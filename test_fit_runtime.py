"""Real spawned-process tests and compact-model equivalence checks."""
from dataclasses import replace
import json
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from fit_runtime import (CompactBank, FitControl, TrainingStore, fitting_worker,
                         poll_fitter, clear_training_store, clear_fit_temporaries)
from online_core import (Config, Epoch, EdgeModelBank, EpochStream, metadata_columns,
                         TRAIN, DRAIN, FIT, ONLINE, WARMUP, STAGE, LABEL, TRAIN_VALID,
                         SEGMENT, VALID, INTENSITY)
from online_experiment import OnlineState, decoder_worker, publish_rows
from util import SharedState


def delayed_fitter(share,cfg,output,control,task):
    while not control.input_ready.wait(.05):
        if not share.is_running.value:return
    time.sleep(1.0)  # Longer than test ring capacity; decoder must keep draining.
    fitting_worker(share,cfg,output,control,task)
    time.sleep(.35)  # A ready artifact must not bypass actual process exit.


def make_bank(mode):
    cfg=replace(Config(),window_size=8,eeg_channels=(0,),bands=((5.,95.),),
                min_samples=2,lda_score_mode=mode)
    rng=np.random.default_rng(7);bank=EdgeModelBank(cfg)
    for edge in range(4):
        for label in range(4):
            for trial in range(5):
                for _ in range(2):
                    x=rng.normal(size=(1,1,4))+label
                    bank.collect(Epoch(edge,100,96,104,x,label,label*5+trial,True,False))
    return cfg,bank


class FitRuntimeTests(unittest.TestCase):
    def test_config_ring_is_independent_of_fit_timeout(self):
        replace(Config(),ring_seconds=2,fit_timeout_seconds=3600).validate()
        for changes in (dict(fit_threads=0),dict(save_full_model=1),dict(fit_shutdown_seconds=0)):
            with self.assertRaises(ValueError):replace(Config(),**changes).validate()

    def test_interrupted_artifact_cleanup_preserves_final_model(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ('frozen_model.joblib.tmp','inference_model.tmp','fit_result.json.tmp',
                         'inference_model.npz','fitter_error.json'):
                (root/name).write_bytes(b'test')
            clear_fit_temporaries(root)
            self.assertEqual({p.name for p in root.iterdir()},
                             {'inference_model.npz','fitter_error.json'})

    def test_compact_both_modes_and_saved_artifact(self):
        for mode in ('in_sample','oof'):
            cfg,bank=make_bank(mode)
            with threadpool_limits(limits=1):bank.fit()
            compact=CompactBank.from_bank(bank)
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'model.npz';compact.save(path,'task')
                restored=CompactBank.load(path,cfg,'task')
                with self.assertRaises(ValueError):CompactBank.load(path,cfg,'other-task')
                with self.assertRaises(ValueError):CompactBank.load(path,replace(cfg,window_size=12),'task')
                for edge in range(4):
                    for x in np.random.default_rng(2).normal(size=(20,1,1,4)):
                        a,sa=bank.predict(edge,x);b,sb=restored.predict(edge,x)
                        self.assertEqual(a,b);np.testing.assert_allclose(sa,sb,rtol=1e-12,atol=1e-12)
                restored.weights['e0_m0_coef_'][0,0]=np.nan
                with self.assertRaises(ValueError):restored.validate()

    def test_fitter_idle_cancellation_and_bad_snapshot(self):
        ctx=mp.get_context('spawn')
        with TemporaryDirectory() as tmp:
            cfg=Config();share=OnlineState(replace(cfg,ring_seconds=.01));control=FitControl()
            share.is_running.value=False
            p=ctx.Process(target=fitting_worker,args=(share,cfg,tmp,control,'cancel'))
            p.start();p.join(15)
            if p.is_alive():p.terminate();p.join();self.fail('Idle fitter did not cancel')
            self.assertEqual(p.exitcode,0);self.assertFalse(control.archive_ready.is_set())
            with self.assertRaises(RuntimeError):poll_fitter(p,control)
            share.is_running.value=True
            root=Path(tmp)/'fit_input';root.mkdir()
            (root/'manifest.json').write_text(json.dumps(dict(task_id='wrong',config={})))
            control.input_ready.set()
            p=ctx.Process(target=fitting_worker,args=(share,cfg,tmp,control,'expected'))
            p.start();p.join(15)
            if p.is_alive():p.terminate();p.join();self.fail('Bad snapshot hung')
            self.assertNotEqual(p.exitcode,0);self.assertTrue(share.failed.value)
            self.assertFalse(control.archive_ready.is_set());self.assertTrue((Path(tmp)/'fitter_error.json').exists())
            clear_training_store(tmp)

    def test_spawned_fit_keeps_decoder_consuming_100_and_500ms(self):
        for ms in (100,500):
            with self.subTest(ms=ms),TemporaryDirectory() as tmp:
                self.run_pipeline(ms,tmp)

    def run_pipeline(self,ms,tmp):
        cfg=replace(Config(),window_ms=ms,eeg_channels=(0,),bands=((5.,95.),),
                    lda_score_mode='in_sample',min_samples=2,ring_seconds=.3,
                    save_full_model=(ms==100))
        # Deliberately undersized test ring: blocked decoder would overrun in .3 s.
        share=OnlineState(cfg);control=FitControl();ctx=mp.get_context('spawn')
        decoder=ctx.Process(target=decoder_worker,args=(share,cfg,tmp,['Aug_FB_LDA'],control,'task'))
        fitter=ctx.Process(target=delayed_fitter,args=(share,cfg,tmp,control,'task'))
        decoder.start();fitter.start();position=0;expected=[];online_epochs={};reference=EpochStream(cfg)
        rng=np.random.default_rng(8)
        def feed(count,stage,label=1,segment=1,stimulus=1,wait=True):
            nonlocal position
            raw=rng.normal(size=(count,9));meta=np.zeros((count,len(metadata_columns(4))))
            meta[:,LABEL]=label;meta[:,TRAIN_VALID]=stage==TRAIN;meta[:,STAGE]=stage
            meta[:,SEGMENT]=segment;meta[:,VALID]=1
            meta[:,INTENSITY+4]=stimulus;meta[:,INTENSITY+6]=1 if stage in (WARMUP,ONLINE) else 0
            for edge in range(4):meta[:,INTENSITY+edge]=(np.arange(position,position+count)+edge*50)%200>=100
            for e in reference.feed(raw,meta):
                if e.training:expected.append([e.edge,e.label,e.segment,e.edge_sample,e.start,e.stop])
                if e.online:online_epochs[e.edge,e.start,e.stop]=e.x.copy()
            publish_rows(share,np.column_stack((raw,np.zeros((count,len(SharedState.STATE_COLUMNS))),meta)))
            position+=count
            if wait:
                deadline=time.perf_counter()+15
                while share.read_idx.value<position:
                    if share.failed.value or time.perf_counter()>deadline:raise AssertionError('Decoder stopped consuming')
                    time.sleep(.001)
        try:
            for label in range(1,5):
                for _ in range(20):feed(200,TRAIN,label,label)
            share.close_idx.value=position
            for _ in range(6):feed(200,DRAIN,stimulus=0)
            self.assertTrue(share.drained.value);self.assertTrue(share.train_ready.value)
            share.fit_requested.value=True
            feed(20,FIT,stimulus=0)
            self.assertTrue(control.input_ready.wait(5))
            before=share.read_idx.value
            for _ in range(70):
                feed(20,FIT,stimulus=0,wait=False)
                time.sleep(.01)
            self.assertGreater(share.read_idx.value,before+500)
            self.assertFalse(share.frozen.value)
            deadline=time.perf_counter()+30
            saw_ready_but_alive=False
            while not control.exited.is_set():
                if time.perf_counter()>deadline:raise AssertionError('Fit exit timed out')
                feed(20,FIT,stimulus=0)
                if control.archive_ready.is_set() and fitter.is_alive():
                    saw_ready_but_alive=True
                    self.assertFalse(share.frozen.value)
                poll_fitter(fitter,control)
                time.sleep(.01)
            self.assertTrue(saw_ready_but_alive)
            while not share.frozen.value:
                if time.perf_counter()>deadline:raise AssertionError('Install timed out')
                feed(20,FIT,stimulus=0)
            self.assertFalse((Path(tmp)/'fit_input').exists())
            share.stage.value=ONLINE;share.test_id.value=1;share.stimulus_id.value=2;share.method_index.value=0
            for _ in range(6):feed(200,WARMUP,stimulus=2)
            for _ in range(10):feed(200,ONLINE,stimulus=2)
            self.assertEqual(share.read_idx.value,share.buff_idx.value)
        finally:
            share.is_running.value=False
            for p in (fitter,decoder):
                p.join(15)
                if p.is_alive():p.terminate();p.join()
        self.assertEqual(fitter.exitcode,0);self.assertEqual(decoder.exitcode,0)
        self.assertFalse(share.failed.value)
        training=json.loads((Path(tmp)/'training.json').read_text())
        self.assertEqual(training['windows'],expected)
        events=control.report()
        order=['snapshot_sealed','fit_started','fit_finished','compact_verified','archive_finished',
               'training_storage_released','worker_finished','worker_exited','model_load_started','model_installed']
        self.assertEqual([events[n] for n in order],sorted(events[n] for n in order))
        self.assertTrue((Path(tmp)/'inference_model.npz').exists())
        self.assertEqual((Path(tmp)/'frozen_model.joblib').exists(),cfg.save_full_model)
        predictions=json.loads((Path(tmp)/'predictions.json').read_text())
        self.assertTrue(predictions)
        compact=CompactBank.load(Path(tmp)/'inference_model.npz',cfg,'task')
        self.assertEqual(compact.cfg.window_size,ms*2)
        scored=[p for p in predictions if p['scores'] is not None]
        self.assertTrue(scored)
        for p in scored:
            x=online_epochs[p['edge']-1,p['start'],p['stop']]
            label,scores=compact.predict(p['edge']-1,x)
            self.assertEqual(p['prediction'],label+1)
            np.testing.assert_allclose(p['scores'],scores,rtol=1e-10,atol=1e-10)


if __name__=='__main__':unittest.main()

"""Process-isolated fitting, chunked calibration storage and compact inference.

No acquisition/display dependencies. Only small shared flags cross processes.
"""
import gc
import json
import multiprocessing as mp
from pathlib import Path
import time
import traceback

import joblib
import numpy as np
from threadpoolctl import threadpool_limits, threadpool_info

from online_core import Config, EdgeModelBank, Epoch, METHODS


EVENTS = ('snapshot_started', 'snapshot_sealed', 'fit_started', 'fit_finished',
          'compact_verified', 'archive_finished', 'training_storage_released',
          'worker_finished', 'worker_exited', 'model_load_started', 'model_installed')


class FitControl:
    def __init__(self):
        self.input_ready = mp.Event()
        self.archive_ready = mp.Event()
        self.exited = mp.Event()
        self.times = mp.RawArray('d', len(EVENTS))
        # Single writer; no lock can be left held if a native fit is terminated.
        self.completed_models = mp.RawValue('i', 0)

    def mark(self, name):
        self.times[EVENTS.index(name)] = time.perf_counter()

    def report(self):
        return {name: self.times[i] or None for i, name in enumerate(EVENTS)}


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


class TrainingStore:
    """Append epochs into fixed-size file mappings; no end-of-training bulk copy."""
    def __init__(self, output, cfg, chunk_epochs=64):
        self.root = Path(output)/'fit_input'
        self.root.mkdir(exist_ok=False)
        self.cfg, self.chunk_epochs = cfg, chunk_epochs
        self.maps, self.entries = {}, []

    def append(self, epoch):
        edge = epoch.edge
        entry = self.maps.get(edge)
        if entry is None or entry[1]['count'] == self.chunk_epochs:
            name = f'edge_{edge}_chunk_{len(self.entries)}.npy'
            array = np.lib.format.open_memmap(self.root/name, mode='w+', dtype=np.float64,
                      shape=(self.chunk_epochs, len(self.cfg.bands), len(self.cfg.eeg_channels),
                             self.cfg.window_size//self.cfg.decimation))
            info = dict(file=name, edge=edge, count=0)
            self.entries.append(info)
            entry = (array, info)
            # Keep earlier mappings until all bank views have been released.
            self.maps[name] = entry
            self.maps[edge] = entry
        array, info = entry
        index = info['count']
        array[index] = epoch.x
        info['count'] += 1
        return Epoch(epoch.edge, epoch.edge_sample, epoch.start, epoch.stop, array[index],
                     epoch.label, epoch.segment, epoch.training, epoch.online)

    def seal(self, bank, task_id):
        manifest = dict(task_id=task_id, config=self.cfg.to_dict(), chunks=self.entries,
                        labels=bank.labels, groups=bank.groups, counts=bank.counts.tolist(),
                        training_index=bank.training_index)
        # Every mmap-backed epoch view must be dropped before closing mappings.
        bank.samples = bank.labels = bank.groups = None
        self.close()
        atomic_json(self.root/'manifest.json', manifest)

    def close(self):
        for key, (array, _) in self.maps.items():
            if isinstance(key, str):
                array._mmap.close()
        self.maps.clear()


def clear_training_store(output):
    """Only known temporary files directly under this run's fit_input directory."""
    root = Path(output).resolve()/'fit_input'
    if not root.exists():
        return
    if root.is_symlink():
        raise RuntimeError('Refusing linked training directory')
    for path in root.iterdir():
        if path.is_symlink() or not (path.name.startswith('edge_') and path.suffix == '.npy'
                                    or path.name in ('manifest.json', 'manifest.json.tmp')):
            raise RuntimeError(f'Unexpected training artifact: {path.name}')
        path.unlink()
    root.rmdir()


def clear_fit_temporaries(output):
    """Parent-only cleanup after both fitter and decoder have stopped."""
    clear_training_store(output)
    root = Path(output).resolve()
    for name in ('frozen_model.joblib.tmp', 'inference_model.tmp',
                 'fit_result.json.tmp', 'fitter_error.json.tmp'):
        path = root/name
        if path.is_symlink():
            raise RuntimeError(f'Refusing linked temporary model: {name}')
        path.unlink(missing_ok=True)


class CompactBank:
    def __init__(self, cfg, weights):
        self.cfg, self.weights = cfg, weights

    @classmethod
    def from_bank(cls, bank):
        arrays = {}
        for edge, (bases, final) in enumerate(bank.banks):
            for index, model in enumerate([*bases, final]):
                prefix = f'e{edge}_m{index}'
                for field in ('coef_', 'intercept_', 'classes_'):
                    arrays[prefix+'_'+field] = np.asarray(getattr(model, field)).copy()
        result = cls(bank.cfg, arrays)
        result.validate()
        return result

    def validate(self):
        expected_keys = set()
        for edge in range(self.cfg.task_m):
            for index in range(len(self.cfg.bands)+1):
                prefix = f'e{edge}_m{index}'
                expected_keys.update(prefix+'_'+f for f in ('coef_', 'intercept_', 'classes_'))
                p = (len(self.cfg.eeg_channels)*self.cfg.window_size//self.cfg.decimation
                     if index < len(self.cfg.bands) else len(self.cfg.bands)*self.cfg.task_m)
                w, b, labels = [self.weights[prefix+'_'+f] for f in ('coef_', 'intercept_', 'classes_')]
                if (w.shape != (self.cfg.task_m,p) or b.shape != (self.cfg.task_m,)
                        or not np.array_equal(labels,np.arange(self.cfg.task_m))
                        or w.dtype != np.float64 or b.dtype != np.float64
                        or not np.isfinite(w).all() or not np.isfinite(b).all()):
                    raise ValueError('Invalid compact LDA parameters')
        if set(self.weights) != expected_keys:
            raise ValueError('Unexpected compact model fields')

    def predict(self, edge, x):
        shape = (len(self.cfg.bands),len(self.cfg.eeg_channels),self.cfg.window_size//self.cfg.decimation)
        if x.shape != shape or not np.isfinite(x).all() or not 0 <= edge < self.cfg.task_m:
            raise ValueError('Invalid prediction epoch')
        def score(index, features):
            prefix = f'e{edge}_m{index}'
            return features.reshape(1,-1) @ self.weights[prefix+'_coef_'].T + self.weights[prefix+'_intercept_']
        z = np.concatenate([score(b,x[b]) for b in range(len(self.cfg.bands))],axis=1)
        scores = score(len(self.cfg.bands),z).ravel()
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite compact scores')
        return int(np.argmax(scores)), scores

    def save(self, path, task_id):
        path=Path(path); temporary=path.with_suffix('.tmp')
        metadata=json.dumps(dict(schema=1,task_id=task_id,config=self.cfg.to_dict()))
        with temporary.open('wb') as handle:
            np.savez(handle,metadata=np.array(metadata),**self.weights)
        temporary.replace(path)

    @classmethod
    def load(cls,path,cfg,task_id):
        with np.load(path,allow_pickle=False) as data:
            metadata=json.loads(data['metadata'].item())
            # JSON normalizes tuples/lists; all configuration values must match.
            if (metadata['schema']!=1 or metadata['task_id']!=task_id
                    or metadata['config']!=json.loads(json.dumps(cfg.to_dict()))):
                raise ValueError('Compact model task/config mismatch')
            result=cls(cfg,{key:data[key] for key in data.files if key!='metadata'})
        result.validate()
        return result


def fitting_worker(share,cfg,output,control,task_id):
    """Own all fit/serialization work; exit before the parent opens test gate."""
    output=Path(output); mappings=[]; bank=None
    try:
        while not control.input_ready.wait(.05):
            if not share.is_running.value:
                return
        if not share.is_running.value:
            return
        manifest=json.loads((output/'fit_input'/'manifest.json').read_text(encoding='utf-8'))
        if manifest['task_id']!=task_id or manifest['config']!=json.loads(json.dumps(cfg.to_dict())):
            raise ValueError('Training snapshot task/config mismatch')
        bank=EdgeModelBank(cfg)
        # Avoid a second copy on load; EdgeModelBank.fit stacks one edge at a time.
        for info in manifest['chunks']:
            name=info['file']
            if Path(name).name!=name:
                raise ValueError('Invalid snapshot path')
            array=np.load(output/'fit_input'/name,mmap_mode='r',allow_pickle=False)
            mappings.append(array)
            bank.samples[info['edge']].extend(array[i] for i in range(info['count']))
        bank.labels=manifest['labels'];bank.groups=manifest['groups']
        bank.counts=np.array(manifest['counts'],dtype=int)
        bank.training_index=manifest['training_index']
        bank.segment_labels={s:y for groups,labels in zip(bank.groups,bank.labels) for s,y in zip(groups,labels)}
        probes=[[(x.copy()) for x in samples[:4]] for samples in bank.samples]
        def check_cancelled():
            if not share.is_running.value:
                raise InterruptedError('Fit cancelled')
        def fitted_one():
            control.completed_models.value+=1
        with threadpool_limits(limits=cfg.fit_threads):
            pools=threadpool_info(); control.mark('fit_started')
            bank.fit(before_fit=check_cancelled, after_fit=fitted_one)
            check_cancelled()
            control.mark('fit_finished')
            compact=CompactBank.from_bank(bank)
            for edge, samples in enumerate(probes):
                for x in samples:
                    a,sa=bank.predict(edge,x);b,sb=compact.predict(edge,x)
                    np.testing.assert_allclose(sa,sb,rtol=1e-10,atol=1e-10)
                    if a!=b:
                        raise RuntimeError('Compact prediction mismatch')
            compact.save(output/'inference_model.npz',task_id)
            # Verify the actual artifact, not just the in-memory export.
            restored=CompactBank.load(output/'inference_model.npz',cfg,task_id)
            for edge,samples in enumerate(probes):
                for x in samples:
                    a,sa=bank.predict(edge,x);b,sb=restored.predict(edge,x)
                    np.testing.assert_allclose(sa,sb,rtol=1e-10,atol=1e-10)
                    if a!=b:raise RuntimeError('Saved compact prediction mismatch')
            control.mark('compact_verified')
            if cfg.save_full_model:
                temporary=output/'frozen_model.joblib.tmp'
                joblib.dump(dict(config=cfg.to_dict(),models={METHODS[0]:bank}),temporary)
                temporary.replace(output/'frozen_model.joblib')
            atomic_json(output/'fit_result.json',dict(task_id=task_id,config=cfg.to_dict(),
                stacking=bank.stacking,counts=bank.counts.tolist(),threadpools=pools,
                fit_seconds=control.times[EVENTS.index('fit_finished')]-control.times[EVENTS.index('fit_started')],
                full_archive=cfg.save_full_model,completed_models=control.completed_models.value))
            control.mark('archive_finished')
        bank=None;probes=None;compact=None;restored=None;array=None
        gc.collect()
        for mapping in mappings:mapping._mmap.close()
        mappings.clear()
        clear_training_store(output)
        control.mark('training_storage_released')
        control.mark('worker_finished')
        control.archive_ready.set()
    except BaseException as exc:
        atomic_json(output/'fitter_error.json',dict(error=str(exc),traceback=traceback.format_exc()))
        share.failed.value=True
        raise
    finally:
        bank=None
        gc.collect()
        for mapping in mappings:
            mapping._mmap.close()


def poll_fitter(process,control):
    """Parent-only: a successful result is not ready until the OS process exits."""
    if control.exited.is_set() or process.is_alive():
        return
    process.join(timeout=0)
    if process.exitcode!=0 or not control.archive_ready.is_set():
        raise RuntimeError('Fitting worker exited without complete model/archive/cleanup')
    control.mark('worker_exited')
    control.exited.set()

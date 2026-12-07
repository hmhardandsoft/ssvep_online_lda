"""GC policy boundaries, live-loop ordering and cleanup fault injection."""
from contextlib import ExitStack
from dataclasses import replace
import gc
import json
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from gc_runtime import MainThreadGC, GC_POLICIES
from online_core import Config, TRAIN, DRAIN, FIT, CATCHUP, WAIT_TEST, WARMUP, ONLINE, END, STAGES
import online_experiment as live
from timing_diagnostics import TimingDiagnostics, interval_scope


def worker_gc_state(result):
    result.value = gc.isenabled()


class GCTests(unittest.TestCase):
    def setUp(self):
        self.initial = gc.isenabled()
        self.thresholds = gc.get_threshold()

    def tearDown(self):
        gc.enable() if self.initial else gc.disable()
        self.assertEqual(gc.get_threshold(), self.thresholds)

    def test_policies_and_repeated_extra_training(self):
        for initial in (False, True):
            for policy in GC_POLICIES:
                gc.enable() if initial else gc.disable()
                control = MainThreadGC(policy)
                with patch('gc_runtime.gc.collect', return_value=0) as collect:
                    control.prepare('training', 'waiting', -1)
                    self.assertEqual(gc.isenabled(), initial and policy != 'stimulus_paused')
                    for block in range(3):
                        control.end_stimulus('draining', block)
                        self.assertEqual(gc.isenabled(), initial)
                        control.resume_training('draining', block)
                        self.assertEqual(gc.isenabled(), initial and policy != 'stimulus_paused')
                    control.end_stimulus('draining', 4)
                    control.prepare('test', 'catchup', 5)
                    self.assertEqual(collect.call_count, {'default': 0, 'precollect': 1,
                                                        'stimulus_paused': 2}[policy])
                    control.restore()
                    self.assertEqual(gc.isenabled(), initial)
        with self.assertRaises(ValueError):
            Config(gc_policy='invalid').validate()
        for stage in ('training', 'test_warmup', 'online'):
            with self.assertRaises(ValueError): control.prepare('test', stage, 0)
            with self.assertRaises(ValueError): control.resume_training(stage, 0)

    def test_spawned_process_is_not_paused(self):
        ctx = mp.get_context('spawn')
        result = ctx.RawValue('i', -1)
        control = MainThreadGC('stimulus_paused')
        process = ctx.Process(target=worker_gc_state, args=(result,))
        try:
            control.prepare('training', 'waiting', -1)
            process.start()
            process.join(15)
            self.assertEqual(process.exitcode, 0)
            self.assertEqual(result.value, 1)
        finally:
            control.restore()
            if process.pid and process.is_alive():
                process.terminate()
                process.join(5)

    def test_cli_override_and_saved_config(self):
        with TemporaryDirectory() as tmp:
            cfg = Path(tmp)/'input.json'
            cfg.write_text(json.dumps(dict(gc_policy='default')), encoding='utf-8')
            output = Path(tmp)/'run'
            with patch.object(live, 'run_live', return_value=0) as run:
                self.assertEqual(live.main(['--config', str(cfg), '--output', str(output),
                                           '--gc-policy', 'stimulus_paused']), 0)
            self.assertEqual(run.call_args.args[0].gc_policy, 'stimulus_paused')
            self.assertEqual(json.loads((output/'config.json').read_text())['gc_policy'],
                             'stimulus_paused')

    def test_record_failure_does_not_mask_original_exception_or_restore(self):
        def fail_run(cfg, output, control, *args):
            control.prepare('training', 'waiting', -1)
            raise RuntimeError('original failure')
        for initial in (True, False):
            gc.enable() if initial else gc.disable()
            with patch.object(live, '_run_live', fail_run), \
                 patch.object(MainThreadGC, 'save', side_effect=OSError('disk failure')):
                with self.assertRaisesRegex(RuntimeError, 'original failure'):
                    live.run_live(Config(), 'unused')
            self.assertEqual(gc.isenabled(), initial)

    def test_gc_attribution_and_interval_scopes(self):
        timing = TimingDiagnostics()
        timing.stage = 'draining'
        timing.presented('training', 10.)
        timing.attach()
        try:
            gc.collect(2)
        finally:
            timing.detach()
        event = timing.gc_events[-1]
        self.assertEqual(event['stage'], 'draining')
        self.assertEqual(event['presented_stage_at_start'], 'training')
        self.assertEqual(event['last_swap_at_start'], 10.)
        self.assertGreater(event['thread_native_id'], 0)
        for a, b, expected in [('training', 'draining', 'transition'),
                               ('catchup', 'catchup', 'non_stimulus'),
                               ('test_warmup', 'online', 'stimulus')]:
            self.assertEqual(interval_scope(dict(stage=a), dict(stage=b)), expected)

    def exercise_live(self, *, initial=True, failure=None, diagnostics=True):
        """Real display loop/scheduler, fake hardware and accelerated wall clock."""
        gc.enable() if initial else gc.disable()
        cfg = replace(Config(), training_blocks=1, max_extra_blocks=2,
                      ring_seconds=2, test_trials_per_target=1,
                      timing_diagnostics=diagnostics)
        share = live.OnlineState(cfg)
        schedule = live.Schedule(cfg)
        clock = SimpleNamespace(now=100.)
        observed = []
        prepared = []
        reentered = False
        stale_after_prepare = False
        ready_checks = []
        cleanup_seen = False
        def now():
            clock.now += .01
            share.last_batch.value = clock.now
            return clock.now
        def training_ready(*args):
            nonlocal stale_after_prepare
            ready_checks.append(len(prepared))
            if prepared and not stale_after_prepare:
                stale_after_prepare = True
                return False
            return True
        original_advance = schedule.advance
        def advance(t, state, start_test=False):
            nonlocal reentered
            if failure == 'training' and schedule.stage == TRAIN:
                raise RuntimeError('injected training failure')
            if schedule.stage in (TRAIN, ONLINE) and schedule.cue_start is not None:
                schedule.cue_start = t-6
            if schedule.stage == DRAIN:
                state.drained.value = True
                state.train_ready.value = schedule.blocks == 3
            if schedule.stage == FIT:
                if failure == 'fit': raise RuntimeError('injected fit failure')
                if failure == 'fit_timeout':
                    schedule.stage_start = t-cfg.fit_timeout_seconds-1
                else:
                    state.frozen.value = True
            if schedule.stage == WAIT_TEST and not reentered:
                state.frozen.value = False
                original_advance(t, state, start_test=True)
                state.frozen.value = True
                reentered = True
                return
            if failure == 'online' and schedule.stage == ONLINE:
                raise RuntimeError('injected online failure')
            original_advance(t, state, start_test)
        stim = SimpleNamespace(window='window', refresh_rate=120, _space_pressed=False,
            _draw_waiting_outlines=lambda: None,
            _draw_centered_text_5x7=lambda *a, **k: None,
            _phase_intensities_for_frame=lambda f: [1.]*4)
        pending_stage = 'waiting'
        presented_stage = 'waiting'
        def draw(*args):
            nonlocal pending_stage
            pending_stage = STAGES[args[3]]
            if args[3] in (TRAIN, WARMUP, ONLINE):
                self.assertFalse(gc.isenabled())
            return 0.
        def swap(*args):
            nonlocal presented_stage
            if (presented_stage in ('training', 'test_warmup', 'online')
                    and pending_stage not in ('training', 'test_warmup', 'online')):
                self.assertFalse(gc.isenabled())
            observed.append((pending_stage, gc.isenabled()))
            presented_stage = pending_stage
        def clear(*args):
            nonlocal pending_stage
            pending_stage = 'ended' if cleanup_seen else 'waiting'
        def closing(*args):
            nonlocal cleanup_seen
            if failure == 'acquisition' and schedule.cue_start is not None:
                share.failed.value = True
            close = (failure == 'startup_close'
                     or failure == 'training_close' and schedule.cue_start is not None
                     or failure == 'online_close' and schedule.stage == ONLINE)
            if close: cleanup_seen = True
            return close
        def prepare(control, phase, stage, frame):
            self.assertNotIn(presented_stage, ('training', 'test_warmup', 'online'))
            prepared.append(phase)
            if phase == 'test':
                schedule.caught_since = clock.now-100  # Must be invalidated.
            real_prepare(control, phase, stage, frame)
            clock.now += 2  # GC time must not count toward catchup stability.
        real_prepare = MainThreadGC.prepare
        real_end = MainThreadGC.end_stimulus
        def end(control, stage, frame):
            self.assertEqual(presented_stage, 'draining')
            real_end(control, stage, frame)
        class Process:
            pid = 123
            exitcode = 0
            def __init__(self, **kw): self.name = kw['name']
            def start(self):
                self_outer.assertEqual(gc.isenabled(), initial)
            def is_alive(self): return share.is_running.value
            def join(self, **kw): pass
        self_outer = self
        glfw = SimpleNamespace(window_should_close=closing, swap_buffers=swap,
            poll_events=lambda: setattr(stim, '_space_pressed', True),
            destroy_window=lambda w: None, terminate=lambda: None)
        graphics = SimpleNamespace(SSVEPStimulator=lambda *a, **k: stim,
                                   glClear=clear, GL_COLOR_BUFFER_BIT=1)
        real_close = live.RenderTraceContext.close
        def close_trace(trace):
            self.assertEqual(gc.isenabled(), initial)
            self.assertNotIn(presented_stage, ('training', 'test_warmup', 'online'))
            real_close(trace)
            if failure == 'cleanup': raise RuntimeError('injected cleanup failure')
        with TemporaryDirectory() as output, ExitStack() as stack:
            for target, value in [('OnlineState', lambda cfg: share), ('Schedule', lambda cfg: schedule),
                                  ('training_ready', training_ready), ('draw_frame', draw),
                                  ('poll_fitter', lambda *a: None)]:
                stack.enter_context(patch.object(live, target, value))
            stack.enter_context(patch.object(schedule, 'advance', advance))
            stack.enter_context(patch.object(live.mp, 'Process', Process))
            stack.enter_context(patch.object(live.time, 'perf_counter', now))
            stack.enter_context(patch.object(live.time, 'sleep', lambda t: None))
            stack.enter_context(patch.object(live.RenderTraceContext, 'close', close_trace))
            stack.enter_context(patch.object(live.RenderTraceContext, 'display', lambda *a: None))
            stack.enter_context(patch.object(TimingDiagnostics, 'attach', lambda *a: None))
            stack.enter_context(patch.object(MainThreadGC, 'prepare', prepare))
            stack.enter_context(patch.object(MainThreadGC, 'end_stimulus', end))
            stack.enter_context(patch.dict('sys.modules', glfw=glfw, SSVEP_stimulator=graphics))
            if failure == 'cleanup':
                with self.assertRaisesRegex(RuntimeError, 'cleanup failure'):
                    live.run_live(cfg, output, simulate=True)
            else:
                code = live.run_live(cfg, output, simulate=True)
                self.assertEqual(code, 0 if failure in
                                 (None, 'startup_close', 'training_close', 'online_close') else 1)
            self.assertEqual(gc.isenabled(), initial)
            report = json.loads((Path(output)/'gc_policy.json').read_text())
            self.assertEqual(report['restored_enabled'], initial)
            if failure is None:
                self.assertEqual(prepared, ['training', 'test'])
                self.assertTrue(reentered)
                self.assertTrue(stale_after_prepare)
                self.assertGreaterEqual(ready_checks.count(1), 2)
                extras = [c for c in report['checkpoints'] if c['event'] == 'extra_training_paused']
                self.assertEqual(len(extras), 2)
                self.assertTrue(all(not c['enabled'] for c in extras))
                test_gc = next(c for c in report['checkpoints']
                               if c['event'] == 'explicit_collection' and c['phase'] == 'test')
                self.assertGreater(schedule.test_ready_time-test_gc['stop'],
                                   2+cfg.catchup_hold_seconds)
                self.assertTrue(any(stage == 'online' for stage, _ in observed))

    def test_live_extra_blocks_readiness_reentry_and_original_states(self):
        for initial in (True, False):
            with self.subTest(initial=initial): self.exercise_live(initial=initial)

    def test_live_failures_and_disabled_diagnostics(self):
        for failure in ('startup_close', 'training_close', 'online_close', 'training',
                        'acquisition', 'fit', 'fit_timeout', 'online', 'cleanup'):
            with self.subTest(failure=failure):
                self.exercise_live(failure=failure, diagnostics=False)


if __name__ == '__main__':
    unittest.main()

"""Diagnostic protocol checks with a fake display; no amplifier or real window."""
import csv
import gc
import json
# Load shared-memory classes before patch.dict(sys.modules); otherwise its restore
# can unload lazy imports still referenced by multiprocessing's global caches.
import multiprocessing.heap
import multiprocessing.sharedctypes
import multiprocessing.synchronize
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import online_experiment as experiment
from online_core import Config
from waiting_diagnostics import waiting_sleep, validate_options


class DisplayTests(unittest.TestCase):
    def test_zero_sleep_does_not_yield_thread(self):
        with patch('waiting_diagnostics.time.sleep') as sleep:
            waiting_sleep(0)
            sleep.assert_not_called()
            waiting_sleep(10)
            sleep.assert_called_once_with(.01)

    def test_invalid_options(self):
        for value in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                validate_options(False, value)
        for simulate, headless in ((True, False), (False, True), (True, True)):
            with self.assertRaises(ValueError):
                validate_options(True, 0, simulate, headless)

    def run_display(self, sleep_ms, cancel=False, fail_draw=False, diagnostics=True):
        clock = SimpleNamespace(now=100., swaps=0)
        stim = SimpleNamespace(window=object(), refresh_rate=600, _space_pressed=False,
            positions=[(0, 0)]*4, _draw_waiting_outlines=Mock(),
            _draw_centered_text_5x7=Mock(), _draw_target_square=Mock(), _draw_cue=Mock(),
            _phase_intensities_for_frame=lambda f: [float(2*((f+i*15)%60)<60) for i in range(4)])
        def swap(window):
            clock.now += .1  # Accelerated virtual frames, not a timing-performance test.
            clock.swaps += 1
        def poll():
            if clock.swaps == 2:
                stim._space_pressed = True
        glfw = Mock()
        glfw.swap_buffers.side_effect = swap
        glfw.poll_events.side_effect = poll
        glfw.window_should_close.side_effect = lambda window: cancel and clock.swaps >= 1
        glfw.get_window_attrib.return_value = 1
        for name in ('focus', 'iconify', 'refresh', 'framebuffer_size'):
            getattr(glfw, 'set_window_'+name+'_callback' if name in ('focus','iconify','refresh')
                    else 'set_framebuffer_size_callback').return_value = None
        graphics = Mock()
        graphics.SSVEPStimulator.return_value = stim
        if fail_draw:
            stim._draw_target_square.side_effect = RuntimeError('injected draw failure')
        initial_gc = gc.isenabled()
        with tempfile.TemporaryDirectory() as folder, patch.dict('sys.modules',
                {'glfw': glfw, 'SSVEP_stimulator': graphics}), \
                patch('online_experiment.mp.Process', side_effect=AssertionError('worker started')), \
                patch('online_experiment.RenderTraceContext'), \
                patch('online_experiment.draw_cue_progress'), \
                patch('online_experiment.time.perf_counter', side_effect=lambda: clock.now), \
                patch('waiting_diagnostics.time.sleep', side_effect=lambda sec: setattr(clock, 'now', clock.now+sec)) as sleep:
            cfg = Config(training_blocks=1, ring_seconds=1, refresh_rate=600,
                         window_ms=100, timing_diagnostics=diagnostics)
            code = experiment.run_live(cfg, Path(folder), display_only=True, waiting_sleep_ms=sleep_ms)
            p = Path(folder)
            summary = json.loads((p/'summary.json').read_text())
            events = json.loads((p/'events.json').read_text())
            with (p/'frames.csv').open(encoding='utf-8-sig') as frame_file:
                frames = list(csv.DictReader(frame_file))
            waiting = json.loads((p/'waiting_timing_summary.json').read_text()) if diagnostics else None
            self.assertEqual(gc.isenabled(), initial_gc)
            self.assertTrue(summary['display_only'])
            self.assertNotIn('tests', summary)
            self.assertNotIn('time_accuracy', summary)
            for name in ('EEG.mat', 'recording.npz', 'training.json', 'predictions.json',
                         'frozen_model.joblib', 'fit_lifecycle.json', 'pipeline_timing_summary.json'):
                self.assertFalse((p/name).exists(), name)
            if sleep_ms == 0:
                sleep.assert_not_called()
            else:
                self.assertTrue(sleep.called)
                self.assertTrue(all(call.args == (.01,) for call in sleep.call_args_list))
            return code, summary, events, frames, waiting

    def test_display_protocol_shared_render_path_both_wait_conditions(self):
        for sleep_ms in (0, 10):
            with self.subTest(sleep_ms=sleep_ms):
                code, summary, events, frames, waiting = self.run_display(sleep_ms)
                self.assertEqual(code, 0)
                self.assertTrue(summary['completed'])
                train = [e for e in events if e['stage']=='training']
                self.assertEqual(len(train), 4)
                self.assertEqual(sorted(e['cue'] for e in train), [1,2,3,4])
                self.assertEqual(events[-1]['stage'], 'draining')
                self.assertTrue(all(b['time']-a['time'] >= 5 for a,b in zip(train, events[1:])))
                self.assertEqual(waiting['frame_rows'], 2)
                self.assertEqual(waiting['complete_rows'], 2)
                self.assertEqual(waiting['waiting_sleep_ms'], sleep_ms)
                self.assertTrue(all(f['stage'] in ('training', 'draining') for f in frames))
                for f in frames:
                    if f['stage']=='training':
                        n=int(f['stimulus_frame'])
                        self.assertEqual(json.loads(f['intensity']), [float(2*((n+i*15)%60)<60) for i in range(4)])

    def test_close_during_wait_saves_incomplete_run(self):
        code, summary, events, frames, waiting = self.run_display(0, cancel=True)
        self.assertEqual(code, 0)
        self.assertFalse(summary['completed'])
        self.assertEqual(events, [])
        self.assertEqual(waiting['frame_rows'], 1)
        self.assertIsNone(waiting['space_accepted_at'])

    def test_draw_failure_saved_and_gc_restored(self):
        code, summary, *_ = self.run_display(0, fail_draw=True)
        self.assertEqual(code, 1)
        self.assertFalse(summary['completed'])
        self.assertIn('injected draw failure', summary['error'])

    def test_diagnostics_can_be_disabled(self):
        code, summary, *_, waiting = self.run_display(0, diagnostics=False)
        self.assertEqual(code, 0)
        self.assertTrue(summary['completed'])
        self.assertIsNone(waiting)


if __name__ == '__main__':
    unittest.main()

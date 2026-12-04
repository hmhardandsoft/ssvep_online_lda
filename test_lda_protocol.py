"""Protocol invariants, randomized schedule properties and single-bank fitting."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import random
import unittest
from unittest.mock import patch

import numpy as np
from online_core import Config, CausalFilterBank, METHODS, fit_lda, WAIT_TEST, WARMUP, ONLINE, END
from online_experiment import Schedule, OnlineState, balanced_test_trials, main


class ProtocolTests(unittest.TestCase):
    def test_defaults_and_both_display_configs(self):
        configs = [Config()] + [Config(**json.loads(p.read_text())) for p in
                               Path(__file__).parent.glob('online_config*.json')]
        for cfg in configs:
            cfg.validate()
            self.assertEqual((cfg.task_m, cfg.method, cfg.training_blocks), (4, 'Aug_FB_LDA', 10))
            self.assertEqual(cfg.online_cue_count, 32)
            self.assertFalse(cfg.enable_rereference)
            self.assertNotIn('online_seconds', cfg.to_dict())
            self.assertNotIn('online_stop_mode', cfg.to_dict())
        self.assertEqual(METHODS, ('Aug_FB_LDA',))

    def test_invalid_protocol_configuration_rejected(self):
        for changes in (dict(task_m=2), dict(method='Aug_FB_TRCA'), dict(online_mode='uncued'),
                        dict(test_trials_per_target=0), dict(test_trials_per_target=-1),
                        dict(test_trials_per_target=1.5), dict(test_trials_per_target=True),
                        dict(train_cue_seconds=(3, 5)), dict(online_cue_seconds=(2, 5))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(Config(), **changes).validate()
        with self.assertRaises(TypeError):
            Config(online_seconds=120)
        with self.assertRaises(SystemExit) as error:
            main(['--online-seconds', '120'])
        self.assertEqual(error.exception.code, 2)

    def test_balanced_sequence_many_seeds_and_sizes(self):
        nonblock_seen = False
        for count in (1, 2, 8, 31):
            cfg = replace(Config(), test_trials_per_target=count)
            for seed in range(250):
                trials = balanced_test_trials(cfg, random.Random(seed))
                labels = [t for t, _ in trials]
                self.assertEqual(Counter(labels), {t: count for t in range(1, 5)})
                self.assertTrue(all(a != b for a, b in zip(labels, labels[1:])))
                self.assertTrue(all(3 <= d <= 5 for _, d in trials))
                nonblock_seen |= any(len(set(labels[i:i+4])) < 4 for i in range(0, len(labels), 4))
                self.assertEqual(trials, balanced_test_trials(cfg, random.Random(seed)))
        self.assertTrue(nonblock_seen)

    def test_training_fixed_duration_and_balanced_blocks(self):
        schedule = Schedule(Config())
        self.assertEqual(len(schedule.cues), 40)
        self.assertEqual([d for _, d in schedule.cues], [5.]*40)
        for i in range(0, 40, 4):
            self.assertEqual({t for t, _ in schedule.cues[i:i+4]}, {1, 2, 3, 4})
        self.assertTrue(all(a[0] != b[0] for a, b in zip(schedule.cues, schedule.cues[1:])))
        schedule.add_block()
        self.assertEqual([d for _, d in schedule.cues[-4:]], [5.]*4)

    def test_single_test_waits_for_space_and_completes_last_trial(self):
        cfg = Config()
        s = Schedule(cfg)
        share = OnlineState(replace(cfg, ring_seconds=.005))
        share.frozen.value = True
        share.last_batch.value = 10.
        s.stage = WAIT_TEST
        s.advance(10., share, start_test=True)  # No visible prompt yet.
        self.assertEqual(s.stage, WAIT_TEST)
        s.test_ready_time = 10.
        s.advance(10., share)
        self.assertEqual(s.stage, WAIT_TEST)
        s.advance(10., share, start_test=True)
        self.assertEqual(s.stage, WARMUP)
        s.test_stimulus_start = 10.
        share.last_batch.value = 10.5
        s.advance(10.5, share)
        self.assertEqual(s.stage, ONLINE)
        s.online_start = now = 10.5
        self.assertEqual(s.method_order, ['Aug_FB_LDA'])
        self.assertEqual(len(s.test_records), 1)
        for trial in range(32):
            s.cue_start = now
            duration = s.cue()[1]
            s.advance(now+duration-.001, share)
            self.assertEqual(s.stage, ONLINE)
            self.assertEqual(s.test_records[0]['cue_count_completed'], trial)
            now += duration+.001
            s.advance(now, share)
            self.assertEqual(s.stage, END if trial == 31 else ONLINE)
        record = s.test_records[0]
        self.assertEqual(record['completed_per_target'], [8]*4)
        self.assertEqual(record['presented_per_target'], [8]*4)
        self.assertEqual(record['stop_reason'], 'completed_cue_count')
        self.assertEqual(record['cue_count_completed'], 32)

    def test_partial_trial_is_not_counted_as_completed(self):
        s = Schedule(Config())
        s.stage = ONLINE
        s.online_start = s.cue_start = 10.
        s.next_online()
        s.cue_start = 10.
        share = OnlineState(replace(Config(), ring_seconds=.005))
        s.advance(11., share)
        self.assertEqual(sum(s.test_records[0]['presented_per_target']), 1)
        self.assertEqual(sum(s.test_records[0]['completed_per_target']), 0)
        self.assertIsNone(s.test_records[0]['stop_reason'])

    def test_default_filter_ignores_reference_channels(self):
        raw = np.random.default_rng(44).normal(size=(2000, 9))
        changed = raw.copy()
        changed[:, (1, 7)] += 10000
        _, a = CausalFilterBank(Config()).process(raw)
        _, b = CausalFilterBank(Config()).process(changed)
        np.testing.assert_array_equal(a, b)
        _, referenced = CausalFilterBank(Config(enable_rereference=True)).process(changed)
        self.assertFalse(np.allclose(a, referenced))

    def test_fits_original_bank_exactly_once(self):
        from unittest.mock import Mock
        bank = Mock()
        bank.fit.return_value = bank
        self.assertEqual(fit_lda(bank), {'Aug_FB_LDA': bank})
        bank.fit.assert_called_once_with()

    def test_rendered_phase_samples_match_original_four_target_formula(self):
        from fractions import Fraction
        from SSVEP_stimulator import SSVEPStimulator
        for rate in (120, 600):
            stim = SSVEPStimulator.__new__(SSVEPStimulator)
            step = Fraction(10, rate)
            stim.task_m = 4
            stim.phase_step_num, stim.phase_step_den = step.numerator, step.denominator
            stim.phase_denominator = step.denominator*4
            for frame in range(rate):
                expected = [float(2*((frame*step.numerator*4+i*step.denominator) %
                                     (step.denominator*4)) < step.denominator*4) for i in range(4)]
                self.assertEqual(stim._phase_intensities_for_frame(frame), expected)


if __name__ == '__main__':
    unittest.main()

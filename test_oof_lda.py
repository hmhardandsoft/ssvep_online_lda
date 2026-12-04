"""Segment leakage, OOF coverage, calibration readiness and deployment refit."""
from dataclasses import replace
from collections import Counter
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import joblib
from threadpoolctl import threadpool_limits

from online_core import Config, EdgeModelBank, Epoch
from online_experiment import main, run_replay


def make_bank(segments_per_class=5, repeats=2):
    cfg = replace(Config(), window_size=8, eeg_channels=(0,), bands=((5., 95.),), min_samples=2)
    bank = EdgeModelBank(cfg)
    for edge in range(4):
        for label in range(4):
            for trial in range(segments_per_class):
                segment = label*100+trial
                for i in range(repeats):
                    x = np.array([[[segment, i, label, edge]]], dtype=float)
                    bank.collect(Epoch(edge, 100, 96, 104, x, label, segment, True, False))
    return bank


class OOFTests(unittest.TestCase):
    def test_fold_configuration_validation(self):
        self.assertEqual(Config().lda_oof_folds, 5)
        for invalid in (1, True, 2.5):
            with self.assertRaises(ValueError):
                replace(Config(), lda_oof_folds=invalid).validate()

    def test_replay_default_and_explicit_training_segment_count(self):
        for argument, expected in (([], 40), (['--replay-train-segments', '24'], 24)):
            with TemporaryDirectory() as temporary, patch('online_experiment.run_replay', return_value=0) as replay:
                output = Path(temporary)/'run'
                self.assertEqual(main(['--replay-eeg', 'eeg.mat', '--replay-states', 'states.mat',
                                       '--output', str(output), *argument]), 0)
                self.assertEqual(replay.call_args.args[-1], expected)
                self.assertEqual(json.loads((output/'config.json').read_text())['lda_oof_folds'], 5)

    def test_replay_rejects_too_few_segments_before_filtering(self):
        labels = np.tile(np.arange(1, 5), 6)
        states = np.zeros((len(labels), 18))
        states[:, 1], states[:, 2] = 4, labels
        eeg = dict(data=np.zeros((len(labels), 9)), Fs=np.array(2000))
        state = dict(states=states, Fs=np.array(2000))
        with patch('online_experiment.loadmat', side_effect=[eeg, state]), \
             self.assertRaisesRegex(ValueError, '5 training segments per class'):
            run_replay(Config(), '.', 'eeg.mat', 'states.mat', 10)

    def test_many_epochs_cannot_replace_independent_segments(self):
        bank = make_bank(segments_per_class=4, repeats=10)
        self.assertTrue(np.all(bank.counts >= bank.cfg.min_samples))
        self.assertFalse(bank.ready())
        with self.assertRaisesRegex(RuntimeError, 'segment folds'):
            bank.fit()

    def test_inconsistent_segment_label_rejected(self):
        bank = make_bank()
        with self.assertRaisesRegex(ValueError, 'one class label'):
            bank.collect(Epoch(0, 100, 96, 104, np.zeros((1, 1, 4)), 1, 0, True, False))

    def test_missing_class_in_one_edge_fold_is_not_ready(self):
        bank = make_bank()
        # Remove the only segment of class 0 in one held fold for edge 0.
        keep = np.array(bank.groups[0]) != 0
        bank.groups[0] = list(np.array(bank.groups[0])[keep])
        bank.labels[0] = list(np.array(bank.labels[0])[keep])
        bank.samples[0] = list(np.array(bank.samples[0])[keep])
        bank.counts[0, 0] -= 2
        self.assertTrue(np.all(bank.counts >= bank.cfg.min_samples))
        self.assertFalse(bank.ready())

    def test_500ms_features_and_model_roundtrip(self):
        cfg = replace(Config(), window_ms=500, eeg_channels=(0,), bands=((5., 95.),), min_samples=2)
        bank = EdgeModelBank(cfg)
        rng = np.random.default_rng(19)
        templates = rng.normal(size=(4, 1, 1, 500))
        for edge in range(4):
            for label in range(4):
                for segment in range(5):
                    for _ in range(2):
                        x = templates[label] + rng.normal(0, .05, (1, 1, 500))
                        bank.collect(Epoch(edge, 1000, 500, 1500, x, label, label*5+segment, True, False))
        with threadpool_limits(limits=1):
            bank.fit()
            buffer = io.BytesIO()
            joblib.dump(bank, buffer)
            buffer.seek(0)
            restored = joblib.load(buffer)
            self.assertEqual(restored.stacking, json.loads(json.dumps(bank.stacking)))
            for edge in range(4):
                self.assertEqual(restored.banks[edge][0][0].n_features_in_, 500)
                for label in range(4):
                    actual, scores = restored.predict(edge, templates[label])
                    self.assertEqual(actual, label)
                    np.testing.assert_array_equal(scores, bank.predict(edge, templates[label])[1])

    def test_every_oof_prediction_excludes_entire_segment_and_refits_all_data(self):
        bank = make_bank()
        self.assertTrue(bank.ready())
        assignment = bank._oof_assignment()
        self.assertEqual(assignment, make_bank()._oof_assignment())
        self.assertEqual(set(assignment.values()), set(range(5)))
        for fold in range(5):
            self.assertEqual({bank.segment_labels[s] for s, f in assignment.items() if f == fold}, set(range(4)))
        fitted, predicted = [], []

        class LeakageDetector:
            def __init__(self, **kwargs):
                pass

            def fit(self, x, y):
                self.segments = set(x[:, 0])
                fitted.append((x.copy(), y.copy()))
                return self

            def decision_function(self, x):
                # The first feature encodes the segment, shared by every epoch
                # of that trial. This catches epoch-wise splits and in-sample scoring.
                if self.segments.intersection(x[:, 0]):
                    raise AssertionError('Segment leaked into its OOF fitting partition')
                predicted.extend(x[:, 0].tolist())
                return np.tile([1., 2., 3., 4.], (len(x), 1))

        with patch('online_core.LinearDiscriminantAnalysis', LeakageDetector):
            bank.fit()
        self.assertTrue(bank.frozen)
        self.assertTrue(bank.ready())
        # Per edge: 5 fold fits, 1 full-data base fit, 1 meta fit.
        self.assertEqual(len(fitted), 4*7)
        self.assertEqual(len(predicted), 4*40)
        self.assertEqual(Counter(predicted), {s: 8 for s in assignment})
        for edge in range(4):
            self.assertEqual(len(fitted[edge*7+5][0]), 40)
            np.testing.assert_array_equal(fitted[edge*7+6][0], np.tile([1., 2., 3., 4.], (40, 1)))
        self.assertEqual({s['segment']: s['fold'] for s in bank.stacking['segment_folds']}, assignment)


if __name__ == '__main__':
    unittest.main()

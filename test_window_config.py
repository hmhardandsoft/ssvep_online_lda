"""Millisecond configuration reaches the decoder and saved run configuration."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from online_core import Config, EpochStream, metadata_columns, LABEL, TRAIN_VALID, STAGE, TRAIN, SEGMENT, VALID, INTENSITY
from online_experiment import main


class WindowConfigTests(unittest.TestCase):
    def test_milliseconds_legacy_precedence_and_roundtrip(self):
        for options, samples in (({}, 200), ({'window_size': 1000}, 1000),
                                 ({'window_ms': 500}, 1000),
                                 ({'window_size': 200, 'window_ms': 500}, 1000),
                                 ({'window_size': 1000, 'window_ms': None}, 1000)):
            with self.subTest(options=options):
                cfg = Config(**options).validate()
                self.assertEqual(cfg.window_size, samples)
                saved = json.loads(json.dumps(cfg.to_dict()))
                self.assertEqual(saved['window_ms'], samples/2)
                self.assertEqual(Config(**saved).validate().window_size, samples)

    def test_invalid_milliseconds_rejected(self):
        for value in (0, -100, True, '500', float('nan'), float('inf'), .1, 100.5, 101, 4000):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Config(window_ms=value).validate()

    def test_500ms_stream_uses_1000_raw_and_500_decimated_samples(self):
        cfg = Config(window_ms=500).validate()
        raw = np.zeros((3000, 9))
        meta = np.zeros((len(raw), len(metadata_columns(4))))
        meta[:, LABEL] = meta[:, TRAIN_VALID] = meta[:, SEGMENT] = meta[:, VALID] = 1
        meta[:, STAGE] = TRAIN
        meta[:, INTENSITY+4] = 1
        for edge in range(4):
            meta[:, INTENSITY+edge] = (np.arange(len(raw))+edge*50) % 200 >= 100
        epochs = EpochStream(cfg).feed(raw, meta)
        self.assertTrue(epochs)
        for epoch in epochs:
            self.assertEqual((epoch.start, epoch.stop), (epoch.edge_sample-500, epoch.edge_sample+500))
            self.assertEqual(epoch.x.shape, (10, 6, 500))

    def test_config_file_reaches_live_entry_and_saved_config(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root/'input.json'
            config.write_text(json.dumps({'window_ms': 500}), encoding='utf-8')
            output = root/'run'
            with patch('online_experiment.run_live', return_value=0) as live:
                self.assertEqual(main(['--config', str(config), '--output', str(output)]), 0)
            self.assertEqual(live.call_args.args[0].window_size, 1000)
            saved = json.loads((output/'config.json').read_text())
            self.assertEqual(saved['window_size'], 1000)
            self.assertEqual(saved['window_ms'], 500)


if __name__ == '__main__':
    unittest.main()

"""Buffered startup-wait probes; no GL calls and no per-frame file writes."""
import csv
import json
import time
from pathlib import Path

import numpy as np


COLUMNS = ('draw_begin', 'clear_end', 'draw_end', 'swap_before', 'swap_after',
           'poll_end', 'sleep_before', 'sleep_after', 'prompt_visible')


def validate_options(display_only, waiting_sleep_ms, simulate=False, headless=False):
    if not np.isfinite(waiting_sleep_ms) or waiting_sleep_ms < 0:
        raise ValueError('waiting_sleep_ms must be finite and nonnegative')
    if display_only and (simulate or headless):
        raise ValueError('--display-only requires a real display; do not combine with --simulate/--headless')


def waiting_sleep(milliseconds):
    # Zero means no sleep call, not sleep(0), which can yield the thread.
    if milliseconds > 0:
        time.sleep(milliseconds / 1000.)


class WaitingDiagnostics:
    def __init__(self, enabled=True, chunk_size=8192):
        self.enabled = enabled
        self.chunk_size = chunk_size
        self.chunks = []
        self.count = 0
        self.row = None

    def begin(self):
        if not self.enabled:
            return
        if self.count % self.chunk_size == 0:
            self.chunks.append(np.full((self.chunk_size, len(COLUMNS)), np.nan))
        self.row = self.chunks[-1][self.count % self.chunk_size]
        self.count += 1
        self.mark('draw_begin')

    def mark(self, name, value=None):
        if self.enabled and self.row is not None:
            self.row[COLUMNS.index(name)] = time.perf_counter() if value is None else value

    def save(self, output, waiting_sleep_ms, prompt_time, accepted_time):
        if not self.enabled:
            return
        rows = (np.concatenate(self.chunks)[:self.count] if self.chunks
                else np.empty((0, len(COLUMNS))))
        path = Path(output)
        with (path/'waiting_frame_timing.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(COLUMNS)
            writer.writerows([[float(v) if np.isfinite(v) else '' for v in row] for row in rows])
        def stats(values):
            values = values[np.isfinite(values)] * 1000
            return dict(count=len(values), **(dict(zip(('p50', 'p95', 'max'),
                map(float, np.percentile(values, (50, 95, 100))))) if len(values) else {}))
        col = lambda name: rows[:, COLUMNS.index(name)]
        report = dict(schema_version=1, enabled=True, waiting_sleep_ms=waiting_sleep_ms,
            frame_rows=self.count, complete_rows=int(np.isfinite(rows).all(axis=1).sum()),
            prompt_time=prompt_time, space_accepted_at=accepted_time,
            prompt_to_space_seconds=(accepted_time-prompt_time
                if prompt_time is not None and accepted_time is not None else None),
            swap_interval_ms=stats(np.diff(col('swap_after'))),
            clear_ms=stats(col('clear_end')-col('draw_begin')),
            swap_call_ms=stats(col('swap_after')-col('swap_before')),
            sleep_span_ms=stats(col('sleep_after')-col('sleep_before')),
            note='Startup waiting only; host timestamps, not physical display timing. '
                 'Intentional sleep is not a stimulus long-frame error. Partial rows are retained.')
        (path/'waiting_timing_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')

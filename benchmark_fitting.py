"""Time the production LDA fitter on a saved recording, without acquisition or display."""
import argparse
import csv
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import time
from unittest.mock import patch

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from threadpoolctl import threadpool_info, threadpool_limits

import online_core
from online_core import Config, EpochStream, EdgeModelBank, FIT, STAGE, metadata_columns, fit_lda


def memory_usage():
    if os.name != 'nt':
        return {}
    class Counters(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('faults', ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in (
                'peak_working_set', 'working_set', 'peak_paged', 'paged',
                'peak_nonpaged', 'nonpaged', 'pagefile', 'peak_pagefile', 'private')]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = ctypes.c_void_p
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    if not get_memory(get_process(), ctypes.byref(counters), counters.cb):
        return {}
    return dict(working_set_mib=counters.working_set/2**20,
                peak_working_set_mib=counters.peak_working_set/2**20,
                private_mib=counters.private/2**20)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


class SamplingComplete(Exception):
    pass


def estimate_fit(records, cfg):
    """Extrapolate first-layer work only; do not claim a measured full runtime."""
    phases = {}
    workload = ([('oof', cfg.task_m*len(cfg.bands)*cfg.lda_oof_folds),
                 ('full_refit', cfg.task_m*len(cfg.bands))] if cfg.lda_score_mode == 'oof'
                else [('full_fit', cfg.task_m*len(cfg.bands))])
    for phase, total in workload:
        values = [float(row['seconds']) for row in records if row['phase'] == phase]
        if not values:
            return None
        phases[phase] = dict(measured_calls=len(values), total_calls=total,
                             mean_seconds=float(np.mean(values)), min_seconds=min(values), max_seconds=max(values))
    return dict(phases=phases,
                projected_first_layer_seconds=sum(p['mean_seconds']*p['total_calls'] for p in phases.values()),
                projected_observed_min_seconds=sum(p['min_seconds']*p['total_calls'] for p in phases.values()),
                projected_observed_max_seconds=sum(p['max_seconds']*p['total_calls'] for p in phases.values()),
                limitation='Extrapolation, not full-run measurement or confidence interval. Excludes meta fits, scoring/array overhead, model serialization, live contention and catchup.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lda-score-mode', choices=('oof', 'in_sample'),
                        help='Override score source without changing the archived configuration')
    parser.add_argument('--max-fit-calls', type=int, default=0,
                        help='Stop after this many fits and extrapolate (0: measure full fit and save)')
    args = parser.parse_args()
    if args.max_fit_calls < 0:
        parser.error('--max-fit-calls must be nonnegative')
    source, output = args.run.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config_path = source/'config.json'
    config = json.loads(config_path.read_text(encoding='utf-8-sig'))
    if args.lda_score_mode:
        config['lda_score_mode'] = args.lda_score_mode
    cfg = Config(**config).validate()
    report = dict(status='running', source=str(source), config=cfg.to_dict(),
                  started_utc=datetime.now(timezone.utc).isoformat(),
                  python=platform.python_version(), cpu=platform.processor(),
                  versions=dict(numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__, joblib=joblib.__version__),
                  core_sha256=hashlib.sha256(Path(online_core.__file__).read_bytes()).hexdigest(),
                  config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                  disk_free_gib=shutil.disk_usage(output).free/2**30,
                  note='Offline single-thread production fitter; excludes live acquisition/render contention. No live timeout or ring is used.')
    write_json(output/'summary.json', report)
    records = []
    started = time.perf_counter()
    try:
        with threadpool_limits(limits=1):
            report['threadpools'] = threadpool_info()
            with np.load(source/'recording.npz', allow_pickle=False) as recording:
                raw, metadata = recording['eeg'], recording['metadata']
                if recording['fs'].item() != cfg.fs or recording['metadata_columns'].tolist() != metadata_columns(cfg.task_m):
                    raise ValueError('Recording sampling rate or metadata schema mismatch')
            fitting = np.flatnonzero(metadata[:, STAGE] == FIT)
            if not len(fitting):
                raise ValueError('No fitting stage boundary in recording')
            stop = int(fitting[0])
            stream, bank = EpochStream(cfg), EdgeModelBank(cfg)
            for start in range(0, stop, 256):
                end = min(start+256, stop)
                for epoch in stream.feed(raw[start:end], metadata[start:end]):
                    if epoch.training:
                        bank.collect(epoch)
            report.update(reconstruction_seconds=time.perf_counter()-started,
                          reconstructed_through_sample_exclusive=stop,
                          counts=bank.counts.tolist(), epochs=len(bank.training_index),
                          segments=len(bank.segment_labels), features_per_band=len(cfg.eeg_channels)*cfg.window_size//cfg.decimation,
                          memory_before_fit=memory_usage())
            if not bank.ready():
                raise ValueError('Reconstructed training bank is not ready')
            del raw, metadata, stream
            print(json.dumps({k: report[k] for k in ['counts', 'epochs', 'segments', 'features_per_band', 'reconstruction_seconds', 'memory_before_fit']}), flush=True)
            write_json(output/'summary.json', report)
            per_band = cfg.lda_oof_folds+1 if cfg.lda_score_mode == 'oof' else 1
            per_edge = len(cfg.bands)*per_band+1
            fields = ['call', 'edge', 'band', 'phase', 'fold', 'samples', 'features', 'seconds', 'elapsed_fit_seconds', 'peak_working_set_mib']
            with (output/'fit_steps.csv').open('w', encoding='utf-8', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                fit_started = time.perf_counter()
                original_fit = LinearDiscriminantAnalysis.fit

                def timed_fit(model, x, y):
                    number = len(records)
                    if args.max_fit_calls and number >= args.max_fit_calls:
                        raise SamplingComplete()
                    edge, slot = divmod(number, per_edge)
                    is_meta = slot == per_edge-1
                    band, fold = divmod(slot, per_band)
                    phase = ('meta' if is_meta else 'full_fit' if cfg.lda_score_mode == 'in_sample'
                             else 'full_refit' if fold == cfg.lda_oof_folds else 'oof')
                    tick = time.perf_counter()
                    result = original_fit(model, x, y)
                    seconds = time.perf_counter()-tick
                    row = dict(call=number+1, edge=edge, band=None if is_meta else band, phase=phase,
                               fold=fold if phase == 'oof' else None, samples=len(x), features=x.shape[1],
                               seconds=seconds, elapsed_fit_seconds=time.perf_counter()-fit_started,
                               peak_working_set_mib=memory_usage().get('peak_working_set_mib'))
                    records.append(row)
                    writer.writerow(row)
                    handle.flush()
                    print(f"fit {number+1}/{cfg.task_m*per_edge}: edge={edge} band={row['band']} {phase} fold={row['fold']} {seconds:.3f}s; elapsed={row['elapsed_fit_seconds']:.1f}s", flush=True)
                    return result

                with patch.object(LinearDiscriminantAnalysis, 'fit', timed_fit):
                    models = fit_lda(bank)
                report['fit_seconds'] = time.perf_counter()-fit_started
            save_started = time.perf_counter()
            joblib.dump(dict(config=cfg.to_dict(), models=models), output/'frozen_model.joblib')
            report.update(save_seconds=time.perf_counter()-save_started,
                          model_bytes=(output/'frozen_model.joblib').stat().st_size,
                          memory_after_save=memory_usage(), stacking=bank.stacking)
            report['fit_and_save_seconds'] = report['fit_seconds']+report['save_seconds']
            report['step_seconds'] = {phase: sum(r['seconds'] for r in records if r['phase'] == phase)
                                      for phase in ('oof', 'full_refit', 'full_fit', 'meta')}
            report['fit_calls'] = len(records)
            if len(records) != cfg.task_m*per_edge or not bank.frozen:
                raise RuntimeError('Unexpected fit count or model not frozen')
            report['status'] = 'completed'
            write_json(output/'training.json', dict(counts=bank.counts.tolist(), stacking=bank.stacking,
                       index_columns=['edge_zero_based','class_zero_based','segment','edge_sample','start','stop'],
                       windows=bank.training_index))
    except SamplingComplete:
        report.update(status='sampled', completed_fit_calls=len(records),
                      sampled_fit_elapsed_seconds=time.perf_counter()-fit_started,
                      estimate=estimate_fit(records, cfg), memory_after_sampling=memory_usage())
    except BaseException as exc:
        report.update(status='failed', error=repr(exc), completed_fit_calls=len(records))
        raise
    finally:
        report['elapsed_seconds'] = time.perf_counter()-started
        write_json(output/'summary.json', report)
    print(json.dumps({k:report.get(k) for k in ('status','fit_seconds','save_seconds','fit_and_save_seconds','estimate')}), flush=True)


if __name__ == '__main__':
    main()

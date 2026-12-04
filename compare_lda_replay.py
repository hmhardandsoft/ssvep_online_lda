"""Paired 100 ms in-sample/segment-OOF comparison on legacy online recordings.

Uses archived publication times as a COMMON schedule for all candidate models.
This isolates classifications and is not a counterfactual live latency measurement.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import sklearn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from threadpoolctl import threadpool_limits, threadpool_info

import online_core
from online_core import Config, EpochStream, EdgeModelBank, STAGE, FIT, VALID, metadata_columns, decision_columns


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def integrate(predictions, start, stop, target):
    """Duration correct under a held output, with missing predictions = incorrect."""
    correct, held, last = 0., 0, start
    for stamp, label in predictions:
        if stamp >= stop:
            break
        if stamp > start:
            if held == target:
                correct += stamp-last
            last = stamp
        held = label
    if held == target:
        correct += stop-last
    return correct


def metrics(events, test, predictions):
    start, end = test['online_start'], test['online_end']
    cues = [e for e in events if e['stage'] == 'online' and e['test_id'] == test['test_id']]
    predictions = sorted(predictions)
    result = dict(duration=end-start, trials=[])
    totals = {str(skip): [0., 0.] for skip in (0., .6, 1.)}
    for i, cue in enumerate(cues):
        a, b = max(start, cue['time']), min(end, cues[i+1]['time'] if i+1 < len(cues) else end)
        target = cue['cue']
        switched = i > 0 and target != cues[i-1]['cue']
        trial = dict(segment=cue['segment'], target=target, duration=b-a,
                     complete=b-a+1e-6 >= cue['duration_requested'])
        for skip in (0., .6, 1.):
            lower = min(b, a+skip if switched else a)
            seconds = integrate(predictions, lower, b, target)
            totals[str(skip)][0] += seconds
            totals[str(skip)][1] += b-lower
            trial['accuracy_'+str(skip)] = seconds/(b-lower) if b > lower else None
        result['trials'].append(trial)
    for skip, (correct, duration) in totals.items():
        result['accuracy_'+skip] = correct/duration
    return result


def fit_in_sample(cfg, samples, labels):
    bank = EdgeModelBank(cfg)
    for group in range(cfg.task_m):
        x, y = np.stack(samples[group]), np.array(labels[group])
        base, scores = [], []
        for band in range(len(cfg.bands)):
            flat = x[:, band].reshape(len(x), -1)
            model = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(flat, y)
            base.append(model)
            scores.append(decision_columns(model, flat))
        meta = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(np.concatenate(scores, axis=1), y)
        bank.banks.append((base, meta))
    bank.frozen = True
    return bank


def key(epoch):
    return (epoch.test_id, epoch.edge+1, epoch.edge_sample, epoch.start, epoch.stop)


def compare(source, output, seed_count):
    read = lambda name: json.loads((source/name).read_text(encoding='utf-8-sig'))
    original, summary, training, events, publications = [read(n) for n in
        ('config.json', 'summary.json', 'training.json', 'events.json', 'predictions.json')]
    if not summary['completed'] or summary['simulated'] or original['window_size']/original['fs'] != .1:
        raise ValueError('Require complete real 100 ms recording')
    fields = ('task_m','fs','decimation','eeg_channels','enable_rereference','reference_channels',
              'enable_notch','notch_hz','notch_q','filter_order','bands','seed')
    # Legacy random trial durations are carried by metadata, not re-created
    # with current fixed-duration schedule validation.
    cfg = Config(**{k:original[k] for k in fields}, window_ms=100)
    with np.load(source/'recording.npz', allow_pickle=False) as d:
        raw, meta = d['eeg'], d['metadata']
        assert d['fs'].item() == cfg.fs and d['metadata_columns'].tolist() == metadata_columns(4)
    assert np.isfinite(raw).all() and np.all(meta[:, VALID] == 1)
    boundary = int(np.flatnonzero(meta[:, STAGE] == FIT)[0])
    stream, collected = EpochStream(cfg), EdgeModelBank(cfg)
    for start in range(0, boundary, 256):
        stop = min(start+256, boundary)
        for e in stream.feed(raw[start:stop], meta[start:stop]):
            if e.training:
                collected.collect(e)
    assert [list(row) for row in collected.training_index] == training['windows'], 'Training reconstruction mismatch'
    assert collected.counts.tolist() == training['counts'] and collected.ready()
    result = dict(source=str(source), original_config=original, counts=collected.counts.tolist(),
                  training_epochs=len(collected.training_index), training_indices_exact=True,
                  fit_seconds={}, tests=[], folds={}, model_notes='Same causal preprocessing; only meta-training score source differs.')
    tick = time.perf_counter()
    models = {'in_sample':fit_in_sample(cfg, collected.samples, collected.labels)}
    result['fit_seconds']['in_sample'] = time.perf_counter()-tick
    print(source.name, 'in_sample', result['fit_seconds']['in_sample'], flush=True)
    for offset in range(seed_count):
        seed_cfg = Config(**{**cfg.to_dict(), 'seed':cfg.seed+offset})
        bank = EdgeModelBank(seed_cfg)
        bank.samples, bank.labels, bank.groups = collected.samples, collected.labels, collected.groups
        bank.segment_labels = collected.segment_labels.copy()
        bank.counts = collected.counts.copy()
        tick = time.perf_counter()
        bank.fit()
        name = 'oof_seed_'+str(seed_cfg.seed)
        result['fit_seconds'][name] = time.perf_counter()-tick
        models[name] = bank
        result['folds'][name] = bank.stacking
        # Full-data base models must be identical across training schemes.
        for r in range(4):
            for b in range(len(cfg.bands)):
                np.testing.assert_allclose(bank.banks[r][0][b].coef_, models['in_sample'].banks[r][0][b].coef_, rtol=1e-10, atol=1e-10)
        print(source.name, name, result['fit_seconds'][name], flush=True)
    lookup = {(p['test_id'], p['edge'], p['edge_sample'], p['start'], p['stop']):p for p in publications}
    assert len(lookup) == len(publications)
    assert all(p['status']=='published' and p['publication_time'] is not None for p in publications)
    outputs = {name:{} for name in models}
    matched, extra, original_agreement, original_total = 0, 0, 0, 0
    inference_times = {name:[] for name in models}
    window_rows = []
    for start in range(boundary, len(raw), 256):
        for e in stream.feed(raw[start:start+256], meta[start:start+256]):
            if not e.online:
                continue
            publication = lookup.get(key(e))
            if publication is None:
                extra += 1
                continue
            matched += 1
            row = dict(test_id=e.test_id, edge=e.edge+1, edge_sample=e.edge_sample,
                       start=e.start, stop=e.stop, time=publication['publication_time'], label_at_center=e.label+1)
            for name, model in models.items():
                tick = time.perf_counter()
                label, _ = model.predict(e.edge, e.x)
                inference_times[name].append(time.perf_counter()-tick)
                row[name] = label+1
                outputs[name].setdefault(e.test_id, []).append((publication['publication_time'], label+1))
            if publication['method'] == 'Aug_FB_LDA':
                original_total += 1
                original_agreement += row['in_sample'] == publication['prediction']
            window_rows.append(row)
    assert matched == len(publications), ('Missing archived predictions', matched, len(publications))
    result.update(matched_publications=matched, extra_reconstructed_windows=extra,
                  original_lda_in_sample_agreement=original_agreement/original_total,
                  original_lda_comparison_windows=original_total,
                  prediction_median_ms={n:float(np.median(v)*1000) for n,v in inference_times.items()})
    for test in summary['tests']:
        record = dict(test_id=test['test_id'], original_method=test['method'], candidates={})
        for name in models:
            record['candidates'][name] = metrics(events, test, outputs[name][test['test_id']])
        # Validate scoring against the ORIGINAL logged labels, independently of refit.
        logged = [(p['publication_time'],p['prediction']) for p in publications if p['test_id']==test['test_id']]
        original_metrics = metrics(events,test,logged)
        assert abs(original_metrics['accuracy_0.0']-test['time_accuracy']) < 1e-9
        assert abs(original_metrics['accuracy_0.6']-test['switch_excluded_600ms']['time_accuracy']) < 1e-9
        record['original_metric_reproduced'] = True
        result['tests'].append(record)
    output.mkdir()
    save(output/'result.json', result)
    with (output/'paired_predictions.csv').open('w', encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(window_rows[0])); writer.writeheader();writer.writerows(window_rows)
    print(source.name,'agreement',result['original_lda_in_sample_agreement'],'matched',matched,flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seeds',type=int,default=3)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    with threadpool_limits(limits=1):
        provenance=dict(window_ms=100, seed_count=args.seeds, sklearn=sklearn.__version__,
                        threadpools=threadpool_info(),core_sha256=hashlib.sha256(Path(online_core.__file__).read_bytes()).hexdigest(),
                        timing='Common archived publication schedule; not measured live latency.',
                        evaluation='Calibration only for training; all three online stages held out. Primary fold seed is archived config seed; two extra seeds are sensitivity checks, not selected on accuracy.')
        save(args.output/'protocol.json',provenance)
        results=[compare(p,args.output/p.name,args.seeds) for p in sorted(args.source.iterdir()) if (p/'recording.npz').exists()]
    save(args.output/'results.json',results)


if __name__=='__main__':
    main()

"""Independently audit protocol events and the pre-generated test plan."""
import argparse
from collections import Counter
import json
from pathlib import Path


def audit(summary, events, plan):
    errors = []
    def check(condition, message):
        if not condition:
            errors.append(message)
    cfg = summary['config']
    count = cfg['test_trials_per_target']
    tests = summary['tests']
    training = [e for e in events if e['stage'] == 'training']
    testing = [e for e in events if e['stage'] == 'online']
    check(summary['completed'] and not summary['error'], 'Run did not complete successfully')
    check(cfg['task_m'] == 4 and cfg['method'] == 'Aug_FB_LDA', 'Wrong paradigm or method')
    check(summary['test_method_order'] == ['Aug_FB_LDA'] and len(tests) == len(plan) == 1,
          'Expected exactly one LDA test')
    check(len(training) >= cfg['training_blocks']*4 and len(training) % 4 == 0,
          'Training block count is incomplete')
    for i in range(0, len(training), 4):
        check({e['cue'] for e in training[i:i+4]} == {1, 2, 3, 4}, 'Unbalanced training block')
    check(all(e['duration_requested'] == 5 for e in training), 'Training duration is not 5 s')
    for sequence, name in ((training, 'training'), (testing, 'testing')):
        check(all(a['cue'] != b['cue'] for a, b in zip(sequence, sequence[1:])),
              f'Adjacent repeated target in {name}')
    # End each scored interval at the next actual presentation event, including the final END.
    for i, event in enumerate(events):
        if event['stage'] in ('training', 'online'):
            check(i+1 < len(events) and events[min(i+1, len(events)-1)]['time']-event['time']
                  >= event['duration_requested']-1e-6, 'A trial ended before its planned duration')
    check(Counter(e['cue'] for e in testing) == {i: count for i in range(1, 5)},
          'Test target counts differ from the balanced quota')
    check(all(3 <= e['duration_requested'] <= 5 for e in testing), 'Test duration outside 3–5 s')
    if len(tests) == len(plan) == 1:
        record = tests[0]
        actual = [(e['cue'], e['duration_requested']) for e in testing]
        expected = [(t['target'], t['seconds']) for t in plan[0]['planned_trials']]
        check(actual == expected, 'Actual trial order/durations differ from pre-run plan')
        check(record['completed_per_target'] == record['presented_per_target'] == [count]*4,
              'Summary counts disagree with full completion')
        check(record['completed'] and record['stop_reason'] == 'completed_cue_count',
              'Wrong stopping condition')
        times = [record.get(k) for k in ('ready_time', 'space_accepted_at', 'stimulus_start', 'online_start')]
        check(all(t is not None for t in times) and times == sorted(times, key=lambda t: t or 0),
              'Test readiness, space and warmup timestamps are out of order')
    train_times = [summary.get('train_ready_time'), summary.get('train_space_accepted_at')]
    check(all(t is not None for t in train_times) and train_times[0] <= train_times[1],
          'Training readiness/space timestamps are missing or out of order')
    return dict(passed=not errors, errors=errors, training_trials=len(training),
                testing_trials=len(testing), completed_targets=dict(Counter(e['cue'] for e in testing)))


def verify(directory):
    root = Path(directory)
    def read(name):
        return json.loads((root/name).read_text(encoding='utf-8-sig'))
    result = audit(read('summary.json'), read('events.json'), read('test_plan.json'))
    (root/'protocol_validation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    result = verify(parser.parse_args().directory)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)

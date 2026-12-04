from copy import deepcopy
import unittest
from verify_protocol_run import audit


class ProtocolAuditTests(unittest.TestCase):
    def fixture(self):
        events = [dict(stage='training', cue=i+1, duration_requested=5, time=2+i*5)
                  for i in range(4)]
        events.append(dict(stage='fitting', time=22))
        events.extend(dict(stage='online', cue=i+1, duration_requested=3, time=30+i*3)
                      for i in range(4))
        events.append(dict(stage='ended', time=42))
        record = dict(completed=True, completed_per_target=[1]*4, presented_per_target=[1]*4,
                      stop_reason='completed_cue_count', ready_time=28, space_accepted_at=29,
                      stimulus_start=29.5, online_start=30)
        summary = dict(completed=True, error=None, tests=[record], test_method_order=['Aug_FB_LDA'],
                       train_ready_time=0, train_space_accepted_at=1,
                       config=dict(task_m=4, method='Aug_FB_LDA', training_blocks=1, test_trials_per_target=1))
        plan = [dict(planned_trials=[dict(target=i+1, seconds=3) for i in range(4)])]
        return summary, events, plan

    def test_accepts_complete_protocol(self):
        self.assertTrue(audit(*self.fixture())['passed'])

    def test_detects_truncated_last_trial_and_wrong_target(self):
        summary, events, plan = self.fixture()
        events[-1]['time'] -= .1
        self.assertFalse(audit(summary, events, plan)['passed'])
        events[-1]['time'] = 42
        events[-2]['cue'] = 3
        result = audit(summary, events, plan)
        self.assertFalse(result['passed'])
        self.assertTrue(any('Adjacent' in e for e in result['errors']))

    def test_rejects_missing_keypress_or_incomplete_summary(self):
        for key in ('ready_time', 'space_accepted_at', 'stimulus_start', 'online_start'):
            summary, events, plan = self.fixture()
            summary['tests'][0][key] = None
            self.assertFalse(audit(summary, events, plan)['passed'])
        summary, events, plan = self.fixture()
        summary['completed'] = False
        self.assertFalse(audit(summary, events, plan)['passed'])


if __name__ == '__main__':
    unittest.main()

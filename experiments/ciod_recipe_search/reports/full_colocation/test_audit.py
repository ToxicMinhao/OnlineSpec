"""CPU fixtures for the standalone auditor, without production helper imports."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from audit import Audit, canonical, phases, scientific_state


class IndependentAuditTests(unittest.TestCase):
    def test_tensor_dtype_value_and_nan_are_not_tolerated(self):
        audit = Audit()
        tensor = torch.tensor([1, 2], dtype=torch.bfloat16)
        audit.equal({'state': tensor}, {'state': tensor.clone()}, 'equal')
        self.assertEqual(audit.failure_count, 0)
        audit.equal(tensor, tensor.float(), 'dtype')
        audit.equal(tensor, tensor + 1, 'value')
        audit.equal(torch.tensor([float('nan')]), torch.tensor([float('nan')]), 'nonfinite')
        self.assertEqual(audit.failure_count, 3)
        self.assertFalse(torch.cuda.is_initialized())

    def test_unknown_identity_and_scientific_fields_remain_visible(self):
        aliases = {'session:q': 'q'}
        value = {'known': 'session:q', 'unknown': 'another:q',
                 'transition': '["D5","session:q"]', 'loss': 0.25, 'seconds': 2}
        normalized = canonical(value, aliases, {'seconds'})
        self.assertEqual(normalized, {'known': 'q', 'unknown': 'another:q',
                                      'transition': '["D5","q"]', 'loss': 0.25})

    def test_only_operational_state_differences_are_removed(self):
        state = {'configuration': {'online': {'output_dir': '/a', 'resume_from': '/E4', 'events': 5},
                                    'training': {'learning_rate': 3e-4}},
                 'progress': {'events': [{'event': 5, 'published_draft': '/a/E5', 'result_path': '/a/result'}],
                              'optimizer_steps': 640},
                 'predictor_history': {'rows': [{'record_id': 's:q', 'target': 1}],
                                       'fits': [{'wall_seconds': 1, 'coefficient': 0.125}]}}
        changed = deepcopy(state)
        changed['configuration']['online']['output_dir'] = '/b'
        changed['progress']['events'][0]['published_draft'] = '/b/E5'
        changed['predictor_history']['fits'][0]['wall_seconds'] = 2
        self.assertEqual(scientific_state(state, {'s:q': 'q'}), scientific_state(changed, {'s:q': 'q'}))
        changed['configuration']['training']['learning_rate'] = 6e-4
        self.assertNotEqual(scientific_state(state, {'s:q': 'q'}), scientific_state(changed, {'s:q': 'q'}))

    def test_phase_intervals_detect_exclusive_serving_overlap(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            rows = []
            for token, sequence, phase, start, end in [('a', 1, 'serving', 1, 4),
                                                       ('b', 2, 'training', 2, 3)]:
                base = {'token': token, 'worker_id': token, 'pid': sequence, 'gpu': 'GPU-fixture',
                        'sequence': sequence, 'phase': phase}
                rows.extend([{**base, 'action': 'requested', 'epoch': start - 0.1},
                             {**base, 'action': 'granted', 'epoch': start},
                             {**base, 'action': 'released', 'epoch': end}])
            rows.sort(key=lambda row: row['epoch'])
            (directory / 'phase_events.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            (directory / 'phase_state.json').write_text(json.dumps({'active': {}, 'waiting': []}))
            audit = Audit()
            phases(audit, directory, 2)
            self.assertTrue(any(row['path'].endswith('.quiet') for row in audit.failures))

    def test_shared_intervals_and_terminal_state_pass(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            base = {'token': 'a', 'worker_id': 'a', 'pid': 1, 'gpu': 'GPU-fixture',
                    'sequence': 1, 'phase': 'serving'}
            rows = [{**base, 'action': 'requested', 'epoch': 0},
                    {**base, 'action': 'granted', 'epoch': 1},
                    {**base, 'action': 'downgraded_to_shared', 'phase': 'training', 'epoch': 2},
                    {**base, 'action': 'released', 'phase': 'training', 'epoch': 3}]
            (directory / 'phase_events.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            (directory / 'phase_state.json').write_text(json.dumps({'active': {}, 'waiting': []}))
            audit = Audit()
            result = phases(audit, directory, 1)
            self.assertEqual(audit.failure_count, 0)
            self.assertEqual(result['exclusive_intervals'], 1)


if __name__ == '__main__':
    unittest.main()

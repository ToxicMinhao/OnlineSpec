import tempfile
import unittest
from unittest.mock import patch

from experiments.ciod_full_curve.resources import GPU0, QuietServing


class QuietTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict('os.environ', {'CUDA_VISIBLE_DEVICES': '0'}))

    def test_wrong_gpu_assignment_stops(self):
        with tempfile.TemporaryDirectory() as root, patch.dict('os.environ', {'CUDA_VISIBLE_DEVICES': '1'}):
            with self.assertRaisesRegex(ValueError, 'physical GPU0'):
                with QuietServing(root)('serving'):
                    self.fail('Wrong GPU must not serve.')

    def test_quiet_serving_and_training_have_distinct_checks(self):
        with tempfile.TemporaryDirectory() as root, \
                patch('experiments.ciod_full_curve.resources.gpu_processes', return_value=[]) as snapshot:
            guard = QuietServing(root)
            with guard('training'):
                pass
            self.assertEqual(snapshot.call_count, 0)
            with guard('serving'):
                guard.share()
            self.assertEqual(snapshot.call_count, 2)

    def test_other_card_work_stops_before_serving(self):
        with tempfile.TemporaryDirectory() as root, \
                patch('experiments.ciod_full_curve.resources.gpu_processes', return_value=[
                    {'gpu': 'other-card', 'pid': '123', 'memory_mib': '20000'}]):
            with self.assertRaisesRegex(RuntimeError, 'Other GPU work'):
                with QuietServing(root)('serving'):
                    self.fail('Must not serve under contention.')

    def test_existing_training_process_context_is_allowed_on_gpu0(self):
        import os
        with tempfile.TemporaryDirectory() as root, \
                patch('experiments.ciod_full_curve.resources.gpu_processes', return_value=[
                    {'gpu': GPU0, 'pid': str(os.getpid()), 'memory_mib': '500'}]):
            with QuietServing(root)('serving'):
                pass

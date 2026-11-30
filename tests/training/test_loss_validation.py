"""Invalid chunk diagnostics must survive pooling and stop before learning."""

from contextlib import redirect_stdout
import io
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import nn

from graduate.training.objective import compute_chunk, reduce_response, response_loss
from graduate.training.trainer import train_event
from tests.training.test_pair_tail import SETTINGS, repair_fixture
from tests.training.test_trainer import AnalyticModel, analytic_response_loss, configuration, optimizer, responses


class LossValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_bad_selected_teacher_row_in_final_partial_chunk_stops_before_backward(self):
        for value in (float('nan'), float('inf'), -float('inf')):
            with self.subTest(value=value):
                logits, teacher, labels, weights = repair_fixture([1] * 11)
                logits.requires_grad_()
                # The teacher's bad entry is outside {canonical, draft rival}.
                teacher[0, -1, 1, 4] = value
                with self.assertRaisesRegex(ValueError, 'PAIR received nonfinite selected logits'):
                    response_loss(logits, teacher, labels, weights, nn.Identity(), (), SETTINGS, 8)
                self.assertIsNone(logits.grad)

    def test_infinite_tail_margin_is_rejected_even_when_tanh_is_finite(self):
        logits, teacher, labels, weights = repair_fixture([1])
        logits[0, 0, 2, 0] = torch.inf
        self.assertTrue(bool(torch.isfinite(torch.tanh(logits[0, 0, 2, 0]))))
        terms = compute_chunk(logits, teacher, labels, weights, (), SETTINGS)
        self.assertFalse(terms.validity.requires_grad)
        with self.assertRaisesRegex(ValueError, 'TAIL received nonfinite continuation margins'):
            reduce_response(terms, SETTINGS)

    def test_mass_above_original_roundoff_tolerance_still_fails(self):
        logits, teacher, labels, weights = repair_fixture([1])
        logsumexp = torch.logsumexp

        def wrong_pair_partition(values, *args, **kwargs):
            result = logsumexp(values, *args, **kwargs)
            return result + 16 if values.shape[-1] == 2 else result

        with patch('graduate.training.objective.torch.logsumexp', side_effect=wrong_pair_partition):
            terms = compute_chunk(logits, teacher, labels, weights, (), SETTINGS)
        # Clamping the invalid mass can hide it in a finite zero PAIR loss.
        self.assertTrue(bool(torch.isfinite(terms.matched_pair_numerator)))
        with self.assertRaisesRegex(ValueError, 'exceeds one beyond FP32 roundoff'):
            reduce_response(terms, SETTINGS)

    def test_later_valid_chunks_cannot_erase_an_earlier_invalid_chunk(self):
        inputs = repair_fixture([1])
        valid = compute_chunk(*inputs, (), SETTINGS)
        logits, teacher, labels, weights = inputs
        bad_teacher = teacher.clone()
        bad_teacher[0, 0, 1, 4] = torch.nan
        invalid = compute_chunk(logits, bad_teacher, labels, weights, (), SETTINGS)
        for pooled in (valid + invalid + valid, invalid + valid + valid):
            with self.assertRaisesRegex(ValueError, 'nonfinite selected logits'):
                reduce_response(pooled, SETTINGS)
        self.assertTrue(bool((valid + valid).validity.all()))

    def test_empty_protection_and_repairs_are_valid(self):
        logits, teacher, labels, weights = repair_fixture([1])
        weights.zero_()
        logits.requires_grad_()
        loss, metrics = response_loss(logits, teacher, labels, weights, nn.Identity(), (), SETTINGS, 8)
        loss.backward()
        self.assertEqual(float(loss.detach()), 0)
        self.assertEqual(int(logits.grad.count_nonzero()), 0)
        self.assertEqual(float(metrics['repair_positions']), 0)

    def test_invalid_second_response_cannot_reach_adam(self):
        model = AnalyticModel()
        adam = optimizer(model.weight)
        before = model.weight.detach().clone()
        calls = 0

        def loss_with_bad_second_response(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return analytic_response_loss(*args, **kwargs)
            logits, teacher, labels, weights = repair_fixture([1])
            teacher[0, 0, 1, 4] = torch.nan
            return response_loss(logits, teacher, labels, weights, nn.Identity(), (), SETTINGS, 8)

        with tempfile.TemporaryDirectory() as directory, \
                patch('graduate.training.trainer.response_loss', side_effect=loss_with_bad_second_response), \
                patch.object(adam, 'step', wraps=adam.step) as step, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, 'nonfinite selected logits'):
                train_event(model, adam, responses(), configuration(), Path(directory) / 'rows.jsonl')
            step.assert_not_called()
            self.assertEqual(len((Path(directory) / 'rows.jsonl').read_text().splitlines()), 1)
        self.assertEqual(calls, 2)
        self.assertTrue(torch.equal(model.weight, before))
        self.assertEqual(len(adam.state), 0)


if __name__ == '__main__':
    unittest.main()

"""Focused PAIR/TAIL math and gradient tests, independent of the native runtime."""

import math
import unittest

import torch

from graduate.config.settings import ObjectiveSettings
from graduate.training.objective import (
    ResponseTerms, _continuation_scores, _repair_pair_loss, compute_chunk, reduce_response,
)


SETTINGS = ObjectiveSettings(
    first_error_redistribution_fraction=0.5,
    prefix_probability_smoothing=0.5,
    prefix_relative_cap=0.25,
    denominator_epsilon=1e-6,
)


def repair_fixture(margins, low_count=0):
    """One first-slot error per block; HIGH followers have the requested margin."""
    logits = torch.zeros(1, len(margins) + low_count, 16, 5, dtype=torch.bfloat16)
    logits[..., 0] = 1
    logits[..., 1, 1] = 2
    for block, margin in enumerate(margins):
        logits[0, block, 2:, 0] = margin
    for block in range(len(margins), logits.shape[1]):
        logits[0, block, 2, 1] = 2
    labels = torch.zeros(logits.shape[:-1], dtype=torch.long)
    weights = torch.ones_like(labels, dtype=torch.float32)
    weights[..., 0] = 0
    teacher = torch.arange(5, dtype=torch.bfloat16).expand_as(logits).clone()
    return logits, teacher, labels, weights


class PairTailTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_pair_value_and_gradient_match_double_precision_definition(self):
        draft = torch.tensor([[[[0, 3, 1, -2], [4, 0, -1, 2], [0, 1, 4, -3]]]],
                             dtype=torch.bfloat16, requires_grad=True)
        teacher = torch.tensor([[[[2, -1, 3, 0], [1, 2, 3, 4], [-1, 2, 1, 0]]]],
                               dtype=torch.bfloat16, requires_grad=True)
        labels = torch.tensor([[[0, 0, 1]]])
        first_error = torch.tensor([[[True, False, True]]])
        proposals = draft.detach().argmax(-1)
        actual, clamps, validity = _repair_pair_loss(draft, teacher, labels, proposals, first_error)

        # Independent full teacher softmax, followed by explicit renormalization
        # over {canonical, current wrong argmax}; no production helper is reused.
        reference_draft = draft.detach().double().requires_grad_()
        reference_losses = []
        for position in (0, 2):
            pair = [int(labels[0, 0, position]), int(proposals[0, 0, position])]
            probability = teacher.detach().double()[0, 0, position].softmax(-1)
            pair_mass = probability[pair].sum()
            conditional = probability[pair] / pair_mass
            log_draft = reference_draft[0, 0, position, pair].log_softmax(-1)
            reference_losses.append((1 - pair_mass) * (conditional * (conditional.log() - log_draft)).sum())
        expected = torch.stack(reference_losses)
        actual.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(actual.double(), expected.detach(), rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(draft.grad, reference_draft.grad.to(torch.bfloat16), rtol=0, atol=0)
        self.assertIsNone(teacher.grad)
        self.assertEqual(float(clamps), 0)
        self.assertEqual(int(torch.count_nonzero(draft.grad)), 4)

    def test_pair_rival_follows_current_wrong_argmax(self):
        draft = torch.tensor([[[[0, 3, 2, -1]]]], dtype=torch.bfloat16)
        teacher = torch.tensor([[[[2, 1, -2, 0]]]], dtype=torch.bfloat16)
        labels = torch.zeros((1, 1, 1), dtype=torch.long)
        repair = torch.ones_like(labels, dtype=torch.bool)
        for rival in (1, 2):
            current = draft.clone()
            current[..., rival] = 4
            current.requires_grad_()
            pair, _, _ = _repair_pair_loss(current, teacher, labels, current.detach().argmax(-1), repair)
            pair.sum().backward()
            self.assertNotEqual(float(current.grad[..., rival]), 0)
            self.assertEqual(float(current.grad[..., 3 - rival]), 0)

    def test_pair_flags_nonfinite_selected_teacher_rows_even_outside_pair(self):
        draft = torch.tensor([[[[0, 2, 1]]]], dtype=torch.bfloat16)
        labels = torch.zeros((1, 1, 1), dtype=torch.long)
        repair = torch.ones_like(labels, dtype=torch.bool)
        for value in (math.inf, -math.inf, math.nan):
            with self.subTest(value=value):
                teacher = torch.tensor([[[[1, 0, value]]]], dtype=torch.bfloat16)
                _, _, validity = _repair_pair_loss(draft, teacher, labels, draft.argmax(-1), repair)
                self.assertFalse(bool(validity[0]))

    def test_tail_effective_repair_weights_preserve_high_mass_bounds_and_low(self):
        # Differentiate the reducer with respect to abstract row losses. This
        # exposes its actual effective coefficients, rather than retesting an
        # allocation formula that production never calls.
        beta = torch.tensor([0.7, 0.3, 0.9, 0.2])
        scores = torch.tensor([0.1, 0.4, 0.9])
        losses = torch.ones(4, requires_grad=True)
        pair_losses = torch.ones(4, requires_grad=True)
        zero = torch.tensor(0.0)
        terms = ResponseTerms(**dict.fromkeys(ResponseTerms._fields, zero))._replace(
            validity=torch.ones(4, dtype=torch.bool),
            native_numerator=(beta * losses).sum(), selected_weight=beta.sum(),
            unmatched_successor_weight=beta[0], matched_successor_weight=beta[1:].sum(),
            unmatched_successor_numerator=beta[0] * losses[0],
            matched_successor_numerator=(beta[1:] * losses[1:]).sum(),
            unmatched_pair_numerator=beta[0] * pair_losses[0],
            matched_pair_numerator=(beta[1:] * pair_losses[1:]).sum(),
            matched_score_weight=(beta[1:] * scores).sum(),
            matched_score_kl=(beta[1:] * scores * losses[1:]).sum(),
            matched_score_pair=(beta[1:] * scores * pair_losses[1:]).sum(),
            repair_count=torch.tensor(4.0), high_scores=scores,
        )
        loss, _ = reduce_response(terms, SETTINGS)
        base, _ = reduce_response(terms._replace(high_scores=torch.empty(0)), SETTINGS)
        applied, pair_applied = torch.autograd.grad(loss, (losses, pair_losses), retain_graph=True)
        native, = torch.autograd.grad(base, losses)
        applied, pair_applied, native = [value * (beta.sum() + 1e-6)
                                         for value in (applied, pair_applied, native)]
        torch.testing.assert_close(applied, pair_applied)
        torch.testing.assert_close(applied[1:].sum(), native[1:].sum())
        torch.testing.assert_close(applied[0], native[0], rtol=0, atol=0)
        self.assertTrue(bool((applied[1:] >= beta[1:]).all()))
        self.assertTrue(bool((applied[1:] <= 1.5 * beta[1:]).all()))
        self.assertFalse(torch.equal(applied[1:], native[1:]))

    def test_continuation_uses_running_minimum_fixed_capacity_and_detached_logits(self):
        logits, _, labels, weights = repair_fixture([4])
        logits[0, 0, 2:6, 0] = torch.tensor([4, 2, 0, 6], dtype=torch.bfloat16)
        weights[..., 6:] = 0
        logits.requires_grad_()
        original = logits.detach().clone()
        first_error = torch.zeros_like(labels, dtype=torch.bool)
        first_error[..., 1] = True
        scores, finite = _continuation_scores(logits, labels, weights > 0, first_error)
        self.assertTrue(bool(finite))
        expected = (math.tanh(2) + math.tanh(1)) / 14
        self.assertAlmostEqual(float(scores), expected, places=7)
        self.assertFalse(scores.requires_grad)
        self.assertTrue(torch.equal(logits.detach(), original))

    def test_eos_gap_last_error_and_correct_tie_classification(self):
        logits, teacher, labels, weights = repair_fixture([1, 1, 1, 1, 1])
        logits[0, 0, 2] = 0  # Canonical id0 wins the tie: HIGH, with zero support.
        weights[0, 1, 2] = 0  # The validity gap stops the continuation.
        labels[0, 2, 1] = 4  # First error is EOS: there is no valid successor.
        labels[0, 3, 0] = 4  # EOS seed: no valid supervised proposal.
        logits[0, 4, 1, 1] = 0
        logits[0, 4, 15, 1] = 2  # Last-slot error is LOW.
        terms = compute_chunk(logits, teacher, labels, weights, (4,), SETTINGS)
        self.assertEqual(float(terms.repair_count), 4)
        self.assertEqual(float(terms.matched_successor_weight), 1)
        self.assertEqual(float(terms.unmatched_successor_weight), 3)
        self.assertTrue(torch.equal(terms.high_scores, torch.tensor([0.0])))
        self.assertEqual(float(terms.matched_score_weight), 0)
        self.assertEqual(float(terms.selected_weight), 18)

    def test_masks_and_allocation_recompute_when_current_predictions_change(self):
        logits, teacher, labels, weights = repair_fixture([1, 3], low_count=1)
        before = compute_chunk(logits, teacher, labels, weights, (), SETTINGS)
        logits[0, 0, 2, 1] = 4  # Same first error, but its successor now fails.
        after = compute_chunk(logits, teacher, labels, weights, (), SETTINGS)
        self.assertEqual(float(before.repair_count), float(after.repair_count))
        self.assertEqual(float(before.matched_successor_weight), 2)
        self.assertEqual(float(after.matched_successor_weight), 1)
        self.assertEqual(float(after.unmatched_successor_weight), 2)
        self.assertEqual(before.high_scores.numel(), 2)
        self.assertEqual(after.high_scores.numel(), 1)

    def test_active_tail_has_no_direct_follower_or_teacher_or_weight_gradient(self):
        logits, teacher, labels, weights = repair_fixture([1, 3], low_count=1)
        logits.requires_grad_()
        teacher.requires_grad_()
        weights.requires_grad_()
        terms = compute_chunk(logits, teacher, labels, weights, (), SETTINGS)
        loss, metrics = reduce_response(terms, SETTINGS)
        loss.backward()
        self.assertEqual(float(metrics['tail_active']), 1)
        self.assertGreater(float(logits.grad[..., 1, :].abs().sum()), 0)
        self.assertEqual(int(torch.count_nonzero(logits.grad[..., 2:, :])), 0)
        self.assertEqual(int(torch.count_nonzero(logits.grad[..., 0, :])), 0)
        self.assertIsNone(teacher.grad)
        self.assertIsNone(weights.grad)

    def test_tail_neutral_cases_preserve_exact_loss_and_gradient(self):
        cases = [('empty', [], 1), ('all_high', [1, 3], 0),
                 ('singleton_high', [1], 1), ('equal_high_scores', [2, 2], 1)]
        for name, margins, low_count in cases:
            with self.subTest(case=name):
                logits, teacher, labels, weights = repair_fixture(margins, low_count)
                logits.requires_grad_()
                if name == 'empty':
                    weights.zero_()
                terms = compute_chunk(logits, teacher, labels, weights, (), SETTINGS)
                actual, metrics = reduce_response(terms, SETTINGS)
                # Empty score metadata bypasses only TAIL; K+, C and PAIR stay
                # on the same graph, so exact equality tests the neutral branch.
                without_tail, _ = reduce_response(terms._replace(high_scores=torch.empty(0)), SETTINGS)
                actual_gradient, = torch.autograd.grad(actual, logits, retain_graph=True)
                reference_gradient, = torch.autograd.grad(without_tail, logits)
                self.assertTrue(torch.equal(actual, without_tail))
                self.assertTrue(torch.equal(actual_gradient, reference_gradient))
                self.assertEqual(float(metrics['tail_delta']), 0)
                self.assertEqual(float(metrics['tail_active']), 0)

    def test_zero_valued_tail_delta_still_changes_gradient(self):
        # Equal current HIGH losses can have unequal sensitivities. A zero
        # numerical delta therefore must not be used as a graph-skipping gate.
        high_losses = torch.tensor([1.0, 1.0], requires_grad=True)
        zero = torch.tensor(0.0)
        values = {name: zero for name in ResponseTerms._fields}
        values.update(
            native_numerator=high_losses.sum(), selected_weight=torch.tensor(3.0),
            unmatched_successor_weight=torch.tensor(1.0), matched_successor_weight=torch.tensor(2.0),
            matched_successor_numerator=high_losses.sum(),
            matched_score_weight=torch.tensor(1.0), matched_score_kl=high_losses[1],
            repair_count=torch.tensor(3.0), high_scores=torch.tensor([0.0, 1.0]),
        )
        values["validity"] = torch.ones(4, dtype=torch.bool)
        terms = ResponseTerms(**values)
        actual, metrics = reduce_response(terms, SETTINGS)
        without_tail, _ = reduce_response(terms._replace(high_scores=torch.empty(0)), SETTINGS)
        actual_gradient, = torch.autograd.grad(actual, high_losses, retain_graph=True)
        reference_gradient, = torch.autograd.grad(without_tail, high_losses)
        self.assertEqual(float(metrics['tail_delta']), 0)
        self.assertEqual(float(metrics['tail_active']), 1)
        self.assertTrue(torch.equal(actual, without_tail))
        expected_delta = torch.tensor([-0.05, 0.05]) / (3 + 1e-6)
        torch.testing.assert_close(actual_gradient - reference_gradient, expected_delta,
                                   rtol=3e-6, atol=1e-8)


if __name__ == '__main__':
    unittest.main()

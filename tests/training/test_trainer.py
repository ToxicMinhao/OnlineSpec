"""CPU optimizer/control-flow checks, not native model or GPU qualification."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from graduate.training.trainer import seed_training, train_event


class AnalyticModel(nn.Module):
    """Expose two BF16 parameters and observable fresh draws to the real loop."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([0.001, -0.002], dtype=torch.bfloat16))
        self.lm_head = nn.Identity()
        self.observations = []

    def forward(self, response):
        # This draw checks loop RNG continuity only, not the native anchor rule.
        anchors = torch.rand(5).argsort()[:2].sort().values.unsqueeze(0)
        self.observations.append((response.record_id, anchors.tolist()[0]))
        return SimpleNamespace(
            hidden=self.weight, teacher_hidden=None, labels=response.coefficients,
            weights=response.denominator, anchors=anchors,
        )


def analytic_response_loss(hidden, teacher_hidden, labels, weights, *unused):
    """Unequal response denominators distinguish response and pooled means."""
    numerator = (hidden.float() * labels).sum()
    return numerator / weights, {
        "numerator": numerator.detach(), "denominator": weights.detach(),
    }


def responses():
    return [
        SimpleNamespace(record_id="a", stop_token_ids=(2,),
                        coefficients=torch.tensor([2.0, 0.0]), denominator=torch.tensor(2.0)),
        SimpleNamespace(record_id="b", stop_token_ids=(2,),
                        coefficients=torch.tensor([0.0, 12.0]), denominator=torch.tensor(3.0)),
    ]


def configuration(passes=2, accumulation=2, step_limit=None):
    return SimpleNamespace(
        training=SimpleNamespace(passes_per_event=passes, accumulation_steps=accumulation,
                                 max_optimizer_steps_per_event=step_limit,
                                 max_grad_norm=1.0, projection_chunk_blocks=8),
        objective=object(),
    )


def optimizer(parameter):
    return torch.optim.AdamW([parameter], lr=3e-4, weight_decay=0.01)


class SeedTrainingTests(unittest.TestCase):
    def test_initializes_all_generators_once_without_consuming_draws(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.enterContext(torch.random.fork_rng(devices=[]))
        seed = 17
        # Exercise torch.manual_seed's real delegation without initializing CUDA.
        with patch("torch.cuda.manual_seed_all") as seed_cuda:
            seed_training(seed)
        seed_cuda.assert_called_once_with(seed)
        self.assertEqual(random.getstate(), random.Random(seed).getstate())
        np.testing.assert_equal(np.random.get_state(), np.random.RandomState(seed).get_state())
        expected_torch = torch.Generator().manual_seed(seed).get_state()
        self.assertTrue(torch.equal(torch.get_rng_state(), expected_torch))


class TrainingLoopTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="graduate-training-test-")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.enterContext(torch.random.fork_rng(devices=[]))

    def run_event(self, model, adam, feedback, passes=2, name="presentations.jsonl", *,
                  accumulation=2, step_limit=None, starting_optimizer_step=0,
                  starting_presentation=0):
        path = self.directory / name
        with patch("graduate.training.trainer.response_loss", side_effect=analytic_response_loss):
            with redirect_stdout(io.StringIO()):
                result = train_event(
                    model, adam, feedback, configuration(passes, accumulation, step_limit), path,
                    starting_optimizer_step=starting_optimizer_step,
                    starting_presentation=starting_presentation,
                )
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        return result, rows

    def assert_matches_analytic_steps(self, model, adam, steps):
        reference = nn.Parameter(torch.tensor([0.001, -0.002], dtype=torch.bfloat16))
        reference_adam = optimizer(reference)
        # d[(2*x/2 + 12*y/3)/2] = [0.5, 2]. Pooling denominators
        # would instead give [0.4, 2.4]; clipping each response also differs.
        for _ in range(steps):
            reference.grad = torch.tensor([0.5, 2.0], dtype=torch.bfloat16)
            expected_norm = torch.nn.utils.clip_grad_norm_([reference], 1.0)
            reference_adam.step()
            reference_adam.zero_grad(set_to_none=True)
        self.assertTrue(torch.equal(model.weight, reference))
        actual_state, expected_state = adam.state[model.weight], reference_adam.state[reference]
        for name in ("step", "exp_avg", "exp_avg_sq"):
            with self.subTest(optimizer_state=name):
                self.assertTrue(torch.equal(actual_state[name], expected_state[name]))
        self.assertEqual(actual_state["exp_avg"].dtype, torch.bfloat16)
        self.assertEqual(actual_state["exp_avg_sq"].dtype, torch.bfloat16)
        self.assertIsNone(model.weight.grad)
        return expected_norm.item()

    def test_separate_response_means_accumulate_then_clip_once_before_bf16_adam(self):
        model = AnalyticModel().eval()
        adam = optimizer(model.weight)
        result, rows = self.run_event(model, adam, responses(), passes=1)
        self.assertTrue(model.training)
        expected_norm = self.assert_matches_analytic_steps(model, adam, steps=1)
        self.assertEqual(result["presentations"], 2)
        self.assertEqual(result["optimizer_steps"], 1)
        self.assertNotIn("optimizer_step", rows[0])
        self.assertEqual(rows[1]["optimizer_step"], 1)
        self.assertEqual(rows[1]["gradient_norm"], expected_norm)

    def test_two_shuffled_passes_preserve_interleaved_model_draws(self):
        seed = 17
        generator = torch.Generator().manual_seed(seed)
        expected = []
        feedback = responses()
        for _ in range(2):
            order = torch.randperm(len(feedback), generator=generator).tolist()
            for index in order:
                anchors = torch.rand(5, generator=generator).argsort()[:2].sort().values.tolist()
                expected.append((feedback[index].record_id, anchors))

        model = AnalyticModel()
        adam = optimizer(model.weight)
        torch.manual_seed(seed)
        result, rows = self.run_event(model, adam, feedback)
        self.assertEqual(model.observations, expected)
        self.assertTrue(torch.equal(torch.get_rng_state(), generator.get_state()))
        self.assertEqual([row["pass"] for row in rows], [1, 1, 2, 2])
        self.assertEqual([row["presentation"] for row in rows], [1, 2, 3, 4])
        self.assertEqual([row.get("optimizer_step") for row in rows], [None, 1, None, 2])
        self.assertEqual(result["responses"], 2)
        self.assertEqual(result["presentations"], 4)
        self.assertEqual(result["optimizer_steps"], 2)
        self.assert_matches_analytic_steps(model, adam, steps=2)

    def test_full_128_response_event_executes_both_passes_and_128_continuous_adam_steps(self):
        # Full event accounting uses the real training loop and BF16 Adam, with
        # an analytic two-parameter loss rather than a native GPU model.
        feedback = [SimpleNamespace(
            record_id=f"response-{index:03d}", stop_token_ids=(2,),
            coefficients=torch.tensor([1 + index / 128, (index % 5 - 2) / 3]),
            denominator=torch.tensor(float(index % 7 + 1)),
        ) for index in range(128)]
        generator = torch.Generator().manual_seed(17)
        expected_observations, expected_order = [], []
        for _ in range(2):
            order = torch.randperm(128, generator=generator).tolist()
            expected_order.extend(order)
            for index in order:
                anchors = torch.rand(5, generator=generator).argsort()[:2].sort().values.tolist()
                expected_observations.append((feedback[index].record_id, anchors))

        model = AnalyticModel()
        adam = optimizer(model.weight)
        torch.manual_seed(17)
        with patch("torch.nn.utils.clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_) as clip, \
                patch.object(adam, "step", wraps=adam.step) as step:
            result, rows = self.run_event(model, adam, feedback)
        self.assertEqual(clip.call_count, 128)
        self.assertEqual(step.call_count, 128)
        self.assertEqual(result["responses"], 128)
        self.assertEqual(result["presentations"], 256)
        self.assertEqual(result["optimizer_steps"], 128)
        self.assertEqual(result["available_presentations"], 256)
        self.assertIsNone(result["max_optimizer_steps_per_event"])
        self.assertEqual(model.observations, expected_observations)
        self.assertTrue(torch.equal(torch.get_rng_state(), generator.get_state()))
        self.assertEqual([row["presentation"] for row in rows], list(range(1, 257)))
        self.assertEqual([row["cumulative_optimizer_step"] for row in rows],
                         [presentation // 2 for presentation in range(1, 257)])
        for pass_index in (1, 2):
            pass_rows = [row for row in rows if row["pass"] == pass_index]
            self.assertEqual(len(pass_rows), 128)
            self.assertEqual({row["record_id"] for row in pass_rows},
                             {response.record_id for response in feedback})
        self.assertEqual([row["optimizer_step"] for row in rows if "optimizer_step" in row],
                         list(range(1, 129)))

        # A direct optimizer trajectory verifies moments were advanced, not
        # recreated between pairs. Preserve per-response BF16 accumulation.
        reference = nn.Parameter(torch.tensor([0.001, -0.002], dtype=torch.bfloat16))
        reference_adam = optimizer(reference)
        for presentation, index in enumerate(expected_order, 1):
            response = feedback[index]
            loss, _ = analytic_response_loss(reference, None, response.coefficients,
                                             response.denominator)
            (loss / 2).backward()
            if presentation % 2 == 0:
                torch.nn.utils.clip_grad_norm_([reference], 1., error_if_nonfinite=True)
                reference_adam.step()
                reference_adam.zero_grad(set_to_none=True)
        self.assertTrue(torch.equal(model.weight, reference))
        for name in ("step", "exp_avg", "exp_avg_sq"):
            self.assertTrue(torch.equal(adam.state[model.weight][name], reference_adam.state[reference][name]), name)
        self.assertEqual(adam.state[model.weight]["step"].item(), 128)
        self.assertEqual(adam.state[model.weight]["exp_avg"].dtype, torch.bfloat16)
        self.assertEqual(adam.state[model.weight]["exp_avg_sq"].dtype, torch.bfloat16)
        self.assertIsNone(model.weight.grad)

    def test_successive_events_keep_the_same_adam_moments_and_step_count(self):
        model = AnalyticModel()
        adam = optimizer(model.weight)
        self.run_event(model, adam, responses(), passes=1, name="first.jsonl")
        second, rows = self.run_event(model, adam, responses(), passes=1, name="second.jsonl",
                                      starting_optimizer_step=1, starting_presentation=2)
        self.assertEqual(second["optimizer_steps"], 1)
        self.assertEqual(second["cumulative_optimizer_step"], 2)
        self.assertEqual(second["cumulative_presentation"], 4)
        self.assertEqual([row["cumulative_optimizer_step"] for row in rows], [1, 2])
        self.assertEqual([row["cumulative_presentation"] for row in rows], [3, 4])
        self.assertEqual(adam.state[model.weight]["step"].item(), 2)
        self.assert_matches_analytic_steps(model, adam, steps=2)

    def test_two_events_match_continuous_passes_weights_state_and_rng(self):
        continuous = AnalyticModel()
        continuous_adam = optimizer(continuous.weight)
        torch.manual_seed(17)
        self.run_event(continuous, continuous_adam, responses(), passes=4, name="continuous.jsonl")
        expected_rng = torch.get_rng_state().clone()

        online = AnalyticModel()
        online_adam = optimizer(online.weight)
        torch.manual_seed(17)
        first, _ = self.run_event(online, online_adam, responses(), name="event1.jsonl")
        second, _ = self.run_event(
            online, online_adam, responses(), name="event2.jsonl",
            starting_optimizer_step=first["cumulative_optimizer_step"],
            starting_presentation=first["cumulative_presentation"],
        )
        self.assertEqual(online.observations, continuous.observations)
        self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
        self.assertTrue(torch.equal(online.weight, continuous.weight))
        for name in ("step", "exp_avg", "exp_avg_sq"):
            self.assertTrue(torch.equal(online_adam.state[online.weight][name],
                                        continuous_adam.state[continuous.weight][name]))
        self.assertEqual(second["cumulative_optimizer_step"], 4)
        self.assertEqual(second["cumulative_presentation"], 8)
        self.assertIsNone(online.weight.grad)

    def test_step_caps_stop_without_extra_forward_or_next_pass_shuffle(self):
        # Exercise both a pass boundary and a cap that stops inside the next pass.
        for count, passes, accumulation, cap in ((4, 3, 2, 2), (4, 3, 2, 3), (3, 2, 3, 1)):
            with self.subTest(responses=count, passes=passes, accumulation=accumulation, cap=cap):
                feedback = [SimpleNamespace(record_id=str(index), stop_token_ids=(2,),
                                            coefficients=torch.tensor([2.0, 0.0]),
                                            denominator=torch.tensor(2.0))
                            for index in range(count)]
                expected = []
                generator = torch.Generator().manual_seed(17)
                while len(expected) < cap * accumulation:
                    order = torch.randperm(count, generator=generator).tolist()
                    for index in order:
                        anchors = torch.rand(5, generator=generator).argsort()[:2].sort().values.tolist()
                        expected.append((feedback[index].record_id, anchors))
                        if len(expected) == cap * accumulation:
                            break

                model = AnalyticModel()
                adam = optimizer(model.weight)
                torch.manual_seed(17)
                result, rows = self.run_event(
                    model, adam, feedback, passes=passes, accumulation=accumulation, step_limit=cap,
                    starting_optimizer_step=7, starting_presentation=19,
                )
                self.assertEqual(model.observations, expected)
                self.assertTrue(torch.equal(torch.get_rng_state(), generator.get_state()))
                self.assertEqual(result["available_presentations"], count * passes)
                self.assertEqual(result["presentations"], cap * accumulation)
                self.assertEqual(result["optimizer_steps"], cap)
                self.assertEqual(result["cumulative_optimizer_step"], 7 + cap)
                self.assertEqual(result["cumulative_presentation"], 19 + cap * accumulation)
                self.assertEqual(adam.state[model.weight]["step"].item(), cap)
                self.assertIsNone(model.weight.grad)
                self.assertEqual(rows[-1]["optimizer_step"], cap)
                self.assertEqual(len(rows), cap * accumulation)

    def test_step_cap_cannot_add_passes_or_forward_work(self):
        model = AnalyticModel()
        adam = optimizer(model.weight)
        with self.assertRaisesRegex(ValueError, "exceeds the available"):
            self.run_event(model, adam, responses(), passes=1, step_limit=2)
        self.assertEqual(model.observations, [])
        self.assertEqual(len(adam.state), 0)
        self.assertFalse((self.directory / "presentations.jsonl").exists())

    def test_incomplete_window_fails_before_forward_or_optimizer_work(self):
        model = AnalyticModel()
        adam = optimizer(model.weight)
        before = model.weight.detach().clone()
        path = self.directory / "incomplete.jsonl"
        with self.assertRaisesRegex(ValueError, "complete accumulation window"):
            train_event(model, adam, responses()[:1], configuration(passes=1), path)
        self.assertEqual(model.observations, [])
        self.assertEqual(len(adam.state), 0)
        self.assertTrue(torch.equal(model.weight, before))
        self.assertFalse(path.exists())

    def test_forward_failure_propagates_without_retry_or_optimizer_step(self):
        model = AnalyticModel()
        adam = optimizer(model.weight)
        before = model.weight.detach().clone()
        calls = 0

        def fail_second_response(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("response forward failed")
            return analytic_response_loss(*args)

        path = self.directory / "failed.jsonl"
        with patch("graduate.training.trainer.response_loss", side_effect=fail_second_response):
            with redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "response forward failed"):
                    train_event(model, adam, responses(), configuration(), path)
        self.assertEqual(calls, 2)
        self.assertEqual(len(model.observations), 2)
        self.assertEqual(len(adam.state), 0)
        self.assertTrue(torch.equal(model.weight, before))
        self.assertEqual(len(path.read_text().splitlines()), 1)


if __name__ == "__main__":
    unittest.main()

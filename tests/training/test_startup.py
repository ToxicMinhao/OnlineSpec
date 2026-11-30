"""Disposable compiler startup: real CPU autograd and state restoration, no GPU."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from graduate.training.checkpoint import capture_rng, restore_rng
from graduate.training.trainer import prepare_training, train_event
from tests.training.test_trainer import AnalyticModel, analytic_response_loss, configuration, optimizer, responses


class StatefulModel(AnalyticModel):
    """Observe mode, RNG and mutable buffers without simulating compilation."""

    def __init__(self):
        super().__init__()
        self.child = nn.Identity()
        self.register_buffer("forward_count", torch.tensor(7))
        self.register_buffer("scratch", torch.tensor([2.0, 3.0]), persistent=False)
        self.global_step = 11
        self.presentations = 22
        self.mode_observations = []
        self.random_observations = []

    def forward(self, response):
        self.mode_observations.append([module.training for module in self.modules()])
        self.random_observations.append((random.random(), float(np.random.random())))
        self.forward_count.add_(1)
        self.scratch.add_(torch.rand(2))
        return super().forward(response)


class StartupTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(patch("torch.cuda.is_initialized", return_value=False))
        self.enterContext(patch("torch.cuda.manual_seed_all"))
        self.enterContext(patch("torch.cuda.synchronize", side_effect=AssertionError("CPU fixture must not use CUDA")))
        temporary = tempfile.TemporaryDirectory(prefix="graduate-startup-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = StatefulModel().eval()
        self.model.child.train()  # Preserve mixed modes, not merely root.training.
        self.adam = optimizer(self.model.weight)
        # A resumed optimizer already has moments and a nonzero counter.
        self.model.weight.float().square().sum().backward()
        self.adam.step()
        self.adam.zero_grad(set_to_none=True)
        self.feedback = responses()
        self.settings = configuration()

    def snapshot(self):
        return {
            "parameters": {name: value.detach().clone() for name, value in self.model.named_parameters()},
            "buffers": {name: value.detach().clone() for name, value in self.model.named_buffers()},
            "modes": {name: module.training for name, module in self.model.named_modules()},
            "optimizer": deepcopy(self.adam.state_dict()),
            "rng": capture_rng(),
            "counters": (self.model.global_step, self.model.presentations),
        }

    def assert_tree_equal(self, actual, expected):
        if isinstance(expected, torch.Tensor):
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertTrue(torch.equal(actual, expected))
        elif isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                with self.subTest(field=key):
                    self.assert_tree_equal(actual[key], expected[key])
        elif isinstance(expected, (tuple, list)):
            self.assertEqual(type(actual), type(expected))
            self.assertEqual(len(actual), len(expected))
            for left, right in zip(actual, expected):
                self.assert_tree_equal(left, right)
        else:
            self.assertEqual(actual, expected)

    def assert_restored(self, before):
        self.assert_tree_equal(self.snapshot(), before)
        self.assertTrue(all(parameter.grad is None for parameter in self.model.parameters()))

    def test_first_two_responses_warm_real_backward_without_advancing_adam(self):
        before = self.snapshot()
        gradients = []
        handle = self.model.weight.register_hook(lambda value: gradients.append(value.detach().clone()))
        self.addCleanup(handle.remove)
        extra = deepcopy(self.feedback[0])
        extra.record_id = "must-not-run"
        with patch("graduate.training.trainer.response_loss", side_effect=analytic_response_loss) as loss, \
                patch.object(self.adam, "step", side_effect=AssertionError("Startup must not step Adam")), \
                patch("torch.optim.AdamW", side_effect=AssertionError("Startup must not create Adam")), \
                patch("torch.nn.utils.clip_grad_norm_", side_effect=AssertionError("Startup must not clip")):
            result = prepare_training(self.model, [*self.feedback, extra], self.settings)
        self.assertEqual([record for record, _ in self.model.observations], ["a", "b"])
        self.assertEqual(loss.call_count, 2)
        self.assertEqual(len(gradients), 2)
        self.assertTrue(torch.equal(gradients[0], torch.tensor([0.5, 0.0], dtype=torch.bfloat16)))
        self.assertTrue(torch.equal(gradients[1], torch.tensor([0.0, 2.0], dtype=torch.bfloat16)))
        self.assertTrue(all(all(modes) for modes in self.model.mode_observations))
        self.assertEqual((result["forwards"], result["backwards"], result["optimizer_steps"]), (2, 2, 0))
        self.assertGreaterEqual(result["seconds"], 0)
        self.assert_restored(before)

    def test_short_pool_fails_before_forward_or_state_changes(self):
        before = self.snapshot()
        with patch("graduate.training.trainer.response_loss", side_effect=analytic_response_loss) as loss:
            for size in (0, 1):
                with self.subTest(responses=size):
                    with self.assertRaisesRegex(ValueError, "at least two feedback responses"):
                        prepare_training(self.model, self.feedback[:size], self.settings)
                    self.assert_restored(before)
        loss.assert_not_called()
        self.assertEqual(self.model.observations, [])

    def test_uses_configured_accumulation_without_changing_response_normalization(self):
        before = self.snapshot()
        gradients = []
        handle = self.model.weight.register_hook(lambda value: gradients.append(value.detach().clone()))
        self.addCleanup(handle.remove)
        with patch("graduate.training.trainer.response_loss", side_effect=analytic_response_loss):
            prepare_training(self.model, self.feedback, configuration(accumulation=4))
        self.assertTrue(torch.equal(gradients[0], torch.tensor([0.25, 0.0], dtype=torch.bfloat16)))
        self.assertTrue(torch.equal(gradients[1], torch.tensor([0.0, 1.0], dtype=torch.bfloat16)))
        self.assert_restored(before)

    def test_nonfinite_objective_failure_restores_state_after_first_backward(self):
        before = self.snapshot()
        failure = ValueError("PAIR produced nonfinite loss")
        calls = 0

        def finite_boundary(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                self.assertIsNotNone(self.model.weight.grad)
                raise failure
            return analytic_response_loss(*args)

        with patch("graduate.training.trainer.response_loss", side_effect=finite_boundary):
            with self.assertRaises(ValueError) as caught:
                prepare_training(self.model, self.feedback, self.settings)
        self.assertIs(caught.exception, failure)
        self.assertEqual(calls, 2)
        self.assert_restored(before)

    def test_backward_failure_restores_state_without_replacing_original_error(self):
        before = self.snapshot()
        failure = RuntimeError("bounded backward failure")
        calls = 0

        def stop_second_backward(gradient):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise failure
            return gradient

        handle = self.model.weight.register_hook(stop_second_backward)
        self.addCleanup(handle.remove)
        with patch("graduate.training.trainer.response_loss", side_effect=analytic_response_loss):
            with self.assertRaises(RuntimeError) as caught:
                prepare_training(self.model, self.feedback, self.settings)
        self.assertIs(caught.exception, failure)
        self.assertEqual(calls, 2)
        self.assert_restored(before)

    def test_rejects_existing_accumulation_before_discarding_or_running_it(self):
        self.model.weight.grad = torch.ones_like(self.model.weight)
        original_gradient = self.model.weight.grad
        before = self.snapshot()
        with patch("graduate.training.trainer.response_loss") as loss:
            with self.assertRaisesRegex(ValueError, "empty gradient accumulation"):
                prepare_training(self.model, self.feedback, self.settings)
        loss.assert_not_called()
        self.assertEqual(self.model.observations, [])
        self.assertIs(self.model.weight.grad, original_gradient)
        self.assertTrue(torch.equal(self.model.weight.grad, torch.ones_like(self.model.weight)))
        self.assert_tree_equal(self.snapshot(), before)

    def test_startup_then_event_matches_plain_training_weights_adam_rng_and_schedule(self):
        initial_model = deepcopy(self.model)
        initial_optimizer = deepcopy(self.adam.state_dict())
        initial_rng = capture_rng()
        with patch("graduate.training.trainer.response_loss", side_effect=analytic_response_loss):
            with redirect_stdout(io.StringIO()):
                plain_result = train_event(self.model, self.adam, self.feedback, self.settings,
                                           self.root / "plain.jsonl", starting_optimizer_step=11,
                                           starting_presentation=22)
        expected = self.snapshot()
        expected_observations = deepcopy(self.model.observations)
        expected_draws = deepcopy(self.model.random_observations)
        expected_rows = [json.loads(line) for line in (self.root / "plain.jsonl").read_text().splitlines()]

        self.model = initial_model
        self.adam = optimizer(self.model.weight)
        self.adam.load_state_dict(initial_optimizer)
        restore_rng(initial_rng)
        with patch("graduate.training.trainer.response_loss", side_effect=analytic_response_loss):
            prepare_training(self.model, self.feedback, self.settings)
            # These test-only lists observe work; unlike training state, startup
            # calls intentionally remain visible until this comparison boundary.
            self.model.observations.clear()
            self.model.random_observations.clear()
            self.model.mode_observations.clear()
            with redirect_stdout(io.StringIO()):
                warmed_result = train_event(self.model, self.adam, self.feedback, self.settings,
                                            self.root / "warmed.jsonl", starting_optimizer_step=11,
                                            starting_presentation=22)
        self.assert_tree_equal(self.snapshot(), expected)
        self.assertEqual(self.model.observations, expected_observations)
        self.assertEqual(self.model.random_observations, expected_draws)
        actual_rows = [json.loads(line) for line in (self.root / "warmed.jsonl").read_text().splitlines()]
        self.assertEqual(actual_rows, expected_rows)
        self.assertEqual({key: value for key, value in warmed_result.items() if key != "training_seconds"},
                         {key: value for key, value in plain_result.items() if key != "training_seconds"})
        self.assertTrue(all(parameter.grad is None for parameter in self.model.parameters()))


if __name__ == "__main__":
    unittest.main()

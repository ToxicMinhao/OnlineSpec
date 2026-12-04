"""Focused CPU checks for recipe forks and observer state boundaries."""

from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

from graduate.config.settings import Configuration
from graduate.feedback.requests import GenerationRequest
from graduate.online.workflow import _check_initial_references, _gpu_phase, run_online
from graduate.training.checkpoint import (
    capture_rng, publish_checkpoint, read_checkpoint, read_recipe_fork,
    restore_recipe_fork, restore_training_state,
)


def configuration(root):
    return Configuration.model_validate({
        "models": {"target": root / "target", "draft": root / "draft"},
        "collection": {"requests": root / "feedback.json"},
        "online": {"output_dir": root / "runs", "events": 4},
        "evaluation": {"requests": root / "evaluation.json", "repeats": 1},
        "training": {
            "seed": 17, "responses_per_event": 128, "passes_per_event": 2,
            "microbatch_size": 1, "accumulation_steps": 2, "context_limit": 4096,
            "max_anchors_per_response": 512, "projection_chunk_blocks": 8,
            "learning_rate": 3e-4, "weight_decay": 0.01, "max_grad_norm": 1.0,
            "loss_decay_gamma": 7.0, "shuffle_responses": True,
            "parameter_dtype": "bfloat16", "probability_dtype": "bfloat16",
            "optimizer": "bf16_adamw", "learning_rate_schedule": "constant",
            "attention_backend": "flex_attention",
        },
        "objective": {
            "first_error_redistribution_fraction": 0.5,
            "prefix_probability_smoothing": 0.5, "prefix_relative_cap": 0.25,
            "denominator_epsilon": 1e-6, "continuation": "none",
        },
        "serving": {
            "runtime": "sglang", "context_limit": 4096, "block_size": 16,
            "max_new_tokens": 2048, "concurrency": 1, "greedy": True,
            "parameter_dtype": "bfloat16", "attention_backend": "fa3",
            "memory_fraction": 0.8, "chunked_prefill_tokens": 2048,
            "cuda_graphs": True, "cuda_graph_max_batch_size": 1,
        },
    })


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.draft_model = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(patch("torch.cuda.is_initialized", return_value=False))
        temporary = tempfile.TemporaryDirectory(prefix="ciod-runtime-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = configuration(self.root)
        self.config.models.draft.mkdir()
        (self.config.models.draft / "config.json").write_text('{"block_size": 16}\n')
        self.model = TinyModel()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=3e-4)
        for parameter in self.model.parameters():
            parameter.grad = torch.ones_like(parameter)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.references = {"dev": {
            "record_id": "dev", "prompt_ids": [10], "response_ids": [20, 2],
            "finish_reason": "eos", "source_checkpoint": "released",
        }}
        self.progress = {
            "events": [{"event": event, "published_draft": f"parent-{event}",
                        "result_path": f"event-{event}.json", "predictor_training": None}
                       for event in range(1, 5)],
            "request_offset": 512, "presentations": 1024, "optimizer_steps": 512,
            "feedback_inputs": [{"record_id": f"feedback-{index}", "prompt": str(index),
                                 "role": "feedback", "prompt_ids": [11, index]}
                                for index in range(640)],
            "evaluation_inputs": [{"record_id": "dev", "prompt": "development",
                                   "role": "evaluation", "prompt_ids": [10]}],
            "initial_evaluation": {"references": self.references, "result_path": "initial.json"},
        }
        self.parent = publish_checkpoint(
            self.model, self.optimizer, self.config, self.progress, self.root / "parent",
        )

    def changed(self, section, **changes):
        return self.config.model_copy(update={
            section: getattr(self.config, section).model_copy(update=changes),
        })

    def assert_nested_equal(self, actual, expected):
        if isinstance(expected, torch.Tensor):
            self.assertTrue(torch.equal(actual, expected))
        elif isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                self.assert_nested_equal(actual[key], expected[key])
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(len(actual), len(expected))
            for left, right in zip(actual, expected):
                self.assert_nested_equal(left, right)
        else:
            self.assertEqual(actual, expected)

    def restored(self, state, config, *, fork):
        model = TinyModel()
        model.draft_model.load_state_dict(load_file(str(self.parent / "model.safetensors")))
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.training.learning_rate)
        if fork:
            restore_recipe_fork(model, optimizer, state, config.training)
        else:
            restore_training_state(model, optimizer, state)
        return model, optimizer

    def test_normal_resume_rejects_lr_and_pass_changes_but_explicit_fork_accepts(self):
        for passes, lr in ((1, 3e-4), (4, 1.5e-4), (2, 6e-4)):
            config = self.changed("training", passes_per_event=passes, learning_rate=lr)
            with self.subTest(passes=passes, learning_rate=lr):
                with self.assertRaisesRegex(ValueError, "Resume configuration changes"):
                    read_checkpoint(self.parent, config)
                state = read_recipe_fork(self.parent, config)
                self.assertEqual(state["progress"], self.progress)
                self.assertEqual(state["configuration"]["training"]["learning_rate"], 3e-4)

    def test_fork_rejects_changes_outside_the_two_recipe_fields(self):
        changes = (
            ("training", {"weight_decay": 0.02}),
            ("training", {"seed": 18}),
            ("training", {"max_optimizer_steps_per_event": 1}),
            ("serving", {"memory_fraction": 0.7}),
            ("objective", {"continuation": "tail"}),
            ("collection", {"requests": self.root / "other.json"}),
            ("evaluation", {"repeats": 3}),
            ("models", {"target": self.root / "other-target"}),
        )
        for section, values in changes:
            with self.subTest(section=section, values=values):
                with self.assertRaisesRegex(ValueError, "Recipe fork configuration changes"):
                    read_recipe_fork(self.parent, self.changed(section, **values))

    def test_same_recipe_fork_restores_identical_optimizer_and_rng(self):
        ordinary = read_checkpoint(self.parent, self.config)
        fork = read_recipe_fork(self.parent, self.config)
        self.assert_nested_equal(fork, ordinary)
        _, optimizer = self.restored(ordinary, self.config, fork=False)
        expected = deepcopy(optimizer.state_dict())
        expected_rng = capture_rng()
        random.random()
        np.random.random(3)
        torch.rand(5)
        _, optimizer = self.restored(fork, self.config, fork=True)
        self.assert_nested_equal(optimizer.state_dict(), expected)
        self.assert_nested_equal(capture_rng(), expected_rng)

    def test_lr_override_follows_adam_load_and_preserves_moments_and_counters(self):
        config = self.changed("training", learning_rate=6e-4, passes_per_event=1)
        state = read_recipe_fork(self.parent, config)
        model, optimizer = self.restored(state, config, fork=True)
        self.assertEqual([group["lr"] for group in optimizer.param_groups], [6e-4])
        self.assert_nested_equal(optimizer.state_dict()["state"], state["optimizer"]["state"])
        self.assert_nested_equal(capture_rng(), state["rng"])
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_branch_publication_resumes_normally_with_new_recipe(self):
        config = self.changed("training", learning_rate=1.5e-4, passes_per_event=4)
        state = read_recipe_fork(self.parent, config)
        model, optimizer = self.restored(state, config, fork=True)
        branch = publish_checkpoint(model, optimizer, config, state["progress"], self.root / "branch")
        resumed = read_checkpoint(branch, config)
        self.assertEqual(resumed["optimizer"]["param_groups"][0]["lr"], 1.5e-4)
        self.assertEqual(resumed["configuration"]["training"]["passes_per_event"], 4)
        with self.assertRaises(ValueError):
            read_checkpoint(branch, self.config)

    def test_cumulative_predictor_history_is_retained_without_reinitializing_it(self):
        values = self.config.model_dump()
        values["objective"]["continuation"] = "adapt"
        values["predictor_training"] = {"responses": 64, "anchors": 64, "seed": 20261130}
        config = Configuration.model_validate(values)
        history = {"schema": "graduate_predictor_history_v2", "initial": None,
                   "transitions": [{"transition": "D4", "rows": [{"target": 1}]}],
                   "fits": [{"for_event": 4}], "candidate": {"sentinel": 7}}
        parent = publish_checkpoint(self.model, self.optimizer, config, self.progress,
                                    self.root / "adapt-parent", predictor_history=history)
        changed = config.model_copy(update={
            "training": config.training.model_copy(update={"learning_rate": 6e-4}),
        })
        state = read_recipe_fork(parent, changed)
        self.assertEqual(state["predictor_history"], history)
        self.assertIsNone(state["configuration"]["objective"]["predictor"])

    def test_external_reference_subset_must_match_saved_outputs(self):
        request = GenerationRequest(record_id="dev", prompt="development", role="evaluation")
        prepared = [(request, [10])]
        same = deepcopy(self.references)
        same["dev"]["source_checkpoint"] = "E4"
        _check_initial_references(same, prepared, self.references)
        self.assertEqual(self.references["dev"]["source_checkpoint"], "released")
        for changed in ({}, {**same, "extra": same["dev"]},
                        {"dev": {**same["dev"], "response_ids": [99]}},
                        {"dev": {**same["dev"], "prompt_ids": [12]}}):
            with self.subTest(references=changed), self.assertRaises(ValueError):
                _check_initial_references(changed, prepared, self.references)

    def workflow_fixture(self, *, events=5):
        config = self.changed("online", events=events, resume_from=self.parent)
        self.enterContext(patch("graduate.online.workflow.read_feature_layout", return_value=None))
        self.enterContext(patch.dict(sys.modules, {
            "graduate.training.model": SimpleNamespace(load_model=lambda *_: TinyModel()),
        }))
        self.enterContext(patch("graduate.online.workflow.make_optimizer",
                                side_effect=lambda model, settings: torch.optim.AdamW(
                                    model.parameters(), lr=settings.learning_rate)))
        return config

    def test_observer_uses_existing_engine_and_cannot_mutate_inputs_references_or_rng(self):
        config = self.workflow_fixture()
        engine = object()
        observed = []

        @contextmanager
        def collection_engine(*_):
            yield engine

        def observer(**kwargs):
            observed.append((kwargs["event"], kwargs["generator"], kwargs["evaluation"]))
            kwargs["requests"][0][1].append(999)
            kwargs["references"]["dev"]["response_ids"].append(999)
            random.random()
            np.random.random(5)
            torch.rand(8)

        def collect(*args, **kwargs):
            self.assertIs(kwargs["generator"], engine)
            return {"consumed_requests": 0, "training_responses": 0}

        expected_rng = read_checkpoint(self.parent, config)["rng"]
        with patch("graduate.online.workflow.collection_engine", collection_engine), \
                patch("graduate.online.workflow.collect_requests", side_effect=collect), \
                patch("graduate.online.workflow.train_event") as train:
            result = run_online(config, event_observer=observer, initial_references=self.references)
        self.assertEqual(observed, [(4, engine, None)])
        self.assertEqual(result["status"], "incomplete_feedback")
        self.assertEqual(result["consumed_requests"], 512)
        self.assertEqual(self.references["dev"]["response_ids"], [20, 2])
        self.assert_nested_equal(capture_rng(), expected_rng)
        train.assert_not_called()

    def test_final_observer_reuses_final_report_without_another_engine(self):
        config = self.workflow_fixture(events=4)
        report = {"status": "completed", "records_path": "final-records.json"}
        observer_calls = []
        completed = {"4": ["retained/raw/0000-01.json"]}
        with patch("graduate.online.workflow.evaluate_checkpoint", return_value=report) as evaluate, \
                patch("graduate.online.workflow.collection_engine") as collect:
            result = run_online(config, event_observer=lambda **kwargs: observer_calls.append(kwargs),
                                reference_policy="record", completed_evaluation_records=completed)
        evaluate.assert_called_once()
        self.assertEqual(evaluate.call_args.kwargs["reference_policy"], "record")
        self.assertEqual(evaluate.call_args.kwargs["completed_records"], completed["4"])
        collect.assert_not_called()
        self.assertEqual(len(observer_calls), 1)
        self.assertEqual(observer_calls[0]["event"], 4)
        self.assertIsNone(observer_calls[0]["generator"])
        self.assertEqual(observer_calls[0]["evaluation"], report)
        self.assertEqual(result["executed_events"], 0)
        self.assertEqual(result["reference_policy"], "record")
        self.assertNotIn("reference_policy", read_checkpoint(self.parent, config)["configuration"])

    def test_initial_evaluation_receives_reference_policy_and_preserves_reference_binding(self):
        config = self.workflow_fixture()
        recovery = read_checkpoint(self.parent, config)
        recovery["progress"]["initial_evaluation"] = None
        reference_path = self.root / "initial-references.json"
        reference_path.write_text(json.dumps(self.references))
        report = {"status": "completed", "references_path": str(reference_path)}

        @contextmanager
        def engine(*_):
            yield object()

        with patch("graduate.online.workflow.read_checkpoint", return_value=recovery), \
                patch("graduate.online.workflow.collection_engine", engine), \
                patch("graduate.online.workflow.evaluate_checkpoint", return_value=report) as evaluate, \
                patch("graduate.online.workflow.collect_requests", return_value={
                    "consumed_requests": 0, "training_responses": 0,
                }):
            run_online(config, initial_references=self.references, reference_policy="record")
        evaluate.assert_called_once()
        self.assertEqual(evaluate.call_args.kwargs["reference_policy"], "record")
        self.assertEqual(evaluate.call_args.kwargs["references"], self.references)
        self.assertEqual(self.references["dev"]["response_ids"], [20, 2])

    def test_observer_failure_restores_rng_and_prevents_collection(self):
        config = self.workflow_fixture()
        expected_rng = read_checkpoint(self.parent, config)["rng"]

        @contextmanager
        def collection_engine(*_):
            yield object()

        def fail(**kwargs):
            random.random()
            np.random.random()
            torch.rand(7)
            raise RuntimeError("observer failure")

        with patch("graduate.online.workflow.collection_engine", collection_engine), \
                patch("graduate.online.workflow.collect_requests") as collect:
            with self.assertRaisesRegex(RuntimeError, "observer failure"):
                run_online(config, event_observer=fail)
        collect.assert_not_called()
        self.assert_nested_equal(capture_rng(), expected_rng)
        self.assertEqual(read_checkpoint(self.parent, config)["progress"], self.progress)

    def test_conflicting_fork_and_resume_pointers_fail_before_reading_state(self):
        config = self.changed("online", resume_from=self.parent)
        with patch("graduate.online.workflow.read_recipe_fork") as read:
            with self.assertRaisesRegex(ValueError, "different parents"):
                run_online(config, recipe_fork=self.root / "different")
        read.assert_not_called()

    def test_phase_default_adds_no_cuda_work_and_guard_cleans_before_release(self):
        ordering = []

        @contextmanager
        def guard(name):
            ordering.append(("enter", name))
            try:
                yield
            finally:
                ordering.append(("exit", name))

        with patch("torch.cuda.is_initialized", return_value=True), \
                patch("torch.cuda.synchronize", side_effect=lambda: ordering.append("sync")), \
                patch("torch.cuda.empty_cache", side_effect=lambda: ordering.append("empty")):
            with _gpu_phase(None, "training"):
                ordering.append("default")
            self.assertEqual(ordering, ["default"])
            with _gpu_phase(guard, "training"):
                ordering.append("work")
        self.assertEqual(ordering, ["default", ("enter", "training"), "work", "sync", "empty",
                                    ("exit", "training")])

    def test_phase_failure_reaches_guard_without_a_successful_release(self):
        errors = []

        @contextmanager
        def guard(_):
            try:
                yield
            except RuntimeError as error:
                errors.append(str(error))
                raise

        with patch("torch.cuda.synchronize") as synchronize, \
                patch("torch.cuda.empty_cache") as empty:
            with self.assertRaisesRegex(RuntimeError, "native failure"):
                with _gpu_phase(guard, "training"):
                    raise RuntimeError("native failure")
        self.assertEqual(errors, ["native failure"])
        synchronize.assert_not_called()
        empty.assert_not_called()

    def test_phase_integration_keeps_restore_probe_collection_training_and_final_order(self):
        config = self.workflow_fixture()
        actions = []

        class Guard:
            active = None

            @contextmanager
            def __call__(guard, name):
                self.assertIsNone(guard.active)
                guard.active = name
                actions.append(("enter", name))
                try:
                    yield
                finally:
                    actions.append(("exit", name))
                    guard.active = None

            def share(guard):
                self.assertEqual(guard.active, "serving")
                actions.append("share")
                guard.active = "collection"

        guard = Guard()
        current_guard = [None]

        def require(phase):
            if current_guard[0] is not None:
                self.assertEqual(current_guard[0].active, phase)

        def load_model(_, device):
            require("training")
            self.assertEqual(device, "cpu")
            model = TinyModel()
            model.draft_model.load_state_dict(load_file(str(self.parent / "model.safetensors")))
            return model

        @contextmanager
        def engine(*_):
            require("serving")
            yield object()
            require("collection")

        def observer(**kwargs):
            require("serving")

        def collect(*args, **kwargs):
            require("collection")
            return {"consumed_requests": 128, "training_responses": 128,
                    "feedback_manifest": "fixture-manifest.json"}

        def feedback(*_):
            require("training")
            return [object()] * 128

        def move(*_):
            require("training")

        def train(model, optimizer, feedback, event_config, path, **kwargs):
            require("training")
            self.assertEqual(event_config.training.passes_per_event, 2)
            # Tiny CPU update makes RNG/Adam equivalence observable in this fixture.
            for parameter in model.parameters():
                parameter.grad = torch.rand_like(parameter)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            random.random()
            np.random.random()
            return {"responses": 128, "presentations": 256, "optimizer_steps": 128,
                    "training_seconds": 1.0}

        def evaluate(*args, **kwargs):
            require("serving")
            return {"status": "completed", "records_path": "fixture-final.json"}

        results = []
        with patch.dict(sys.modules, {"graduate.training.model": SimpleNamespace(load_model=load_model)}), \
                patch("graduate.online.workflow.collection_engine", engine), \
                patch("graduate.online.workflow.collect_requests", side_effect=collect), \
                patch("graduate.online.workflow.load_feedback_pool", side_effect=feedback), \
                patch("graduate.online.workflow.move_training_state", side_effect=move), \
                patch("graduate.online.workflow.prepare_training", return_value={"optimizer_steps": 0}), \
                patch("graduate.online.workflow.train_event", side_effect=train), \
                patch("graduate.online.workflow.evaluate_checkpoint", side_effect=evaluate), \
                patch("torch.cuda.reset_peak_memory_stats"), \
                patch("torch.cuda.max_memory_allocated", return_value=0), \
                patch("torch.cuda.empty_cache"):
            for selected_guard in (None, guard):
                current_guard[0] = selected_guard
                results.append(run_online(config, event_observer=observer, phase_guard=selected_guard))
        self.assertEqual(actions, [("enter", "training"), ("exit", "training"),
                                   ("enter", "serving"), "share", ("exit", "serving"),
                                   ("enter", "training"), ("exit", "training"),
                                   ("enter", "serving"), ("exit", "serving")])
        states = [read_checkpoint(Path(result["final_draft"]), config) for result in results]
        for name in ("optimizer", "rng", "trainable_names", "training_mode"):
            self.assert_nested_equal(states[0][name], states[1][name])
        weights = [load_file(str(Path(result["final_draft"]) / "model.safetensors")) for result in results]
        self.assert_nested_equal(weights[0], weights[1])
        self.assertEqual([result["cumulative_optimizer_steps"] for result in results], [640, 640])


if __name__ == "__main__":
    unittest.main()

"""CPU online orchestration; native generation and CUDA transfers are substituted."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import tomllib
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from safetensors.torch import load_file

from graduate.training.batches import load_feedback_pool, read_feature_layout
from graduate.config.settings import Configuration
from graduate.online.evaluation import evaluate_checkpoint
from graduate.training.checkpoint import publish_checkpoint
from graduate.online.workflow import move_training_state, preserve_training_rng, run_online
from graduate.training.trainer import make_optimizer, seed_training, train_event
from tests.feedback.test_collection import CPUGenerator
from tests.training.test_trainer import AnalyticModel, analytic_response_loss


from tests.fixtures import CONFIG_TOML


def unrelated_random_draws():
    random.random()
    np.random.random(3)
    torch.rand(7)


class OnlineCPUModel(AnalyticModel):
    """Keep real BF16 Adam training on CPU while observing requested transfers."""

    def __init__(self):
        super().__init__()
        unrelated_random_draws()
        self.moves = []
        self.other_draws = []

    @property
    def draft_model(self):
        return self

    def to(self, device):
        self.moves.append(str(device))
        return super().to("cpu")

    def forward(self, response):
        self.other_draws.append((random.random(), float(np.random.random())))
        first_response_token = int(response.input_ids[0, 2])
        proxy = SimpleNamespace(
            record_id=response.record_id,
            coefficients=torch.tensor([2.0, 0.0] if first_response_token == 21 else [0.0, 12.0]),
            denominator=torch.tensor(2.0 if first_response_token == 21 else 3.0),
        )
        return super().forward(proxy)


class NoisyCPUGenerator(CPUGenerator):
    """The real collector receives synthetic native tokens and feature rows."""

    def __init__(self, responses):
        super().__init__(responses)
        self.enters = self.closes = 0

    def __enter__(self):
        self.enters += 1
        unrelated_random_draws()
        return super().__enter__()

    def __exit__(self, *exception):
        self.closes += 1
        unrelated_random_draws()
        return super().__exit__(*exception)

    def generate(self, *args, **kwargs):
        if self.closes:
            raise AssertionError("Generation used a closed engine")
        unrelated_random_draws()
        result = super().generate(*args, **kwargs)
        for block in result.trace:
            block["committed_progress"] = 1
        return result


class OnlineTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.enterContext(torch.random.fork_rng(devices=[]))
        temporary = tempfile.TemporaryDirectory(prefix="graduate-online-cpu-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        target, draft = self.root / "target", self.root / "draft"
        target.mkdir()
        draft.mkdir()
        (target / "config.json").write_text(json.dumps({
            "hidden_size": 2, "vocab_size": 128, "num_hidden_layers": 4,
        }))
        self.draft_metadata = {
            "hidden_size": 2, "vocab_size": 128, "block_size": 16,
            "dflash_config": {"target_layer_ids": [1, 3]},
        }
        (draft / "config.json").write_text(json.dumps(self.draft_metadata))
        values = tomllib.loads(CONFIG_TOML)
        values["models"] = {"target": target, "draft": draft}
        values["collection"] = {"requests": self.root / "requests.json"}
        values["online"] = {"events": 2, "output_dir": self.root / "online"}
        values["evaluation"] = {"requests": self.root / "evaluation.json", "repeats": 1}
        values["training"].update(context_limit=16, responses_per_event=2)
        values["serving"].update(context_limit=16, max_new_tokens=8)
        self.config = Configuration.model_validate(values)
        self.config.collection.requests.write_text(json.dumps([
            {"record_id": f"request-{index}", "prompt": f"Prompt {index}"}
            for index in range(4)
        ]))
        self.config.evaluation.requests.write_text(json.dumps([
            {"record_id": "eval-1", "prompt": "Evaluation problem", "role": "evaluation"},
        ]))
        tokenizer = Mock()
        tokenizer.apply_chat_template.side_effect = lambda messages, **kwargs: (
            [13, 14] if messages[0]["content"].startswith("Evaluation") else [11, 12]
        )
        self.tokenizer_loader = self.enterContext(patch(
            "graduate.feedback.collection.AutoTokenizer.from_pretrained", return_value=tokenizer))
        self.enterContext(patch("torch.cuda.is_initialized", return_value=False))
        self.enterContext(patch("torch.cuda.reset_peak_memory_stats"))
        self.enterContext(patch("torch.cuda.max_memory_allocated", return_value=0))
        self.enterContext(patch("torch.cuda.empty_cache"))
        self.enterContext(patch("torch.cuda.manual_seed_all"))
        self.enterContext(patch("graduate.training.trainer.response_loss", side_effect=analytic_response_loss))
        self.loaded_models = []
        self.optimizers = []
        self.serving_drafts = []
        self.published_weights = []
        self.requested_transfers = []
        self.evaluated_drafts = []
        self.generators = []

        def load_model(config, device):
            model = OnlineCPUModel()
            weights = config.models.draft / "model.safetensors"
            if weights.exists():
                model.load_state_dict(load_file(str(weights)))
            self.loaded_models.append(model)
            return model

        def create_optimizer(model, settings):
            optimizer = make_optimizer(model, settings)
            self.optimizers.append(optimizer)
            return optimizer

        def publish(model, optimizer, config, progress, destination):
            checkpoint = publish_checkpoint(model, optimizer, config, progress, destination)
            self.published_weights.append(model.weight.detach().clone())
            unrelated_random_draws()
            return checkpoint

        def evaluate(config, prepared_requests, output_dir, *, references=None, generator=None):
            unrelated_random_draws()
            self.evaluated_drafts.append(config.models.draft)
            if self.loaded_models:
                self.assertIsNone(self.loaded_models[-1].weight.grad)
                self.assertEqual(self.loaded_models[-1].weight.device.type, "cpu")
            reference = references or {
                request.record_id: {"prompt_ids": prompt, "response_ids": [21, 2],
                                    "finish_reason": "eos"}
                for request, prompt in prepared_requests
            }
            return {"status": "passed", "references": reference,
                    "output_directory": str(output_dir), "valid": len(prepared_requests),
                    "invalid": 0, "unattempted": 0}

        def cpu_transfer(model, optimizer, device):
            self.requested_transfers.append(str(device))
            move_training_state(model, optimizer, "cpu")

        self.load_model = Mock(side_effect=load_model)
        self.enterContext(patch.dict(sys.modules, {
            "graduate.training.model": SimpleNamespace(load_model=self.load_model),
        }))
        self.make_optimizer = self.enterContext(patch("graduate.online.workflow.make_optimizer", side_effect=create_optimizer))
        self.publish = self.enterContext(patch("graduate.online.workflow.publish_checkpoint", side_effect=publish))
        self.enterContext(patch("graduate.online.workflow.move_training_state", side_effect=cpu_transfer))
        self.train = self.enterContext(patch("graduate.online.workflow.train_event", wraps=train_event))
        self.evaluate = self.enterContext(patch("graduate.online.workflow.evaluate_checkpoint", side_effect=evaluate))

    def execute(self, responses, config=None):
        sequence = iter(responses)

        def generator(config, control_dir):
            self.serving_drafts.append(config.models.draft)
            instance = NoisyCPUGenerator(sequence)
            self.generators.append(instance)
            return instance

        with patch("graduate.online.workflow.load_generator", side_effect=generator), \
                patch("graduate.online.evaluation.load_generator", side_effect=generator), \
                redirect_stdout(io.StringIO()):
            return run_online(config or self.config)

    def test_initial_evaluation_and_collection_share_engine_then_close_before_training(self):
        self.evaluate.side_effect = evaluate_checkpoint

        def train_after_shutdown(*args, **kwargs):
            self.assertTrue(all(engine.closes == 1 for engine in self.generators))
            return train_event(*args, **kwargs)

        self.train.side_effect = train_after_shutdown
        result = self.execute([[21, 2], [21, 22, 2], [31, 2],
                               [21, 22, 2], [31, 2], [21, 2]])
        self.assertEqual(result["status"], "online_completed")
        self.assertEqual(len(self.generators), 3)
        self.assertEqual([[call["capture"] for call in engine.calls] for engine in self.generators],
                         [[False, True, True], [True, True], [False]])
        self.assertEqual([(engine.enters, engine.closes) for engine in self.generators],
                         [(1, 1), (1, 1), (1, 1)])
        self.assertEqual(self.serving_drafts, [self.config.models.draft,
                                             Path(result["events"][0]["published_draft"]),
                                             Path(result["events"][1]["published_draft"])])
        self.assertIs(self.evaluate.call_args_list[0].kwargs["generator"], self.generators[0])
        self.assertEqual(result["initial_evaluation"]["loading_seconds"], 0)
        self.assertIn("caller", result["initial_evaluation"]["engine_ownership"])
        for event in result["events"]:
            self.assertEqual(event["serving"]["status"], "closed")
            self.assertGreaterEqual(event["serving"]["loading_seconds"], 0)
            self.assertGreaterEqual(event["serving"]["shutdown_seconds"], 0)
            # Startup belongs to the shared session, not both child phases.
            self.assertNotIn("loading_seconds", event["collection"])

    def test_initial_evaluation_failure_closes_shared_engine_and_prevents_collection(self):
        before = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
        self.evaluate.side_effect = ValueError("synthetic initial evaluation mismatch")
        with self.assertRaisesRegex(ValueError, "synthetic initial evaluation mismatch"):
            self.execute([])
        self.assertEqual(len(self.generators), 1)
        self.assertEqual((self.generators[0].enters, self.generators[0].closes), (1, 1))
        self.assertEqual(self.generators[0].calls, [])
        self.train.assert_not_called()
        self.load_model.assert_not_called()
        run_dir, = self.config.online.output_dir.iterdir()
        self.assertFalse((run_dir / "event-001/collection").exists())
        serving = json.loads((run_dir / "event-001/serving.json").read_text())
        self.assertEqual(serving["status"], "failed")
        self.assertEqual(serving["error"]["message"], "synthetic initial evaluation mismatch")
        self.assertGreaterEqual(serving["shutdown_seconds"], 0)
        self.assertEqual(random.getstate(), before[0])
        np.testing.assert_equal(np.random.get_state(), before[1])
        self.assertTrue(torch.equal(torch.get_rng_state(), before[2]))

    def test_shared_startup_failure_records_cost_without_generation_or_training(self):
        before = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())

        def fail_startup(*args):
            unrelated_random_draws()
            raise RuntimeError("synthetic shared startup failure")

        with patch("graduate.online.workflow.load_generator", side_effect=fail_startup) as loader:
            with self.assertRaisesRegex(RuntimeError, "synthetic shared startup failure"):
                run_online(self.config)
        loader.assert_called_once()
        self.evaluate.assert_not_called()
        self.train.assert_not_called()
        self.load_model.assert_not_called()
        run_dir, = self.config.online.output_dir.iterdir()
        serving = json.loads((run_dir / "event-001/serving.json").read_text())
        self.assertEqual(serving["status"], "failed")
        self.assertEqual(serving["error"]["message"], "synthetic shared startup failure")
        self.assertGreaterEqual(serving["loading_seconds"], 0)
        self.assertNotIn("shutdown_seconds", serving)
        self.assertFalse((run_dir / "event-001/collection").exists())
        self.assertEqual(random.getstate(), before[0])
        np.testing.assert_equal(np.random.get_state(), before[1])
        self.assertTrue(torch.equal(torch.get_rng_state(), before[2]))

    def test_shared_shutdown_failure_preserves_packets_and_prevents_training(self):
        before = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
        close = NoisyCPUGenerator.__exit__

        def fail_shutdown(generator, *exception):
            close(generator, *exception)
            raise RuntimeError("synthetic shared shutdown failure")

        with patch.object(NoisyCPUGenerator, "__exit__", fail_shutdown):
            with self.assertRaisesRegex(RuntimeError, "synthetic shared shutdown failure"):
                self.execute([[21, 22, 2], [31, 2]])
        self.assertEqual(self.generators[0].closes, 1)
        self.train.assert_not_called()
        self.load_model.assert_not_called()
        run_dir, = self.config.online.output_dir.iterdir()
        event_dir = run_dir / "event-001"
        serving = json.loads((event_dir / "serving.json").read_text())
        self.assertEqual(serving["status"], "failed")
        self.assertEqual(serving["error"]["message"], "synthetic shared shutdown failure")
        self.assertGreaterEqual(serving["shutdown_seconds"], 0)
        manifest = json.loads((event_dir / "collection/manifest.json").read_text())
        self.assertEqual(len(manifest), 2)
        self.assertTrue(all(Path(row["features"]).exists() for row in manifest))
        self.assertFalse((event_dir / "presentations.jsonl").exists())
        self.assertEqual(random.getstate(), before[0])
        np.testing.assert_equal(np.random.get_state(), before[1])
        self.assertTrue(torch.equal(torch.get_rng_state(), before[2]))

    def test_two_events_activate_new_draft_and_preserve_training_state_and_rng(self):
        result = self.execute([[21, 22, 2], [31, 2], [21, 22, 2], [31, 2]])
        final_rng = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
        self.assertEqual(result["status"], "online_completed")
        self.assertEqual(result["completed_events"], 2)
        self.assertEqual(result["cumulative_optimizer_steps"], 4)
        self.assertEqual(result["cumulative_presentations"], 8)
        startup = result["events"][0]["training_startup"]
        self.assertEqual((startup["forwards"], startup["backwards"], startup["optimizer_steps"]), (2, 2, 0))
        self.assertIsNone(result["events"][1]["training_startup"])
        run_dir = Path(result["output_directory"])
        self.assertTrue((run_dir / "event-001/training_startup.json").is_file())
        self.assertFalse((run_dir / "event-002/training_startup.json").exists())
        self.assertEqual(result["consumed_requests"], 4)
        self.assertEqual(result["unconsumed_requests"], 0)
        self.assertEqual(self.train.call_count, 2)
        self.tokenizer_loader.assert_called_once_with(self.config.models.target, local_files_only=True)
        self.load_model.assert_called_once_with(self.config, "cuda")
        self.assertEqual(self.make_optimizer.call_count, 1)
        self.assertEqual(self.publish.call_count, 2)
        self.assertEqual(self.serving_drafts, [self.config.models.draft,
                                             Path(result["events"][0]["published_draft"])])
        model, adam = self.loaded_models[0], self.optimizers[0]
        self.assertEqual(self.requested_transfers, ["cpu", "cuda", "cpu"])
        self.assertEqual(model.moves, ["cpu", "cpu", "cpu"])
        self.assertIs(adam.param_groups[0]["params"][0], model.weight)

        # Train the same packets without collection/publication between events.
        # Their deliberately noisy RNG operations must leave this exact trajectory intact.
        seed_training(17)
        reference = OnlineCPUModel()
        reference_adam = make_optimizer(reference, self.config.training)
        layout = read_feature_layout(self.config)
        with redirect_stdout(io.StringIO()):
            for index, event in enumerate(result["events"]):
                feedback = load_feedback_pool(Path(event["collection"]["feedback_manifest"]), layout)
                train_event(reference, reference_adam, feedback, self.config,
                            self.root / f"reference-{index}.jsonl")
        # The first two observations are disposable startup, not training rows.
        self.assertEqual(model.observations[2:], reference.observations)
        self.assertEqual(model.other_draws[2:], reference.other_draws)
        self.assertTrue(torch.equal(model.weight, reference.weight))
        for name in ("step", "exp_avg", "exp_avg_sq"):
            self.assertTrue(torch.equal(adam.state[model.weight][name],
                                        reference_adam.state[reference.weight][name]))
        self.assertEqual(random.getstate(), final_rng[0])
        np.testing.assert_equal(np.random.get_state(), final_rng[1])
        self.assertTrue(torch.equal(torch.get_rng_state(), final_rng[2]))

    def test_resume_matches_uninterrupted_weights_adam_sampling_and_rng(self):
        responses = [[21, 22, 2], [31, 2], [21, 22, 2], [31, 2]]
        continuous = self.execute(responses)
        continuous_model, continuous_adam = self.loaded_models[-1], self.optimizers[-1]
        expected_weights = continuous_model.weight.detach().clone()
        expected_adam = {name: tensor.clone() for name, tensor
                         in continuous_adam.state[continuous_model.weight].items()}
        expected_rng = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
        expected_observations = [(identity.rsplit(":", 1)[-1], anchors)
                                 for identity, anchors in continuous_model.observations[2:]]

        first_config = self.config.model_copy(update={
            "online": self.config.online.model_copy(update={"events": 1}),
        })
        first = self.execute(responses[:2], first_config)
        first_model = self.loaded_models[-1]
        first_observations = [(identity.rsplit(":", 1)[-1], anchors)
                              for identity, anchors in first_model.observations[2:]]
        first_draws = list(first_model.other_draws[2:])
        checkpoint = Path(first["final_draft"])
        self.assertTrue((checkpoint / "recovery.pt").is_file())
        preserved = {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        resume_config = self.config.model_copy(update={
            "online": self.config.online.model_copy(update={"resume_from": checkpoint}),
        })
        self.tokenizer_loader.reset_mock()
        self.train.reset_mock()
        self.load_model.reset_mock()
        unrelated_random_draws()
        with patch("graduate.online.workflow.seed_training", side_effect=AssertionError("resume reseeded")):
            resumed = self.execute(responses[2:], resume_config)
        resumed_model, resumed_adam = self.loaded_models[-1], self.optimizers[-1]
        self.tokenizer_loader.assert_not_called()
        self.assertEqual(self.train.call_count, 1)
        self.assertEqual(self.load_model.call_count, 1)
        self.assertEqual(self.load_model.call_args.args[1], "cpu")
        self.assertEqual(resumed["completed_events"], 2)
        self.assertEqual(resumed["executed_events"], 1)
        self.assertEqual(resumed["cumulative_optimizer_steps"], 4)
        self.assertEqual(resumed["cumulative_presentations"], 8)
        self.assertEqual(resumed["consumed_requests"], 4)
        self.assertNotEqual(first["output_directory"], resumed["output_directory"])
        self.assertTrue(torch.equal(resumed_model.weight, expected_weights))
        for name, value in expected_adam.items():
            self.assertTrue(torch.equal(resumed_adam.state[resumed_model.weight][name], value), name)
        self.assertEqual(first_observations + [(identity.rsplit(":", 1)[-1], anchors)
                         for identity, anchors in resumed_model.observations[2:]], expected_observations)
        self.assertEqual(first_draws + resumed_model.other_draws[2:], continuous_model.other_draws[2:])
        resumed_startup = resumed["events"][-1]["training_startup"]
        self.assertEqual((resumed_startup["forwards"], resumed_startup["backwards"],
                          resumed_startup["optimizer_steps"]), (2, 2, 0))
        self.assertEqual(random.getstate(), expected_rng[0])
        np.testing.assert_equal(np.random.get_state(), expected_rng[1])
        self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng[2]))
        self.assertIsNone(resumed_model.weight.grad)
        for path, original in preserved.items():
            self.assertEqual(path.read_bytes(), original)
        self.assertFalse((Path(resumed["output_directory"]) / "event-001").exists())
        self.assertEqual(self.serving_drafts[-1], checkpoint)

    def test_resume_uses_saved_rendered_inputs_without_rereading_request_files(self):
        first_config = self.config.model_copy(update={
            "online": self.config.online.model_copy(update={"events": 1}),
        })
        first = self.execute([[21, 22, 2], [31, 2]], first_config)
        self.config.collection.requests.write_text("invalid replacement input")
        self.config.evaluation.requests.write_text("invalid replacement input")
        config = self.config.model_copy(update={
            "online": self.config.online.model_copy(update={"resume_from": Path(first["final_draft"])}),
        })
        self.tokenizer_loader.reset_mock()
        resumed = self.execute([[21, 22, 2], [31, 2]], config)
        self.assertEqual(resumed["status"], "online_completed")
        self.tokenizer_loader.assert_not_called()
        requests = resumed["events"][-1]["collection"]["requests"]
        self.assertEqual([row["request_id"] for row in requests], ["request-2", "request-3"])

    def test_resume_rejects_learning_recipe_change_before_loading_or_generation(self):
        first_config = self.config.model_copy(update={
            "online": self.config.online.model_copy(update={"events": 1}),
        })
        first = self.execute([[21, 22, 2], [31, 2]], first_config)
        config = self.config.model_copy(update={
            "online": self.config.online.model_copy(update={"resume_from": Path(first["final_draft"])}),
            "training": self.config.training.model_copy(update={"learning_rate": 1e-4}),
        })
        self.load_model.reset_mock()
        self.train.reset_mock()
        self.evaluate.reset_mock()
        with self.assertRaises(ValueError):
            self.execute([], config)
        self.load_model.assert_not_called()
        self.train.assert_not_called()
        self.evaluate.assert_not_called()

    def test_final_evaluation_failure_can_resume_without_repeating_training(self):
        evaluate = self.evaluate.side_effect
        calls = 0

        def fail_final(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ValueError("synthetic final evaluation mismatch")
            return evaluate(*args, **kwargs)

        self.evaluate.side_effect = fail_final
        with self.assertRaisesRegex(ValueError, "synthetic final evaluation mismatch"):
            self.execute([[21, 22, 2], [31, 2], [21, 22, 2], [31, 2]])
        original_run, = self.config.online.output_dir.iterdir()
        checkpoint = original_run / "event-002/checkpoint"
        self.assertTrue((checkpoint / "recovery.pt").is_file())
        original_files = {path: path.read_bytes() for path in original_run.rglob("*") if path.is_file()}
        expected_weights = self.loaded_models[-1].weight.detach().clone()
        self.evaluate.side_effect = evaluate
        self.evaluate.reset_mock()
        self.train.reset_mock()
        self.publish.reset_mock()
        self.serving_drafts.clear()
        config = self.config.model_copy(update={
            "online": self.config.online.model_copy(update={"resume_from": checkpoint}),
        })
        resumed = self.execute([], config)
        self.assertEqual(resumed["status"], "online_completed")
        self.assertEqual(resumed["executed_events"], 0)
        self.assertEqual(resumed["cumulative_optimizer_steps"], 4)
        self.assertEqual(self.evaluate.call_count, 1)
        self.train.assert_not_called()
        self.publish.assert_not_called()
        self.assertEqual(self.serving_drafts, [])
        self.assertTrue(torch.equal(self.loaded_models[-1].weight, expected_weights))
        for path, original in original_files.items():
            self.assertEqual(path.read_bytes(), original)

    def test_evaluation_overlap_stops_before_generation_and_training(self):
        for row in ({"record_id": "request-0", "prompt": "Different prompt", "role": "evaluation"},
                    {"record_id": "eval-1", "prompt": "  PROMPT   0  ", "role": "evaluation"}):
            with self.subTest(row=row):
                self.config.evaluation.requests.write_text(json.dumps([row]))
                with self.assertRaises(ValueError):
                    self.execute([])
        self.load_model.assert_not_called()
        self.train.assert_not_called()
        self.evaluate.assert_not_called()
        self.assertEqual(self.serving_drafts, [])

    def test_incomplete_eligible_pool_is_preserved_without_training(self):
        result = self.execute([[21, 2], [2], [2], [2]])
        self.assertEqual(result["status"], "incomplete_feedback")
        self.assertEqual([(engine.enters, engine.closes) for engine in self.generators], [(1, 1)])
        self.assertEqual(result["completed_events"], 0)
        self.assertEqual(result["cumulative_optimizer_steps"], 0)
        self.assertEqual(result["consumed_requests"], 4)
        collection = result["pending_collection"]
        manifest = json.loads(Path(collection["feedback_manifest"]).read_text())
        self.assertEqual(len(manifest), 1)
        self.assertTrue(Path(manifest[0]["features"]).is_file())
        self.load_model.assert_not_called()
        self.make_optimizer.assert_not_called()
        self.train.assert_not_called()
        self.publish.assert_not_called()

    def test_malformed_packet_stops_before_model_creation_and_training(self):
        generator = CPUGenerator([[21, 2], [31, 2]], hidden_size=3)
        with patch("graduate.online.workflow.load_generator", return_value=generator), \
                patch("graduate.online.workflow.load_feedback_pool", wraps=load_feedback_pool) as load_pool, \
                redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "must be detached CPU BF16 features"):
                run_online(self.config)
        load_pool.assert_called_once()
        self.load_model.assert_not_called()
        self.make_optimizer.assert_not_called()
        self.train.assert_not_called()
        self.publish.assert_not_called()
        self.assertEqual(len(generator.calls), 2)
        run_dir, = self.config.online.output_dir.iterdir()
        event_dir = run_dir / "event-001"
        manifest = json.loads((event_dir / "collection/manifest.json").read_text())
        self.assertEqual(len(manifest), 2)
        for entry, response_ids in zip(manifest, ([21, 2], [31, 2])):
            response_path = Path(entry["response"])
            self.assertEqual(json.loads(response_path.read_text())["response_ids"], response_ids)
            generation = json.loads(response_path.with_name("generation.json").read_text())
            self.assertEqual(generation["response_ids"], response_ids)
            self.assertTrue(Path(entry["features"]).is_file())
        self.assertFalse((event_dir / "presentations.jsonl").exists())
        self.assertFalse((event_dir / "checkpoint").exists())

    def test_separate_runs_keep_source_inputs_and_prior_receipts_unchanged(self):
        responses = [[21, 22, 2], [31, 2], [21, 22, 2], [31, 2]]
        first = self.execute(responses)
        preserved = {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        second = self.execute(responses)
        self.assertNotEqual(first["output_directory"], second["output_directory"])
        for result in (first, second):
            run_dir = Path(result["output_directory"])
            self.assertEqual(json.loads((run_dir / "result.json").read_text()), result)
            inputs = json.loads((run_dir / "inputs.json").read_text())
            self.assertEqual(inputs["configuration"], self.config.model_dump(mode="json"))
            self.assertEqual([request["record_id"] for request in inputs["requests"]],
                             [f"request-{index}" for index in range(4)])
        for path, content in preserved.items():
            self.assertEqual(path.read_bytes(), content)

    def test_optimizer_uses_only_trainable_parameters_and_qualified_defaults(self):
        model = torch.nn.Module()
        model.register_parameter("draft", torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16)))
        model.register_parameter("target", torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16),
                                                             requires_grad=False))
        optimizer = make_optimizer(model, self.config.training)
        self.assertEqual(optimizer.param_groups[0]["params"], [model.draft])
        self.assertEqual(optimizer.param_groups[0]["lr"], 3e-4)
        self.assertEqual(optimizer.param_groups[0]["weight_decay"], 0.01)
        self.assertEqual(len(optimizer.state), 0)

    def test_second_collection_failure_does_not_repeat_or_start_an_update(self):
        def responses():
            yield [21, 22, 2]
            yield [31, 2]
            raise RuntimeError("synthetic collection failure")

        with self.assertRaisesRegex(RuntimeError, "synthetic collection failure"):
            self.execute(responses())
        self.assertEqual(self.train.call_count, 1)
        self.assertEqual(self.publish.call_count, 1)
        self.assertEqual(len(self.loaded_models), 1)
        self.assertEqual([(engine.enters, engine.closes) for engine in self.generators],
                         [(1, 1), (1, 1)])
        model, adam = self.loaded_models[0], self.optimizers[0]
        self.assertEqual(adam.state[model.weight]["step"].item(), 2)
        self.assertTrue(torch.equal(model.weight, self.published_weights[0]))
        self.assertIsNone(model.weight.grad)
        run_dir, = self.config.online.output_dir.iterdir()
        progress = json.loads((run_dir / "progress.json").read_text())
        self.assertEqual(progress["phase"], "collection")
        self.assertEqual(progress["current_event"], 2)
        self.assertEqual(len(progress["events"]), 1)
        self.assertTrue((run_dir / "event-001" / "result.json").is_file())
        self.assertFalse((run_dir / "event-002" / "presentations.jsonl").exists())
        serving = json.loads((run_dir / "event-002/serving.json").read_text())
        self.assertEqual(serving["status"], "failed")
        self.assertEqual(serving["error"]["message"], "synthetic collection failure")

    def test_cpu_offload_keeps_parameter_identity_moments_and_cpu_adam_step(self):
        model = torch.nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
        adam = make_optimizer(model, self.config.training)
        model.weight.grad = torch.ones_like(model.weight)
        adam.step()
        adam.zero_grad(set_to_none=True)
        parameter = model.weight
        before = {name: value.clone() for name, value in adam.state[parameter].items()}
        move_training_state(model, adam, "cpu")
        self.assertIs(model.weight, parameter)
        self.assertIs(adam.param_groups[0]["params"][0], parameter)
        for name, value in before.items():
            self.assertTrue(torch.equal(adam.state[parameter][name], value))
        self.assertEqual(adam.state[parameter]["step"].device.type, "cpu")
        self.assertEqual(adam.state[parameter]["exp_avg"].dtype, torch.bfloat16)

    def test_rng_restored_after_failure_including_mocked_cuda_state(self):
        before = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
        cuda_states = [torch.tensor([3, 5, 7], dtype=torch.uint8)]
        with patch("torch.cuda.is_initialized", return_value=True), \
                patch("torch.cuda.get_rng_state_all", return_value=cuda_states), \
                patch("torch.cuda.set_rng_state_all") as restore_cuda:
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with preserve_training_rng():
                    unrelated_random_draws()
                    raise RuntimeError("interrupted")
        self.assertEqual(random.getstate(), before[0])
        np.testing.assert_equal(np.random.get_state(), before[1])
        self.assertTrue(torch.equal(torch.get_rng_state(), before[2]))
        restore_cuda.assert_called_once_with(cuda_states)


if __name__ == "__main__":
    unittest.main()

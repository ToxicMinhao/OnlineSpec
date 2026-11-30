"""CPU event-boundary serialization and continuation; no native engine or GPU."""

from copy import deepcopy
import json
from pathlib import Path
import random
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file
import torch

from graduate.training.checkpoint import (
    capture_rng, preserve_training_rng, publish_checkpoint, read_checkpoint,
    restore_rng, restore_training_state,
)
from graduate.config.settings import Configuration
from graduate.training.trainer import make_optimizer


from tests.fixtures import CONFIG_TOML


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.draft_model = torch.nn.Sequential(
            torch.nn.Linear(4, 2, bias=False, dtype=torch.bfloat16),
            torch.nn.LayerNorm(2, bias=False, dtype=torch.bfloat16),
        )
        self.embed_tokens = torch.nn.Embedding(8, 2, dtype=torch.bfloat16)
        self.lm_head = torch.nn.Linear(2, 8, bias=False, dtype=torch.bfloat16)
        self.embed_tokens.requires_grad_(False)
        self.lm_head.requires_grad_(False)


def update(model, optimizer):
    inputs = torch.rand(3, 4) * (random.random() + float(np.random.random()))
    loss = model.draft_model(inputs.to(torch.bfloat16)).float().square().mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(patch("torch.cuda.is_initialized", return_value=False))
        temporary = tempfile.TemporaryDirectory(prefix="graduate-checkpoint-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "released"
        self.source.mkdir()
        released_config = {
            "architectures": ["DFlashDraftModel"], "block_size": 16,
            "dflash_config": {"mask_token_id": 151669, "target_layer_ids": [1, 9, 17, 25, 33]},
            "rope_theta": 1000000, "rope_scaling": None,
        }
        (self.source / "config.json").write_text(json.dumps(released_config, indent=2) + "\n")
        values = tomllib.loads(CONFIG_TOML)
        values["models"] = {"target": self.root / "target", "draft": self.source}
        self.config = Configuration.model_validate(values)
        self.model = TinyModel()
        self.optimizer = make_optimizer(self.model, self.config.training)
        self.destination = self.root / "checkpoints" / "event-1"
        self.progress = {"completed_events": 1, "request_offset": 2,
                         "cumulative_optimizer_steps": 1,
                         "requests": [{"record_id": "q", "prompt_ids": [3, 4]}],
                         "evaluation": {"references": [{"response_ids": [5, 2]}]}}

    def publish(self):
        return publish_checkpoint(self.model, self.optimizer, self.config,
                                  self.progress, self.destination)

    def assert_rng_equal(self, actual, expected):
        self.assertEqual(actual["python"], expected["python"])
        self.assertEqual(actual["numpy"], expected["numpy"])
        self.assertTrue(torch.equal(actual["torch"], expected["torch"]))
        if expected["cuda"] is None:
            self.assertIsNone(actual["cuda"])
        else:
            self.assertEqual(len(actual["cuda"]), len(expected["cuda"]))
            for observed, saved in zip(actual["cuda"], expected["cuda"]):
                self.assertTrue(torch.equal(observed, saved))

    def test_bundle_keeps_exact_draft_config_and_complete_recovery_without_target_weights(self):
        update(self.model, self.optimizer)
        expected = {name: value.detach().clone() for name, value in self.model.draft_model.state_dict().items()}
        rng = capture_rng()
        self.assertEqual(self.publish(), self.destination)
        self.assertEqual({path.name for path in self.destination.iterdir()},
                         {"model.safetensors", "config.json", "recovery.pt"})
        self.assertEqual((self.destination / "config.json").read_bytes(),
                         (self.source / "config.json").read_bytes())
        saved = load_file(str(self.destination / "model.safetensors"))
        self.assertEqual(saved.keys(), expected.keys())
        for name, value in expected.items():
            self.assertEqual(saved[name].dtype, torch.bfloat16)
            self.assertTrue(torch.equal(saved[name], value))
        with safe_open(self.destination / "model.safetensors", framework="pt") as exported:
            self.assertEqual(exported.metadata(), {"format": "pt"})
        state = read_checkpoint(self.destination, self.config)
        self.assertEqual(set(state), {"schema_version", "boundary", "accumulation", "optimizer",
                                     "trainable_names", "rng", "training_mode", "configuration", "progress"})
        self.assertEqual(state["progress"], self.progress)
        self.assertEqual(state["accumulation"], 0)
        self.assert_rng_equal(state["rng"], rng)
        self.assert_rng_equal(capture_rng(), rng)
        self.assertFalse(self.destination.with_name("event-1.pending").exists())

    def test_serialized_resume_matches_uninterrupted_bf16_weights_adam_and_rng(self):
        update(self.model, self.optimizer)
        self.publish()
        update(self.model, self.optimizer)
        expected_rng = capture_rng()
        expected_weights = {name: value.clone() for name, value in self.model.draft_model.state_dict().items()}
        expected_optimizer = deepcopy(self.optimizer.state_dict())

        # Construction and unrelated work deliberately perturb all three RNGs.
        random.random()
        np.random.random(9)
        restored = TinyModel()
        restored.draft_model.load_state_dict(load_file(str(self.destination / "model.safetensors")))
        restored_optimizer = make_optimizer(restored, self.config.training)
        state = read_checkpoint(self.destination, self.config)
        restore_training_state(restored, restored_optimizer, state)
        update(restored, restored_optimizer)
        for name, expected in expected_weights.items():
            self.assertTrue(torch.equal(restored.draft_model.state_dict()[name], expected))
        actual_optimizer = restored_optimizer.state_dict()
        self.assertEqual(actual_optimizer["param_groups"], expected_optimizer["param_groups"])
        for parameter, fields in expected_optimizer["state"].items():
            for name, expected in fields.items():
                actual = actual_optimizer["state"][parameter][name]
                self.assertTrue(torch.equal(actual, expected))
                self.assertEqual(actual.device.type, "cpu")
                self.assertEqual(actual.dtype, torch.float32 if name == "step" else torch.bfloat16)
        self.assert_rng_equal(capture_rng(), expected_rng)

    def test_restore_clears_gradients_and_restores_mode_and_rng_last(self):
        update(self.model, self.optimizer)
        self.model.eval()
        self.publish()
        state = read_checkpoint(self.destination, self.config)
        restored = TinyModel()
        optimizer = make_optimizer(restored, self.config.training)
        for parameter in restored.draft_model.parameters():
            parameter.grad = torch.ones_like(parameter)
        original_load = optimizer.load_state_dict

        def noisy_load(value):
            random.random()
            np.random.random(5)
            torch.rand(3)
            return original_load(value)

        with patch.object(optimizer, "load_state_dict", side_effect=noisy_load):
            restore_training_state(restored, optimizer, state)
        self.assertFalse(restored.training)
        self.assertTrue(all(parameter.grad is None for parameter in restored.parameters()))
        self.assert_rng_equal(capture_rng(), state["rng"])

    def test_existing_checkpoint_is_never_overwritten(self):
        self.publish()
        original = {path: path.read_bytes() for path in self.destination.iterdir()}
        with self.assertRaises(FileExistsError):
            self.publish()
        self.assertEqual({path: path.read_bytes() for path in self.destination.iterdir()}, original)

    def test_failed_state_write_leaves_only_an_unreadable_pending_boundary(self):
        with patch("graduate.training.checkpoint.torch.save", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.publish()
        pending = self.destination.with_name("event-1.pending")
        self.assertFalse(self.destination.exists())
        self.assertTrue((pending / "model.safetensors").is_file())
        with self.assertRaisesRegex(ValueError, "pending"):
            read_checkpoint(pending, self.config)

    def test_nonempty_accumulation_cannot_be_published(self):
        next(self.model.draft_model.parameters()).grad = torch.zeros_like(next(self.model.draft_model.parameters()))
        with self.assertRaisesRegex(ValueError, "empty accumulation"):
            self.publish()
        self.assertFalse(self.destination.parent.exists())

    def test_resume_allows_operational_changes_but_rejects_recipe_changes(self):
        self.publish()
        operational = self.config.model_copy(update={
            "online": self.config.online.model_copy(update={
                "events": 9, "output_dir": self.root / "branch", "resume_from": self.destination,
            }),
        })
        self.assertEqual(read_checkpoint(self.destination, operational)["progress"], self.progress)
        cases = {"training": {"learning_rate": 1e-4}, "serving": {"max_new_tokens": 128},
                 "collection": {"requests": self.root / "different.json"},
                 "models": {"target": self.root / "different-target"}}
        for section, changes in cases.items():
            with self.subTest(section=section):
                changed = self.config.model_copy(update={
                    section: getattr(self.config, section).model_copy(update=changes),
                })
                with self.assertRaisesRegex(ValueError, "configuration changes"):
                    read_checkpoint(self.destination, changed)

    def test_wrong_parameter_names_or_optimizer_order_fail_before_state_changes(self):
        self.publish()
        state = read_checkpoint(self.destination, self.config)
        state["trainable_names"] = list(reversed(state["trainable_names"]))
        with self.assertRaisesRegex(ValueError, "parameter order"):
            restore_training_state(self.model, self.optimizer, state)
        state = read_checkpoint(self.destination, self.config)
        reversed_optimizer = torch.optim.AdamW(list(reversed(list(self.model.draft_model.parameters()))), lr=3e-4)
        with self.assertRaisesRegex(ValueError, "Optimizer parameter order"):
            restore_training_state(self.model, reversed_optimizer, state)
        self.assertEqual(len(reversed_optimizer.state), 0)

    def test_missing_files_or_incomplete_marker_cannot_resume(self):
        self.publish()
        state_path = self.destination / "recovery.pt"
        state = torch.load(state_path, weights_only=True)
        for change in ({"schema_version": 2}, {"boundary": "training"}, {"accumulation": 1}):
            with self.subTest(change=change):
                torch.save(dict(state, **change), state_path)
                with self.assertRaisesRegex(ValueError, "event boundary"):
                    read_checkpoint(self.destination, self.config)
        state_path.unlink()
        with self.assertRaises(FileNotFoundError):
            read_checkpoint(self.destination, self.config)

    def test_cuda_rng_and_failure_restoration_use_exact_saved_state(self):
        cuda = [torch.tensor([2, 4, 7], dtype=torch.uint8)]
        before = capture_rng()
        with patch("torch.cuda.is_initialized", return_value=True), \
                patch("torch.cuda.get_rng_state_all", return_value=cuda), \
                patch("torch.cuda.set_rng_state_all") as restore_cuda:
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with preserve_training_rng():
                    random.random()
                    np.random.random()
                    torch.rand(9)
                    raise RuntimeError("interrupted")
        self.assert_rng_equal(capture_rng(), before)
        restore_cuda.assert_called_once_with(cuda)


if __name__ == "__main__":
    unittest.main()

"""Configuration and current CLI boundaries; no model weights or GPU execution."""

from contextlib import chdir, redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import re
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from graduate.__main__ import main
from graduate.training.batches import FeatureLayout, read_feature_layout
from graduate.config.settings import Configuration, load_config


from tests.fixtures import CONFIG_TOML


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.values = tomllib.loads(CONFIG_TOML)

    def test_qualified_recipe_and_derived_counts_are_preserved(self):
        config = Configuration.model_validate(self.values)
        expected = {
            "seed": 17, "responses_per_event": 128, "passes_per_event": 2,
            "max_optimizer_steps_per_event": None,
            "microbatch_size": 1, "accumulation_steps": 2, "context_limit": 4096,
            "max_anchors_per_response": 512, "projection_chunk_blocks": 8,
            "learning_rate": 3e-4, "weight_decay": 0.01, "max_grad_norm": 1.0,
            "loss_decay_gamma": 7.0, "shuffle_responses": True,
            "parameter_dtype": "bfloat16", "probability_dtype": "bfloat16",
            "optimizer": "bf16_adamw", "learning_rate_schedule": "constant",
            "attention_backend": "flex_attention",
        }
        self.assertEqual(config.training.model_dump(), expected)
        self.assertEqual(config.objective.model_dump(), {
            "first_error_redistribution_fraction": 0.5,
            "prefix_probability_smoothing": 0.5,
            "prefix_relative_cap": 0.25, "denominator_epsilon": 1e-6,
        })
        self.assertEqual(config.training.presentations_per_event, 256)
        self.assertEqual(config.online.events, 2)
        original = config.model_dump()
        selected = config.with_draft(Path("/saved/event-001/checkpoint"))
        self.assertEqual(config.model_dump(), original)
        expected_selected = deepcopy(original)
        expected_selected["models"]["draft"] = Path("/saved/event-001/checkpoint")
        self.assertEqual(selected.model_dump(), expected_selected)

    def test_step_limit_must_fit_the_configured_pass_budget(self):
        self.values["training"].update(responses_per_event=3, passes_per_event=1,
                                       max_optimizer_steps_per_event=1)
        self.assertEqual(Configuration.model_validate(self.values).training.presentations_per_event, 3)
        self.values["training"]["max_optimizer_steps_per_event"] = 2
        with self.assertRaisesRegex(ValueError, "step limit"):
            Configuration.model_validate(self.values)

    def test_misspelled_and_missing_options_do_not_get_defaults(self):
        for section in self.values:
            with self.subTest(section=section):
                values = deepcopy(self.values)
                values[section]["misspelled_option"] = 1
                with self.assertRaises(ValueError):
                    Configuration.model_validate(values)
        del self.values["training"]["learning_rate"]
        with self.assertRaises(ValueError):
            Configuration.model_validate(self.values)

    def test_nonfinite_values_and_wrong_types_are_rejected(self):
        cases = [
            ("training", "learning_rate", float("nan")),
            ("training", "learning_rate", float("inf")),
            ("training", "weight_decay", float("-inf")),
            ("training", "seed", "17"),
            ("training", "responses_per_event", True),
            ("training", "learning_rate", "0.0003"),
            ("training", "microbatch_size", True),
            ("training", "microbatch_size", 1.0),
            ("training", "shuffle_responses", 1),
            ("serving", "block_size", True),
        ]
        for section, name, value in cases:
            with self.subTest(section=section, name=name, value=value):
                values = deepcopy(self.values)
                values[section][name] = value
                with self.assertRaises(ValueError):
                    Configuration.model_validate(values)

    def test_inconsistent_context_boundaries_are_rejected(self):
        cases = [
            ("training", "context_limit", 8),
            ("serving", "block_size", 8192),
        ]
        for section, name, value in cases:
            with self.subTest(section=section, name=name):
                values = deepcopy(self.values)
                values[section][name] = value
                with self.assertRaises(ValueError):
                    Configuration.model_validate(values)

    def test_accumulation_can_cross_passes_but_must_complete_the_event(self):
        self.values["training"]["responses_per_event"] = 3
        config = Configuration.model_validate(self.values)
        self.assertEqual(config.training.presentations_per_event, 6)
        self.values["training"]["passes_per_event"] = 1
        with self.assertRaises(ValueError):
            Configuration.model_validate(self.values)

    def test_startup_requires_two_responses_even_if_one_would_complete_accumulation(self):
        self.values["training"].update(responses_per_event=1, passes_per_event=2,
                                       accumulation_steps=2)
        with self.assertRaisesRegex(ValueError, "responses_per_event"):
            Configuration.model_validate(self.values)
        self.values["training"]["responses_per_event"] = 2
        self.assertEqual(Configuration.model_validate(self.values).training.presentations_per_event, 4)

    def test_context_reserves_native_slots_and_at_least_one_prompt_token(self):
        config = Configuration.model_validate(self.values)
        self.assertEqual(config.serving.max_prompt_tokens, 2046)
        for output_cap in (4094, 4095, 4096):
            with self.subTest(output_cap=output_cap):
                self.values["serving"]["max_new_tokens"] = output_cap
                with self.assertRaisesRegex(ValueError, "native limits"):
                    Configuration.model_validate(self.values)
        self.values["serving"]["max_new_tokens"] = 4093
        self.assertEqual(Configuration.model_validate(self.values).serving.max_prompt_tokens, 1)

    def test_small_output_caps_also_respect_native_prompt_only_limit(self):
        for output_cap in (1, 2, 3, 4, 5):
            with self.subTest(output_cap=output_cap):
                self.values["serving"]["max_new_tokens"] = output_cap
                self.assertEqual(Configuration.model_validate(self.values).serving.max_prompt_tokens, 4089)


class EntryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="graduate-cli-test-")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.target = self.directory / "target"
        self.draft = self.directory / "draft"
        for directory in (self.target, self.draft):
            directory.mkdir()
        self.target_metadata = {"hidden_size": 16, "vocab_size": 32, "num_hidden_layers": 4}
        self.draft_metadata = dict(self.target_metadata, num_hidden_layers=1, block_size=16,
                                   dflash_config={"target_layer_ids": [0, 2]})
        (self.target / "config.json").write_text(json.dumps(self.target_metadata))
        (self.draft / "config.json").write_text(json.dumps(self.draft_metadata))
        text = CONFIG_TOML
        self.config_path = self.directory / "fixture.toml"
        self.config_path.write_text(text)

    def test_relative_configuration_paths_do_not_depend_on_working_directory(self):
        with chdir(self.directory.parent):
            config = load_config(self.config_path)
        self.assertEqual(config.models.target, self.target)
        self.assertEqual(config.models.draft, self.draft)
        self.assertEqual(config.collection.requests, self.directory / "requests.json")
        self.assertEqual(config.online.output_dir, self.directory / "online-output")
        self.assertEqual(config.evaluation.requests, self.directory / "evaluation-inputs.json")
        self.assertIsNone(config.online.resume_from)
        self.assertEqual(read_feature_layout(config), FeatureLayout(4096, 32, 16, (0, 2)))

    def test_incompatible_model_pair_is_rejected(self):
        cases = [
            ({"hidden_size": 8}, "hidden_size"), ({"vocab_size": 64}, "vocab_size"),
            ({"block_size": 8}, "block_size"),
            ({"dflash_config": {"target_layer_ids": []}}, "target-layer"),
            ({"dflash_config": {"target_layer_ids": [-1, 2]}}, "target-layer"),
            ({"dflash_config": {"target_layer_ids": [0, 4]}}, "target-layer"),
        ]
        config = load_config(self.config_path)
        for changes, message in cases:
            with self.subTest(changes=changes):
                metadata = dict(self.draft_metadata, **changes)
                (self.draft / "config.json").write_text(json.dumps(metadata))
                with self.assertRaisesRegex(ValueError, message):
                    read_feature_layout(config)

    def test_target_directory_cannot_be_used_as_the_draft(self):
        text = self.config_path.read_text().replace('draft = "draft"', 'draft = "target"')
        self.config_path.write_text(text)
        with self.assertRaises(KeyError):
            read_feature_layout(load_config(self.config_path))

    def test_missing_model_metadata_preserves_the_original_error(self):
        (self.draft / "config.json").unlink()
        with self.assertRaises(FileNotFoundError) as error:
            read_feature_layout(load_config(self.config_path))
        self.assertEqual(Path(error.exception.filename), self.draft / "config.json")

    def test_missing_collection_settings_fail_before_any_output_write(self):
        text = re.sub(r"(?ms)^\[collection\]\n.*?(?=^\[|\Z)", "", self.config_path.read_text())
        self.config_path.write_text(text)
        before = {path: path.read_bytes() for path in self.directory.rglob("*") if path.is_file()}
        with self.assertRaisesRegex(ValueError, "collection"):
            main(["--config", str(self.config_path)])
        self.assertEqual(
            {path: path.read_bytes() for path in self.directory.rglob("*") if path.is_file()}, before,
        )
        self.assertFalse((self.directory / "online-output").exists())

    def test_previous_demonstration_commands_are_not_exposed(self):
        for command in ("inspect", "feedback", "collect", "train", "online"):
            with self.subTest(command=command), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main([command, "--config", str(self.config_path)])
                self.assertEqual(error.exception.code, 2)

    def test_entry_applies_overrides_before_shared_loop_dispatch(self):
        result = {"status": "online_completed"}
        output = io.StringIO()
        with patch("graduate.online.workflow.run_online", return_value=result) as online, redirect_stdout(output):
            self.assertEqual(main(["--config", str(self.config_path),
                                   "--responses-per-event", "2", "--events", "3",
                                   "--steps-per-event", "1"]), 0)
        config = online.call_args.args[0]
        self.assertEqual(config.training.responses_per_event, 2)
        self.assertEqual(config.training.passes_per_event, 2)
        self.assertEqual(config.training.max_optimizer_steps_per_event, 1)
        self.assertEqual(config.online.events, 3)
        self.assertEqual(config.training.learning_rate, 3e-4)
        self.assertEqual(json.loads(output.getvalue()), result)

    def test_resume_option_selects_an_explicit_completed_checkpoint(self):
        with patch("graduate.online.workflow.run_online", return_value={}) as online, redirect_stdout(io.StringIO()):
            main(["--config", str(self.config_path), "--resume", str(self.directory / "event-001/checkpoint")])
        self.assertEqual(online.call_args.args[0].online.resume_from,
                         self.directory / "event-001/checkpoint")

    def test_invalid_overrides_do_not_enter_online_work(self):
        for arguments in (("--responses-per-event", "0"), ("--responses-per-event", "1"),
                          ("--events", "-1"),
                          ("--steps-per-event", "129")):
            with self.subTest(arguments=arguments), patch("graduate.online.workflow.run_online") as online:
                with self.assertRaises(ValueError):
                    main(["--config", str(self.config_path), *arguments])
                online.assert_not_called()



if __name__ == "__main__":
    unittest.main()

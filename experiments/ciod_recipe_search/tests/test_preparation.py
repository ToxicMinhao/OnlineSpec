"""Input separation, fixed recipe counts and initializer-preserving configs."""

from copy import deepcopy
import tempfile
import tomllib
from pathlib import Path
import unittest

from experiments.ciod_recipe_search.prepare import (
    choose_development, digest, fingerprints, input_bindings, input_rows,
    merge_fingerprints, normalize, runtime_rows, text_hash,
)
from experiments.ciod_recipe_search.recipes import RECIPES, configuration, render_toml, write_configs


def source_row(index, text=None, pool="evaluation"):
    raw = text or f"Implement task {index}."
    source = {"dataset": "nvidia/OpenCodeInstruct", "revision": "pinned",
              "split": "train", "raw_index": index}
    rendered = "<user>" + raw + "</user><assistant>"
    ids = [ord(character) for character in rendered]
    return {"source_identity": source, "source_identity_sha256": digest(source),
            "pool": pool, "raw_input": raw,
            "normalized_raw_sha256": text_hash(normalize(raw)),
            "rendered_prompt": rendered, "rendered_prompt_sha256": text_hash(rendered),
            "prompt_ids": ids, "prompt_ids_sha256": digest(ids)}


class PreparationTests(unittest.TestCase):
    def test_selection_is_order_independent_and_probe_is_subset(self):
        rows = [source_row(index) for index in range(20)]
        excluded = merge_fingerprints()
        selected, probe, receipt = choose_development(rows, excluded, count=8, probe_count=3)
        reversed_selection, _, _ = choose_development(rows[::-1], excluded, count=8, probe_count=3)
        self.assertEqual(selected, reversed_selection)
        self.assertEqual(probe, selected[:3])
        self.assertEqual(receipt["selection_seed"], 20261203)
        self.assertFalse(receipt["performance_used"])

    def test_excludes_identity_normalized_text_and_token_duplicates(self):
        rows = [source_row(index) for index in range(15)]
        history = fingerprints([rows[0], source_row(100, rows[1]["raw_input"])])
        history["prompt_ids_sha256"].add(rows[2]["prompt_ids_sha256"])
        selected, _, receipt = choose_development(rows, history, count=10, probe_count=2)
        self.assertTrue(all(row not in selected for row in rows[:3]))
        self.assertEqual(receipt["exclusion_counts"]["recorded_exposure_or_reserved_input"], 3)

    def test_cross_pool_and_within_pool_duplicates_are_excluded(self):
        rows = [source_row(index) for index in range(12)]
        rows += [source_row(100, rows[0]["raw_input"], pool="train"),
                 source_row(101, rows[1]["raw_input"])]
        selected, _, receipt = choose_development(rows, merge_fingerprints(), count=10, probe_count=2)
        self.assertNotIn(rows[0], selected)
        self.assertEqual(receipt["exclusion_counts"]["duplicate_across_source_pools"], 1)
        texts = [row["normalized_raw_sha256"] for row in selected]
        self.assertEqual(len(texts), len(set(texts)))
        self.assertEqual(receipt["exclusion_counts"]["duplicate_within_source_pool"], 1)

    def test_invalid_inputs_never_become_candidates(self):
        rows = [source_row(index) for index in range(5)]
        rows[0]["exclusion"] = "prompt_exceeds_native_input_limit"
        selected, _, receipt = choose_development(rows, merge_fingerprints(), count=4, probe_count=2)
        self.assertNotIn(rows[0], selected)
        self.assertEqual(receipt["exclusion_counts"]["prompt_exceeds_native_input_limit"], 1)

    def test_runtime_case_folded_overlap_is_also_excluded(self):
        rows = [source_row(index) for index in range(6)]
        rows += [source_row(100, rows[0]["raw_input"].upper(), pool="train")]
        selected, _, receipt = choose_development(
            rows, merge_fingerprints(), count=4, probe_count=2,
            reserved_prompts=[rows[1]["raw_input"].upper()])
        self.assertNotIn(rows[0], selected)
        self.assertNotIn(rows[1], selected)
        self.assertEqual(receipt["exclusion_counts"]["runtime_normalized_reserved_input"], 2)

    def test_insufficient_panel_fails_without_replacement(self):
        with self.assertRaises(ValueError):
            choose_development([source_row(0)], merge_fingerprints(), count=2, probe_count=1)

    def test_runtime_rows_contain_only_inputs_and_explicit_role(self):
        rows = [source_row(0), source_row(1)]
        rows[0]["answer"] = "Do not read this."
        rows[0]["request_id"] = "retained-original-ID"
        actual = runtime_rows(rows, "feedback")
        self.assertEqual(actual[0], {"record_id": "retained-original-ID",
                                    "prompt": rows[0]["raw_input"], "role": "feedback"})
        self.assertEqual(set(actual[1]), {"record_id", "prompt", "role"})
        self.assertEqual(input_bindings(rows)[0]["prompt_ids"], rows[0]["prompt_ids"])

    def test_history_reader_does_not_visit_answer_containers(self):
        row, answer = source_row(0), source_row(1)
        document = {"evaluation_requests": [row], "answers": [answer], "metrics": {"requests": [answer]}}
        self.assertEqual(list(input_rows(document)), [row])
        found = fingerprints(input_rows(document))
        self.assertIn(row["source_identity_sha256"], found["source_identity_sha256"])
        self.assertNotIn(answer["source_identity_sha256"], found["source_identity_sha256"])

    def test_normalization_is_nfkc_then_whitespace_not_case_folding(self):
        self.assertEqual(normalize("Ａ \n  B"), "A B")
        self.assertNotEqual(normalize("a"), normalize("A"))


class RecipeTests(unittest.TestCase):
    def template(self):
        return {
            "models": {"target": "/target", "draft": "/released-draft"},
            "training": {"parameter_dtype": "bfloat16", "weight_decay": 0.01,
                         "max_optimizer_steps_per_event": 1},
            "objective": {"continuation": "tail", "prefix_relative_cap": 0.25,
                          "predictor_file": "/old-import.json"},
            "serving": {"memory_fraction": 0.88},
        }

    def test_prespecified_update_and_presentation_counts(self):
        self.assertEqual([recipe.updates_per_event for recipe in RECIPES], [128,64,256,128,128,256,64])
        self.assertEqual([recipe.counts()["total_optimizer_updates"] for recipe in RECIPES],
                         [1536,1024,2560,1536,1536,2560,1024])
        self.assertEqual(sum(recipe.counts()["new_optimizer_updates"] for recipe in RECIPES), 8192)
        self.assertEqual(sum(recipe.counts()["new_presentations"] for recipe in RECIPES), 16384)
        self.assertTrue(all(recipe.counts()["total_feedback_responses"] == 1536 for recipe in RECIPES))

    def test_parent_and_trials_share_inputs_and_keep_original_initializers(self):
        template = self.template()
        before = deepcopy(template)
        parent = configuration(template, "/study/sealed", "/study")
        self.assertEqual(parent["online"]["events"], 4)
        self.assertEqual(parent["training"]["passes_per_event"], 2)
        for recipe in RECIPES:
            trial = configuration(template, "/study/sealed", "/study", recipe)
            self.assertEqual(trial["online"]["events"], 12)
            self.assertNotIn("resume_from", trial["online"])
            self.assertEqual(trial["models"], template["models"])
            self.assertEqual(trial["collection"], parent["collection"])
            self.assertEqual(trial["evaluation"], parent["evaluation"])
            self.assertEqual(trial["serving"], parent["serving"])
            self.assertEqual(trial["objective"], {"continuation": "adapt", "prefix_relative_cap": 0.25})
            self.assertNotIn("max_optimizer_steps_per_event", trial["training"])
            self.assertEqual(trial["predictor_training"], {"responses":64,"anchors":64,"seed":20261130})
        self.assertEqual(template, before)

    def test_toml_round_trip_and_all_eight_configs(self):
        template = self.template()
        self.assertEqual(tomllib.loads(render_toml(template)), template)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            template_path = root / "template.toml"
            template_path.write_text(render_toml(template))
            files = write_configs(template_path, root / "sealed", root, root / "configs")
            self.assertEqual(set(files), {"parent", *(recipe.name for recipe in RECIPES)})
            for recipe in RECIPES:
                parsed = tomllib.loads(Path(files[recipe.name]).read_text())
                self.assertEqual(parsed["training"]["learning_rate"], recipe.learning_rate)
                self.assertEqual(parsed["training"]["passes_per_event"], recipe.passes)
                self.assertEqual(parsed["evaluation"]["repeats"], 1)


if __name__ == "__main__":
    unittest.main()

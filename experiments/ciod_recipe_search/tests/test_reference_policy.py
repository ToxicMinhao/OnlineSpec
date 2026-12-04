"""Reference differences are measurements; same-checkpoint repeats stay exact."""

from copy import deepcopy
import hashlib
import itertools
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from graduate.feedback.requests import GenerationRequest
from graduate.online.evaluation import compare_reference, evaluate_checkpoint


class ReferencePolicyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ciod-reference-policy-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.prepared = [(GenerationRequest(record_id="q1", prompt="code", role="evaluation"), [1, 2])]
        self.references = {"q1": {"record_id": "q1", "prompt_ids": [1, 2],
                                  "response_ids": [4, 5, 9], "finish_reason": "eos"}}
        self.original_references = deepcopy(self.references)
        self.target = self.root / "target"
        self.target.mkdir()
        (self.target / "generation_config.json").write_text('{"eos_token_id": 9}')

    def generate(self, responses, *, terminations=None, counts=None, policy="exact", references=True,
                 completed_records=None):
        generated = iter(responses)
        endings = iter(terminations or ["eos"] * len(responses))
        call_counts = iter(counts or [1] * len(responses))

        class Generator:
            runtime = {"fixture": True}
            peak_cuda_bytes = 0
            calls = 0

            def generate(generator, prompt, *, capture):
                self.assertFalse(capture)
                generator.calls += 1
                ids = next(generated)
                trace = [{"output_start": 0, "verify_size": len(ids), "anchor_token": ids[0],
                          "draft_tokens": ids[1:], "target_argmax": ids[1:] + [8],
                          "accepted_draft_tokens": len(ids) - 1, "committed_progress": len(ids) - 1,
                          "committed_tokens": ids[1:]} for _ in range(next(call_counts))]
                return SimpleNamespace(response_ids=ids, finish_reason=next(endings),
                                       trace=trace, native_generation_seconds=0.01)

        generator = Generator()
        config = SimpleNamespace(models=SimpleNamespace(draft=Path("draft"), target=self.target),
                                 serving=SimpleNamespace(max_new_tokens=6, block_size=16),
                                 evaluation=SimpleNamespace(repeats=len(responses)),
                                 model_dump=lambda **kwargs: {})
        self.output = self.root / f"evaluation-{len(list(self.root.iterdir()))}"
        with patch("graduate.online.evaluation.time.perf_counter", side_effect=itertools.count()):
            result = evaluate_checkpoint(config, self.prepared, self.output,
                                         references=self.references if references else None,
                                         generator=generator, reference_policy=policy,
                                         completed_records=completed_records)
        return result, generator

    def read(self, filename):
        return json.loads((self.output / filename).read_text())

    def test_exact_default_retains_mismatch_and_failure(self):
        with self.assertRaisesRegex(ValueError, "canonical reference"):
            self.generate([[4, 6, 9]])
        self.assertEqual(self.references, self.original_references)
        self.assertEqual(self.read("result.json")["status"], "validation_failed")
        raw = self.read("raw/0000-01.json")
        self.assertEqual(raw["response_ids"], [4, 6, 9])
        self.assertFalse(raw["canonical_match"])
        self.assertFalse(raw["valid"])
        self.assertEqual(raw["first_difference"], 1)
        self.assertEqual(raw["mismatch_positions"], 1)
        self.assertEqual(raw["comparison_classification"], "unclassified_difference")

    def test_record_keeps_complete_panel_and_identical_variants_across_repeats(self):
        result, generator = self.generate([[4, 6, 9], [4, 6, 9]], policy="record")
        self.assertEqual(generator.calls, 2)
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["metrics_valid"])
        self.assertEqual(result["reference_mismatches"], 2)
        self.assertEqual(result["valid_executions"], 2)
        self.assertEqual(self.references, self.original_references)
        self.assertEqual(self.read("references.json"), self.original_references)
        for row in [*self.read("records.json"), *self.read("requests.json"), self.read("raw/0000-01.json")]:
            self.assertFalse(row["canonical_match"])
            self.assertFalse(row["reference_tokens_match"])
            self.assertTrue(row["reference_termination_match"])
            self.assertEqual(row["reference_output_tokens"], 3)
            self.assertEqual(row["reference_policy"], "record")
            self.assertTrue(row["reference_warnings"])

    def test_record_does_not_allow_different_repeat_tokens_with_same_counts(self):
        with self.assertRaisesRegex(ValueError, "between repeats"):
            self.generate([[4, 6, 9], [4, 7, 9]], policy="record")
        result = self.read("result.json")
        self.assertEqual(result["status"], "validation_failed")
        self.assertEqual(result["valid_executions"], 1)
        self.assertEqual(result["invalid_executions"], 1)
        self.assertIsNone(result["totals"])
        self.assertEqual(self.read("raw/0000-02.json")["response_ids"], [4, 7, 9])

    def test_record_termination_difference_is_nonblocking_but_repeat_change_is_not(self):
        result, _ = self.generate([[4, 5, 9]], terminations=["length"], policy="record")
        self.assertEqual(result["status"], "completed")
        row = self.read("records.json")[0]
        self.assertTrue(row["reference_tokens_match"])
        self.assertFalse(row["reference_termination_match"])
        self.assertIsNone(row["first_difference"])
        self.assertEqual(row["mismatch_positions"], 0)
        with self.assertRaisesRegex(ValueError, "Termination differs between repeats"):
            self.generate([[4, 5, 9], [4, 5, 9]], terminations=["length", "eos"], policy="record")

    def test_record_still_checks_repeat_counts(self):
        with self.assertRaisesRegex(ValueError, "verification_calls differs"):
            self.generate([[4, 6, 9], [4, 6, 9]], counts=[1, 2], policy="record")

    def test_reference_identity_prompt_and_required_output_stay_hard_gates(self):
        variants = ({}, {"q1": None}, {"extra": self.references["q1"]},
                    {"q1": {**self.references["q1"], "record_id": "other"}},
                    {"q1": {**self.references["q1"], "prompt_ids": [2, 1]}},
                    {"q1": {"record_id": "q1", "prompt_ids": [1, 2]}})
        for references in variants:
            with self.subTest(references=references):
                self.references = references
                with self.assertRaises(ValueError):
                    self.generate([[4, 5, 9]], policy="record")
                result = self.read("result.json")
                self.assertEqual(result["status"], "invalid_references")
                self.assertEqual(result["unattempted_executions"], 1)
                self.assertFalse((self.output / "raw").exists())

    def test_length_tail_counts_and_zero_based_first_difference(self):
        for ids, first, mismatches in (([4, 5], 2, 1), ([4, 5, 9, 10], 3, 1),
                                       ([7, 5], 0, 2), ([], 0, 3)):
            with self.subTest(ids=ids):
                row = compare_reference(ids, "eos", self.references["q1"], reference_policy="record")
                self.assertEqual(row["first_difference"], first)
                self.assertEqual(row["mismatch_positions"], mismatches)

    def test_establishment_never_weakens_own_repeat_check(self):
        result, _ = self.generate([[4, 6, 9], [4, 6, 9]], references=False, policy="record")
        self.assertEqual(result["reference_mismatches"], 0)
        self.assertEqual(self.read("raw/0000-01.json")["comparison_classification"], "reference_established")
        self.assertEqual(self.read("references.json")["q1"]["response_ids"], [4, 6, 9])
        with self.assertRaisesRegex(ValueError, "between repeats"):
            self.generate([[4, 6, 9], [4, 7, 9]], references=False, policy="record")

    def test_unknown_policy_fails_before_generation_or_output_creation(self):
        with self.assertRaisesRegex(ValueError, "reference_policy"):
            self.generate([[4, 5, 9]], policy="approximate")
        self.assertFalse(self.output.exists())

    def retained_variant(self):
        with self.assertRaisesRegex(ValueError, "canonical reference"):
            self.generate([[4, 6, 9]])
        return self.output / "raw/0000-01.json"

    def test_reuse_reclassifies_original_failed_row_and_only_generates_remaining_repeat(self):
        retained = self.retained_variant()
        original = retained.read_bytes()
        result, generator = self.generate([[4, 6, 9], [4, 6, 9]], policy="record",
                                           completed_records=[retained])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["reused_executions"], 1)
        self.assertEqual(result["new_executions"], 1)
        self.assertEqual(result["planned_executions"], 2)
        self.assertEqual(generator.calls, 1)
        self.assertEqual(retained.read_bytes(), original)
        reused, new = self.read("records.json")
        self.assertEqual(reused["reused_from"], str(retained))
        self.assertEqual(reused["reused_sha256"], hashlib.sha256(original).hexdigest())
        self.assertEqual(reused["measurement_origin"], "retained_execution")
        self.assertEqual(new["measurement_origin"], "new_execution")
        self.assertTrue(reused["valid"])
        self.assertEqual(self.read("references.json"), self.original_references)

    def test_reused_row_still_has_exact_repeat_consistency(self):
        retained = self.retained_variant()
        with self.assertRaisesRegex(ValueError, "between repeats"):
            self.generate([[4, 7, 9], [4, 7, 9]], policy="record", completed_records=[retained])
        self.assertEqual(self.read("result.json")["reused_executions"], 1)
        self.assertEqual(self.read("result.json")["new_executions"], 1)

    def test_reuse_rejects_checkpoint_prefix_trace_and_eos_corruption(self):
        retained = self.retained_variant()
        original = json.loads(retained.read_text())
        corruptions = ({"checkpoint": "other"}, {"request_ordinal": 1}, {"repeat": 2},
                       {"prompt_ids": [2, 1]}, {"finish_reason": "length"},
                       {"verification_calls": 2}, {"native_generation_seconds": 0},
                       {"trace": [{**original["trace"][0], "accepted_draft_tokens": 0}]},
                       {"trace": [{**original["trace"][0], "committed_tokens": [7, 9]}]})
        for change in corruptions:
            with self.subTest(change=change):
                retained.write_text(json.dumps({**original, **change}))
                with self.assertRaises(ValueError):
                    self.generate([[4, 6, 9], [4, 6, 9]], policy="record", completed_records=[retained])
                result = self.read("result.json")
                self.assertEqual(result["status"], "invalid_completed_records")
                self.assertEqual(result["new_executions"], 0)
                self.assertFalse((self.output / "raw").exists())

    def test_reuse_requires_distinct_prefix_and_existing_canonical_references(self):
        retained = self.retained_variant()
        with self.assertRaisesRegex(ValueError, "distinct prefix"):
            self.generate([[4, 6, 9], [4, 6, 9]], policy="record", completed_records=[retained, retained])
        with self.assertRaisesRegex(ValueError, "retained canonical"):
            self.generate([[4, 6, 9]], policy="record", references=False, completed_records=[retained])


if __name__ == "__main__":
    unittest.main()

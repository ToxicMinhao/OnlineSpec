"""CPU evaluation bookkeeping and failure boundaries; no native model execution."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from graduate.online.evaluation import evaluate_checkpoint
from graduate.serving.engine import GenerationResult


def output(tokens, calls, *, finish_reason="eos", accepted=0):
    progress = len(tokens) - 1
    trace = [{"committed_progress": progress - calls + 1 if index == 0 else 1,
              "accepted_draft_tokens": accepted if index == 0 else 0}
             for index in range(calls)]
    return GenerationResult(list(tokens), finish_reason, trace, None, prefill_forwards=1)


class FakeGenerator:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []
        self.stop_token_ids = [2]
        self.runtime = {"scope": "synthetic CPU fixture"}
        self.peak_cuda_bytes = 0
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.closed = True
        return False

    def generate(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        result = next(self.outputs)
        if isinstance(result, Exception):
            raise result
        return result


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="graduate-evaluation-cpu-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = SimpleNamespace(
            models=SimpleNamespace(draft=self.root / "released"),
            evaluation=SimpleNamespace(repeats=2),
            serving=SimpleNamespace(max_new_tokens=8, block_size=16),
            model_dump=lambda **unused: {"scope": "CPU evaluation test"},
        )
        self.requests = []
        for record_id, prompt in (("a", [11, 12]), ("b", [13, 14])):
            request = SimpleNamespace(record_id=record_id,
                                      model_dump=lambda identity=record_id: {
                                          "record_id": identity, "prompt": f"Prompt {identity}",
                                          "role": "evaluation",
                                      })
            self.requests.append((request, prompt))

    def evaluate(self, outputs, name="evaluation", references=None):
        generator = FakeGenerator(outputs)
        self.generator = generator
        with patch("graduate.online.evaluation.load_generator", return_value=generator) as loader:
            result = evaluate_checkpoint(self.config, self.requests, self.root / name,
                                         references=references)
        loader.assert_called_once_with(self.config, self.root / name / "native")
        return result

    def reference(self):
        return {
            "a": {"record_id": "a", "prompt_ids": [11, 12], "response_ids": [21, 22, 2],
                  "finish_reason": "eos", "source_checkpoint": "released"},
            "b": {"record_id": "b", "prompt_ids": [13, 14], "response_ids": [2],
                  "finish_reason": "eos", "source_checkpoint": "released"},
        }

    def test_borrowed_engine_remains_open_and_does_not_charge_another_startup(self):
        generator = FakeGenerator([output([21, 22, 2], 2), output([21, 22, 2], 2),
                                   output([2], 0), output([2], 0)])
        with patch("graduate.online.evaluation.load_generator") as loader:
            result = evaluate_checkpoint(self.config, self.requests, self.root / "borrowed",
                                         generator=generator)
        loader.assert_not_called()
        self.assertFalse(generator.closed)
        self.assertTrue(result["metrics_valid"])
        self.assertEqual(result["loading_seconds"], 0)
        self.assertIn("caller", result["engine_ownership"])
        self.assertEqual(len(generator.calls), 4)
        self.assertTrue(all(kwargs == {"capture": False} for _, kwargs in generator.calls))
        generator.runtime["scope"] = "later collection changed runtime metadata"
        self.assertEqual(result["runtime"]["scope"], "synthetic CPU fixture")

    def test_borrowed_engine_failure_saves_raw_evidence_and_leaves_shutdown_to_owner(self):
        generator = FakeGenerator([output([21, 77, 2], 2)])
        output_dir = self.root / "borrowed-failure"
        with patch("graduate.online.evaluation.load_generator") as loader:
            with self.assertRaisesRegex(ValueError, "Output token IDs differ"):
                evaluate_checkpoint(self.config, self.requests, output_dir,
                                    references=self.reference(), generator=generator)
        loader.assert_not_called()
        self.assertFalse(generator.closed)
        report = json.loads((output_dir / "result.json").read_text())
        self.assertEqual((report["valid_executions"], report["invalid_executions"],
                          report["unattempted_executions"]), (0, 1, 3))
        self.assertFalse(report["metrics_valid"])
        self.assertEqual(json.loads((output_dir / "raw/0000-01.json").read_text())["response_ids"],
                         [21, 77, 2])

    def test_first_execution_establishes_reference_and_repeats_only_supply_timing(self):
        result = self.evaluate([output([21, 22, 2], 2), output([21, 22, 2], 2),
                                output([2], 0), output([2], 0)])
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["metrics_valid"])
        self.assertEqual((result["valid_executions"], result["invalid_executions"],
                          result["unattempted_executions"]), (4, 0, 0))
        self.assertEqual(result["references"]["a"]["response_ids"], [21, 22, 2])
        self.assertEqual(result["references"]["b"]["prompt_ids"], [13, 14])
        self.assertEqual(result["totals"]["verification_calls"], 2)
        self.assertEqual(result["totals"]["output_tokens"], 4)
        self.assertEqual(result["totals"]["committed_progress"], 2)
        self.assertIsNone(result["requests"][1]["output_progress_per_call"])
        self.assertEqual(result["totals"]["mean_request_seconds"],
                         sum(row["request_seconds"] for row in result["records"]) / 2)
        self.assertEqual(result["repeat_seconds"], [
            sum(row["request_seconds"] for row in result["records"] if row["repeat"] == repeat)
            for repeat in (1, 2)
        ])
        self.assertTrue(self.generator.closed)
        self.assertEqual(len(self.generator.calls), 4)
        self.assertEqual([args[0] for args, _ in self.generator.calls],
                         [[11, 12], [11, 12], [13, 14], [13, 14]])
        for args, kwargs in self.generator.calls:
            self.assertEqual(len(args), 1)
            self.assertEqual(kwargs, {"capture": False})
        self.assertFalse(list(self.root.rglob("features.pt")))
        self.assertFalse(list(self.root.rglob("manifest.json")))
        self.assertEqual(json.loads((self.root / "evaluation/references.json").read_text()),
                         result["references"])
        self.assertEqual(json.loads((self.root / "evaluation/result.json").read_text()), result)

    def test_later_checkpoint_may_change_calls_but_not_tokens_or_termination(self):
        references = self.reference()
        original = json.dumps(references, sort_keys=True)
        self.config.models.draft = self.root / "trained"
        result = self.evaluate([output([21, 22, 2], 1, accepted=1),
                                output([21, 22, 2], 1, accepted=1), output([2], 0), output([2], 0)],
                               references=references)
        self.assertEqual(result["totals"]["verification_calls"], 1)
        self.assertEqual(result["totals"]["accepted_draft_tokens"], 1)
        self.assertEqual(result["requests"][0]["output_progress_per_call"], 3)
        self.assertEqual(json.dumps(references, sort_keys=True), original)

    def test_reference_identity_and_rendered_input_fail_before_loading(self):
        for field, value in (("record_id", "wrong-id"), ("prompt_ids", [11, 99])):
            with self.subTest(field=field):
                references = self.reference()
                references["a"][field] = value
                path = self.root / field
                with patch("graduate.online.evaluation.load_generator") as loader:
                    with self.assertRaisesRegex(ValueError, "Reference input differs"):
                        evaluate_checkpoint(self.config, self.requests, path, references=references)
                    loader.assert_not_called()
                report = json.loads((path / "result.json").read_text())
                self.assertEqual(report["unattempted_executions"], 4)
                self.assertEqual(report["valid_executions"], 0)
                self.assertFalse(report["metrics_valid"])
                self.assertIsNone(report["totals"])

    def test_output_and_termination_mismatch_keep_raw_records_then_stop(self):
        cases = [output([21, 23, 2], 2), output([21, 22, 2], 2, finish_reason="length")]
        for index, bad_output in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ValueError):
                self.evaluate([bad_output], name=f"mismatch-{index}", references=self.reference())
            path = self.root / f"mismatch-{index}"
            raw = json.loads((path / "raw/0000-01.json").read_text())
            self.assertEqual(raw["response_ids"], bad_output.response_ids)
            self.assertEqual(raw["finish_reason"], bad_output.finish_reason)
            self.assertNotIn("valid", raw)
            report = json.loads((path / "result.json").read_text())
            self.assertEqual((report["valid_executions"], report["invalid_executions"],
                              report["unattempted_executions"]), (0, 1, 3))
            self.assertFalse(report["records"][0]["valid"])
            self.assertIsNone(report["totals"])
            self.assertEqual(len(self.generator.calls), 1)
            self.assertTrue(self.generator.closed)

    def test_repeat_count_failure_is_not_silently_removed_from_metrics(self):
        with self.assertRaisesRegex(ValueError, "Verification counts differ"):
            self.evaluate([output([21, 22, 2], 2), output([21, 22, 2], 1)])
        report = json.loads((self.root / "evaluation/result.json").read_text())
        self.assertEqual((report["valid_executions"], report["invalid_executions"],
                          report["unattempted_executions"]), (1, 1, 2))
        self.assertEqual(len(list((self.root / "evaluation/raw").glob("*.json"))), 2)
        self.assertIsNone(report["totals"])

    def test_runtime_failure_records_attempt_and_unattempted_work_without_retry(self):
        with self.assertRaisesRegex(RuntimeError, "native failed"):
            self.evaluate([output([21, 22, 2], 2), RuntimeError("native failed")])
        report = json.loads((self.root / "evaluation/result.json").read_text())
        self.assertEqual(report["failed_executions"], 1)
        self.assertEqual(report["valid_executions"], 1)
        self.assertEqual(report["invalid_executions"], 0)
        self.assertEqual(report["unattempted_executions"], 2)
        self.assertEqual(report["failed_attempt"]["repeat"], 2)
        self.assertEqual(len(self.generator.calls), 2)
        self.assertTrue(self.generator.closed)

    def test_loading_failure_has_no_generation_attempts(self):
        path = self.root / "loading"
        with patch("graduate.online.evaluation.load_generator", side_effect=RuntimeError("load failed")):
            with self.assertRaisesRegex(RuntimeError, "load failed"):
                evaluate_checkpoint(self.config, self.requests, path)
        report = json.loads((path / "result.json").read_text())
        self.assertEqual(report["status"], "loading_failed")
        self.assertEqual(report["unattempted_executions"], 4)
        self.assertEqual(report["failed_executions"], 0)
        self.assertGreaterEqual(report["loading_seconds"], 0)

    def test_shutdown_failure_retains_all_completed_rows_without_claiming_completion(self):
        with patch.object(FakeGenerator, "__exit__", side_effect=RuntimeError("shutdown failed")):
            with self.assertRaisesRegex(RuntimeError, "shutdown failed"):
                self.evaluate([output([21, 22, 2], 2), output([21, 22, 2], 2),
                               output([2], 0), output([2], 0)])
        report = json.loads((self.root / "evaluation/result.json").read_text())
        self.assertEqual(report["status"], "awaiting_shutdown")
        self.assertEqual(report["valid_executions"], 4)
        self.assertEqual(report["unattempted_executions"], 0)
        self.assertFalse(report["metrics_valid"])
        self.assertEqual(len(report["records"]), 4)


if __name__ == "__main__":
    unittest.main()

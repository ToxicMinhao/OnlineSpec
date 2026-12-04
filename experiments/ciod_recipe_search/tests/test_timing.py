"""Timer placement and evaluation persistence without native model work."""

import itertools
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from graduate.feedback.requests import GenerationRequest
from graduate.online.evaluation import evaluate_checkpoint
from graduate.serving.engine import GenerationResult, SGLangGenerator


class NativeTimingTests(unittest.TestCase):
    def test_native_timer_excludes_trace_rpcs(self):
        order = []

        class Engine:
            def collective_rpc(self, operation, **kwargs):
                order.append(operation)
                if operation == "graduate_finish":
                    Path(kwargs["trace_path"]).write_text(json.dumps({
                        "response_ids": [4, 9], "trace": [], "peak_cuda_bytes": 0,
                        "prefill_forwards": 1,
                    }))

            def generate(self, **kwargs):
                order.append("generate")
                return {"output_ids": [4, 9], "meta_info": {"finish_reason": {"type": "stop"}}}

        moments = iter([10.0, 10.25])

        def clock():
            order.append("clock")
            return next(moments)

        config = SimpleNamespace(serving=SimpleNamespace(max_new_tokens=10, max_prompt_tokens=20))
        with tempfile.TemporaryDirectory() as directory:
            generator = SGLangGenerator(Engine(), config, [9], {}, directory)
            with patch("graduate.serving.engine.time.perf_counter", side_effect=clock):
                result = generator.generate([1, 2], capture=False)
            self.assertEqual(result.native_generation_seconds, 0.25)
            self.assertEqual(result.response_ids, [4, 9])
            self.assertIsNone(result.capture)
            self.assertEqual(order, ["graduate_begin", "clock", "generate", "clock", "graduate_finish"])

    def test_evaluator_keeps_both_timer_scopes(self):
        request = GenerationRequest(record_id="q1", prompt="write code", role="evaluation")
        references = {"q1": {"record_id": "q1", "prompt_ids": [1, 2],
                              "response_ids": [4, 9], "finish_reason": "eos"}}
        trace = [{"accepted_draft_tokens": 1, "committed_progress": 2}]

        class Generator:
            runtime = {"backend": "test"}
            peak_cuda_bytes = 0

            def generate(self, prompt, *, capture):
                assert not capture
                return GenerationResult([4, 9], "eos", trace, None, 1, 0.25)

        config = SimpleNamespace(models=SimpleNamespace(draft=Path("draft")),
                                 evaluation=SimpleNamespace(repeats=3),
                                 model_dump=lambda **kwargs: {})
        with tempfile.TemporaryDirectory() as directory:
            with patch("graduate.online.evaluation.time.perf_counter", side_effect=itertools.count()):
                result = evaluate_checkpoint(config, [(request, [1, 2])], Path(directory) / "evaluation",
                                             references=references, generator=Generator())
            rows = json.loads(Path(result["records_path"]).read_text())
            requests = json.loads(Path(result["requests_path"]).read_text())
            self.assertEqual([row["native_generation_seconds"] for row in rows], [0.25] * 3)
            self.assertEqual([row["request_seconds"] for row in rows], [1] * 3)
            self.assertEqual(requests[0]["mean_native_generation_seconds"], 0.25)
            self.assertEqual(result["totals"]["mean_native_generation_seconds"], 0.25)
            self.assertEqual(result["repeat_native_seconds"], [0.25] * 3)
            self.assertEqual(result["valid_executions"], 3)


if __name__ == "__main__":
    unittest.main()

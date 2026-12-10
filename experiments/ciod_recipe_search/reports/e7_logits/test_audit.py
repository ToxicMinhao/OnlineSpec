"""CPU fixtures for the independent audit, including a failed observation."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import torch

import audit as diagnostic


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def fixture(root, missing_capture=False):
    manifest = {"execution_commit": "fixture", "source": "/source", "physical_gpu": "0",
                "generation_budget": 2, "optimizer_steps": 0, "extra_warmups": 0,
                "observed_position": 1450, "disk_free_bytes": 500_000_000_000,
                "peak_writes_budget": 100_000_000, "original_clock": {"start": 0},
                "quiet_admission": {"parked_campaign_pids": [], "gpu_processes": ""},
                "cases": {}, "inputs": [], "weights": []}
    run = {"status": "completed", "reproduction_passed": not missing_capture,
           "checkpoint_files_unchanged": True, "arms": {}, "lease": {"id": 1},
           "started_epoch": 0, "finished_epoch": 10, "elapsed_seconds": 10}
    serving = {"runtime": "sglang", "context_limit": 4096, "block_size": 16,
               "max_new_tokens": 2048, "concurrency": 1, "greedy": True,
               "parameter_dtype": "bfloat16", "attention_backend": "fa3"}
    runtime = {"backend": "sglang_fa3", "sglang_version": "0.5.18", "draft_block_size": 16,
               "target_attention_backend": "fa3", "draft_attention_backend": "fa3"}
    for arm, word in (("E4", 311), ("E7", 369)):
        case_dir = root / arm
        checkpoint = f"/remote/{arm}/checkpoint"
        source = {"checkpoint": checkpoint, "raw": f"/retained/{arm}/raw.json",
                  "native": f"/retained/{arm}/native.json"}
        manifest["cases"][arm] = source
        manifest["weights"].append({"path": checkpoint + "/model.safetensors", "bytes": 1, "sha256": "a" * 64})
        response = [10, word, 151645]
        blocks = [{"candidates": [10, 311] + [99] * 14,
                   "posterior": [word, 151645] + [7] * 14,
                   "positions": list(range(1450, 1466)), "progress": 2 if arm == "E4" else 1,
                   "target_cuda_graph": True}]
        if arm == "E7":
            blocks.append({"candidates": [369] + [99] * 15, "posterior": [151645] + [7] * 15,
                           "positions": list(range(1451, 1467)), "progress": 1, "target_cuda_graph": True})
        trace, offset = [], 0
        for block in blocks:
            count = block["progress"]
            trace.append({"output_start": offset, "verify_size": 16,
                          "anchor_token": block["candidates"][0], "draft_tokens": block["candidates"][1:],
                          "target_argmax": block["posterior"], "accepted_draft_tokens": count - 1,
                          "committed_progress": count, "committed_tokens": block["posterior"][:count]})
            offset += count
        native = {"response_ids": response, "trace": trace, "raw_blocks": blocks,
                  "prefill_forwards": 1, "target_graph_forward_flags": [False] + [True] * len(blocks)}
        generated = {"response_ids": response, "finish_reason": "eos", "trace": trace,
                     "capture": None, "prefill_forwards": 1, "native_generation_seconds": 1.0}
        retained = {**generated, "prompt_ids": [1] * 1450, "output_tokens": 3,
                    "verification_calls": len(blocks), "committed_progress": 2,
                    "accepted_draft_tokens": 1 if arm == "E4" else 0}
        for key, value in (("raw", retained), ("native", native)):
            path = root / "retained" / arm / f"{key}.json"
            save(path, value)
            manifest["inputs"].append({**diagnostic.fingerprint(path), "path": source[key]})
        counts = {phase: {role: {scope: {"attempted": 0, "completed": 0} for scope in
                  ("runner_forwards", "decode_capture_forwards", "prefill_body_forwards")}
                  for role in ("target", "draft")} for phase in ("startup", "request")}
        counts["request"]["target"]["runner_forwards"] = {"attempted": len(blocks) + 1, "completed": len(blocks) + 1}
        capture = {"armed": True, "absolute_position": 1450,
                   "expected_input_ids": blocks[0]["candidates"], "extra_model_forwards": 0,
                   "rows": [], "counts": counts, "counter_scopes": {"aggregation": "nonadditive"}}
        case_dir.mkdir(parents=True)
        if not missing_capture:
            vector = torch.zeros(151936)
            vector[311], vector[369] = (20, 19) if arm == "E4" else (19, 20)
            path = case_dir / "LOGITS_000.pt"
            torch.save(vector, path)
            values, indices = vector.topk(8)
            capture["rows"].append({
                "row": 0, "position": 1450, "input_ids": blocks[0]["candidates"],
                "positions": blocks[0]["positions"], "logit_positions": blocks[0]["positions"],
                "dtype": str(vector.dtype), "shape": list(vector.shape),
                "tensor_path": f"/remote/{arm}/LOGITS_000.pt", "finite": True,
                "argmax": word, "maximizer_ids": [word], "top_ids": indices.tolist(),
                "top_values": values.tolist(), "rival_logits": {"311": float(vector[311]), "369": float(vector[369])},
                "matches_expected_input_ids": True,
            })
        agreement = {key: True for key in ("response_ids", "termination", "trace", "native_blocks",
                                           "prefill_forwards", "target_graph_flags")}
        agreement["target_logit_binding"] = not missing_capture
        receipt = {"arm": arm, "status": "not_reproduced" if missing_capture else "completed",
                   "checkpoint": checkpoint, "execution_commit": "fixture", "optimizer_steps": 0,
                   "generation_attempts": 1, "completed_generations": 1, "agreement": agreement,
                   "selected_logit_rows": capture["rows"], "runtime": runtime,
                   "loading_seconds": 0.5, "native_generation_seconds": 1.0, "elapsed_seconds": 2.0,
                   "started_epoch": 1, "finished_epoch": 3, "peak_cuda_bytes": 123}
        for name, value in {"receipt.json": receipt, "generation.json": generated,
                            "CAPTURE.json": capture, "config.json": {"models": {"draft": checkpoint}, "serving": serving},
                            "native/000000.json": native,
                            "native/000000-engine.json": {"output_ids": response, "meta_info": {"finish_reason": {"type": "stop"}}}}.items():
            save(case_dir / name, value)
        run["arms"][arm] = {"exit_code": 0, "receipt": receipt}
    save(root / "MANIFEST.json", manifest)
    save(root / "RUN.json", run)


class IndependentAuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        torch.set_num_threads(1)

    def test_complete_synthetic_native_packet(self):
        fixture(self.root)
        checks = diagnostic.Audit()
        report = diagnostic.audit_attempt(self.root, checks)
        self.assertFalse([row for row in checks.checks if not row["passed"]])
        self.assertTrue(report["comparison"]["native_reproduction_passed"])
        self.assertTrue(report["comparison"]["logit_capture_passed"])
        self.assertEqual(report["comparison"]["first_output_difference"], 1)
        self.assertEqual(report["comparison"]["logit_summaries"]["E7"]["argmax"], 369)

    def test_missing_capture_preserves_native_reproduction_conclusion(self):
        fixture(self.root, missing_capture=True)
        checks = diagnostic.Audit()
        report = diagnostic.audit_attempt(self.root, checks)
        self.assertTrue(report["comparison"]["native_reproduction_passed"])
        self.assertFalse(report["comparison"]["logit_capture_passed"])
        self.assertTrue([row for row in checks.checks if not row["passed"]])
        self.assertFalse([row for row in checks.checks if "exception" in row["name"]])

    def test_saved_vector_tampering_is_detected(self):
        fixture(self.root)
        path = self.root / "E4/LOGITS_000.pt"
        vector = torch.load(path, weights_only=True)
        vector[100] = 50
        torch.save(vector, path)
        checks = diagnostic.Audit()
        diagnostic.audit_attempt(self.root, checks)
        failed = {row["name"] for row in checks.checks if not row["passed"]}
        self.assertIn("E4/vector/0/argmax", failed)
        self.assertIn("E4/target_native_argmax_binding", failed)

    def test_raw_acceptance_miscalculation_is_detected(self):
        fixture(self.root)
        native = json.loads((self.root / "E4/native/000000.json").read_text())
        record = json.loads((self.root / "E4/generation.json").read_text())
        native["raw_blocks"][0]["progress"] = 3
        checks = diagnostic.Audit()
        diagnostic.inspect_trace(checks, "fixture", record, native, [1] * 1450)
        self.assertIn("fixture/block/0/acceptance", [row["name"] for row in checks.checks if not row["passed"]])

    def test_retained_source_bytes_are_authenticated(self):
        fixture(self.root)
        path = self.root / "retained/E4/raw.json"
        path.write_text(path.read_text() + "\n")
        checks = diagnostic.Audit()
        diagnostic.audit_attempt(self.root, checks)
        self.assertIn("source//retained/E4/raw.json/exact_bytes",
                      [row["name"] for row in checks.checks if not row["passed"]])


if __name__ == "__main__":
    unittest.main()

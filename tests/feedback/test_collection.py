"""CPU orchestration with real capture packets; no native/GPU qualification."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import tomllib
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from graduate.training.batches import load_feedback_pool, read_feature_layout
from graduate.feedback.requests import read_requests
from graduate.feedback.capture import FeedbackCapture
from graduate.config.settings import Configuration
from graduate.feedback.records import read_response
from graduate.feedback.collection import collect_requests, prepare_requests


from tests.fixtures import CONFIG_TOML


class CPUGenerator:
    """Emit prescribed tokens and exercise the real canonical-row collector."""

    def __init__(self, responses, hidden_size=2):
        self.responses = iter(responses)
        self.hidden_size = hidden_size
        self.calls = []
        self.prefill_forwards = 1
        self.stop_token_ids = [2]
        self.peak_cuda_bytes = 0
        self.runtime = {"verification": "CPU orchestration fixture; no native model execution"}

    def features(self, positions):
        auxiliary = torch.tensor([[position] * (2 * self.hidden_size) for position in positions],
                                 dtype=torch.bfloat16)
        final = torch.tensor([[100 + position] * self.hidden_size for position in positions],
                             dtype=torch.bfloat16)
        return auxiliary, final

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def generate(self, prompt, *, capture):
        self.calls.append({"prompt": prompt, "capture": capture})
        response = next(self.responses)
        collected = None
        trace = [{"accepted_draft_tokens": 0} for _ in response[1:]]
        if capture:
            collected = FeedbackCapture(prompt, [1, 3], "sglang_live_capture")
            collected.prefill(response[0], *self.features(range(len(prompt))))
            for offset, successor in enumerate(response[1:]):
                position = len(prompt) + offset
                collected.verify([response[offset], 77], [successor, 88], 1,
                                 *self.features([position, 99]))
            collected.final_token(response[-1], *self.features([len(prompt) + len(response) - 1]))
        return SimpleNamespace(response_ids=response, finish_reason="eos", trace=trace,
                               capture=collected, prefill_forwards=self.prefill_forwards)


class LiveCollectionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="graduate-live-cpu-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        target, draft = self.root / "target", self.root / "draft"
        target.mkdir()
        draft.mkdir()
        (target / "config.json").write_text(json.dumps({
            "hidden_size": 2, "vocab_size": 128, "num_hidden_layers": 4,
        }))
        (draft / "config.json").write_text(json.dumps({
            "hidden_size": 2, "vocab_size": 128, "block_size": 16,
            "dflash_config": {"target_layer_ids": [1, 3]},
        }))
        values = tomllib.loads(CONFIG_TOML)
        values["models"] = {"target": target, "draft": draft}
        values["collection"] = {"requests": self.root / "requests.json"}
        values["online"] = {"events": 2, "output_dir": self.root / "online"}
        values["training"].update(context_limit=16)
        values["serving"].update(context_limit=16, max_new_tokens=8, block_size=16)
        self.config = Configuration.model_validate(values)
        self.tokenizer = Mock()
        self.tokenizer.apply_chat_template.return_value = [11, 12]
        self.tokenizer_loader = self.enterContext(patch(
            "graduate.feedback.collection.AutoTokenizer.from_pretrained", return_value=self.tokenizer))

    def run_requests(self, requests, responses, *, hidden_size=2, name="window"):
        self.config.collection.requests.write_text(json.dumps(requests))
        generator = CPUGenerator(responses, hidden_size)
        with redirect_stdout(io.StringIO()):
            prepared = prepare_requests(self.config, read_requests(self.config.collection.requests))
            result = collect_requests(self.config, prepared, self.root / name,
                                      generator=generator, feedback_limit=len(requests))
        return result, generator

    def test_feedback_is_serialized_without_starting_training(self):
        result, generator = self.run_requests([
            {"record_id": "feedback-1", "prompt": "Feedback example", "role": "feedback"},
            {"record_id": "feedback-2", "prompt": "Another feedback example"},
        ], [[21, 22, 2], [31, 2]])
        run_dir = Path(result["output_directory"])
        manifest = json.loads(Path(result["feedback_manifest"]).read_text())
        self.assertEqual([call["capture"] for call in generator.calls], [True, True])
        self.assertEqual(len(manifest), 2)
        response = read_response(Path(manifest[0]["response"]))
        packet = torch.load(manifest[0]["features"], map_location="cpu", weights_only=True)
        self.assertEqual(response.prompt_ids, (11, 12))
        self.assertEqual(response.response_ids, (21, 22, 2))
        self.assertEqual(packet["input_ids"].tolist(), [[11, 12, 21, 22, 2]])
        self.assertEqual(packet["loss_mask"].tolist(), [[0, 0, 1, 1, 1]])
        self.assertEqual(packet["hidden_states"][0, :, 0].tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(json.loads((run_dir / "0001/generation.json").read_text())["purpose"], "feedback")
        self.assertEqual(result["requests"][1]["status"], "saved")
        self.assertTrue(result["requests"][1]["training_eligible"])
        self.assertEqual(result["requests"][1]["terminal_feature_forwards"], 1)
        self.assertEqual(result["optimizer_steps"], 0)
        self.assertFalse(self.config.online.output_dir.exists())
        self.assertEqual(self.tokenizer.apply_chat_template.call_count, 2)
        for call in self.tokenizer.apply_chat_template.call_args_list:
            self.assertIs(call.kwargs["return_dict"], False)

    def test_collection_records_observed_chunked_prefill_count(self):
        self.config.collection.requests.write_text(json.dumps([
            {"record_id": "chunked", "prompt": "A feedback input"},
        ]))
        prepared = prepare_requests(self.config, read_requests(self.config.collection.requests))
        generator = CPUGenerator([[21, 2]])
        generator.prefill_forwards = 3
        run_dir = self.root / "chunked"
        with redirect_stdout(io.StringIO()):
            result = collect_requests(self.config, prepared, run_dir,
                                      generator=generator, feedback_limit=1)
        self.assertEqual(result["requests"][0]["prefill_forwards"], 3)
        self.assertEqual(json.loads((run_dir / "0000/generation.json").read_text())["prefill_forwards"], 3)
        self.assertEqual(result["requests"][0]["terminal_feature_forwards"], 1)

    def test_first_token_eos_saves_evidence_and_is_excluded_without_replacement(self):
        result, generator = self.run_requests([
            {"record_id": "short", "prompt": "A short feedback example"},
        ], [[2]])
        request_dir = Path(result["output_directory"]) / "0000"
        self.assertEqual(len(generator.calls), 1)
        self.assertEqual(result["training_responses"], 0)
        self.assertEqual(result["requests"][0]["status"], "no_training_anchors")
        self.assertEqual(json.loads(Path(result["feedback_manifest"]).read_text()), [])
        response = read_response(request_dir / "response.json")
        self.assertEqual(response.response_ids, (2,))
        packet = torch.load(request_dir / "features.pt", map_location="cpu", weights_only=True)
        self.assertEqual(packet["input_ids"].tolist(), [[11, 12, 2]])
        self.assertEqual(packet["hidden_states"].shape, (1, 3, 4))
        self.assertEqual(packet["label_binding"]["target_argmax_ids"], [2])

    def test_evaluation_requests_fail_before_rendering_or_collection(self):
        with self.assertRaises(ValueError):
            self.run_requests([
                {"record_id": "eval-only", "prompt": "Evaluate separately", "role": "evaluation"},
            ], [[31, 2]])
        self.tokenizer_loader.assert_not_called()
        self.assertFalse((self.root / "window").exists())

    def test_context_failure_precedes_model_loading_and_artifact_creation(self):
        self.config.collection.requests.write_text(json.dumps([
            {"record_id": "oversized", "prompt": "A long input"},
        ]))
        self.tokenizer.apply_chat_template.return_value = list(range(10))
        with self.assertRaisesRegex(ValueError, "Prompt plus output allowance"):
            prepare_requests(self.config, read_requests(self.config.collection.requests))
        self.assertFalse((self.root / "window").exists())

    def test_prompt_preparation_respects_both_reserved_context_slots(self):
        self.config.collection.requests.write_text(json.dumps([
            {"record_id": "boundary", "prompt": "A boundary input"},
        ]))
        requests = read_requests(self.config.collection.requests)
        # This fixture uses context 16 and output cap 8: six prompt tokens fit.
        for prompt_length in (7, 8):
            with self.subTest(prompt_length=prompt_length):
                self.tokenizer.apply_chat_template.return_value = [11] * prompt_length
                with self.assertRaisesRegex(ValueError, "native prompt/output limits"):
                    prepare_requests(self.config, requests)
        self.tokenizer.apply_chat_template.return_value = [11] * 6
        self.assertEqual(prepare_requests(self.config, requests), [(requests[0], [11] * 6)])
        self.assertFalse((self.root / "window").exists())

    def test_small_output_cap_respects_native_prompt_only_limit_in_preparation(self):
        values = self.config.model_dump()
        values["serving"]["max_new_tokens"] = 1
        config = Configuration.model_validate(values)
        config.collection.requests.write_text(json.dumps([
            {"record_id": "small-cap", "prompt": "A boundary input"},
        ]))
        requests = read_requests(config.collection.requests)
        # Context 16 has a separate native prompt limit of nine tokens.
        self.tokenizer.apply_chat_template.return_value = [11] * 10
        with self.assertRaisesRegex(ValueError, "native prompt/output limits"):
            prepare_requests(config, requests)
        self.tokenizer.apply_chat_template.return_value = [11] * 9
        self.assertEqual(prepare_requests(config, requests), [(requests[0], [11] * 9)])

    def test_saved_packet_is_validated_when_the_training_pool_is_loaded(self):
        result, _ = self.run_requests([
            {"record_id": "wrong-width", "prompt": "Retain a failed capture"},
        ], [[21, 2]], hidden_size=3)
        generation_files = list(self.root.glob("window/0000/generation.json"))
        self.assertEqual(len(generation_files), 1)
        saved = json.loads(generation_files[0].read_text())
        self.assertEqual(saved["response_ids"], [21, 2])
        self.assertEqual(saved["runtime"]["verification"], "CPU orchestration fixture; no native model execution")
        self.assertTrue(generation_files[0].with_name("response.json").exists())
        self.assertTrue(generation_files[0].with_name("features.pt").exists())
        manifest = Path(result["feedback_manifest"])
        self.assertEqual(len(json.loads(manifest.read_text())), 1)
        saved_files = {path: path.read_bytes() for path in manifest.parent.rglob("*") if path.is_file()}
        with self.assertRaisesRegex(ValueError, "must be detached CPU BF16 features"):
            load_feedback_pool(manifest, read_feature_layout(self.config))
        for path, original in saved_files.items():
            self.assertEqual(path.read_bytes(), original)

    def test_new_collection_manifest_contains_only_its_own_panel(self):
        first, _ = self.run_requests([
            {"record_id": "first", "prompt": "First panel"},
        ], [[21, 2]], name="first-window")
        first_manifest = json.loads(Path(first["feedback_manifest"]).read_text())
        first_files = {path: path.read_bytes() for path in Path(first["output_directory"]).rglob("*")
                       if path.is_file()}
        second, _ = self.run_requests([
            {"record_id": "second", "prompt": "Second panel"},
        ], [[31, 2]], name="second-window")
        second_manifest = json.loads(Path(second["feedback_manifest"]).read_text())
        self.assertNotEqual(first["output_directory"], second["output_directory"])
        self.assertEqual(len(second_manifest), 1)
        self.assertEqual(read_response(Path(second_manifest[0]["response"])).metadata["request_id"], "second")
        self.assertEqual(json.loads((Path(first["output_directory"]) / "manifest.json").read_text()), first_manifest)
        self.assertTrue(Path(first_manifest[0]["features"]).exists())
        for path, original in first_files.items():
            self.assertEqual(path.read_bytes(), original)

    def test_online_window_stops_at_eligible_count_and_preserves_short_response(self):
        self.config.collection.requests.write_text(json.dumps([
            {"record_id": str(index), "prompt": f"Question {index}"} for index in range(4)
        ]))
        prepared = prepare_requests(self.config, read_requests(self.config.collection.requests))
        generator = CPUGenerator([[2], [21, 2], [31, 2], [41, 2]])
        run_dir = self.root / "window"
        with redirect_stdout(io.StringIO()):
            result = collect_requests(self.config, prepared, run_dir, generator=generator, feedback_limit=2)
        self.assertEqual(len(generator.calls), 3)
        self.assertEqual(result["training_responses"], 2)
        self.assertEqual(result["feedback_manifest"], str(run_dir / "manifest.json"))
        self.assertEqual(result["requests"][0]["status"], "no_training_anchors")
        self.assertTrue((run_dir / "0000/features.pt").exists())
        self.assertFalse((run_dir / "0003").exists())


if __name__ == "__main__":
    unittest.main()

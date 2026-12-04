"""CPU-only passive-hook fixtures; also discoverable by pytest."""

import ast
from enum import IntEnum, auto
from importlib.metadata import distribution
import inspect
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from experiments.ciod_recipe_search import e7_capture as diagnostic


class Mode:
    def __init__(self, prefill=False):
        self.prefill = prefill

    def is_extend(self):
        # SGLang 0.5.18 includes TARGET_VERIFY in its broad extend category.
        return True

    def is_target_verify(self):
        return not self.prefill

    def __str__(self):
        return "EXTEND" if self.prefill else "TARGET_VERIFY"


def batch(*, prefill=False):
    return SimpleNamespace(input_ids=torch.arange(16), positions=torch.arange(1448, 1464),
                           seq_lens=torch.tensor([1448]), forward_mode=Mode(prefill))


def output():
    logits = torch.zeros(16, 400)
    logits[:, 311], logits[:, 369] = 10, 9
    return SimpleNamespace(logits_output=SimpleNamespace(next_token_logits=logits), can_run_graph=True)


def native_classes():
    class Runner:
        def __init__(self, draft=False, result=None):
            self.is_draft_worker, self.result = draft, result
            self.calls = 0

        def forward(self, forward_batch, *, marker=None):
            self.calls += 1
            if isinstance(self.result, Exception):
                raise self.result
            return self.result

    class Decode:
        def __init__(self, runner):
            self.model_runner, self.in_capture = runner, False

        def capture_one_shape(self, size, forward, stream_idx=None):
            self.callback_signature = inspect.signature(forward)
            self.in_capture = True
            try:
                return [forward(size, marker=stream_idx) for _ in range(3)]
            finally:
                self.in_capture = False

    class Prefill:
        def __init__(self, runner):
            self.model_runner, self.in_capture = runner, False

        def _run_forward(self, forward_batch, num_tokens):
            return forward_batch, num_tokens

        def capture_one_shape(self, size, *, prefix_num_chunks=0):
            self.in_capture = True
            try:
                return [self._run_forward("fixture", size) for _ in range(2)]
            finally:
                self.in_capture = False

    return Runner, Decode, Prefill


class PassiveCaptureTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.observer = diagnostic.Observer(self.root)

    def test_position_mapping_is_exact(self):
        self.assertEqual(diagnostic.logit_positions([4, 5, 6], 1), [6])
        self.assertEqual(diagnostic.logit_positions([4, 5, 6], 3), [4, 5, 6])
        with self.assertRaises(ValueError):
            diagnostic.logit_positions([4, 5, 6], 2)

    def test_installed_native_verify_enum_is_extend_and_still_captured(self):
        # Evaluate the installed enum's exact source without importing SGLang's
        # GPU runtime. This checks the dependency semantics the fixture models.
        package = distribution("sglang")
        self.assertEqual(package.version, "0.5.18")
        source = package.locate_file("sglang/srt/model_executor/forward_batch_info.py")
        node = next(node for node in ast.parse(source.read_text()).body
                    if isinstance(node, ast.ClassDef) and node.name == "ForwardMode")
        namespace = {"IntEnum": IntEnum, "auto": auto}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
        mode = namespace["ForwardMode"]
        self.assertTrue(mode.TARGET_VERIFY.is_extend())
        self.assertTrue(mode.TARGET_VERIFY.is_target_verify())
        self.assertFalse(mode.EXTEND.is_target_verify())
        request = batch()
        request.forward_mode = mode.TARGET_VERIFY
        self.observer.arm(self.root)
        with patch("graduate.serving.capture._ACTIVE", object()):
            self.observer.observe_target(request, output())
        self.assertEqual(len(self.observer.rows), 1)
        self.assertEqual(self.observer.rows[0]["position"], 1450)

    def test_forward_result_tensor_and_rng_are_unchanged(self):
        Runner, Decode, Prefill = native_classes()
        diagnostic.install_observer(Runner, Decode, Prefill, self.observer)
        result = output()
        before = result.logits_output.next_token_logits.clone()
        runner = Runner(result=result)
        self.observer.arm(self.root, expected_input_ids=list(range(16)))
        rng = torch.get_rng_state().clone()
        with patch("graduate.serving.capture._ACTIVE", object()):
            returned = runner.forward(batch(), marker="unchanged")
        self.assertIs(returned, result)
        self.assertEqual(runner.calls, 1)
        self.assertTrue(torch.equal(result.logits_output.next_token_logits, before))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        row = self.observer.rows[0]
        self.assertEqual((row["position"], row["row"], row["argmax"]), (1450, 2, 311))
        saved = torch.load(row["tensor_path"], weights_only=True)
        self.assertTrue(torch.equal(saved, before[2]))
        self.assertTrue(row["matches_expected_input_ids"])

    def test_every_occurrence_is_saved_including_uncommitted_hypotheses(self):
        self.observer.arm(self.root, expected_input_ids=list(range(16)))
        different = batch()
        different.input_ids[1] = 99
        with patch("graduate.serving.capture._ACTIVE", object()):
            self.observer.observe_target(different, output())
            self.observer.observe_target(batch(), output())
        self.assertEqual([row["matches_expected_input_ids"] for row in self.observer.rows], [False, True])
        self.assertEqual(len(list(self.root.glob("LOGITS_*.pt"))), 2)

    def test_ties_keep_native_argmax_and_all_maximizers(self):
        result = output()
        result.logits_output.next_token_logits[:, 369] = 10
        self.observer.arm(self.root)
        with patch("graduate.serving.capture._ACTIVE", object()):
            self.observer.observe_target(batch(), result)
        row = self.observer.rows[0]
        self.assertEqual(row["argmax"], 311)
        self.assertEqual(row["maximizer_ids"], [311, 369])

    def test_nonfinite_vector_and_binding_survive_validation_failure(self):
        result = output()
        result.logits_output.next_token_logits[2, 369] = float("nan")
        self.observer.arm(self.root)
        with patch("graduate.serving.capture._ACTIVE", object()):
            with self.assertRaises(FloatingPointError):
                self.observer.observe_target(batch(), result)
        receipt = json.loads((self.root / "CAPTURE.json").read_text())
        row = receipt["rows"][0]
        self.assertFalse(row["finite"])
        self.assertEqual(row["rival_logits"]["369"], "nan")
        self.assertTrue(torch.isnan(torch.load(row["tensor_path"], weights_only=True)[369]))

    def test_startup_request_and_target_draft_counts_stay_separate(self):
        Runner, Decode, Prefill = native_classes()
        diagnostic.install_observer(Runner, Decode, Prefill, self.observer)
        target, draft = Runner(result=output()), Runner(draft=True, result=output())
        with patch("graduate.serving.capture._ACTIVE", None):
            target.forward(batch(prefill=True))
            draft.forward(batch())
        self.observer.arm(self.root)
        with patch("graduate.serving.capture._ACTIVE", object()):
            target.forward(batch(prefill=True))
            draft.forward(batch())
        for phase in ("startup", "request"):
            for role in ("target", "draft"):
                self.assertEqual(self.observer.counts[phase][role]["runner_forwards"],
                                 {"attempted": 1, "completed": 1})
        self.assertEqual(self.observer.rows, [])

    def test_capture_callbacks_preserve_args_and_never_write_inside_capture(self):
        Runner, Decode, Prefill = native_classes()
        diagnostic.install_observer(Runner, Decode, Prefill, self.observer)
        decode, prefill = Decode(Runner()), Prefill(Runner(draft=True))
        writes = []

        def receipt():
            self.assertFalse(decode.in_capture or prefill.in_capture)
            writes.append(True)

        def body(size, *, marker):
            return size, marker

        with patch.object(self.observer, "receipt", side_effect=receipt), patch("graduate.serving.capture._ACTIVE", None):
            self.assertEqual(decode.capture_one_shape(1, body, stream_idx=7), [(1, 7)] * 3)
            self.assertEqual(decode.callback_signature, inspect.signature(body))
            prefill._run_forward("dummy", 2)
            prefill.capture_one_shape(4)
        self.assertEqual(len(writes), 3)
        self.assertEqual(self.observer.counts["startup"]["target"]["decode_capture_forwards"],
                         {"attempted": 3, "completed": 3})
        self.assertEqual(self.observer.counts["startup"]["draft"]["prefill_body_forwards"],
                         {"attempted": 3, "completed": 3})

    def test_failed_forward_counts_attempt_without_claiming_completion(self):
        Runner, Decode, Prefill = native_classes()
        diagnostic.install_observer(Runner, Decode, Prefill, self.observer)
        with patch("graduate.serving.capture._ACTIVE", None):
            with self.assertRaisesRegex(RuntimeError, "native failure"):
                Runner(result=RuntimeError("native failure")).forward(batch())
        self.assertEqual(self.observer.counts["startup"]["target"]["runner_forwards"],
                         {"attempted": 1, "completed": 0})
        self.assertTrue((self.root / "CAPTURE.json").is_file())

    def test_rpc_arm_is_single_use_and_requires_idle_scheduler(self):
        scheduler = SimpleNamespace(is_fully_idle=lambda: True)
        with patch.object(diagnostic, "_observer", self.observer), patch("graduate.serving.capture._ACTIVE", None):
            diagnostic.e7_arm(scheduler, str(self.root), expected_input_ids=list(range(16)))
            with self.assertRaisesRegex(ValueError, "once"):
                diagnostic.e7_arm(scheduler, str(self.root))
            self.assertTrue(diagnostic.e7_receipt(scheduler)["armed"])
        with patch.object(diagnostic, "_observer", diagnostic.Observer()), patch("graduate.serving.capture._ACTIVE", object()):
            with self.assertRaisesRegex(ValueError, "idle"):
                diagnostic.e7_arm(scheduler, str(self.root))


if __name__ == "__main__":
    unittest.main()

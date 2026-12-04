"""Passive logits and work accounting for the two authorized E4/E7 replays.

Install only in a fresh diagnostic scheduler. No extra model call is made and
the original forward result is returned unchanged. Instrumented elapsed times
are diagnostic costs, not serving benchmarks.
"""

from functools import wraps
import math
import os
from pathlib import Path

from graduate.storage import write_json


_observer = None


def logit_positions(positions, rows):
    if rows == 1 and positions:
        return positions[-1:]
    if rows == len(positions):
        return list(positions)
    raise ValueError("Unrecognized native target-logit row mapping")


def _ids(tensor):
    return tensor.detach().reshape(-1).cpu().tolist()


def _number(value):
    value = float(value)
    return value if math.isfinite(value) else str(value)


class Observer:
    def __init__(self, directory=None):
        self.directory = Path(directory).resolve() if directory else None
        self.armed = False
        self.position = None
        self.expected_inputs = None
        self.rows = []
        self.counts = {phase: {role: {kind: {"attempted": 0, "completed": 0}
                       for kind in ("runner_forwards", "decode_capture_forwards", "prefill_body_forwards")}
                       for role in ("target", "draft")} for phase in ("startup", "request")}

    def phase(self):
        from graduate.serving import capture
        return "request" if self.armed and capture._ACTIVE is not None else "startup"

    def count(self, role, kind):
        row = self.counts[self.phase()][role][kind]
        row["attempted"] += 1
        return row

    def receipt(self):
        result = {"armed": self.armed, "absolute_position": self.position,
                  "expected_input_ids": self.expected_inputs, "rows": self.rows, "counts": self.counts,
                  "extra_model_forwards": 0,
                  "counter_scopes": {
                      "runner_forwards": "ModelRunner.forward calls, including graph replay",
                      "decode_capture_forwards": "Actual decode capture/warmup forward callbacks",
                      "prefill_body_forwards": "Prefill _run_forward calls, including dummy/capture body calls",
                      "aggregation": "Separate API/body observations can overlap; do not sum as physical forwards",
                  }}
        if self.directory is not None:
            write_json(self.directory / "CAPTURE.json", result)
        return result

    def arm(self, output_dir, absolute_position=1450, expected_input_ids=None):
        directory = Path(output_dir).resolve()
        if self.armed or type(absolute_position) is not int or absolute_position < 0:
            raise ValueError("Diagnostic capture must be armed once at a valid input position")
        if self.directory is not None and self.directory != directory:
            raise ValueError("Diagnostic output differs from its startup-counter directory")
        if expected_input_ids is not None and (len(expected_input_ids) != 16 or
                any(type(token) is not int or token < 0 for token in expected_input_ids)):
            raise ValueError("Expected verification input must contain sixteen exact token IDs")
        self.directory, self.position = directory, absolute_position
        self.expected_inputs = list(expected_input_ids) if expected_input_ids is not None else None
        self.armed = True
        return self.receipt()

    def observe_target(self, batch, output):
        """Copy every matching existing row, including uncommitted hypotheses."""
        if not self.armed or self.phase() != "request" or not batch.forward_mode.is_target_verify():
            return
        import torch

        positions = _ids(batch.positions)
        if self.position not in positions:
            return
        logits = output.logits_output.next_token_logits
        mapped = logit_positions(positions, logits.shape[0])
        for index, position in enumerate(mapped):
            if position != self.position:
                continue
            inputs = _ids(batch.input_ids)
            vector = logits[index].detach().to("cpu", copy=True).contiguous()
            tensor_path = self.directory / f"LOGITS_{len(self.rows):03d}.pt"
            tensor_path.parent.mkdir(parents=True, exist_ok=True)
            if tensor_path.exists():
                raise FileExistsError(f"Refusing to overwrite a retained logit vector: {tensor_path}")
            # Preserve the full vector and its binding before finite/input checks.
            torch.save(vector, tensor_path)
            row = {"row": index, "position": position, "input_ids": inputs,
                   "positions": positions, "logit_positions": mapped,
                   "seq_lens": _ids(batch.seq_lens), "forward_mode": str(batch.forward_mode),
                   "can_run_graph": bool(output.can_run_graph), "dtype": str(vector.dtype),
                   "shape": list(vector.shape), "tensor_path": str(tensor_path),
                   "matches_expected_input_ids": inputs == self.expected_inputs if self.expected_inputs is not None else None,
                   "stage": "native ModelRunner output before verification logits adjustments"}
            self.rows.append(row)
            self.receipt()
            values, indices = vector.topk(min(8, vector.numel()))
            row.update(finite=bool(torch.isfinite(vector).all()), argmax=int(vector.argmax()),
                       top_ids=indices.tolist(), top_values=[_number(value) for value in values.tolist()],
                       maximizer_ids=(vector == vector.max()).nonzero().reshape(-1).tolist(),
                       rival_logits={str(token): _number(vector[token]) for token in (311, 369)
                                     if token < vector.numel()})
            self.receipt()
            if not row["finite"]:
                raise FloatingPointError("Nonfinite native target logits; original vector retained")


def install_observer(model_runner, decode_runner, prefill_runner, observer):
    """Wrap the pinned public forward/capture boundaries, preserving signatures."""
    original_forward = model_runner.forward

    @wraps(original_forward)
    def forward(runner, forward_batch, *args, **kwargs):
        role = "draft" if runner.is_draft_worker else "target"
        count = observer.count(role, "runner_forwards")
        try:
            result = original_forward(runner, forward_batch, *args, **kwargs)
            count["completed"] += 1
            if role == "target":
                observer.observe_target(forward_batch, result)
            return result
        finally:
            observer.receipt()

    model_runner.forward = forward
    original_decode = decode_runner.capture_one_shape

    @wraps(original_decode)
    def decode_capture(runner, size, forward, *args, **kwargs):
        role = "draft" if runner.model_runner.is_draft_worker else "target"

        @wraps(forward)
        def counted_forward(*forward_args, **forward_kwargs):
            count = observer.count(role, "decode_capture_forwards")
            result = forward(*forward_args, **forward_kwargs)
            count["completed"] += 1
            return result

        try:
            return original_decode(runner, size, counted_forward, *args, **kwargs)
        finally:
            observer.receipt()  # Outside the CUDA capture callback.

    decode_runner.capture_one_shape = decode_capture
    original_prefill, original_body = prefill_runner.capture_one_shape, prefill_runner._run_forward

    @wraps(original_body)
    def prefill_body(runner, *args, **kwargs):
        role = "draft" if runner.model_runner.is_draft_worker else "target"
        count = observer.count(role, "prefill_body_forwards")
        try:
            result = original_body(runner, *args, **kwargs)
            count["completed"] += 1
            return result
        finally:
            if not getattr(runner, "_e7_inside_capture", False):
                observer.receipt()

    @wraps(original_prefill)
    def prefill_capture(runner, *args, **kwargs):
        previous = getattr(runner, "_e7_inside_capture", False)
        runner._e7_inside_capture = True
        try:
            return original_prefill(runner, *args, **kwargs)
        finally:
            runner._e7_inside_capture = previous
            observer.receipt()

    prefill_runner._run_forward, prefill_runner.capture_one_shape = prefill_body, prefill_capture


def e7_arm(self, output_dir, absolute_position=1450, expected_input_ids=None):
    from graduate.serving import capture
    if not self.is_fully_idle() or capture._ACTIVE is not None:
        raise ValueError("Arm logits capture only before the single idle diagnostic request")
    return _observer.arm(output_dir, absolute_position, expected_input_ids)


def e7_receipt(self):
    return _observer.receipt()


def run_scheduler_process(*args, **kwargs):
    global _observer
    from graduate.serving import capture
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner

    if _observer is not None:
        raise RuntimeError("Diagnostic scheduler hooks are already installed")
    capture.install()
    _observer = Observer(os.environ.get("CIOD_E7_CAPTURE_DIR"))
    install_observer(ModelRunner, DecodeCudaGraphRunner, PrefillCudaGraphRunner, _observer)
    Scheduler.e7_arm, Scheduler.e7_receipt = e7_arm, e7_receipt
    _observer.receipt()
    from sglang.srt.managers.scheduler import run_scheduler_process as upstream
    return upstream(*args, **kwargs)

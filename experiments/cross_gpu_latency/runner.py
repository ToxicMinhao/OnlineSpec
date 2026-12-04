"""Bounded GPU0 evaluation with GPU1 idle or doing native evaluation.

This separate experiment deliberately permits simultaneous serving; it never
uses or changes CIOD's exclusive phase coordinator. Invoke through the qualified
CIOD run.sh: ``-m experiments.cross_gpu_latency.runner controller --plan ...``.
The sealed JSON plan binds inputs, source, checkpoints and all sixteen blocks.
No training, feedback capture, correction of times, or automatic retry occurs.
"""

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from graduate.storage import write_json


COUNT_FIELDS = ("output_tokens", "verification_calls", "accepted_draft_tokens", "committed_progress")
FIXED_GPUS = ("GPU-9986735a-3e68-d1bd-5998-9634ef24341e",
              "GPU-c6943f33-bcd0-a724-0b35-f77af6b0a3f1")


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mark(path, **fields):
    write_json(path, {"monotonic": time.monotonic(), "epoch": time.time(), **fields})


def validate_plan(plan):
    """Reject accidental extensions of the agreed fixed experiment."""
    fixed = {"schema_version": 1, "warmups": 2, "foreground_requests": 64,
             "background_max_requests": 128, "background_checkpoint": "A0E12",
             "foreground_gpu": FIXED_GPUS[0], "background_gpu": FIXED_GPUS[1]}
    for name, value in fixed.items():
        if plan.get(name) != value:
            raise ValueError(f"Plan must retain {name}={value!r}")
    if not 0 < plan["timeout_seconds"] <= 7200:
        raise ValueError("Controller may run at most 120 minutes")
    if not 0.2 <= plan["telemetry_interval_seconds"] <= 5:
        raise ValueError("Periodic telemetry interval must be between 0.2 and 5 seconds")
    if plan["storage_reserve_bytes"] < 400_000_000_000 or plan["peak_write_bytes"] < 5_000_000_000:
        raise ValueError("Retain the 400 GB reserve and budget at least 5 GB peak writes")
    if set(plan["checkpoints"]) != {"A0E12", "A3E12"}:
        raise ValueError("Exactly the two selected checkpoints are supported")
    expected = []
    for pair in range(1, 5):
        conditions = ([("A0E12", "idle"), ("A3E12", "busy"),
                       ("A0E12", "busy"), ("A3E12", "idle")] if pair % 2 else
                      [("A0E12", "busy"), ("A3E12", "idle"),
                       ("A0E12", "idle"), ("A3E12", "busy")])
        expected.extend((checkpoint, pair, condition) for checkpoint, condition in conditions)
    actual = [(row["checkpoint"], row["pair"], row["condition"]) for row in plan["schedule"]]
    if actual != expected or len({row["id"] for row in plan["schedule"]}) != 16:
        raise ValueError("Schedule must retain the sealed sixteen-block balanced order")
    for row in plan["schedule"]:
        if not row["id"] or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in row["id"]):
            raise ValueError("Block identifiers must be simple distinct directory names")
    for name in ("source_root", "output_root", "config", "prepared_panel"):
        if not Path(plan[name]).is_absolute():
            raise ValueError(f"{name} must be absolute")
    required = {plan["config"], plan["prepared_panel"]}
    for item in plan["checkpoints"].values():
        if not Path(item["path"]).is_absolute() or not Path(item["references"]).is_absolute():
            raise ValueError("Checkpoint and reference paths must be absolute")
        required.add(item["references"])
    if not required <= set(plan["input_sha256"]):
        raise ValueError("Every config/panel/own-reference input must be hash-bound")
    if "experiments/cross_gpu_latency/runner.py" not in plan["source_sha256"]:
        raise ValueError("The actual runner source must be hash-bound")
    for mapping in (plan["input_sha256"], plan["source_sha256"]):
        if not mapping or any(len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
                              for value in mapping.values()):
            raise ValueError("Artifact bindings require full lowercase SHA256 values")
    return plan


def check_bindings(plan, *, include_checkpoints=True):
    checked = {}
    paths = {str(Path(plan["source_root"]) / name): digest
             for name, digest in plan["source_sha256"].items()}
    paths.update(plan["input_sha256"])
    checkpoint_roots = [Path(item["path"]) for item in plan["checkpoints"].values()]
    for root in checkpoint_roots:
        files = {str(path) for path in root.rglob("*") if path.is_file()}
        if not files or not files <= set(plan["input_sha256"]):
            raise ValueError(f"Checkpoint files are not fully sealed: {root}")
    for name, digest in paths.items():
        if not include_checkpoints and any(Path(name).is_relative_to(root) for root in checkpoint_roots):
            continue
        actual = sha256(name)
        if actual != digest:
            raise ValueError(f"Sealed artifact changed: {name}")
        checked[name] = actual
    return checked


def own_errors(row, reference):
    errors = []
    for name in ("checkpoint", "record_id", "prompt_ids", "response_ids", "finish_reason", *COUNT_FIELDS):
        if row[name] != reference[name]:
            errors.append(f"Own-checkpoint historical {name} differs")
    return errors


class ObservedGenerator:
    """Symmetric instrumentation around unchanged outer and native API calls.

    Native engine responses/traces are persisted by the existing generator.
    This wrapper additionally saves complete rows before historical/native-trace
    checks. The unchanged evaluator writes its ordinary per-request artifacts.
    """

    def __init__(self, generator, config, prepared, references, directory, deadline, abort_path):
        self.generator, self.config = generator, config
        self.references, self.directory = references, Path(directory)
        self.deadline, self.abort_path = deadline, Path(abort_path)
        self.requests = {tuple(prompt): request for request, prompt in prepared}
        if len(self.requests) != len(prepared):
            raise ValueError("Exact prompt identities must be distinct for interval binding")
        self.phase, self.index = "warmup", 0
        self.rows, self.current_native = [], None
        self.active_path = None
        original = generator.engine.generate

        def observed_native(*args, **kwargs):
            # READY/ACTIVE are coordination evidence, not inferred CUDA activity.
            if self.active_path is not None and not self.active_path.exists():
                mark(self.active_path, phase=self.phase)
            start = time.monotonic()
            error = None
            try:
                return original(*args, **kwargs)
            except BaseException as failure:
                error = {"type": type(failure).__name__, "message": str(failure)}
                raise
            finally:
                self.current_native = {"start": start, "end": time.monotonic(), "error": error}

        generator.engine.generate = observed_native

    @property
    def runtime(self):
        return self.generator.runtime

    @property
    def peak_cuda_bytes(self):
        return self.generator.peak_cuda_bytes

    def generate(self, prompt, *, capture=False):
        from graduate.online.evaluation import read_completed_records

        if capture is not False:
            raise ValueError("This evaluation must never capture training feedback")
        if self.abort_path.exists():
            raise RuntimeError("Controller requested a cooperative stop")
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Original controller deadline reached")
        request = self.requests[tuple(prompt)]
        path = self.directory / "observations" / f"{self.index:04d}.json"
        self.index += 1
        row = {"record_id": request.record_id, "checkpoint": str(self.config.models.draft),
               "prompt_ids": list(prompt), "request_ordinal": 0, "repeat": 1,
               "phase": self.phase, "outer_start": time.monotonic(), "status": "started",
               "capture": False, "observation_path": str(path)}
        write_json(path, row)
        self.current_native = None
        try:
            generated = self.generator.generate(prompt, capture=False)
            row.update(outer_end=time.monotonic(), response_ids=list(generated.response_ids),
                       finish_reason=generated.finish_reason, trace=generated.trace,
                       output_tokens=len(generated.response_ids), verification_calls=len(generated.trace),
                       accepted_draft_tokens=sum(block["accepted_draft_tokens"] for block in generated.trace),
                       committed_progress=sum(block["committed_progress"] for block in generated.trace),
                       native_generation_seconds=generated.native_generation_seconds,
                       native_interval=self.current_native, status="completed_unchecked")
            row["request_seconds"] = row["outer_end"] - row["outer_start"]
            write_json(path, row)  # Preserve raw output even when any following check fails.
            native = row["native_interval"]
            if (native is None or native["error"] is not None
                    or not row["outer_start"] <= native["start"] < native["end"] <= row["outer_end"]):
                raise ValueError("Missing or invalid observed native API interval")
            # Reuse the qualified native trace/EOS/coverage/timer checker verbatim.
            read_completed_records(self.config, [(request, list(prompt))], 1, [path])
            errors = own_errors(row, self.references[request.record_id])
            row.update(validation_errors=errors, valid=not errors)
            write_json(path, row)
            if errors:
                raise ValueError("; ".join(errors))
            row["status"] = "completed"
            return generated
        except BaseException as error:
            row.update(status="failed", valid=False,
                       error={"type": type(error).__name__, "message": str(error)})
            raise
        finally:
            row.setdefault("outer_end", time.monotonic())
            row.setdefault("native_interval", self.current_native)
            row.setdefault("request_seconds", row["outer_end"] - row["outer_start"])
            write_json(path, row)
            self.rows.append(row)


def wait_for(path, deadline, abort_path):
    while not Path(path).exists():
        if Path(abort_path).exists():
            raise RuntimeError("Controller requested a cooperative stop")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out awaiting {path}")
        time.sleep(0.02)


def background_can_stop(stop_path, foreground_end_path, rows):
    """Keep the actual API envelope through foreground completion, within cap."""
    if not Path(stop_path).exists() or not Path(foreground_end_path).exists():
        return False
    end = read_json(foreground_end_path)["monotonic"]
    native_ends = [row["native_interval"]["end"] for row in rows
                  if row["phase"] == "background" and row.get("native_interval") is not None]
    return bool(native_ends) and max(native_ends) >= end


def worker(plan_path, block_id, role, deadline):
    from graduate.config.settings import load_config
    from graduate.feedback.requests import restore_requests
    from graduate.online.evaluation import evaluate_checkpoint, reference_input_errors, read_completed_records
    from graduate.serving.engine import load_generator

    started = time.monotonic()
    plan = validate_plan(read_json(plan_path))
    block = next(row for row in plan["schedule"] if row["id"] == block_id)
    directory = Path(plan["output_root"]) / "blocks" / block_id / role
    directory.mkdir(parents=True, exist_ok=False)
    control = directory.parent
    checkpoint_id = block["checkpoint"] if role == "foreground" else plan["background_checkpoint"]
    item = plan["checkpoints"][checkpoint_id]
    receipt = {"status": "running", "pid": os.getpid(), "process_group": os.getpgrp(),
               "role": role, "block": block, "checkpoint_id": checkpoint_id,
               "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "execution_commit": os.environ.get("CIOD_EXECUTION_COMMIT"),
               "started_monotonic": started, "started_epoch": time.time(),
               "planned_warmups": 2, "planned_scored": 64 if role == "foreground" else 0,
               "background_request_cap": 128 if role == "background" else 0,
               "optimizer_steps": 0, "feedback_captures": 0, "loading_seconds": None}
    write_json(directory / "receipt.json", receipt)
    observer = None
    generator = None
    try:
        expected_gpu = plan[f"{role}_gpu"]
        if os.environ.get("CUDA_VISIBLE_DEVICES") != expected_gpu:
            raise ValueError("Worker GPU identity differs from the sealed physical GPU")
        receipt["checked_inputs"] = check_bindings(plan, include_checkpoints=False)
        receipt["actual_python_sources"] = {}
        for function in (load_config, restore_requests, evaluate_checkpoint, read_completed_records, load_generator):
            path = Path(inspect.getfile(function)).resolve()
            if not path.is_relative_to(Path(plan["source_root"]).resolve()):
                raise ValueError(f"Imported implementation is outside the sealed source: {path}")
            relative = str(path.relative_to(Path(plan["source_root"]).resolve()))
            digest = sha256(path)
            if plan["source_sha256"].get(relative) != digest:
                raise ValueError(f"Actually imported implementation is not hash-bound: {path}")
            receipt["actual_python_sources"][str(path)] = digest
        config = load_config(Path(plan["config"])).with_draft(Path(item["path"]))
        config = config.model_copy(update={"evaluation": config.evaluation.model_copy(update={"repeats": 1})})
        prepared = restore_requests(read_json(plan["prepared_panel"]))
        if len(prepared) != 64 or len({request.record_id for request, _ in prepared}) != 64:
            raise ValueError("The exact retained panel must contain 64 distinct requests")
        references = read_json(item["references"])
        errors = reference_input_errors(prepared, references)
        if errors:
            raise ValueError(" ".join(errors))
        # Validate retained raw references without model execution; originals stay immutable.
        for ordinal, (request, prompt) in enumerate(prepared):
            reference = references[request.record_id]
            if reference.get("valid") is not True or reference.get("checkpoint") != str(config.models.draft):
                raise ValueError("Own reference must be an explicitly valid execution of this checkpoint")
            normalized = {**reference, "request_ordinal": 0, "repeat": 1}
            path = directory / "reference_validation" / f"{ordinal:04d}.json"
            write_json(path, normalized)
            read_completed_records(config, [(request, prompt)], 1, [path])
        write_json(directory / "configuration.json", config.model_dump(mode="json"))
        loading = time.monotonic()
        receipt["loading_start_monotonic"] = loading
        generator = load_generator(config, directory / "native")
        receipt["loading_seconds"] = time.monotonic() - loading
        observer = ObservedGenerator(generator, config, prepared, references, directory,
                                     deadline, control / "ABORT.json")
        warmup_panel = prepared[:2]
        evaluate_checkpoint(config, warmup_panel, directory / "warmups", generator=observer,
                            references={request.record_id: references[request.record_id]
                                        for request, _ in warmup_panel})
        mark(directory / "READY.json", pid=os.getpid(), warmups=2,
             runtime=dict(generator.runtime), loading_seconds=receipt["loading_seconds"])
        wait_for(directory / "GO.json", deadline, control / "ABORT.json")
        if role == "foreground":
            observer.phase = "foreground"
            if block["condition"] == "busy":
                wait_for(control / "background" / "ACTIVE.json", deadline, control / "ABORT.json")
            mark(directory / "START.json")
            evaluate_checkpoint(config, prepared, directory / "evaluation", generator=observer,
                                references=references)
            mark(directory / "END.json", completed_requests=64)
        else:
            observer.phase = "background"
            observer.active_path = directory / "ACTIVE.json"
            for index in range(128):
                if background_can_stop(directory / "STOP.json", control / "foreground" / "END.json", observer.rows):
                    break
                request, prompt = prepared[index % 64]
                evaluate_checkpoint(config, [(request, prompt)], directory / "evaluation" / f"{index:04d}",
                                    generator=observer, references={request.record_id: references[request.record_id]})
            if not background_can_stop(directory / "STOP.json", control / "foreground" / "END.json", observer.rows):
                raise RuntimeError("Background request cap exhausted before STOP; coverage is not established")
            mark(directory / "END.json", completed_requests=sum(row["phase"] == "background" for row in observer.rows))
        receipt.update(status="completed", runtime=dict(generator.runtime), peak_cuda_bytes=generator.peak_cuda_bytes)
    except BaseException as error:
        receipt.update(status="failed", error={"type": type(error).__name__, "message": str(error)},
                       traceback=traceback.format_exc())
        raise
    finally:
        if receipt["loading_seconds"] is None and "loading_start_monotonic" in receipt:
            receipt["loading_seconds"] = time.monotonic() - receipt["loading_start_monotonic"]
        close_started = time.monotonic()
        if generator is not None:
            try:
                generator.close()
            except BaseException as error:
                receipt.update(status="failed", shutdown_error=str(error))
        receipt["shutdown_seconds"] = time.monotonic() - close_started
        rows = observer.rows if observer else []
        receipt.update(ended_monotonic=time.monotonic(), elapsed_seconds=time.monotonic() - started,
                       attempted_generations=len(rows),
                       completed_generations=sum("response_ids" in row for row in rows),
                       valid_generations=sum(row.get("valid") is True for row in rows),
                       invalid_or_unknown_generations=sum(row.get("valid") is not True for row in rows),
                       warmup_generations=sum(row["phase"] == "warmup" for row in rows),
                       foreground_generations=sum(row["phase"] == "foreground" for row in rows),
                       background_generations=sum(row["phase"] == "background" for row in rows),
                       unattempted_warmups=2 - sum(row["phase"] == "warmup" for row in rows),
                       unattempted_foreground=(64 - sum(row["phase"] == "foreground" for row in rows)
                                              if role == "foreground" else 0),
                       unused_background_allowance=(128 - sum(row["phase"] == "background" for row in rows)
                                                    if role == "background" else 0),
                       native_api_seconds=sum(row.get("native_generation_seconds", 0) or 0 for row in rows),
                       observed_native_api_seconds=sum(row["native_interval"]["end"] - row["native_interval"]["start"]
                                                       for row in rows if row.get("native_interval") is not None),
                       outer_request_seconds=sum(row["request_seconds"] for row in rows))
        write_json(directory / "receipt.json", receipt)


def smi_snapshot():
    fields = "index,uuid,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks.mem"
    commands = (["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits"])
    results = [subprocess.run(command, text=True, capture_output=True, check=True, timeout=10).stdout
               for command in commands]
    gpu_names = fields.split(",")
    gpus = [dict(zip(gpu_names, [value.strip() for value in row])) for row in csv.reader(results[0].splitlines()) if row]
    jobs = [dict(zip(("gpu_uuid", "pid", "process_name", "used_memory"), [value.strip() for value in row]))
            for row in csv.reader(results[1].splitlines()) if row]
    return {"monotonic": time.monotonic(), "epoch": time.time(), "gpus": gpus, "jobs": jobs}


def check_jobs(snapshot, workers=()):
    groups = {process.pid for process in workers}
    ownership = []
    if {row["uuid"] for row in snapshot["gpus"]} != set(FIXED_GPUS):
        raise RuntimeError("GPU inventory differs from the sealed two-card host")
    for job in snapshot["jobs"]:
        try:
            group = os.getpgid(int(job["pid"]))
        except ProcessLookupError as error:
            # A host PID outside this namespace cannot be assumed to be owned.
            raise RuntimeError(f"GPU PID is not verifiably owned; no signal sent: {job}") from error
        if group not in groups:
            raise RuntimeError(f"Unknown GPU process detected; no signal sent to it: {job}")
        ownership.append({"pid": int(job["pid"]), "process_group": group, "gpu_uuid": job["gpu_uuid"]})
    return ownership


def union_seconds(intervals):
    total, end = 0.0, -math.inf
    for start, finish in sorted(intervals):
        if finish < start:
            raise ValueError("Reversed interval")
        total += max(0.0, finish - max(start, end))
        end = max(end, finish)
    return total


def overlap_report(foreground, background):
    fg = [row["native_interval"] for row in foreground if row["phase"] == "foreground"]
    bg = [row["native_interval"] for row in background if row["phase"] == "background"]
    if len(fg) != 64 or not bg or any(row is None or row["error"] for row in fg + bg):
        raise ValueError("Complete successful API intervals are required for overlap reporting")
    envelope = [min(row["start"] for row in bg), max(row["end"] for row in bg)]
    intersections = [(max(a["start"], b["start"]), min(a["end"], b["end"]))
                     for a in fg for b in bg if max(a["start"], b["start"]) < min(a["end"], b["end"])]
    seconds = union_seconds(intersections)
    denominator = union_seconds((row["start"], row["end"]) for row in fg)
    covered = all(envelope[0] <= row["start"] and row["end"] <= envelope[1] for row in fg)
    return {"background_native_envelope": envelope, "foreground_native_seconds_observed": denominator,
            "native_api_overlap_seconds": seconds, "native_api_overlap_fraction": seconds / denominator,
            "all_foreground_native_intervals_inside_background_envelope": covered,
            "background_requests": len(bg),
            "interpretation": "API wall intervals include synchronous waits; this is not CUDA-kernel occupancy. Natural request gaps are retained."}


def read_observations(directory):
    return [read_json(path) for path in sorted((directory / "observations").glob("*.json"))]


def controller(plan_path):
    started = time.monotonic()
    plan_path = Path(plan_path).resolve()
    plan = validate_plan(read_json(plan_path))
    deadline = started + plan["timeout_seconds"]
    root = Path(plan["output_root"])
    root.mkdir(parents=True, exist_ok=False)  # Never overwrite or silently restart an attempt.
    shutil.copyfile(plan_path, root / "plan.json")
    plan_path = root / "plan.json"
    receipt = {"status": "running", "pid": os.getpid(), "plan_sha256": sha256(plan_path),
               "started_monotonic": started, "started_epoch": time.time(),
               "deadline_monotonic": deadline, "blocks": [{**row, "status": "unattempted"} for row in plan["schedule"]],
               "execution_commit": os.environ.get("CIOD_EXECUTION_COMMIT"),
               "cost_scope": "Controller wall time, worker lifetimes, startup/shutdown, warmups and all actual foreground/background requests are separate; none imply GPU occupancy."}
    write_json(root / "receipt.json", receipt)
    workers, logs = [], []
    current = None
    last_sample = -math.inf

    def poll(*, idle=False, force=False):
        nonlocal last_sample
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError("Original 120-minute-or-lower controller deadline reached")
        if force or now - last_sample >= plan["telemetry_interval_seconds"]:
            snapshot = smi_snapshot()
            snapshot.update(block=current["id"] if current else None,
                            free_bytes=shutil.disk_usage(root).free,
                            allowed_worker_process_groups=[] if idle else [process.pid for process in workers])
            with (root / "telemetry.jsonl").open("a") as stream:
                stream.write(json.dumps(snapshot) + "\n")
            ownership = check_jobs(snapshot, () if idle else workers)
            with (root / "isolation_checks.jsonl").open("a") as stream:
                stream.write(json.dumps({"telemetry_monotonic": snapshot["monotonic"],
                                         "owned_gpu_jobs": ownership, "passed": True}) + "\n")
            if snapshot["free_bytes"] < plan["storage_reserve_bytes"]:
                raise RuntimeError("Storage reserve crossed; stopping own work cooperatively")
            last_sample = now

    def await_path(path, expected):
        while not path.exists():
            poll()
            for process in workers:
                if process.poll() is not None and ((process is expected and not path.exists()) or process.returncode != 0):
                    raise RuntimeError(f"Worker exited before {path.name}; PID {process.pid}, code {process.returncode}")
            time.sleep(0.02)

    def launch(role):
        command = [sys.executable, "-m", "experiments.cross_gpu_latency.runner", "worker",
                   "--plan", str(plan_path), "--block", current["id"], "--role", role,
                   "--deadline", str(deadline)]
        log = (root / "blocks" / current["id"] / f"{role}.log").open("w")
        logs.append(log)
        process = subprocess.Popen(command, cwd=plan["source_root"],
                                   env={**os.environ, "CUDA_VISIBLE_DEVICES": plan[f"{role}_gpu"]},
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        workers.append(process)
        current.setdefault("workers", {})[role] = {"pid": process.pid, "command": command}
        write_json(root / "receipt.json", receipt)
        return process

    try:
        # Admission includes checkpoint/read staging plus the explicitly budgeted writes.
        poll(idle=True, force=True)
        if shutil.disk_usage(root).free < plan["storage_reserve_bytes"] + plan["peak_write_bytes"]:
            raise RuntimeError("Insufficient free storage for peak writes and required reserve")
        receipt["initial_artifact_checks"] = check_bindings(plan)
        for current in receipt["blocks"]:
            workers = []
            poll(idle=True, force=True)
            if shutil.disk_usage(root).free < plan["storage_reserve_bytes"] + plan["peak_write_bytes"]:
                raise RuntimeError("Next block lacks peak-write headroom")
            directory = root / "blocks" / current["id"]
            directory.mkdir(parents=True, exist_ok=False)
            current.update(status="running", start_monotonic=time.monotonic())
            if current["condition"] == "busy":
                # Background readiness comes first so foreground warmup has no
                # busy-only model-loading delay before its scored requests.
                background = launch("background")
                await_path(directory / "background" / "READY.json", background)
            foreground = launch("foreground")
            await_path(directory / "foreground" / "READY.json", foreground)
            if current["condition"] == "busy":
                mark(directory / "background" / "GO.json")
                await_path(directory / "background" / "ACTIVE.json", background)
            mark(directory / "foreground" / "GO.json")
            await_path(directory / "foreground" / "END.json", foreground)
            if current["condition"] == "busy":
                mark(directory / "background" / "STOP.json")
            while any(process.poll() is None for process in workers):
                poll()
                if any(process.poll() not in (None, 0) for process in workers):
                    raise RuntimeError("A worker failed; inspect its retained receipt and native outputs")
                time.sleep(0.05)
            if any(process.returncode != 0 for process in workers):
                raise RuntimeError("A worker exited unsuccessfully")
            for role, metadata in current["workers"].items():
                metadata["exit_code"] = next(process.returncode for process in workers if process.pid == metadata["pid"])
            receipts = {role: read_json(directory / role / "receipt.json")
                        for role in current["workers"]}
            if any(row["status"] != "completed" for row in receipts.values()):
                raise RuntimeError("Incomplete worker evidence")
            current["worker_receipts"] = receipts
            if current["condition"] == "busy":
                current["overlap"] = overlap_report(read_observations(directory / "foreground"),
                                                    read_observations(directory / "background"))
                if not current["overlap"]["all_foreground_native_intervals_inside_background_envelope"]:
                    raise ValueError("Foreground requests escaped the sustained background envelope")
            current.update(status="completed", end_monotonic=time.monotonic())
            poll(idle=True, force=True)
            write_json(root / "receipt.json", receipt)
        receipt["final_artifact_checks"] = check_bindings(plan)
        receipt["status"] = "completed"
    except BaseException as error:
        receipt.update(status="failed", error={"type": type(error).__name__, "message": str(error)},
                       traceback=traceback.format_exc())
        if current is not None and current["status"] == "running":
            current.update(status="failed", error=str(error))
        if current is not None:
            mark(root / "blocks" / current["id"] / "ABORT.json", reason=str(error))
            mark(root / "blocks" / current["id"] / "background" / "STOP.json", reason=str(error))
        # Unknown jobs are never signalled. Only these fresh owned process groups
        # receive the hard-deadline signal; earlier failures request a graceful stop.
        while any(process.poll() is None for process in workers) and time.monotonic() < deadline:
            time.sleep(0.1)
        if any(process.poll() is None for process in workers):
            print("Hard deadline reached; stopping only this controller's owned worker groups.", flush=True)
            for process in workers:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
            for process in workers:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=10)
        raise
    finally:
        if current is not None:
            for metadata in current.get("workers", {}).values():
                metadata["exit_code"] = next((process.poll() for process in workers
                                               if process.pid == metadata["pid"]), None)
        for log in logs:
            log.close()
        receipt.update(ended_monotonic=time.monotonic(), elapsed_seconds=time.monotonic() - started,
                       free_bytes_after=shutil.disk_usage(root).free)
        # Include partial/failed worker costs as well as the unattempted block list.
        receipt["all_worker_receipts"] = {str(path.relative_to(root)): read_json(path)
                                          for path in sorted((root / "blocks").glob("*/*/receipt.json"))}
        write_json(root / "receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("controller", "worker", "validate"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--block")
    parser.add_argument("--role", choices=("foreground", "background"))
    parser.add_argument("--deadline", type=float)
    arguments = parser.parse_args()
    if arguments.action == "controller":
        controller(arguments.plan)
    elif arguments.action == "validate":
        plan = validate_plan(read_json(arguments.plan))
        check_bindings(plan)
        print("Sealed plan and artifact bindings validated; no GPU generation performed.")
    else:
        if arguments.block is None or arguments.role is None or arguments.deadline is None:
            parser.error("worker requires --block, --role and --deadline")
        worker(arguments.plan, arguments.block, arguments.role, arguments.deadline)


if __name__ == "__main__":
    main()

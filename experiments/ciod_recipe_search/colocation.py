"""Disposable E4 training-only qualification; this never advances a trial.

Four clones execute two unchanged passes over four retained long responses:
32 presentations, 16 temporary Adam updates, eight compiler-warmup forwards
and backwards, and no generation. The supervisor owns launch/admission/gates.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import traceback


RESPONSES = 4
PASSES = 2
ACCUMULATION = 2


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def identity(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "inode": stat.st_ino, "device": stat.st_dev, "sha256": digest(path)}


def verify_identity(saved, *, contents=False):
    stat = Path(saved["path"]).stat()
    actual = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
              "inode": stat.st_ino, "device": stat.st_dev}
    if any(saved[key] != value for key, value in actual.items()):
        raise ValueError(f"Sealed input changed: {saved['path']}")
    if contents and digest(saved["path"]) != saved["sha256"]:
        raise ValueError(f"Sealed content changed: {saved['path']}")


def source_binding():
    source = Path(__file__).resolve().parents[2]
    paths = sorted((source / "src/graduate").rglob("*.py"))
    paths += sorted((source / "experiments/ciod_recipe_search").glob("*.py"))
    paths += [source / "experiments/ciod_recipe_search/run.sh", source / "pyproject.toml"]
    return {"execution_commit": os.environ.get("CIOD_EXECUTION_COMMIT"),
            "files": {str(path.relative_to(source)): digest(path) for path in paths}}


def select_responses(rows):
    """Use whole longest eligible responses; never pad, truncate or resample."""
    eligible = [row for row in rows if row["eligible_anchors"] >= 512]
    selected = sorted(eligible, key=lambda row: (-row["context_tokens"], row["record_id"]))[:RESPONSES]
    if len(selected) != RESPONSES:
        raise ValueError("E4 needs four retained responses with at least 512 eligible anchors.")
    if len({row["record_id"] for row in selected}) != RESPONSES:
        raise ValueError("Qualification response identities must be distinct.")
    return selected


def prepare_plan(config_path, checkpoint, output):
    from graduate.config.settings import load_config
    from graduate.feedback.records import read_response

    output, checkpoint = Path(output), Path(checkpoint).resolve(strict=True)
    if output.exists():
        raise FileExistsError(output)
    config = load_config(Path(config_path))
    settings = config.training
    if (settings.passes_per_event != PASSES or settings.accumulation_steps != ACCUMULATION
            or settings.microbatch_size != 1 or settings.max_anchors_per_response != 512
            or settings.max_optimizer_steps_per_event is not None
            or settings.learning_rate != 3e-4 or settings.context_limit != 4096):
        raise ValueError("Qualification requires the unchanged parent/A0 recipe.")
    event = read_json(checkpoint.parent / "result.json")
    if (event["status"] != "completed" or event["event"] != 4
            or Path(event["published_draft"]).resolve() != checkpoint):
        raise ValueError("Qualification requires the complete shared E4 parent.")
    collection = read_json(event["collection_path"])
    manifest = Path(collection["feedback_manifest"])
    rows = []
    for entry in read_json(manifest):
        response_path = (manifest.parent / entry["response"]).resolve(strict=True)
        response = read_response(response_path)
        rows.append({"record_id": response.record_id,
                     "source_record_id": response.metadata["request_id"],
                     "context_tokens": len(response.input_ids),
                     "response_tokens": len(response.response_ids),
                     "eligible_anchors": response.eligible_anchor_count,
                     "response": str(response_path),
                     "features": str((manifest.parent / entry["features"]).resolve(strict=True))})
    selected = select_responses(rows)
    for row in selected:
        row["response_identity"] = identity(row["response"])
        row["features_identity"] = identity(row["features"])
    plan = {"schema": "ciod_colocation_v1", "scope": "disposable_training_only",
            "checkpoint": str(checkpoint), "config": identity(config_path),
            "configuration": config.model_dump(mode="json"), "source": source_binding(),
            "parent_files": [identity(checkpoint / name) for name in
                             ("model.safetensors", "recovery.pt", "config.json")],
            "responses": selected, "selection": "four longest complete E4 responses with >=512 eligible anchors",
            "per_clone": {"responses": RESPONSES, "passes": PASSES, "presentations": 8,
                          "optimizer_steps": 4, "startup_forwards": 2, "startup_backwards": 2,
                          "generations": 0},
            "total_four_clones": {"presentations": 32, "optimizer_steps": 16,
                                  "startup_forwards": 8, "startup_backwards": 8, "generations": 0},
            "created_epoch": time.time()}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, plan)
    return plan


def process_tree_rss(pid):
    pending, seen, total = [pid], set(), 0
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        try:
            total += int(Path(f"/proc/{current}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
            for task in Path(f"/proc/{current}/task").iterdir():
                pending.extend(int(value) for value in (task / "children").read_text().split())
        except FileNotFoundError:
            pass
    return total


class ResourceSampler:
    """Observe the entire worker lifetime without initializing a CUDA context."""

    def __init__(self, output):
        self.output = output
        self.phase = "initialization"
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.errors = []

    def run(self):
        with self.output.open("w") as stream:
            while True:
                try:
                    raw = subprocess.check_output([
                        "nvidia-smi", "--query-gpu=uuid,memory.used,memory.total,utilization.gpu",
                        "--format=csv,noheader,nounits"], text=True, timeout=5)
                    devices = []
                    for line in raw.strip().splitlines():
                        uuid, used, total, utilization = [part.strip() for part in line.split(",")]
                        devices.append({"uuid": uuid, "used_mib": int(used), "total_mib": int(total),
                                        "utilization_percent": int(utilization)})
                    available = next(int(line.split()[1]) * 1024
                                     for line in Path("/proc/meminfo").read_text().splitlines()
                                     if line.startswith("MemAvailable:"))
                    row = {"epoch": time.time(), "phase": self.phase, "gpus": devices,
                           "process_tree_rss_bytes": process_tree_rss(os.getpid()),
                           "host_available_bytes": available}
                except Exception as error:
                    row = {"epoch": time.time(), "phase": self.phase, "error": repr(error)}
                    self.errors.append(row)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                if self.stop.wait(0.5):
                    return

    def close(self):
        self.stop.set()
        self.thread.join(timeout=10)
        if self.thread.is_alive():
            self.errors.append({"error": "resource sampler did not stop"})


def wait_for_start(path, timeout):
    if path is None:
        return
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if Path(path).exists():
            start = float(read_json(path)["start_epoch"])
            if time.time() >= start:
                return
        time.sleep(0.02)
    raise TimeoutError("Qualification start barrier was not released in time.")


def train_clone(model, optimizer, recovery, feedback, config, predictor, output,
                receipt, sampler, start_file, barrier_timeout):
    """Called while holding a training lease; leave all training tensors on CPU."""
    import torch
    from graduate.online.workflow import move_training_state
    from graduate.training.checkpoint import capture_rng, restore_training_state
    from graduate.training.trainer import prepare_training, train_event

    activation = time.perf_counter()
    restore_training_state(model, optimizer, recovery)
    # Adam now owns the restored moments; release the redundant CPU reference
    # before moving those moments to CUDA.
    recovery.pop("optimizer")
    move_training_state(model, optimizer, "cuda")
    torch.cuda.synchronize()
    receipt["activation_seconds"] = time.perf_counter() - activation
    if [float(group["lr"]) for group in optimizer.param_groups] != [3e-4]:
        raise ValueError("Restored Adam learning rate differs from the unchanged recipe.")
    sampler.phase = "compiler_warmup"
    torch.cuda.reset_peak_memory_stats()
    receipt["startup"] = prepare_training(model, feedback, config, predictor)
    receipt["startup"].update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                              peak_reserved_bytes=torch.cuda.max_memory_reserved())
    receipt.update(status="ready", ready_epoch=time.time())
    write_json(output / "receipt.json", receipt)
    write_json(output / "READY.json", {"pid": os.getpid(), "ready_epoch": receipt["ready_epoch"],
                                       "plan_sha256": receipt["plan_sha256"]})
    sampler.phase = "start_barrier"
    wait_for_start(start_file, barrier_timeout)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    sampler.phase = "training"
    receipt.update(status="training", training_started_epoch=time.time(),
                   training_started_monotonic=time.monotonic())
    write_json(output / "receipt.json", receipt)
    training = train_event(model, optimizer, feedback, config, output / "presentations.jsonl",
                           predictor=predictor, starting_optimizer_step=512, starting_presentation=1024)
    torch.cuda.synchronize()
    receipt.update(training_finished_monotonic=time.monotonic(), training_finished_epoch=time.time(),
                   training=training, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved())
    receipt["synchronized_training_seconds"] = (receipt["training_finished_monotonic"]
                                                - receipt["training_started_monotonic"])
    if (training["responses"], training["presentations"], training["optimizer_steps"]) != (4, 8, 4):
        raise ValueError("Disposable qualification exceeded or missed its fixed work count.")
    sampler.phase = "offload"
    offload = time.perf_counter()
    rng = capture_rng()
    move_training_state(model, optimizer, "cpu")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    receipt["offload_seconds"] = time.perf_counter() - offload
    return rng


def run_native(plan, output, receipt, sampler, start_file, barrier_timeout,
               phase_directory, training_slots):
    import torch
    from graduate.config.settings import load_config
    from graduate.training.batches import load_feedback, read_feature_layout
    from graduate.feedback.records import read_response
    from graduate.training.checkpoint import read_checkpoint
    from graduate.training.continuation import FrozenPredictor
    from graduate.training.model import load_model
    from graduate.training.predictor import PredictorHistory
    from graduate.training.trainer import make_optimizer
    from .phases import PhaseCoordinator

    sampler.phase = "restore"
    started = time.perf_counter()
    if plan["schema"] != "ciod_colocation_v1" or source_binding() != plan["source"]:
        raise ValueError("Qualification source differs from its sealed plan.")
    verify_identity(plan["config"], contents=True)
    for item in plan["parent_files"]:
        verify_identity(item)
    config = load_config(Path(plan["config"]["path"]))
    if config.model_dump(mode="json") != plan["configuration"]:
        raise ValueError("Qualification configuration differs from its sealed plan.")
    recovery = read_checkpoint(Path(plan["checkpoint"]), config)
    progress = recovery["progress"]
    if ([event["event"] for event in progress["events"]] != [1, 2, 3, 4]
            or progress["optimizer_steps"] != 512 or progress["presentations"] != 1024):
        raise ValueError("Parent recovery does not describe the complete shared E4 state.")
    history = PredictorHistory.from_dict(recovery["predictor_history"])
    if history.candidate is None or history.version != "P4":
        raise ValueError("E4 must supply its fitted P4 predictor.")
    event_config = config.model_copy(update={
        "objective": config.objective.model_copy(update={"continuation": "adapt", "predictor": history.candidate}),
        "predictor_training": None})
    layout = read_feature_layout(config)
    feedback = []
    for row in plan["responses"]:
        verify_identity(row["response_identity"], contents=True)
        verify_identity(row["features_identity"])
        feedback.append(load_feedback(read_response(Path(row["response"])), Path(row["features"]), layout))
    model = load_model(config.with_draft(Path(plan["checkpoint"])), "cpu")
    optimizer = make_optimizer(model, config.training)
    predictor = FrozenPredictor(history.candidate)
    receipt["restore_seconds"] = time.perf_counter() - started
    sampler.phase = "lease_wait"
    coordinator = PhaseCoordinator(phase_directory, worker_id=output.name,
                                   gpu=receipt["physical_gpu"], training_slots_per_gpu=training_slots)
    with coordinator("training") as lease:
        rng = train_clone(model, optimizer, recovery, feedback, event_config, predictor,
                          output, receipt, sampler, start_file, barrier_timeout)
    receipt["training_lease"] = lease
    del recovery
    sampler.phase = "comparison_state"
    persistence = time.perf_counter()
    state = {"draft": model.draft_model.state_dict(), "optimizer": optimizer.state_dict(),
             "rng": rng, "predictor_history": history.to_dict(), "parent_progress": progress,
             "training_mode": model.training,
             "trainable_names": [name for name, parameter in model.named_parameters() if parameter.requires_grad]}
    torch.save(state, output / "comparison_state.pt")
    receipt["comparison_state_save_seconds"] = time.perf_counter() - persistence
    for item in plan["parent_files"]:
        verify_identity(item)
    receipt["comparison_state"] = str(output / "comparison_state.pt")


def observed_work(output):
    path = Path(output) / "presentations.jsonl"
    rows = []
    incomplete = False
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                incomplete = True
    return {"logged_presentations": len(rows),
            "logged_optimizer_steps": sum("optimizer_step" in row for row in rows),
            "partial_log_line": incomplete,
            "failed_work_accounting": "logged work is a lower bound after abnormal exit; in-flight work may be unknown"}


def worker(plan_path, output, start_file=None, barrier_timeout=600,
           phase_directory=None, training_slots=1):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    receipt = {"status": "running", "scope": "disposable_training_only", "pid": os.getpid(),
               "started_epoch": time.time(), "started_monotonic": started,
               "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "plan_sha256": digest(plan_path), "plan": str(Path(plan_path).resolve()),
               "execution_commit": os.environ.get("CIOD_EXECUTION_COMMIT"),
               "generations": 0, "start_file": str(start_file) if start_file else None}
    write_json(output / "receipt.json", receipt)
    sampler = ResourceSampler(output / "resources.jsonl")
    sampler.thread.start()
    try:
        if phase_directory is None:
            raise ValueError("Qualification workers require an explicit phase-coordinator directory.")
        if not (receipt["physical_gpu"] or "").startswith("GPU-") or "," in receipt["physical_gpu"]:
            raise ValueError("Qualification requires exactly one physical GPU UUID.")
        run_native(read_json(plan_path), output, receipt, sampler, start_file, barrier_timeout,
                   phase_directory, training_slots)
        receipt["status"] = "completed"
    except BaseException as error:
        receipt.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        sampler.close()
        receipt.update(finished_epoch=time.time(), finished_monotonic=time.monotonic(),
                       elapsed_seconds=time.monotonic() - started,
                       observed_work=observed_work(output), resource_sampling_errors=sampler.errors)
        write_json(output / "receipt.json", receipt)
    return receipt


def summarize_jobs(serial, concurrent):
    """Fail closed and preserve costs even when a worker did not finish."""
    jobs = [*serial, *concurrent]
    if len(serial) != 2 or len(concurrent) != 2:
        raise ValueError("Exactly two serial and two concurrent clone receipts are required.")
    result = {"completed": all(job["status"] == "completed" for job in jobs),
              "observed_presentations": sum(job.get("observed_work", {}).get("logged_presentations", 0) for job in jobs),
              "observed_optimizer_steps": sum(job.get("observed_work", {}).get("logged_optimizer_steps", 0) for job in jobs),
              "elapsed_process_seconds": sum(job.get("elapsed_seconds", 0) for job in jobs),
              "startup_forwards": sum(job.get("startup", {}).get("forwards", 0) for job in jobs),
              "startup_backwards": sum(job.get("startup", {}).get("backwards", 0) for job in jobs),
              "generations": sum(job.get("generations", 0) for job in jobs),
              "failed_or_incomplete_workers": [i for i, job in enumerate(jobs) if job["status"] != "completed"],
              "unknown_inflight_work_possible": any(job["status"] != "completed" for job in jobs)}
    if not result["completed"]:
        return result
    for job in jobs:
        if (job["training"]["presentations"], job["training"]["optimizer_steps"]) != (8, 4):
            raise ValueError("A clone's work differs from the fixed qualification count.")
    spans = [(j["training_started_monotonic"], j["training_finished_monotonic"]) for j in jobs]
    if any(end <= start for start, end in spans):
        raise ValueError("Invalid training interval.")
    if max(spans[0][0], spans[1][0]) < min(spans[0][1], spans[1][1]):
        raise ValueError("Serial control training intervals overlap.")
    overlap = min(end for start, end in spans[2:]) - max(start for start, end in spans[2:])
    if overlap <= 0:
        raise ValueError("Concurrent training did not overlap.")
    serial_seconds = sum(end - start for start, end in spans[:2])
    concurrent_seconds = max(end for start, end in spans[2:]) - min(start for start, end in spans[2:])
    serial_elapsed = sum(job["finished_monotonic"] - job["started_monotonic"] for job in serial)
    concurrent_elapsed = (max(job["finished_monotonic"] for job in concurrent)
                          - min(job["started_monotonic"] for job in concurrent))
    if serial_elapsed <= 0 or concurrent_elapsed <= 0:
        raise ValueError("Invalid worker elapsed interval.")
    result.update(serial_training_seconds=serial_seconds, concurrent_training_makespan_seconds=concurrent_seconds,
                  concurrent_overlap_seconds=overlap,
                  start_skew_seconds=abs(spans[2][0] - spans[3][0]),
                  aggregate_throughput_ratio=serial_seconds / concurrent_seconds,
                  throughput_improved=concurrent_seconds < serial_seconds,
                  serial_worker_seconds=serial_elapsed, concurrent_worker_makespan_seconds=concurrent_elapsed,
                  overall_throughput_ratio=serial_elapsed / concurrent_elapsed,
                  overall_throughput_improved=concurrent_elapsed < serial_elapsed,
                  restore_seconds=[job["restore_seconds"] for job in jobs],
                  startup_seconds=[job["startup"]["seconds"] for job in jobs])
    return result


def compare(serial_paths, concurrent_paths, output, *, gpu_reserve_mib, host_reserve_bytes):
    paths = [Path(path) for path in [*serial_paths, *concurrent_paths]]
    jobs = [read_json(path / "receipt.json") for path in paths]
    report = {"status": "failed", "criterion": "exact", "scope": "training_only",
              "jobs": [str(path) for path in paths], "counts": {"tensors": 0, "scalars": 0, "scalar_mismatches": 0},
              "failures": [], "resource_limits": {"gpu_reserve_mib": gpu_reserve_mib,
                                                   "host_reserve_bytes": host_reserve_bytes}}
    try:
        report["accounting"] = summarize_jobs(jobs[:2], jobs[2:])
        if not report["accounting"]["completed"]:
            raise ValueError("One or more qualification workers did not complete.")
        if len({job["plan_sha256"] for job in jobs}) != 1 or len({job["physical_gpu"] for job in jobs}) != 1:
            raise ValueError("All four clones must use the identical plan and physical GPU.")
        import torch
        from .checks import compare_tree

        reference = torch.load(paths[0] / "comparison_state.pt", map_location="cpu", weights_only=True, mmap=True)
        logs = [[json.loads(line) for line in (path / "presentations.jsonl").read_text().splitlines()]
                for path in paths]
        for index in range(1, 4):
            candidate = torch.load(paths[index] / "comparison_state.pt", map_location="cpu", weights_only=True, mmap=True)
            compare_tree(reference, candidate, f"clone{index}.state", report["failures"], report["counts"])
            compare_tree(logs[0], logs[index], f"clone{index}.presentations", report["failures"], report["counts"])
            del candidate
        report["exact_state_and_logs_passed"] = not report["failures"]
        samples = []
        for job, path in zip(jobs, paths):
            if job["resource_sampling_errors"]:
                raise ValueError("Resource sampling failed; admission evidence is incomplete.")
            rows = [json.loads(line) for line in (path / "resources.jsonl").read_text().splitlines()]
            if not rows or any("error" in row for row in rows):
                raise ValueError("Missing or invalid resource observations.")
            for row in rows:
                gpu = next(item for item in row["gpus"] if item["uuid"] == job["physical_gpu"])
                samples.append({"free_gpu_mib": gpu["total_mib"] - gpu["used_mib"],
                                "host_available_bytes": row["host_available_bytes"]})
        report["sampled_minimum_free_gpu_mib"] = min(row["free_gpu_mib"] for row in samples)
        report["sampled_minimum_available_host_bytes"] = min(row["host_available_bytes"] for row in samples)
        report["resource_passed"] = (report["sampled_minimum_free_gpu_mib"] >= gpu_reserve_mib
                                     and report["sampled_minimum_available_host_bytes"] >= host_reserve_bytes)
        report["sampling_limit"] = "0.5-second samples can miss transients; PyTorch allocated/reserved peaks are retained per worker"
        if (report["exact_state_and_logs_passed"] and report["resource_passed"]
                and report["accounting"]["throughput_improved"]
                and report["accounting"]["overall_throughput_improved"]):
            report["status"] = "passed"
    except Exception as error:
        report["error"] = repr(error)
    write_json(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--config", type=Path, required=True)
    prepare.add_argument("--checkpoint", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("worker")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--start-file", type=Path)
    run.add_argument("--barrier-timeout-seconds", type=float, default=600)
    run.add_argument("--phase-directory", type=Path, required=True)
    run.add_argument("--training-slots", type=int, choices=(1, 2), default=1)
    audit = commands.add_parser("compare")
    audit.add_argument("--serial", type=Path, nargs=2, required=True)
    audit.add_argument("--concurrent", type=Path, nargs=2, required=True)
    audit.add_argument("--output", type=Path, required=True)
    audit.add_argument("--gpu-reserve-mib", type=int, required=True)
    audit.add_argument("--host-reserve-bytes", type=int, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare_plan(args.config, args.checkpoint, args.output)
    elif args.action == "worker":
        worker(args.plan, args.output, args.start_file, args.barrier_timeout_seconds,
               args.phase_directory, args.training_slots)
    else:
        result = compare(args.serial, args.concurrent, args.output,
                         gpu_reserve_mib=args.gpu_reserve_mib, host_reserve_bytes=args.host_reserve_bytes)
        if result["status"] != "passed":
            raise SystemExit(1)


if __name__ == "__main__":
    main()

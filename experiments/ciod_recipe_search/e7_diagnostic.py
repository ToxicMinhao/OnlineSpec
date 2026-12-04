"""Two retained native replays; observe target logits without training or forcing tokens."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from graduate.storage import write_json
from .phases import PhaseCoordinator


def read_json(path):
    return json.loads(Path(path).read_text())


def retained_cases(root):
    trial = root / "trials/A0/20261204T065709342264Z"
    return {
        "E4": {"checkpoint": root / "parent/20261204T035200870364Z/event-004/checkpoint",
               "raw": root / "jobs/canonical/evaluation/raw/0018-01.json",
               "native": root / "jobs/canonical/native/000018.json"},
        "E7": {"checkpoint": trial / "event-007/checkpoint",
               "raw": trial / "evaluation-event-007/raw/0018-01.json",
               "native": trial / "event-008/native/000018.json"},
    }


def replay_agreement(generated, native, retained, retained_native):
    """Check each replay against its own evidence, not against the other draft."""
    return {
        "response_ids": generated["response_ids"] == retained["response_ids"],
        "termination": generated["finish_reason"] == retained["finish_reason"],
        "trace": generated["trace"] == retained["trace"],
        "native_blocks": native["raw_blocks"] == retained_native["raw_blocks"],
        "prefill_forwards": native["prefill_forwards"] == retained_native["prefill_forwards"],
        "target_graph_flags": native["target_graph_forward_flags"] == retained_native["target_graph_forward_flags"],
    }


def fingerprint(path):
    path = Path(path)
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": hasher.hexdigest()}


def assert_quiet(root):
    # The lease parks campaign training on CPU; its parent CUDA contexts can
    # remain visible. Only those authenticated, parked workers are allowed.
    campaign = read_json(root / "CAMPAIGN.json")
    parked = set()
    for job in campaign["active_jobs"].values():
        pid = job["pid"]
        command_path = Path(f"/proc/{pid}/cmdline")
        if command_path.exists():
            command = command_path.read_bytes().split(b"\0")
            if (b"experiments.ciod_recipe_search.worker" in command
                    and str(root).encode() in command and os.getpgid(pid) == pid
                    and [b"--phase-directory", str(root / "quiet-phases").encode()] in
                        [command[i:i + 2] for i in range(len(command) - 1)]
                    and [b"--training-slots", b"1"] in
                        [command[i:i + 2] for i in range(len(command) - 1)]):
                parked.add(pid)
    processes = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
        "--format=csv,noheader,nounits"], text=True).strip()
    foreign = [row for row in processes.splitlines() if int(row.split(",")[1]) not in parked]
    if foreign:
        raise RuntimeError(f"Uncoordinated GPU processes under exclusive lease: {foreign}")
    return {"parked_campaign_pids": sorted(parked), "gpu_processes": processes}


def replay(arguments):
    # Imported only in the isolated native child. No training model or optimizer.
    from graduate.config.settings import load_config
    from graduate.serving import capture
    from graduate.serving.engine import load_generator
    from . import e7_capture

    case = retained_cases(arguments.root)[arguments.arm]
    retained, retained_native = read_json(case["raw"]), read_json(case["native"])
    destination = arguments.output / arguments.arm
    destination.mkdir()
    config = load_config(arguments.root / "configs/A0.toml").with_draft(case["checkpoint"])
    write_json(destination / "config.json", config.model_dump(mode="json"))
    capture.run_scheduler_process = e7_capture.run_scheduler_process
    os.environ["CIOD_E7_CAPTURE_DIR"] = str(destination)
    started = time.time()
    receipt = {"arm": arguments.arm, "status": "starting", "started_epoch": started,
               "checkpoint": str(case["checkpoint"]), "optimizer_steps": 0,
               "generation_attempts": 0, "execution_commit": os.environ["CIOD_EXECUTION_COMMIT"]}
    write_json(destination / "receipt.json", receipt)
    try:
        with load_generator(config, destination / "native") as generator:
            receipt["loading_seconds"] = time.time() - started
            observed_block = next(block for block in retained_native["raw_blocks"]
                                  if block["positions"][0] == 1450)
            generator.engine.collective_rpc("e7_arm", output_dir=str(destination), absolute_position=1450,
                                            expected_input_ids=observed_block["candidates"])
            receipt.update(status="generating", generation_attempts=1)
            write_json(destination / "receipt.json", receipt)
            generated = generator.generate(retained["prompt_ids"], capture=False)
            record = asdict(generated)
            write_json(destination / "generation.json", record)
            generator.engine.collective_rpc("e7_receipt")
            native = read_json(destination / "native/000000.json")
            checks = replay_agreement(record, native, retained, retained_native)
            captured = read_json(destination / "CAPTURE.json")
            bound_rows = [row for row in captured["rows"]
                          if row["positions"] == observed_block["positions"]
                          and row["input_ids"] == observed_block["candidates"] and row["row"] == 0]
            checks["target_logit_binding"] = (len(bound_rows) == 1 and bound_rows[0]["finite"]
                and bound_rows[0]["argmax"] == observed_block["posterior"][0]
                and Path(bound_rows[0]["tensor_path"]).is_file())
            receipt["selected_logit_rows"] = bound_rows
            receipt.update(status="completed" if all(checks.values()) else "not_reproduced",
                           agreement=checks, completed_generations=1,
                           native_generation_seconds=generated.native_generation_seconds,
                           runtime=generator.runtime, peak_cuda_bytes=generator.peak_cuda_bytes)
    except BaseException as error:
        receipt.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        receipt.update(finished_epoch=time.time(), elapsed_seconds=time.time() - started)
        write_json(destination / "receipt.json", receipt)


def run(arguments):
    arguments.output.mkdir(parents=True, exist_ok=False)
    cases = retained_cases(arguments.root)
    records = [read_json(case["raw"]) for case in cases.values()]
    if records[0]["prompt_ids"] != records[1]["prompt_ids"]:
        raise ValueError("The two retained prompts differ")
    free = shutil.disk_usage(arguments.output).free
    if free < 400_000_000_000 + 100_000_000:
        raise RuntimeError("Diagnostic writes would cross the 400 GB reserve")
    manifest = {"execution_commit": os.environ["CIOD_EXECUTION_COMMIT"],
                "source": str(Path(__file__).resolve().parents[2]),
                "original_clock": read_json(arguments.root / "ORIGINAL_CLOCK.json"),
                "physical_gpu": os.environ["CUDA_VISIBLE_DEVICES"],
                "generation_budget": 2, "optimizer_steps": 0, "extra_warmups": 0,
                "observed_position": 1450, "disk_free_bytes": free, "peak_writes_budget": 100_000_000,
                "cases": {name: {key: str(value) for key, value in case.items()}
                          for name, case in cases.items()},
                "weights": []}
    write_json(arguments.output / "MANIFEST.json", manifest)
    coordinator = PhaseCoordinator(arguments.root / "quiet-phases", worker_id="E7-logit-diagnostic",
                                   gpu=os.environ["CUDA_VISIBLE_DEVICES"], timeout_seconds=3600)
    report = {"status": "waiting_for_quiet_phase", "started_epoch": time.time(), "arms": {}}
    write_json(arguments.output / "RUN.json", report)
    try:
        with coordinator("serving") as lease:
            report.update(status="running", lease=lease)
            write_json(arguments.output / "RUN.json", report)
            manifest["quiet_admission"] = assert_quiet(arguments.root)
            manifest["inputs"] = [fingerprint(case[key]) for case in cases.values()
                                  for key in ("raw", "native")]
            manifest["weights"] = [fingerprint(case["checkpoint"] / "model.safetensors")
                                   for case in cases.values()]
            write_json(arguments.output / "MANIFEST.json", manifest)
            for name in cases:
                command = [sys.executable, "-m", "experiments.ciod_recipe_search.e7_diagnostic",
                           "replay", "--root", str(arguments.root), "--output", str(arguments.output),
                           "--arm", name]
                from .density import reap_process_group
                with (arguments.output / f"{name}.console.log").open("w") as log:
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                               start_new_session=True)
                    try:
                        report["active"] = {"arm": name, "pid": process.pid, "command": command}
                        write_json(arguments.output / "RUN.json", report)
                        code = process.wait(timeout=1800)
                        # Account for resource-tracker shutdown as well as the
                        # direct child. No later phase may race remaining GPU work.
                        reap_process_group(process, deadline=time.monotonic() + 60)
                    except BaseException:
                        try:
                            os.killpg(process.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        reap_process_group(process, deadline=time.monotonic() + 30)
                        raise
                assert_quiet(arguments.root)
                receipt = arguments.output / name / "receipt.json"
                report["arms"][name] = {"exit_code": code,
                                         "receipt": read_json(receipt) if receipt.exists() else None}
                report.pop("active", None)
                write_json(arguments.output / "RUN.json", report)
                if code:
                    report.update(status="failed", unattempted=[arm for arm in cases if arm not in report["arms"]])
                    break
            else:
                report.update(status="completed", reproduction_passed=all(
                    arm["receipt"]["status"] == "completed" for arm in report["arms"].values()))
            current_weights = [fingerprint(item["path"]) for item in manifest["weights"]]
            report["checkpoint_files_unchanged"] = current_weights == manifest["weights"]
            if not report["checkpoint_files_unchanged"]:
                raise RuntimeError("Retained checkpoint files changed during diagnosis")
            # A normal diagnostic mismatch is evidence, not an exception; all children
            # have exited and GPU allocations are gone before releasing this lease.
    except BaseException as error:
        report.update(status="failed", error=repr(error), traceback=traceback.format_exc(),
                      unattempted=[arm for arm in cases if arm not in report["arms"]
                                   and arm != report.get("active", {}).get("arm")])
        raise
    finally:
        report.update(finished_epoch=time.time(), elapsed_seconds=time.time() - report["started_epoch"])
        write_json(arguments.output / "RUN.json", report)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "replay"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("E4", "E7"))
    arguments = parser.parse_args()
    (run if arguments.action == "run" else replay)(arguments)


if __name__ == "__main__":
    main()

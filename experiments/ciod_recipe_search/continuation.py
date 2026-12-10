"""Resume explicitly selected CIOD attempts after the record-only amendment.

The executor supplies a sealed plan after the previous controller and workers
finish. Existing jobs, checkpoints, probes, canonical outputs and the original
clock are never replaced. Only new attempts use reference_policy="record".
"""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import traceback

from graduate.storage import write_json
from . import density
from .phases import PhaseCoordinator
from .recipes import RECIPES
from .supervisor import Campaign, candidate_metadata, read_json


SCHEMA = "ciod_reference_policy_continuation_v1"
TRIALS = {recipe.name for recipe in RECIPES}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_check(specification):
    """Use a retained check file or a named check inside PASSED.json."""
    if isinstance(specification, str):
        return read_json(specification)
    return read_json(specification["path"])[specification["component"]]


def require_stopped(plan):
    """A dead direct parent is insufficient while its serving children exist."""
    for key, probe in (("required_stopped_pids", os.kill),
                       ("required_stopped_process_groups", os.killpg)):
        for identity in plan[key]:
            if type(identity) is not int or identity <= 0:
                raise ValueError(f"Invalid process identity in {key}")
            try:
                probe(identity, 0)
            except ProcessLookupError:
                continue
            raise RuntimeError(f"Prior execution still exists: {key}={identity}")


def validate_plan(plan):
    """Read only compact metadata; native recovery remains the worker's job."""
    root = Path(plan["root"])
    if plan["schema"] != SCHEMA or not root.is_absolute():
        raise ValueError("Continuation requires the explicit schema and an absolute study root")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", plan["attempt_id"]):
        raise ValueError("Use a new simple continuation attempt identifier")
    if set(plan["trials"]) != TRIALS or len(plan["gpus"]) != 2 or len(set(plan["gpus"])) != 2:
        raise ValueError("Declare all seven recipes and two distinct physical GPUs")
    if plan["reserve_bytes"] < 400_000_000_000 or plan["peak_budget_bytes"] < 0:
        raise ValueError("Continuation cannot weaken the 400 GB storage reserve")
    if sha256(root / "ORIGINAL_CLOCK.json") != plan["original_clock_sha256"]:
        raise ValueError("Original campaign clock changed")
    if not plan["required_stopped_pids"]:
        raise ValueError("The old controller's stopped identity must be explicit")
    parent = read_json(plan["parent_receipt"])
    canonical = read_json(plan["canonical_receipt"])
    if parent["status"] != "completed" or canonical["status"] != "completed":
        raise ValueError("Retained parent and canonical job must be complete")
    parent_checkpoint = Path(parent["result"]["final_draft"])
    if parent["result"]["completed_events"] != 4:
        raise ValueError("The shared parent must remain E4")
    for label in ("parent_check", "observer_check"):
        if read_check(plan[label])["status"] != "passed":
            raise ValueError(f"Retained {label} has not passed")
    for binding in plan.get("file_bindings", []):
        if sha256(binding["path"]) != binding["sha256"]:
            raise ValueError(f"Sealed continuation input changed: {binding['path']}")
    names = set()
    for trial, entry in plan["trials"].items():
        mode = entry["mode"]
        if mode == "reuse":
            job = read_json(entry["receipt"])
            if (job["status"] != "completed" or job["trial"] != trial
                    or job["result"]["completed_events"] != 12):
                raise ValueError(f"{trial}: reuse requires its own completed E12 job")
            continue
        if mode not in ("resume", "fork"):
            raise ValueError(f"Unknown continuation mode for {trial}: {mode}")
        checkpoint = Path(entry["checkpoint"])
        event = read_json(checkpoint.parent / "result.json")
        if (event["status"] != "completed" or event["event"] != entry["completed_events"]
                or event["published_draft"] != str(checkpoint)
                or not all((checkpoint / name).is_file()
                           for name in ("model.safetensors", "recovery.pt", "config.json"))):
            raise ValueError(f"{trial}: incomplete or incorrectly bound recovery checkpoint")
        if mode == "fork":
            if checkpoint != parent_checkpoint or entry["completed_events"] != 4:
                raise ValueError(f"{trial}: a fresh recipe must fork the original E4 parent")
            if (root / "jobs" / trial / "receipt.json").exists():
                raise ValueError(f"{trial}: existing work cannot be replaced by a new E4 fork")
        elif not (5 <= entry["completed_events"] <= 12 and
                  checkpoint.is_relative_to(root / "trials" / trial)):
            raise ValueError(f"{trial}: ordinary continuation must restore its own committed state")
        name = entry["job_name"]
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) or name in names
                or (root / "jobs" / name).exists()):
            raise ValueError(f"New attempt job identity is unavailable: {name}")
        names.add(name)
        if entry.get("completed_probes"):
            read_json(entry["completed_probes"])
    order = plan.get("trial_order", ["A0", "A2", "A5", "A3", "A4", "A1", "A6"])
    if set(order) != TRIALS or len(order) != len(TRIALS):
        raise ValueError("Trial order must name every recipe exactly once")
    return parent, canonical, order


def worker_options(trial, entry, probe_references):
    """Resume does not pass a fork or alter any scientific configuration."""
    options = {"trial": trial, "events": 12, "observe": True,
               "references": Path(probe_references), "reference_policy": "record"}
    options["fork" if entry["mode"] == "fork" else "resume"] = Path(entry["checkpoint"])
    if entry.get("completed_probes"):
        options["completed_probes"] = Path(entry["completed_probes"])
    return options


@contextmanager
def controller_lock(root):
    """Prevent two new continuation controllers; the old one is checked by PID."""
    with (root / "CONTINUATION.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def run(plan_path):
    plan_path = Path(plan_path).resolve()
    plan = read_json(plan_path)
    root = Path(plan["root"])
    with controller_lock(root):
        parent, canonical, order = validate_plan(plan)
        require_stopped(plan)
        coordinator = PhaseCoordinator(root / "quiet-phases", worker_id="continuation-preflight",
                                       gpu="cpu")
        with coordinator.locked_state(write=False) as state:
            if state["active"] or state["waiting"]:
                raise RuntimeError("Previous phase leases must finish before controller takeover")
        # This admission occurs before Campaign.__init__ can write CAMPAIGN.json.
        processes = subprocess.check_output([
            "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
            "--format=csv,noheader,nounits"], text=True).strip()
        if processes:
            raise RuntimeError(f"Both GPUs must be quiet at takeover: {processes}")
        output = root / "continuations" / plan["attempt_id"]
        output.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(plan_path, output / "PLAN.json")
        shutil.copyfile(root / "CAMPAIGN.json", output / "PREVIOUS_CAMPAIGN.json")
        previous = read_json(output / "PREVIOUS_CAMPAIGN.json")
        receipt = {"status": "prepared", "plan_sha256": sha256(plan_path),
                   "attempt_id": plan["attempt_id"], "original_clock_sha256": plan["original_clock_sha256"],
                   "execution_commit": os.environ["CIOD_EXECUTION_COMMIT"],
                   "controller_pid": os.getpid(), "started_epoch": time.time(),
                   "previous_campaign": str(output / "PREVIOUS_CAMPAIGN.json"),
                   "reference_policy": "record", "scientific_settings_changed": False}
        write_json(output / "CONTINUATION.json", receipt)
        campaign = None
        try:
            campaign = Campaign(root, plan["gpus"], plan["reserve_bytes"], plan["peak_budget_bytes"],
                                plan.get("job_timeout_seconds", 48 * 3600), quiet_probes=True)
            campaign.status.update(continuation_plan=str(output / "PLAN.json"),
                                   historical_failed_jobs=previous.get("failed_jobs", []),
                                   historical_completed_jobs=previous.get("completed_jobs", []))
            campaign.save()
            campaign.status["admission"] = campaign.admission(initial=True, quiet=True)
            trial_jobs = {trial: Path(entry["receipt"]) for trial, entry in plan["trials"].items()
                          if entry["mode"] == "reuse"}
            pending = [trial for trial in order if trial not in trial_jobs]
            receipt.update(status="running", authoritative_attempts={key: str(value) for key, value in trial_jobs.items()})
            write_json(output / "CONTINUATION.json", receipt)
            while pending or campaign.active:
                while pending:
                    gpu = density.next_gpu(plan["gpus"], [job[2] for job in campaign.active.values()], per_gpu=1)
                    if gpu is None:
                        break
                    trial = pending.pop(0)
                    entry = plan["trials"][trial]
                    trial_jobs[trial] = campaign.start(
                        entry["job_name"], gpu, "train", root / "configs" / f"{trial}.toml",
                        **worker_options(trial, entry, plan["probe_references"]))
                    receipt["authoritative_attempts"][trial] = str(trial_jobs[trial])
                    write_json(output / "CONTINUATION.json", receipt)
                time.sleep(10)
                campaign.poll()
                campaign.retire_completed_pools()
            parent_result = parent["result"]
            parent_probe = read_json(parent_result["final_evaluation_path"])
            parent_point = {**candidate_metadata("PARENT", 4, parent_result["final_draft"]),
                            "evaluation": parent_result["final_evaluation_path"],
                            "native_seconds": parent_probe["totals"]["mean_native_generation_seconds"]}
            final = campaign.finalize(
                parent_point, read_check(plan["parent_check"]), read_check(plan["observer_check"]),
                canonical["result"]["result"]["references_path"], trial_jobs=trial_jobs,
                output_directory=output, job_prefix=plan["attempt_id"] + "-",
                reference_policy="record", reference_observations=plan.get("reference_observations", []),
                require_all_trials=True)
            receipt.update(status=campaign.status["status"], final_manifest=str(final))
        except BaseException as error:
            receipt.update(status="failed", error=repr(error), traceback=traceback.format_exc())
            if campaign is not None:
                campaign.status.update(status="stopped", error=repr(error))
                campaign.stop_own_jobs()
                campaign.save()
            raise
        finally:
            receipt.update(finished_epoch=time.time(), elapsed_seconds=time.time() - receipt["started_epoch"])
            receipt["original_clock_unchanged"] = sha256(root / "ORIGINAL_CLOCK.json") == plan["original_clock_sha256"]
            write_json(output / "CONTINUATION.json", receipt)
    return output / "CONTINUATION.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--check-plan", action="store_true", help="CPU metadata validation only; no process or GPU checks")
    arguments = parser.parse_args()
    if arguments.check_plan:
        validate_plan(read_json(arguments.plan))
        print("Continuation plan metadata passed; no execution launched.")
    else:
        print(run(arguments.plan))


if __name__ == "__main__":
    main()

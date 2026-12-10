"""Evidence and live resource gates for optional two-worker GPU scheduling.

The full-event comparison qualifies two workers on one card. Its evidence does
not by itself admit four host-resident feedback pools; that separate, explicit
host budget is checked again before every new process.
"""

import hashlib
import json
import os
from pathlib import Path
import signal
import time


class AdmissionDeferred(RuntimeError):
    """An additional worker must wait; already admitted work may continue."""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scientific_hashes(source):
    source = Path(source)
    paths = sorted((source / "src/graduate").rglob("*.py"))
    if not paths:
        raise ValueError("No Graduate source found for density qualification")
    paths += [source / "experiments/ciod_recipe_search" / name
              for name in ("worker.py", "phases.py")]
    return {str(path.relative_to(source)): digest(path) for path in paths}


def _artifact(reference, base):
    path = Path(reference["path"])
    if not path.is_absolute():
        path = base / path
    if digest(path) != reference["sha256"]:
        raise ValueError(f"Density evidence digest differs: {path}")
    return json.loads(path.read_text())


def load_admission(path, *, source, gpus):
    """Reject unbound, unsuccessful, or scientifically stale qualification."""
    path = Path(path).resolve(strict=True)
    admission = json.loads(path.read_text())
    if admission.get("schema") != "ciod_density_admission_v1" or admission.get("status") != "passed":
        raise ValueError("Density requires a passed explicit admission")
    if admission.get("max_workers_per_gpu") != 2 or admission.get("max_active_workers") not in (3, 4):
        raise ValueError("Density supports two workers per GPU and three or four total")
    if len(gpus) != 2 or len(set(gpus)) != 2 or admission.get("physical_gpu_uuids") != list(gpus):
        raise ValueError("Density admission must bind both ordered physical GPU UUIDs")
    if any(not gpu.startswith("GPU-") for gpu in gpus):
        raise ValueError("Density requires physical GPU UUIDs, not device ordinals")
    for field, minimum in (("per_worker_host_budget_bytes", 1),
                           ("host_reserve_bytes", 32_000_000_000),
                           ("disk_reserve_bytes", 400_000_000_000)):
        if type(admission.get(field)) is not int or admission[field] < minimum:
            raise ValueError(f"Invalid density resource budget: {field}")
    if (type(admission.get("required_disk_free_bytes")) is not int or
            admission["required_disk_free_bytes"] < admission["disk_reserve_bytes"] + 20_000_000_000):
        raise ValueError("Density storage budget must include pending writes above its reserve")
    if not isinstance(admission.get("host_budget_basis"), str) or not admission["host_budget_basis"].strip():
        raise ValueError("Density requires the evidence/basis of its full-pool host budget")

    comparison = _artifact(admission["full_check"], path.parent)
    plan = _artifact(admission["qualified_plan"], path.parent)
    audit = _artifact(admission["independent_audit"], path.parent)
    if comparison.get("status") != "passed" or any(comparison.get(key) is not True for key in (
            "correctness_passed", "resources_passed", "total_completion_time_improved", "parent_preserved")):
        raise ValueError("Full-event correctness, resources, parent preservation and completion time must pass")
    serial, concurrent = comparison["serial_pair_seconds"], comparison["concurrent_pair_seconds"]
    if not 0 < concurrent < serial:
        raise ValueError("Full-event pair completion time did not improve")
    if plan.get("schema") != "ciod_full_event_colocation_v1" or plan.get("physical_gpu") not in gpus:
        raise ValueError("Density requires the matching full-event qualification plan")
    if (audit.get("status") != "passed" or
            audit.get("full_check_sha256") != admission["full_check"]["sha256"] or
            audit.get("qualified_plan_sha256") != admission["qualified_plan"]["sha256"]):
        raise ValueError("Independent audit must pass and bind this full check and plan")
    current = scientific_hashes(source)
    qualified = {name: value for name, value in plan["source"]["files"].items()
                 if name.startswith("src/graduate/") and name.endswith(".py") or
                 name in ("experiments/ciod_recipe_search/worker.py",
                          "experiments/ciod_recipe_search/phases.py")}
    if current != qualified:
        raise ValueError("Scientific source differs from the qualified full-event source")
    return {**admission, "admission_path": str(path), "admission_sha256": digest(path),
            "scientific_source_hashes": current}


def next_gpu(gpus, occupied, *, per_gpu=1, maximum=None):
    """Balance active processes, preserving GPU order for ties and queue order."""
    occupied = list(occupied)
    maximum = len(gpus) * per_gpu if maximum is None else maximum
    if len(occupied) >= maximum:
        return None
    candidates = [gpu for gpu in gpus if occupied.count(gpu) < per_gpu]
    return min(candidates, key=occupied.count) if candidates else None


def host_available():
    return next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemAvailable:"))


def anonymous_pss(pid):
    """Credit only unreclaimable resident process memory, never mmap file RSS.

    Missing/inaccessible proc data gets no credit. MemAvailable already counts
    reclaimable file pages, so subtracting file-backed RSS would count it twice.
    """
    import psutil
    try:
        parent = psutil.Process(pid)
        family = [parent, *parent.children(recursive=True)]
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0
    total = 0
    for process in family:
        try:
            text = Path(f"/proc/{process.pid}/smaps_rollup").read_text()
        except (OSError, ProcessLookupError):
            continue
        total += next((int(line.split()[1]) * 1024 for line in text.splitlines()
                       if line.startswith("Pss_Anon:")), 0)
    return total


def host_requirement(admission, resident_anonymous=(), *, new_workers=0):
    budget = admission["per_worker_host_budget_bytes"]
    resident = list(resident_anonymous)
    credit = sum(min(max(0, amount), budget) for amount in resident)
    return {"required_bytes": admission["host_reserve_bytes"] +
            (len(resident) + new_workers) * budget - credit,
            "resident_anonymous_credit_bytes": credit,
            "per_worker_budget_bytes": budget,
            "active_workers": len(resident), "new_workers": new_workers}


def qualification_supplements(root):
    """Keep differently shaped engineering-work ledgers separate and complete."""
    result = []
    for name in ("COLOCATION.json", "FULL_COLOCATION.json"):
        path = Path(root) / "qualification" / name
        if path.exists():
            result.append({"path": str(path), "sha256": digest(path),
                           "record": json.loads(path.read_text())})
    return result


def reap_process_group(process, *, deadline):
    """After SIGTERM, reap the parent and wait for every original group member.

    A dead direct child is insufficient: a serving descendant can outlive it.
    Escalate the original group after the grace deadline, and fail closed if it
    still exists after a further 30 seconds. No lease is released here.
    """
    killed = False
    while True:
        process.poll()  # Reap a zombie parent before testing group existence.
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            break
        if time.monotonic() >= deadline:
            if killed:
                raise RuntimeError("Worker process group survived SIGKILL; lease retained")
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            killed, deadline = True, time.monotonic() + 30
        time.sleep(0.25)
    process.wait(timeout=30)

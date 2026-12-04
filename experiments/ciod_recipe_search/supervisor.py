"""Run the fixed seven-recipe screen, then serial, repeated checkpoint timing.

Each native job owns one physical GPU and a fresh process. A failed job is never
retried here. Successful receipts allow inspection/restart of this controller
without repeating completed scientific work.
"""

import argparse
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
from .recipes import RECIPES


def read_json(path):
    return json.loads(Path(path).read_text())


def candidate_metadata(trial, event, checkpoint):
    recipe = next((r for r in RECIPES if r.name == trial), RECIPES[0])
    counts = recipe.counts(event)
    return {"candidate_id": f"{trial}_E{event:02d}", "trial": trial,
            "event": event, "checkpoint": str(checkpoint),
            "learning_rate": recipe.learning_rate, "passes": recipe.passes,
            "total_feedback": counts["total_feedback_responses"],
            "total_updates": counts["total_optimizer_updates"],
            "new_updates": counts["new_optimizer_updates"],
            "presentations": counts["total_presentations"]}


def select_candidates(parent, curves):
    """E4, every E12, and at most one earlier, strictly faster point per trial."""
    selected = [parent]
    for recipe in RECIPES:
        points = [row for row in curves if row["trial"] == recipe.name]
        endpoint = next((p for p in points if p["event"] == 12), None)
        if endpoint is None:
            continue
        selected.append(endpoint)
        earlier = [p for p in points if 5 <= p["event"] <= 11]
        if earlier:
            best = min(earlier, key=lambda p: (p["native_seconds"], p["event"]))
            if best["native_seconds"] < endpoint["native_seconds"]:
                selected.append(best)
    return selected


def measurement_order(candidates):
    """Fixed forward/reverse/half-rotation; every checkpoint gets three repeats."""
    count = len(candidates)
    indices = list(range(count))
    orders = (indices, indices[::-1], indices[count // 2:] + indices[:count // 2])
    return [(repeat, candidates[index]) for repeat, order in enumerate(orders, 1)
            for index in order]


class Campaign:
    def __init__(self, root, gpus, reserve, peak_budget, job_timeout=48 * 3600):
        self.root, self.gpus = Path(root), gpus
        self.reserve, self.peak_budget = reserve, peak_budget
        self.job_timeout = job_timeout
        clock = self.root / "ORIGINAL_CLOCK.json"
        self.started = read_json(clock)["started_epoch"] if clock.exists() else time.time()
        if not clock.exists():
            write_json(clock, {"started_epoch": self.started})
        self.active = {}
        self.retired = set()
        self.status = {"status": "running", "execution_commit": os.environ["CIOD_EXECUTION_COMMIT"],
                       "started_epoch": self.started, "gpus": gpus,
                       "reserve_bytes": reserve, "peak_budget_bytes": peak_budget,
                       "job_timeout_seconds": job_timeout,
                       "completed_jobs": [], "failed_jobs": []}
        self.save()

    def save(self):
        self.status.update(updated_epoch=time.time(), elapsed_seconds=time.time() - self.started,
                           active_jobs={name: {"pid": item[0].pid, "gpu": item[2]}
                                        for name, item in self.active.items()})
        write_json(self.root / "CAMPAIGN.json", self.status)

    def admission(self, *, initial=False, quiet=False):
        free = shutil.disk_usage(self.root).free
        required = self.reserve + (self.peak_budget if initial else 20_000_000_000)
        if free < required:
            raise RuntimeError(f"Storage admission failed: {free} bytes free, {required} required")
        if quiet:
            processes = subprocess.check_output([
                "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits"], text=True).strip()
            if processes:
                raise RuntimeError(f"Both GPUs must be quiet before final timing: {processes}")
        return {"free_bytes": free, "required_bytes": required}

    def start(self, name, gpu, action, config, **options):
        self.admission()
        receipt = self.root / "jobs" / name / "receipt.json"
        if receipt.exists():
            saved = read_json(receipt)
            if saved["status"] == "completed":
                return receipt
            raise RuntimeError(f"Refusing automatic retry of {name}: {saved['status']}")
        receipt.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-m", "experiments.ciod_recipe_search.worker", action,
                   "--root", str(self.root), "--config", str(config), "--receipt", str(receipt)]
        for key, value in options.items():
            if value is None or value is False:
                continue
            command.append("--" + key.replace("_", "-"))
            if value is not True:
                command.append(str(value))
        environment = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
        log = (receipt.parent / "console.log").open("w")
        process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        self.active[name] = (process, log, gpu, receipt, time.time())
        self.status["phase"] = name
        self.save()
        return receipt

    def poll(self):
        self.admission()
        for name, (process, log, gpu, receipt, started) in list(self.active.items()):
            code = process.poll()
            if code is None:
                if time.time() - started > self.job_timeout:
                    raise TimeoutError(f"{name} exceeded the declared {self.job_timeout}-second process timeout")
                continue
            log.close()
            if receipt.exists():
                saved = read_json(receipt)
            else:
                saved = {"status": "failed", "action": "unknown", "trial": name,
                         "physical_gpu": gpu, "exit_code": code,
                         "elapsed_seconds": time.time() - started,
                         "error": {"type": "MissingReceipt", "message": "Child exited before writing its native receipt"},
                         "execution_commit": self.status["execution_commit"]}
                write_json(receipt, saved)
            success = code == 0 and saved["status"] == "completed"
            self.status["completed_jobs" if success else "failed_jobs"].append(name)
            del self.active[name]
        # Sample resource use from this controller's children only. These are
        # observed peaks at polling intervals, not allocator high-water marks.
        import psutil
        for name, (process, _, gpu, _, _) in self.active.items():
            try:
                parent = psutil.Process(process.pid)
                family = [parent, *parent.children(recursive=True)]
                rss = sum(p.memory_info().rss for p in family if p.is_running())
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                continue
            peak = self.status.setdefault("sampled_peak_rss_bytes", {})
            peak[name] = max(peak.get(name, 0), rss)
        self.save()

    def retire_completed_pools(self):
        """Only completed branch pools, after their checkpoint and readouts exist."""
        from .accounting import retire_event_features
        for path in sorted((self.root / "trials").glob("*/*/event-*/result.json")):
            if str(path) in self.retired or read_json(path)["status"] != "completed":
                continue
            retire_event_features(path, owned_root=self.root, role="trial")
            self.retired.add(str(path))

    def wait(self, name):
        while name in self.active:
            time.sleep(10)
            self.poll()
        receipt = self.root / "jobs" / name / "receipt.json"
        saved = read_json(receipt)
        if saved["status"] != "completed":
            raise RuntimeError(f"Required native job failed: {name}; see {receipt}")
        return saved["result"]

    def check(self, kind, left, right=None):
        from .checks import check_parent, compare_observer
        output = self.root / "qualification" / f"{kind}.json"
        result = (check_parent(left, output) if kind == "parent"
                  else compare_observer(left, right, output))
        if result["status"] != "passed":
            raise RuntimeError(f"{kind} qualification failed; evidence: {output}")
        return result

    def run(self):
        self.status["admission"] = self.admission(initial=True, quiet=True)
        configs = self.root / "configs"
        parent_job = self.start("parent", self.gpus[0], "train", configs / "parent.toml")
        parent = self.wait("parent")
        parent_check = self.check("parent", parent_job)
        checkpoint = Path(parent["final_draft"])
        parent_probe = read_json(parent["final_evaluation_path"])
        self.start("canonical", self.gpus[0], "evaluate", configs / "parent.toml",
                   checkpoint=checkpoint, panel=self.root / "sealed/dev_select.json")
        canonical = self.wait("canonical")
        references_path = Path(canonical["result"]["references_path"])
        full = read_json(references_path)
        subset = {r["record_id"]: full[r["record_id"]]
                  for r in read_json(self.root / "sealed/dev_probe.json")}
        previous = read_json(parent_probe["references_path"])
        for identity, row in subset.items():
            if any(row[key] != previous[identity][key]
                   for key in ("record_id", "prompt_ids", "response_ids", "finish_reason")):
                raise ValueError(f"E4 common canonical output differs from parent reference: {identity}")
        subset_path = self.root / "sealed/PROBE_REFERENCES.json"
        write_json(subset_path, subset)
        parent_point = {**candidate_metadata("PARENT", 4, checkpoint),
                        "evaluation": parent["final_evaluation_path"],
                        "native_seconds": parent_probe["totals"]["mean_native_generation_seconds"]}
        on = self.start("observer-on", self.gpus[0], "train", configs / "A0.toml",
                        trial="A0", fork=checkpoint, events=5, observe=True,
                        observe_parent=True, references=subset_path)
        on_result = self.wait("observer-on")
        # Ordinary same-recipe resume is the independent, observer-free control.
        off = self.start("observer-off", self.gpus[0], "train", configs / "A0.toml",
                         trial="QUAL_OFF", resume=checkpoint, events=5,
                         output_directory=self.root / "qualification/off", references=subset_path)
        self.wait("observer-off")
        observer_check = self.check("observer", on, off)
        from .accounting import audit_event
        first_event = audit_event(Path(on_result["final_draft"]).parent / "result.json",
                                  passes=2, learning_rate=3e-4)
        costs = first_event["costs"]
        fixed = sum(costs[key] for key in (
            "collection_seconds", "feedback_preparation_seconds", "training_activation_seconds",
            "serving_loading_seconds", "serving_shutdown_seconds", "publication_and_offload_seconds",
            "predictor_before_seconds", "predictor_after_seconds"))
        # Predictor fitting grows with cumulative data. This is a forecast,
        # never a runtime setting or a reason to stop an unfavorable trial.
        fixed += 1.7 * costs["predictor_fit_seconds"]
        probe_seconds = read_json(on_result["final_evaluation_path"])["elapsed_seconds"]
        training = costs["training_seconds"]
        loads = [7 * (fixed + training + probe_seconds), 0.0]
        for name in ("A2", "A5", "A3", "A4", "A1", "A6"):
            recipe = next(r for r in RECIPES if r.name == name)
            index = loads.index(min(loads))
            loads[index] += 8 * (fixed + training * recipe.passes / 2 + probe_seconds)
        final_unit = read_json(self.root / "jobs/canonical/receipt.json")["elapsed_seconds"]
        forecast = {"basis": "measured native monitored E5 and E4 256-request canonical job",
                    "remaining_seconds_low": 1.25 * max(loads) + 8 * 3 * final_unit,
                    "remaining_seconds_high": 1.6 * max(loads) + 15 * 3 * final_unit,
                    "training_linear_pass_scaling_is_an_estimate": True,
                    "predictor_fit_allowance_factor": 1.7,
                    "recorded_epoch": time.time(), "E5_costs": costs}
        write_json(self.root / "FORECAST.json", forecast)
        available = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemAvailable:"))
        largest = max(self.status.get("sampled_peak_rss_bytes", {}).values(), default=0)
        if available < 2 * largest + 32_000_000_000:
            raise RuntimeError("Measured host memory does not admit two isolated trials plus 32GB headroom")
        self.status["parallel_memory_admission"] = {"available_bytes": available,
                                                   "largest_sampled_job_bytes": largest,
                                                   "required_bytes": 2 * largest + 32_000_000_000}
        write_json(self.root / "qualification/PASSED.json", {
            "parent": parent_check, "observer": observer_check,
            "extra_optimizer_steps": 128, "extra_presentations": 256,
            "A0_reused_checkpoint": on_result["final_draft"]})
        self.retire_completed_pools()

        # A0 is measured first. Heavy four-pass arms lead the second device queue.
        pending = ["A2", "A5", "A3", "A4", "A1", "A6"]
        self.start("A0", self.gpus[0], "train", configs / "A0.toml", trial="A0",
                   resume=on_result["final_draft"], observe=True, references=subset_path)
        trials = []
        while pending or self.active:
            occupied = {item[2] for item in self.active.values()}
            for gpu in self.gpus:
                if pending and gpu not in occupied:
                    name = pending.pop(0)
                    self.start(name, gpu, "train", configs / f"{name}.toml", trial=name,
                               fork=checkpoint, observe=True, references=subset_path)
            time.sleep(10)
            self.poll()
            # Bound storage while keeping every checkpoint, compact trace and
            # predictor observation. This is CPU work outside final timing.
            self.retire_completed_pools()

        from .accounting import audit_run, compare_feedback_ids
        audits, curves = [], [parent_point]
        for recipe in RECIPES:
            path = self.root / "jobs" / recipe.name / "receipt.json"
            job = read_json(path)
            trials.append({"trial": recipe.name, "learning_rate": recipe.learning_rate,
                           "passes": recipe.passes, "status": job["status"],
                           "error": job.get("error")})
            if job["status"] != "completed":
                continue
            run_path = Path(job["result"]["output_directory"]) / "result.json"
            audits.append(audit_run(run_path, trial=recipe.name, passes=recipe.passes,
                                    learning_rate=recipe.learning_rate))
            for probe in sorted((self.root / "probes" / recipe.name).glob("E*.json")):
                point = read_json(probe)
                if point["event"] < 5:
                    continue
                measurement = read_json(point["evaluation"])
                curves.append({**candidate_metadata(recipe.name, point["event"], point["checkpoint"]),
                               "evaluation": point["evaluation"],
                               "native_seconds": measurement["totals"]["mean_native_generation_seconds"]})
        accounting = {"runs": audits, "feedback_identity_comparison": compare_feedback_ids(audits)}
        write_json(self.root / "TRAINING_AUDIT.json", accounting)
        candidates = select_candidates(parent_point, curves)
        for candidate in candidates:
            candidate["evaluations"] = []
        sequence = measurement_order(candidates)
        write_json(self.root / "FINAL_PLAN.json", {
            "candidates": candidates, "order": [(r, c["candidate_id"]) for r, c in sequence],
            "scored_generations": len(candidates) * 256 * 3,
            "warmup_rule": "first two fixed dev_select requests before each checkpoint/repeat; excluded from scoring",
            "warmup_generations": len(candidates) * 2 * 3,
            "physical_gpu": self.gpus[0], "both_cards_quiet": True})
        failed_candidates = set()
        for repeat, candidate in sequence:
            if candidate["candidate_id"] in failed_candidates:
                continue
            self.admission(quiet=True)
            name = f"timing-{candidate['candidate_id']}-r{repeat}"
            config = configs / ("parent.toml" if candidate["event"] == 4 else f"{candidate['trial']}.toml")
            self.start(name, self.gpus[0], "evaluate", config, checkpoint=candidate["checkpoint"],
                       panel=self.root / "sealed/dev_select.json", references=references_path, warmups=2)
            try:
                measured = self.wait(name)
            except RuntimeError:
                failed_candidates.add(candidate["candidate_id"])
                candidate["measurement_failure"] = str(self.root / "jobs" / name / "receipt.json")
                write_json(self.root / "MEASUREMENT_PROGRESS.json", candidates)
                continue
            candidate["evaluations"].append({"repeat": repeat, "path": measured["evaluation"]})
            write_json(self.root / "MEASUREMENT_PROGRESS.json", candidates)
        jobs = [read_json(path) for path in sorted((self.root / "jobs").glob("*/receipt.json"))]
        costs = {"jobs": [{key: row.get(key) for key in
                           ("action", "trial", "status", "physical_gpu", "elapsed_seconds")}
                          for row in jobs],
                 "gpu_process_seconds": sum(row.get("elapsed_seconds", 0) for row in jobs),
                 "training_audit": accounting,
                 "qualification": {"additional_steps": 128, "additional_presentations": 256},
                 "prior_startup_failures": [read_json(path) for path in
                                            sorted((self.root / "qualification").glob("STARTUP_FAILURE_*.json"))],
                 "wall_seconds": time.time() - self.started}
        manifest = {"execution_commit": self.status["execution_commit"], "bootstrap_seed": 20261203,
                    "request_ids": [row["record_id"] for row in read_json(self.root / "sealed/dev_select.json")],
                    "trials": trials, "candidates": candidates, "curve": curves, "costs": costs,
                    "parent": parent_check, "qualification": observer_check}
        manifest_path = self.root / "FINAL_MEASUREMENTS.json"
        write_json(manifest_path, manifest)
        from .report import build_report
        build_report(manifest_path, self.root / "report")
        self.status["status"] = "partial" if self.status["failed_jobs"] else "completed"
        self.save()

    def stop_own_jobs(self):
        for process, log, _, _, _ in self.active.values():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--gpus", nargs=2, required=True)
    parser.add_argument("--reserve-bytes", type=int, default=400_000_000_000)
    parser.add_argument("--peak-budget-bytes", type=int, default=650_000_000_000)
    parser.add_argument("--job-timeout-seconds", type=int, default=48 * 3600)
    args = parser.parse_args()
    if (args.root / "CAMPAIGN.json").exists():
        raise FileExistsError("Campaign already has a receipt; inspect it before an explicit continuation.")
    campaign = Campaign(args.root, args.gpus, args.reserve_bytes, args.peak_budget_bytes,
                        args.job_timeout_seconds)
    try:
        campaign.run()
    except BaseException as error:
        campaign.status.update(status="stopped", error=str(error), traceback=traceback.format_exc())
        campaign.stop_own_jobs()
        campaign.save()
        raise


if __name__ == "__main__":
    main()

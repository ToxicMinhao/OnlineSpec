"""Run the fixed seven-recipe screen, then serial, repeated checkpoint timing.

Each native job owns a fresh process. By default it owns one physical GPU;
optional, evidence-bound density admission permits two cooperative workers per
card. Quiet probes can also coordinate one worker per card after the executor's
quality/source audit, without claiming a density benefit. A failed job is never
retried here. Successful receipts allow an explicit controller continuation
without repeating completed scientific work.
"""

import argparse
from contextlib import contextmanager, nullcontext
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
from . import density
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
    def __init__(self, root, gpus, reserve, peak_budget, job_timeout=48 * 3600,
                 density_admission=None, quiet_probes=False):
        if density_admission is not None and quiet_probes:
            raise ValueError("Choose density admission or quiet probes at one worker per GPU")
        self.root, self.gpus = Path(root), gpus
        self.reserve, self.peak_budget = reserve, peak_budget
        self.job_timeout = job_timeout
        self.density = (density.load_admission(density_admission,
                        source=Path(__file__).resolve().parents[2], gpus=gpus)
                        if density_admission is not None else None)
        if self.density and reserve < self.density["disk_reserve_bytes"]:
            raise ValueError("Campaign disk reserve is below the density admission reserve")
        self.coordinated = self.density is not None or quiet_probes
        self.phase_capacity = 2 if self.density else 1
        self.phase_directory = self.root / ("density-phases" if self.density else "quiet-phases")
        self.phase_workers = {}
        self.group_exit_deadlines = {}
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
        if self.density:
            self.status["density_admission"] = self.density
        if self.coordinated:
            self.status["phase_coordination"] = {"quiet_probes": True,
                "max_workers_per_gpu": self.phase_capacity,
                "max_active_workers": self.density["max_active_workers"] if self.density else len(gpus),
                "directory": str(self.phase_directory)}
        self.save()

    def save(self):
        self.status.update(updated_epoch=time.time(), elapsed_seconds=time.time() - self.started,
                           active_jobs={name: {"pid": item[0].pid, "gpu": item[2]}
                                        for name, item in self.active.items()})
        if self.coordinated:
            self.status["awaiting_process_group_exit"] = sorted(self.group_exit_deadlines)
        write_json(self.root / "CAMPAIGN.json", self.status)

    def admission(self, *, initial=False, quiet=False, launching=False):
        free = shutil.disk_usage(self.root).free
        required = self.reserve + (self.peak_budget if initial else 20_000_000_000)
        if self.density and (initial or launching):
            required = max(required, self.density["required_disk_free_bytes"])
        if free < required:
            raise RuntimeError(f"Storage admission failed: {free} bytes free, {required} required")
        if self.density:
            available = density.host_available()
            if available < self.density["host_reserve_bytes"]:
                raise RuntimeError("Density host-memory reserve crossed; preserve partial workers")
            if initial:
                self.host_admission(maximum=True)
        if quiet:
            processes = subprocess.check_output([
                "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits"], text=True).strip()
            if processes:
                raise RuntimeError(f"Both GPUs must be quiet before final timing: {processes}")
        return {"free_bytes": free, "required_bytes": required}

    def host_admission(self, *, maximum=False, new_workers=0, required=True):
        if maximum:
            resident, new_workers = [], self.density["max_active_workers"]
        else:
            resident = [density.anonymous_pss(item[0].pid) for item in self.active.values()]
        result = {**density.host_requirement(self.density, resident, new_workers=new_workers),
                  "available_bytes": density.host_available(), "recorded_epoch": time.time()}
        result["passed"] = result["available_bytes"] >= result["required_bytes"]
        self.status["density_host_admission"] = result
        if required and not result["passed"]:
            raise RuntimeError("Host memory does not admit the declared density plus its reserve")
        return result

    def coordinator(self, worker_id, gpu):
        from .phases import PhaseCoordinator
        return PhaseCoordinator(self.phase_directory, worker_id=worker_id, gpu=gpu,
                                training_slots_per_gpu=self.phase_capacity, timeout_seconds=self.job_timeout)

    @contextmanager
    def maintenance(self):
        """Keep CPU audits/retirement outside quiet probes, while still reaping jobs.

        A blocking context alone would strand a failed child's retained lease.
        Poll while queued so the controller can verify and release dead groups.
        """
        if not self.coordinated:
            with nullcontext():
                yield
            return
        coordinator = self.coordinator("controller-maintenance", "cpu")
        request = coordinator.request("training")
        entered, failure = False, None
        started = time.monotonic()
        try:
            while True:
                self.poll()
                with coordinator.locked_state(write=False) as state:
                    if request["token"] in state["active"]:
                        entered = True
                        break
                if time.monotonic() - started > self.job_timeout:
                    raise TimeoutError("CPU maintenance timed out waiting for quiet probes")
                time.sleep(0.25)
            yield
        except BaseException as error:
            failure = error
            raise
        finally:
            coordinator.release(request, entered=entered, error=failure)

    def start(self, name, gpu, action, config, **options):
        self.admission(launching=True)
        receipt = self.root / "jobs" / name / "receipt.json"
        if receipt.exists():
            saved = read_json(receipt)
            if saved["status"] == "completed":
                return receipt
            raise RuntimeError(f"Refusing automatic retry of {name}: {saved['status']}")
        if self.density:
            admitted = self.host_admission(new_workers=1, required=False)
            if not admitted["passed"]:
                if self.active:
                    raise density.AdmissionDeferred("Host memory defers the next worker")
                raise RuntimeError("Host memory cannot admit the next isolated trial")
        if self.coordinated and action == "train":
            maximum = self.density["max_active_workers"] if self.density else len(self.gpus)
            if density.next_gpu([gpu], [item[2] for item in self.active.values()],
                                per_gpu=self.phase_capacity, maximum=maximum) is None:
                raise RuntimeError("Worker placement exceeds the coordinated phase capacity")
            options.update(phase_directory=self.phase_directory, training_slots=self.phase_capacity)
            self.phase_workers[name] = options.get("trial", "PARENT")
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
        guarded = self.coordinated and action == "train"
        admitted = True
        # Initial recovery deserialization precedes the worker's first native
        # phase request. Cover that CPU I/O without modifying qualified source.
        with (self.maintenance() if guarded else nullcontext()):
            if guarded:
                # The quiet-phase wait may be long; recheck immediately before
                # spawning. A denied new worker releases its CPU lease normally.
                self.admission(launching=True)
                admitted = not self.density or self.host_admission(new_workers=1, required=False)["passed"]
            if admitted:
                if guarded:
                    coordinator = self.coordinator(self.phase_workers[name], gpu)
                    with coordinator.locked_state(write=False):
                        offset = coordinator.events_path.stat().st_size
                log = (receipt.parent / "console.log").open("w")
                process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                self.active[name] = (process, log, gpu, receipt, time.time())
                self.status["phase"] = name
                self.save()
                if guarded:
                    self.wait_for_bootstrap(name, offset)
        if not admitted:
            if self.active:
                raise density.AdmissionDeferred("Host memory changed while waiting to launch")
            raise RuntimeError("Host memory cannot admit the next isolated trial")
        return receipt

    def wait_for_bootstrap(self, name, offset):
        """Release CPU launch protection on the first request, not its grant.

        A queued exclusive probe can block that request while our CPU lease is
        held. Waiting for grant would deadlock. The append-only event log also
        records a request that has already completed before this poll.
        """
        process, _, gpu, _, _ = self.active[name]
        worker_id = self.phase_workers[name]
        coordinator = self.coordinator(worker_id, gpu)
        timeout = min(300, self.job_timeout)
        started = time.monotonic()
        while True:
            with coordinator.locked_state(write=False):
                with coordinator.events_path.open() as stream:
                    stream.seek(offset)
                    events = [json.loads(line) for line in stream]
            if any(row.get("action") == "requested" and row.get("worker_id") == worker_id
                   and row.get("pid") == process.pid for row in events):
                return
            self.poll()
            if name not in self.active or process.poll() is not None:
                raise RuntimeError(f"{name} exited before requesting its first coordinated phase")
            if time.monotonic() - started >= timeout:
                raise TimeoutError(f"{name} did not request its first phase within {timeout} seconds")
            time.sleep(0.25)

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
            if self.coordinated and name in self.phase_workers:
                # release_stopped_worker checks the reaped PID AND its entire
                # process group; an exited parent alone cannot release a lease.
                try:
                    self.coordinator(self.phase_workers[name], gpu).release_stopped_worker(
                        self.phase_workers[name], process.pid, process_group=process.pid)
                except RuntimeError:
                    deadline = self.group_exit_deadlines.setdefault(name, time.monotonic() + 30)
                    if time.monotonic() < deadline:
                        # A serving child may still be exiting after its Python
                        # parent. Keep its capacity/lease reserved during grace.
                        continue
                    raise
                self.group_exit_deadlines.pop(name, None)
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
        with self.maintenance():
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
        with self.maintenance():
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
        if self.density:
            self.status["parallel_memory_admission"] = self.host_admission(maximum=True)
        else:
            available = density.host_available()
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
        while pending or self.active:
            while pending:
                gpu = density.next_gpu(self.gpus, [item[2] for item in self.active.values()],
                                       per_gpu=2 if self.density else 1,
                                       maximum=self.density["max_active_workers"] if self.density else None)
                if gpu is None:
                    break
                if self.density and not self.host_admission(new_workers=1, required=False)["passed"]:
                    if not self.active:
                        raise RuntimeError("Host memory cannot admit the next isolated trial")
                    break
                name = pending[0]
                try:
                    self.start(name, gpu, "train", configs / f"{name}.toml", trial=name,
                               fork=checkpoint, observe=True, references=subset_path)
                except density.AdmissionDeferred:
                    break
                pending.pop(0)
            time.sleep(10)
            self.poll()
            # Bound storage while keeping every checkpoint, compact trace and
            # predictor observation. This is CPU work outside final timing.
            self.retire_completed_pools()

        self.finalize(parent_point, parent_check, observer_check, references_path)

    def finalize(self, parent_point, parent_check, observer_check, references_path, *,
                 trial_jobs=None, output_directory=None, job_prefix="",
                 reference_policy="exact", reference_observations=(), require_all_trials=False):
        """Measure authoritative completed attempts without erasing earlier jobs."""
        from .accounting import audit_run, compare_feedback_ids
        configs = self.root / "configs"
        output = Path(output_directory) if output_directory is not None else self.root
        output.mkdir(parents=True, exist_ok=True)
        jobs_by_trial = trial_jobs or {recipe.name: self.root / "jobs" / recipe.name / "receipt.json"
                                      for recipe in RECIPES}
        if set(jobs_by_trial) != {recipe.name for recipe in RECIPES}:
            raise ValueError("Finalization requires one authoritative attempt for every recipe")
        trials = []
        audits, curves = [], [parent_point]
        for recipe in RECIPES:
            path = Path(jobs_by_trial[recipe.name])
            job = read_json(path)
            trials.append({"trial": recipe.name, "learning_rate": recipe.learning_rate,
                           "passes": recipe.passes, "status": job["status"],
                           "error": job.get("error"), "authoritative_receipt": str(path)})
            if job["status"] != "completed":
                if require_all_trials:
                    raise RuntimeError(f"Stage A is incomplete: {recipe.name} has no completed E12 attempt")
                continue
            run_path = Path(job["result"]["output_directory"]) / "result.json"
            audits.append(audit_run(run_path, trial=recipe.name, passes=recipe.passes,
                                    learning_rate=recipe.learning_rate))
            for probe in sorted((self.root / "probes" / recipe.name).glob("E*.json")):
                point = read_json(probe)
                if point["event"] < 5:
                    continue
                measurement = read_json(point["evaluation"])
                if measurement["status"] != "completed":
                    raise ValueError(f"Incomplete probe cannot select a checkpoint: {probe}")
                curves.append({**candidate_metadata(recipe.name, point["event"], point["checkpoint"]),
                               "evaluation": point["evaluation"],
                               "native_seconds": measurement["totals"]["mean_native_generation_seconds"]})
        accounting = {"runs": audits, "feedback_identity_comparison": compare_feedback_ids(audits)}
        write_json(output / "TRAINING_AUDIT.json", accounting)
        if require_all_trials:
            for recipe in RECIPES:
                events = [row["event"] for row in curves if row["trial"] == recipe.name]
                if sorted(events) != list(range(5, 13)):
                    raise ValueError(f"Missing or repeated E5–E12 probe for {recipe.name}: {events}")
        candidates = select_candidates(parent_point, curves)
        for candidate in candidates:
            candidate["evaluations"] = []
        sequence = measurement_order(candidates)
        write_json(output / "FINAL_PLAN.json", {
            "candidates": candidates, "order": [(r, c["candidate_id"]) for r, c in sequence],
            "scored_generations": len(candidates) * 256 * 3,
            "warmup_rule": "first two fixed dev_select requests before each checkpoint/repeat; excluded from scoring",
            "warmup_generations": len(candidates) * 2 * 3,
            "physical_gpu": self.gpus[0], "both_cards_quiet": True,
            "reference_policy": reference_policy})
        observations = list(reference_observations)
        failed_candidates = set()
        for repeat, candidate in sequence:
            if candidate["candidate_id"] in failed_candidates:
                continue
            self.admission(quiet=True)
            name = f"{job_prefix}timing-{candidate['candidate_id']}-r{repeat}"
            config = configs / ("parent.toml" if candidate["event"] == 4 else f"{candidate['trial']}.toml")
            self.start(name, self.gpus[0], "evaluate", config, checkpoint=candidate["checkpoint"],
                       panel=self.root / "sealed/dev_select.json", references=references_path, warmups=2,
                       reference_policy=reference_policy)
            try:
                measured = self.wait(name)
            except RuntimeError:
                failed_candidates.add(candidate["candidate_id"])
                candidate["measurement_failure"] = str(self.root / "jobs" / name / "receipt.json")
                evaluation = self.root / "jobs" / name / "evaluation/result.json"
                if evaluation.exists():
                    observations.append({"scope": "final", "evaluation": str(evaluation),
                                         "trial": candidate["trial"], "event": candidate["event"],
                                         "candidate_id": candidate["candidate_id"], "repeat": repeat,
                                         "attempt": name})
                write_json(output / "MEASUREMENT_PROGRESS.json", candidates)
                continue
            finally:
                warmups = self.root / "jobs" / name / "warmups.json"
                if warmups.exists():
                    observations.append({"scope": "warmup", "path": str(warmups),
                                         "references": str(references_path), "trial": candidate["trial"],
                                         "event": candidate["event"], "candidate_id": candidate["candidate_id"],
                                         "repeat": repeat, "attempt": name})
            candidate["evaluations"].append({"repeat": repeat, "path": measured["evaluation"]})
            write_json(output / "MEASUREMENT_PROGRESS.json", candidates)
        jobs = [{**read_json(path), "receipt_path": str(path)}
                for path in sorted((self.root / "jobs").glob("*/receipt.json"))]
        costs = {"jobs": [{key: row.get(key) for key in
                           ("action", "trial", "status", "physical_gpu", "elapsed_seconds", "execution_commit")}
                          | {"receipt_path": row["receipt_path"]} for row in jobs],
                 "gpu_process_seconds": sum(row.get("elapsed_seconds", 0) for row in jobs),
                 "training_audit": accounting,
                 "qualification": {"scope": "observer-off control only",
                                   "additional_steps": 128, "additional_presentations": 256},
                 "qualification_supplements": density.qualification_supplements(self.root),
                 "prior_startup_failures": [read_json(path) for path in
                                            sorted((self.root / "qualification").glob("STARTUP_FAILURE_*.json"))],
                 "wall_seconds": time.time() - self.started}
        manifest = {"execution_commit": self.status["execution_commit"], "bootstrap_seed": 20261203,
                    "request_ids": [row["record_id"] for row in read_json(self.root / "sealed/dev_select.json")],
                    "trials": trials, "candidates": candidates, "curve": curves, "costs": costs,
                    "parent": parent_check, "qualification": observer_check,
                    "reference_policy": reference_policy, "reference_observations": observations}
        manifest_path = output / "FINAL_MEASUREMENTS.json"
        write_json(manifest_path, manifest)
        from .report import build_report
        build_report(manifest_path, output / "report")
        self.status["status"] = "partial" if self.status["failed_jobs"] else "completed"
        self.status["final_manifest"] = str(manifest_path)
        self.save()
        return manifest_path

    def stop_own_jobs(self):
        if self.coordinated:
            # A worker can exit before its serving children. Signal our original
            # process groups even when the direct Python child has been reaped.
            deadline = time.monotonic() + 30
            for name, (process, _, _, _, _) in self.active.items():
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                except OSError as error:
                    self.status.setdefault("lease_cleanup_errors", {})[name] = str(error)
            for name, (process, log, gpu, _, _) in self.active.items():
                try:
                    density.reap_process_group(process, deadline=deadline)
                    if name in self.phase_workers:
                        self.coordinator(self.phase_workers[name], gpu).release_stopped_worker(
                            self.phase_workers[name], process.pid, process_group=process.pid)
                except Exception as error:
                    # Keep blocked leases and record any surviving group;
                    # never grant quiet work based only on the parent exit.
                    self.status.setdefault("lease_cleanup_errors", {})[name] = str(error)
                finally:
                    log.close()
            return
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
    coordination = parser.add_mutually_exclusive_group()
    coordination.add_argument("--density-admission", type=Path,
                              help="Passed, source-bound full-event and host resource admission JSON")
    coordination.add_argument("--quiet-probes", action="store_true",
                              help="Coordinate one worker per GPU; executor must first retain the quality/source audit")
    args = parser.parse_args()
    if (args.root / "CAMPAIGN.json").exists():
        raise FileExistsError("Campaign already has a receipt; inspect it before an explicit continuation.")
    campaign = Campaign(args.root, args.gpus, args.reserve_bytes, args.peak_budget_bytes,
                        args.job_timeout_seconds, density_admission=args.density_admission,
                        quiet_probes=args.quiet_probes)
    try:
        campaign.run()
    except BaseException as error:
        campaign.status.update(status="stopped", error=str(error), traceback=traceback.format_exc())
        campaign.stop_own_jobs()
        campaign.save()
        raise


if __name__ == "__main__":
    main()

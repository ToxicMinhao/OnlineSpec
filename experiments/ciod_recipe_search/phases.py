"""Cooperative GPU phase leases for independent recipe workers.

Training and collection may share a card up to the qualified capacity. Serving
startup and checkpoint-selection probes begin exclusively across the campaign.
A live engine can downgrade its lease to shared work after its probe finishes.
Workers release only after parking/engine closure; no live process is suspended.
"""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import time
from uuid import uuid4


def grant_waiting(state):
    """Admit a compatible training wave without jumping a queued serving phase."""
    active = state["active"]
    if any(row.get("failed") or row["phase"] == "serving" for row in active.values()):
        return []
    granted = []
    for request in list(state["waiting"]):
        if request["phase"] == "serving":
            if not active:
                granted.append(request)
                active[request["token"]] = request
                state["waiting"].remove(request)
            break
        occupied = sum(row["gpu"] == request["gpu"] for row in active.values())
        if occupied < state["training_slots_per_gpu"]:
            granted.append(request)
            active[request["token"]] = request
            state["waiting"].remove(request)
    return granted


class PhaseCoordinator:
    """File-locked leases shared by all trial workers on this single server.

    A failed body keeps its lease blocked until the controller verifies that its
    complete process group has exited. This prevents a new serving engine from
    racing an exception path with outstanding CUDA work or resident allocations.
    """

    def __init__(self, directory, *, worker_id, gpu, training_slots_per_gpu=1,
                 timeout_seconds=48 * 3600, poll_seconds=0.25):
        if training_slots_per_gpu not in (1, 2):
            raise ValueError("Only qualified one- or two-worker training capacity is supported")
        if not worker_id or not gpu:
            raise ValueError("Phase leases require worker and physical GPU identities")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.worker_id, self.gpu = worker_id, gpu
        self.capacity = training_slots_per_gpu
        self.timeout, self.poll_seconds = timeout_seconds, poll_seconds
        self.state_path = self.directory / "phase_state.json"
        self.events_path = self.directory / "phase_events.jsonl"

    @contextmanager
    def locked_state(self, *, write=True):
        with (self.directory / "phase.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = (json.loads(self.state_path.read_text()) if self.state_path.exists() else
                     {"schema": 1, "training_slots_per_gpu": self.capacity,
                      "next_sequence": 1, "active": {}, "waiting": []})
            if state["training_slots_per_gpu"] != self.capacity:
                raise ValueError("Workers disagree on the qualified phase capacity")
            yield state
            if write:
                pending = self.state_path.with_suffix(".pending")
                with pending.open("w") as stream:
                    json.dump(state, stream, indent=2)
                    stream.flush()
                    os.fsync(stream.fileno())
                pending.replace(self.state_path)

    def record(self, action, request, **fields):
        # Called only under the state lock, keeping the shared event log ordered.
        row = {"action": action, "epoch": time.time(), **request, **fields}
        with self.events_path.open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    def grant(self, state):
        for request in grant_waiting(state):
            request["granted_epoch"] = time.time()
            request["wait_seconds"] = request["granted_epoch"] - request["requested_epoch"]
            self.record("granted", request)

    def request(self, phase):
        if phase not in ("training", "serving"):
            raise ValueError(f"Unknown GPU phase: {phase}")
        request = {"token": uuid4().hex, "worker_id": self.worker_id, "pid": os.getpid(),
                   "process_group": os.getpgrp(), "gpu": self.gpu, "phase": phase,
                   "requested_epoch": time.time()}
        with self.locked_state() as state:
            existing = [*state["active"].values(), *state["waiting"]]
            if any(row["worker_id"] == self.worker_id for row in existing):
                raise ValueError("A worker must close its current phase before requesting another")
            request["sequence"] = state["next_sequence"]
            state["next_sequence"] += 1
            state["waiting"].append(request)
            self.record("requested", request)
            self.grant(state)
        return request

    def release(self, request, *, entered, error=None):
        with self.locked_state() as state:
            active = state["active"].get(request["token"])
            if entered and error is not None:
                active.update(failed=True, failure=str(error))
                self.record("failed_blocked", active, error_type=type(error).__name__)
                return
            if active is not None:
                del state["active"][request["token"]]
                self.record("released", active,
                            active_seconds=time.time() - active["granted_epoch"])
            else:
                state["waiting"] = [row for row in state["waiting"] if row["token"] != request["token"]]
                self.record("cancelled", request, error=str(error) if error else None)
            self.grant(state)

    def share(self):
        """Atomically downgrade this worker's exclusive engine lease.

        The engine stays resident for collection. Existing queue order still
        prevents new shared work from jumping an earlier exclusive request.
        An upgrade while holding shared GPU allocations is never supported.
        """
        with self.locked_state() as state:
            owned = [row for row in state["active"].values()
                     if row["worker_id"] == self.worker_id and row["pid"] == os.getpid()]
            if len(owned) != 1 or owned[0]["phase"] != "serving" or owned[0].get("failed"):
                raise ValueError("Only an active exclusive serving lease can become shared work")
            active = owned[0]
            if len(state["active"]) != 1:
                raise RuntimeError("An exclusive serving lease overlapped another active phase")
            active.update(phase="training", shared_epoch=time.time())
            self.record("downgraded_to_shared", active, previous_phase="serving")
            self.grant(state)

    @contextmanager
    def __call__(self, phase):
        request = self.request(phase)
        started = time.monotonic()
        entered, error = False, None
        try:
            while True:
                with self.locked_state(write=False) as state:
                    active = state["active"].get(request["token"])
                    if active is not None:
                        entered = True
                        receipt = dict(active)
                        break
                if time.monotonic() - started >= self.timeout:
                    raise TimeoutError(f"Timed out waiting for {phase} GPU lease: {self.worker_id}")
                time.sleep(self.poll_seconds)
            yield receipt
        except BaseException as failure:
            error = failure
            raise
        finally:
            self.release(request, entered=entered, error=error)

    def release_stopped_worker(self, worker_id, pid, *, process_group=None):
        """Controller cleanup after reaping a failed worker and all its children.

        Production workers are launched in their own process groups. Never infer
        that an exited Python parent means its serving child has also exited.
        """
        process_group = pid if process_group is None else process_group
        for function, identity in ((os.kill, pid), (os.killpg, process_group)):
            try:
                function(identity, 0)
            except ProcessLookupError:
                pass
            else:
                raise RuntimeError("Worker or child process group is still alive; GPU lease retained")
        with self.locked_state() as state:
            requests = [row for row in [*state["active"].values(), *state["waiting"]]
                        if row["worker_id"] == worker_id]
            for request in requests:
                if request["pid"] != pid or request["process_group"] != process_group:
                    raise ValueError("Stopped-process identity differs from the retained lease")
                state["active"].pop(request["token"], None)
                state["waiting"] = [row for row in state["waiting"] if row["token"] != request["token"]]
                self.record("stopped_worker_released", request)
            self.grant(state)
        return len(requests)

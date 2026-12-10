"""GPU-free checks of phase capacity, fairness, failure retention and accounting."""

import json
import multiprocessing
import os
from pathlib import Path
from queue import Empty
import tempfile
import unittest
from unittest.mock import patch

from experiments.ciod_recipe_search.phases import PhaseCoordinator, grant_waiting


def request(token, phase="training", gpu="GPU0"):
    return {"token": token, "phase": phase, "gpu": gpu}


def state(active=(), waiting=(), capacity=2):
    return {"active": {row["token"]: row for row in active}, "waiting": list(waiting),
            "training_slots_per_gpu": capacity}


def hold_phase(directory, worker_id, phase, ready, release):
    coordinator = PhaseCoordinator(directory, worker_id=worker_id, gpu="GPU0",
                                   training_slots_per_gpu=2, timeout_seconds=15, poll_seconds=0.01)
    with coordinator(phase):
        ready.put(worker_id)
        if not release.wait(15):
            raise TimeoutError("CPU test release was not signalled")


class PhaseSchedulingTests(unittest.TestCase):
    def test_processes_share_training_but_not_serving(self):
        context = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as directory:
            ready, training_release, serving_release = context.Queue(), context.Event(), context.Event()
            processes = [context.Process(target=hold_phase,
                                         args=(directory, name, "training", ready, training_release))
                         for name in ("A0", "A1")]
            serving = context.Process(target=hold_phase,
                                      args=(directory, "probe", "serving", ready, serving_release))
            try:
                for process in processes:
                    process.start()
                self.assertEqual({ready.get(timeout=10), ready.get(timeout=10)}, {"A0", "A1"})
                serving.start()
                with self.assertRaises(Empty):
                    ready.get(timeout=0.2)
                training_release.set()
                self.assertEqual(ready.get(timeout=10), "probe")
                serving_release.set()
                for process in [*processes, serving]:
                    process.join(timeout=10)
                    self.assertEqual(process.exitcode, 0)
                ledger = json.loads((Path(directory) / "phase_state.json").read_text())
                self.assertEqual(ledger["active"], {})
                self.assertEqual(ledger["waiting"], [])
            finally:
                training_release.set()
                serving_release.set()
                for process in [*processes, serving]:
                    if process.pid is not None and process.is_alive():
                        process.terminate()
                        process.join(timeout=5)

    def test_two_per_card_capacity(self):
        pending = [request(str(index), gpu=f"GPU{index // 3}") for index in range(6)]
        ledger = state(waiting=pending)
        self.assertEqual([row["token"] for row in grant_waiting(ledger)], ["0", "1", "3", "4"])
        self.assertEqual([row["token"] for row in ledger["waiting"]], ["2", "5"])

    def test_serving_waits_for_both_cards(self):
        ledger = state(active=[request("other-card", gpu="GPU1")],
                       waiting=[request("probe", "serving")])
        self.assertEqual(grant_waiting(ledger), [])
        ledger["active"].clear()
        self.assertEqual([row["token"] for row in grant_waiting(ledger)], ["probe"])

    def test_queued_serving_blocks_new_training(self):
        ledger = state(active=[request("current")], waiting=[request("probe", "serving"),
                                                            request("later", gpu="GPU1")])
        self.assertEqual(grant_waiting(ledger), [])
        del ledger["active"]["current"]
        grant_waiting(ledger)
        self.assertEqual(list(ledger["active"]), ["probe"])
        del ledger["active"]["probe"]
        grant_waiting(ledger)
        self.assertEqual(list(ledger["active"]), ["later"])

    def test_training_before_serving_has_no_circular_wait(self):
        ledger = state(active=[request("running")],
                       waiting=[request("queued"), request("probe", "serving")], capacity=1)
        self.assertEqual(grant_waiting(ledger), [])
        del ledger["active"]["running"]
        grant_waiting(ledger)
        self.assertEqual(list(ledger["active"]), ["queued"])
        del ledger["active"]["queued"]
        grant_waiting(ledger)
        self.assertEqual(list(ledger["active"]), ["probe"])

    def test_failed_phase_prevents_any_new_admission(self):
        failed = {**request("broken"), "failed": True}
        ledger = state(active=[failed], waiting=[request("later", gpu="GPU1")])
        self.assertEqual(grant_waiting(ledger), [])

    def test_context_records_wait_and_execution_without_scientific_state(self):
        with tempfile.TemporaryDirectory() as directory:
            coordinator = PhaseCoordinator(directory, worker_id="A0", gpu="GPU0")
            with coordinator("training") as receipt:
                self.assertEqual(receipt["phase"], "training")
                self.assertGreaterEqual(receipt["wait_seconds"], 0)
                self.assertEqual(len(json.loads(coordinator.state_path.read_text())["active"]), 1)
            ledger = json.loads(coordinator.state_path.read_text())
            self.assertEqual(ledger["active"], {})
            events = [json.loads(line) for line in coordinator.events_path.read_text().splitlines()]
            self.assertEqual([row["action"] for row in events], ["requested", "granted", "released"])
            self.assertGreaterEqual(events[-1]["active_seconds"], 0)

    def test_live_engine_downgrade_admits_shared_work_without_releasing_owner(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = PhaseCoordinator(directory, worker_id="engine", gpu="GPU0", training_slots_per_gpu=2)
            trainer = PhaseCoordinator(directory, worker_id="trainer", gpu="GPU0", training_slots_per_gpu=2)
            with engine("serving"):
                waiting = trainer.request("training")
                before = json.loads(engine.state_path.read_text())
                self.assertEqual(len(before["active"]), 1)
                token = next(iter(before["active"]))
                engine.share()
                after = json.loads(engine.state_path.read_text())
                self.assertEqual(set(after["active"]), {token, waiting["token"]})
                self.assertEqual(after["active"][token]["phase"], "training")
                self.assertEqual(after["active"][token]["worker_id"], "engine")
                trainer.release(waiting, entered=True)
                with self.assertRaisesRegex(ValueError, "exclusive serving"):
                    engine.share()
            self.assertEqual(json.loads(engine.state_path.read_text())["active"], {})

    def test_downgrade_respects_single_slot_and_queued_exclusive_priority(self):
        for capacity in (1, 2):
            with self.subTest(capacity=capacity), tempfile.TemporaryDirectory() as directory:
                engine = PhaseCoordinator(directory, worker_id="engine", gpu="GPU0",
                                          training_slots_per_gpu=capacity)
                probe = PhaseCoordinator(directory, worker_id="probe", gpu="GPU1",
                                         training_slots_per_gpu=capacity)
                trainer = PhaseCoordinator(directory, worker_id="trainer", gpu="GPU0",
                                           training_slots_per_gpu=capacity)
                with engine("serving"):
                    probe_request = probe.request("serving")
                    training_request = trainer.request("training")
                    engine.share()
                    ledger = json.loads(engine.state_path.read_text())
                    self.assertEqual(len(ledger["active"]), 1)
                    self.assertEqual([row["worker_id"] for row in ledger["waiting"]], ["probe", "trainer"])
                ledger = json.loads(engine.state_path.read_text())
                self.assertEqual([row["worker_id"] for row in ledger["active"].values()], ["probe"])
                probe.release(probe_request, entered=True)
                trainer.release(training_request, entered=True)

    def test_downgrade_without_owned_serving_lease_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            coordinator = PhaseCoordinator(directory, worker_id="A0", gpu="GPU0")
            with self.assertRaisesRegex(ValueError, "exclusive serving"):
                coordinator.share()
            with coordinator("training"):
                with self.assertRaisesRegex(ValueError, "exclusive serving"):
                    coordinator.share()

    def test_failure_after_downgrade_still_blocks_all_admission(self):
        with tempfile.TemporaryDirectory() as directory:
            coordinator = PhaseCoordinator(directory, worker_id="A0", gpu="GPU0")
            with self.assertRaisesRegex(RuntimeError, "collection failed"):
                with coordinator("serving"):
                    coordinator.share()
                    raise RuntimeError("collection failed")
            state = json.loads(coordinator.state_path.read_text())
            retained = next(iter(state["active"].values()))
            self.assertEqual(retained["phase"], "training")
            self.assertTrue(retained["failed"])

    def test_scope_exception_keeps_blocked_lease_until_verified_process_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            coordinator = PhaseCoordinator(directory, worker_id="A0", gpu="GPU0")
            with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                with coordinator("training"):
                    raise RuntimeError("fixture failure")
            ledger = json.loads(coordinator.state_path.read_text())
            self.assertTrue(next(iter(ledger["active"].values()))["failed"])
            with self.assertRaisesRegex(RuntimeError, "still alive"):
                coordinator.release_stopped_worker("A0", os.getpid(), process_group=os.getpgrp())
            with patch("os.kill", side_effect=ProcessLookupError), patch("os.killpg", side_effect=ProcessLookupError):
                self.assertEqual(coordinator.release_stopped_worker("A0", os.getpid(),
                                                                   process_group=os.getpgrp()), 1)
            self.assertEqual(json.loads(coordinator.state_path.read_text())["active"], {})

    def test_wait_timeout_removes_only_waiter(self):
        with tempfile.TemporaryDirectory() as directory:
            holder = PhaseCoordinator(directory, worker_id="A0", gpu="GPU0")
            waiter = PhaseCoordinator(directory, worker_id="A1", gpu="GPU1", timeout_seconds=0)
            with holder("serving"):
                with self.assertRaises(TimeoutError):
                    with waiter("training"):
                        self.fail("A globally exclusive serving lease was bypassed")
                ledger = json.loads(holder.state_path.read_text())
                self.assertEqual(len(ledger["active"]), 1)
                self.assertEqual(ledger["waiting"], [])

    def test_nested_scope_and_policy_mismatch_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            coordinator = PhaseCoordinator(directory, worker_id="A0", gpu="GPU0")
            with coordinator("training"):
                with self.assertRaisesRegex(ValueError, "close its current phase"):
                    with coordinator("serving"):
                        self.fail("Nested phase would deadlock")
            different = PhaseCoordinator(directory, worker_id="A1", gpu="GPU1", training_slots_per_gpu=2)
            with self.assertRaisesRegex(ValueError, "disagree"):
                with different("training"):
                    self.fail("Mismatched resource policies were accepted")


if __name__ == "__main__":
    unittest.main()

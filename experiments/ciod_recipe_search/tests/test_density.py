"""CPU fixtures for evidence-bound density admission and production dispatch."""

from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import psutil

from experiments.ciod_recipe_search import density
from experiments.ciod_recipe_search.supervisor import Campaign


GPUS = ["GPU-zero", "GPU-one"]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return {"path": str(path), "sha256": density.digest(path)}


def evidence(root):
    source = root / "source"
    for relative in ("src/graduate/model.py", "experiments/ciod_recipe_search/worker.py",
                     "experiments/ciod_recipe_search/phases.py"):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# qualified scientific source\n")
    plan = {"schema": "ciod_full_event_colocation_v1", "physical_gpu": GPUS[0],
            "source": {"files": density.scientific_hashes(source)}}
    comparison = {"status": "passed", "correctness_passed": True,
                  "resources_passed": True, "total_completion_time_improved": True,
                  "parent_preserved": True, "serial_pair_seconds": 200,
                  "concurrent_pair_seconds": 180}
    admission = {"schema": "ciod_density_admission_v1", "status": "passed",
                 "max_workers_per_gpu": 2, "max_active_workers": 3,
                 "physical_gpu_uuids": GPUS, "per_worker_host_budget_bytes": 36_000_000_000,
                 "host_reserve_bytes": 32_000_000_000, "disk_reserve_bytes": 400_000_000_000,
                 "required_disk_free_bytes": 500_000_000_000,
                 "host_budget_basis": "Fixture worst-case full pool plus resident model and runtime",
                 "full_check": write(root / "COMPARISON.json", comparison),
                 "qualified_plan": write(root / "PLAN.json", plan)}
    audit = {"status": "passed", "full_check_sha256": admission["full_check"]["sha256"],
             "qualified_plan_sha256": admission["qualified_plan"]["sha256"]}
    admission["independent_audit"] = write(root / "AUDIT.json", audit)
    path = root / "ADMISSION.json"
    write(path, admission)
    return source, path, admission


class DensityEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source, self.path, self.admission = evidence(self.root)

    def load(self):
        return density.load_admission(self.path, source=self.source, gpus=GPUS)

    def test_passed_evidence_binds_current_scientific_source(self):
        result = self.load()
        self.assertEqual(result["max_active_workers"], 3)
        self.assertEqual(result["scientific_source_hashes"], density.scientific_hashes(self.source))
        # Production scheduling changes require CPU review, not another
        # scientific replay; worker/phase changes do require native qualification.
        (self.source / "experiments/ciod_recipe_search/supervisor.py").write_text("# new scheduler\n")
        self.load()
        (self.source / "experiments/ciod_recipe_search/phases.py").write_text("# changed phase behavior\n")
        with self.assertRaisesRegex(ValueError, "Scientific source"):
            self.load()

    def test_added_scientific_file_cannot_hide_from_source_binding(self):
        extra = self.source / "src/graduate/extra.py"
        extra.write_text("# unqualified addition\n")
        with self.assertRaisesRegex(ValueError, "Scientific source"):
            self.load()

    def test_changed_evidence_digest_is_rejected(self):
        (self.root / "COMPARISON.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "digest"):
            self.load()

    def test_failed_full_check_is_rejected_even_with_matching_audit(self):
        path = self.root / "COMPARISON.json"
        comparison = json.loads(path.read_text())
        comparison["total_completion_time_improved"] = False
        self.admission["full_check"] = write(path, comparison)
        audit = {"status": "passed", "full_check_sha256": density.digest(path),
                 "qualified_plan_sha256": self.admission["qualified_plan"]["sha256"]}
        self.admission["independent_audit"] = write(self.root / "AUDIT.json", audit)
        write(self.path, self.admission)
        with self.assertRaisesRegex(ValueError, "Full-event"):
            self.load()

    def test_unrelated_or_failed_independent_audit_is_rejected(self):
        for mutation in ({"status": "failed"}, {"full_check_sha256": "wrong"},
                         {"qualified_plan_sha256": "wrong"}):
            with self.subTest(mutation=mutation):
                audit = {"status": "passed", "full_check_sha256": self.admission["full_check"]["sha256"],
                         "qualified_plan_sha256": self.admission["qualified_plan"]["sha256"], **mutation}
                self.admission["independent_audit"] = write(self.root / "AUDIT.json", audit)
                write(self.path, self.admission)
                with self.assertRaisesRegex(ValueError, "Independent audit"):
                    self.load()

    def test_caps_reserves_and_gpu_identity_cannot_be_relaxed(self):
        for mutation in ({"max_workers_per_gpu": 3}, {"max_active_workers": 5},
                         {"host_reserve_bytes": 31_999_999_999},
                         {"disk_reserve_bytes": 399_999_999_999},
                         {"required_disk_free_bytes": 400_000_000_000},
                         {"physical_gpu_uuids": GPUS[::-1]}, {"host_budget_basis": ""}):
            with self.subTest(mutation=mutation):
                write(self.path, {**self.admission, **mutation})
                with self.assertRaises(ValueError):
                    self.load()

    def test_four_workers_require_a_separate_explicit_cap(self):
        write(self.path, {**self.admission, "max_active_workers": 4})
        result = self.load()
        self.assertEqual(density.host_requirement(result, new_workers=4)["required_bytes"],
                         176_000_000_000)


class DensityResourceTests(unittest.TestCase):
    def test_balance_keeps_heavy_queue_order_and_counts_a0(self):
        active = [GPUS[0]]  # existing A0 E5 continuation
        assignments = [("A0", GPUS[0])]
        pending = ["A2", "A5", "A3", "A4", "A1", "A6"]
        while (gpu := density.next_gpu(GPUS, active, per_gpu=2, maximum=3)) is not None:
            assignments.append((pending.pop(0), gpu))
            active.append(gpu)
        self.assertEqual(assignments, [("A0", GPUS[0]), ("A2", GPUS[1]), ("A5", GPUS[0])])
        self.assertEqual(pending, ["A3", "A4", "A1", "A6"])
        self.assertIsNone(density.next_gpu(GPUS, [*GPUS], per_gpu=1))
        self.assertEqual(density.next_gpu(GPUS, active, per_gpu=2, maximum=4), GPUS[1])

    def test_host_guard_credits_only_bounded_anonymous_memory(self):
        admission = {"per_worker_host_budget_bytes": 36, "host_reserve_bytes": 32}
        result = density.host_requirement(admission, [9, 100], new_workers=1)
        self.assertEqual(result["resident_anonymous_credit_bytes"], 45)
        self.assertEqual(result["required_bytes"], 95)
        # With no reliable anonymous measurement, reserve the entire pool again.
        self.assertEqual(density.host_requirement(admission, [0, 0], new_workers=1)["required_bytes"], 140)

    def test_mapped_file_rss_is_not_anonymous_credit(self):
        process = SimpleNamespace(pid=123, children=lambda **kwargs: [])
        with patch("psutil.Process", return_value=process), patch.object(Path, "read_text", return_value=(
                "Rss: 90000000 kB\nPss_File: 80000000 kB\nPss_Anon: 100 kB\n")):
            self.assertEqual(density.anonymous_pss(123), 102400)

    def test_both_engineering_supplements_survive_without_schema_assumptions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write(root / "qualification/COLOCATION.json", {"temporary_adam_steps": 16})
            write(root / "qualification/FULL_COLOCATION.json", {"work": {"adam": 512}, "status": "failed"})
            rows = density.qualification_supplements(root)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]["record"]["status"], "failed")

    def test_orphan_group_gets_sigkill_even_when_parent_already_exited(self):
        process = Mock(pid=123, poll=Mock(return_value=1))
        alive = [True]

        def killpg(pid, sent_signal):
            self.assertEqual(pid, 123)
            if not alive[0]:
                raise ProcessLookupError
            if sent_signal == signal.SIGKILL:
                alive[0] = False

        with patch("os.killpg", side_effect=killpg) as kill, patch("time.sleep"):
            density.reap_process_group(process, deadline=0)
        self.assertIn(call(123, signal.SIGKILL), kill.call_args_list)
        process.wait.assert_called_once_with(timeout=30)

    def test_group_surviving_sigkill_fails_closed(self):
        process = Mock(pid=123, poll=Mock(return_value=1))
        with patch("os.killpg"), patch("time.sleep"), patch("time.monotonic", side_effect=[1, 2, 40]):
            with self.assertRaisesRegex(RuntimeError, "lease retained"):
                density.reap_process_group(process, deadline=0)
        process.wait.assert_not_called()


class DensityCampaignTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.env = patch.dict(os.environ, {"CIOD_EXECUTION_COMMIT": "fixture"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.settings = {"max_active_workers": 3, "max_workers_per_gpu": 2,
                         "per_worker_host_budget_bytes": 36_000_000_000,
                         "host_reserve_bytes": 32_000_000_000,
                         "disk_reserve_bytes": 400_000_000_000,
                         "required_disk_free_bytes": 500_000_000_000}

    def campaign(self, enabled=True, *, quiet_probes=False):
        with patch.object(density, "load_admission", return_value=deepcopy(self.settings)):
            return Campaign(self.root, GPUS, 400_000_000_000, 100_000_000_000,
                            density_admission="fixture" if enabled else None,
                            quiet_probes=quiet_probes)

    def test_default_worker_has_no_phase_or_density_flags(self):
        campaign = self.campaign(False)
        process = Mock(pid=12345)
        with patch.object(campaign, "admission"), patch("subprocess.Popen", return_value=process) as launch:
            campaign.start("A0", GPUS[0], "train", "A0.toml", trial="A0", resume="E5")
        command = launch.call_args.args[0]
        self.assertNotIn("--phase-directory", command)
        self.assertEqual(command[command.index("--resume") + 1], "E5")
        campaign.active["A0"][1].close()

    def test_density_flags_keep_e5_resume_and_physical_gpu(self):
        campaign = self.campaign()
        process = Mock(pid=12345)
        with patch.object(campaign, "admission"), patch.object(campaign, "host_admission", return_value={"passed": True}), \
                patch("subprocess.Popen", return_value=process) as launch, patch.object(campaign, "wait_for_bootstrap"):
            campaign.start("A0", GPUS[0], "train", "A0.toml", trial="A0", resume="E5")
        command = launch.call_args.args[0]
        self.assertEqual(command[command.index("--training-slots") + 1], "2")
        self.assertEqual(command[command.index("--resume") + 1], "E5")
        self.assertNotIn("--fork", command)
        self.assertEqual(launch.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], GPUS[0])
        self.assertTrue(launch.call_args.kwargs["start_new_session"])
        campaign.active["A0"][1].close()

    def test_quiet_probes_use_one_slot_without_a_positive_density_admission(self):
        campaign = self.campaign(False, quiet_probes=True)
        process = Mock(pid=12345)
        with patch.object(campaign, "admission"), patch.object(campaign, "host_admission") as host, \
                patch("subprocess.Popen", return_value=process) as launch, patch.object(campaign, "wait_for_bootstrap"):
            campaign.start("A0", GPUS[0], "train", "A0.toml", trial="A0", resume="E5")
        command = launch.call_args.args[0]
        self.assertEqual(command[command.index("--training-slots") + 1], "1")
        self.assertEqual(command[command.index("--phase-directory") + 1], str(self.root / "quiet-phases"))
        self.assertEqual(command[command.index("--resume") + 1], "E5")
        self.assertIsNone(campaign.density)
        self.assertTrue(campaign.coordinated)
        self.assertNotIn("density_admission", campaign.status)
        self.assertEqual(campaign.status["phase_coordination"]["max_active_workers"], 2)
        host.assert_not_called()
        campaign.active["A0"][1].close()

    def test_quiet_and_density_modes_are_explicitly_distinct(self):
        with self.assertRaisesRegex(ValueError, "Choose density"):
            self.campaign(True, quiet_probes=True)

    def test_quiet_mode_maintenance_blocks_probes_with_capacity_one(self):
        campaign = self.campaign(False, quiet_probes=True)
        probe = campaign.coordinator("probe", GPUS[1])
        self.assertEqual(probe.capacity, 1)
        with patch.object(campaign, "poll"):
            with campaign.maintenance():
                request = probe.request("serving")
                with probe.locked_state(write=False) as state:
                    self.assertEqual([row["gpu"] for row in state["active"].values()], ["cpu"])
                    self.assertEqual(state["waiting"][0]["token"], request["token"])
            with probe.locked_state(write=False) as state:
                self.assertIn(request["token"], state["active"])
        probe.release(request, entered=True)

    def test_quiet_mode_stops_and_reaps_entire_groups_before_lease_cleanup(self):
        campaign = self.campaign(False, quiet_probes=True)
        process, log, coordinator = Mock(pid=123), Mock(), Mock()
        campaign.active["A0"] = (process, log, GPUS[0], self.root / "receipt.json", 0)
        campaign.phase_workers["A0"] = "A0"
        with patch("os.killpg") as kill, patch.object(density, "reap_process_group") as reap, \
                patch.object(campaign, "coordinator", return_value=coordinator):
            campaign.stop_own_jobs()
        kill.assert_called_once_with(123, signal.SIGTERM)
        self.assertEqual(reap.call_args.args, (process,))
        coordinator.release_stopped_worker.assert_called_once_with("A0", 123, process_group=123)
        log.close.assert_called_once()

    def test_bootstrap_waits_for_quiet_probe_then_releases_on_request_not_grant(self):
        campaign = self.campaign(False, quiet_probes=True)
        old_probe = campaign.coordinator("old-probe", GPUS[1])
        old_request = old_probe.request("serving")
        next_probe = campaign.coordinator("next-probe", GPUS[1])
        child = campaign.coordinator("A0", GPUS[0])
        process = Mock(pid=12345, poll=Mock(return_value=None))
        requests, polls = {}, []

        def spawn(*args, **kwargs):
            with child.locked_state(write=False) as state:
                self.assertEqual([row["gpu"] for row in state["active"].values()], ["cpu"])
            # A new quiet probe queues while the child's checkpoint CPU read is
            # protected. Its position deliberately precedes the child's request.
            requests["probe"] = next_probe.request("serving")
            return process

        def poll():
            polls.append(True)
            if len(polls) == 1:
                launch.assert_not_called()
                old_probe.release(old_request, entered=True)
            else:
                with child.locked_state(write=False) as state:
                    self.assertEqual([row["gpu"] for row in state["active"].values()], ["cpu"])
                with patch("os.getpid", return_value=12345), patch("os.getpgrp", return_value=12345):
                    requests["child"] = child.request("training")

        with patch.object(campaign, "admission"), patch("subprocess.Popen", side_effect=spawn) as launch, \
                patch.object(campaign, "poll", side_effect=poll), patch("time.sleep"):
            campaign.start("A0", GPUS[0], "train", "A0.toml", trial="A0", resume="E5")
        with child.locked_state(write=False) as state:
            self.assertIn(requests["probe"]["token"], state["active"])
            self.assertEqual(state["waiting"][0]["token"], requests["child"]["token"])
        # start returned although the first child request was never granted.
        next_probe.release(requests["probe"], entered=True)
        child.release(requests["child"], entered=True)
        campaign.active["A0"][1].close()

    def test_bootstrap_accepts_first_request_already_released_before_poll(self):
        campaign = self.campaign(False, quiet_probes=True)
        child = campaign.coordinator("A0", GPUS[0])
        process = Mock(pid=12345, poll=Mock(return_value=None))

        def spawn(*args, **kwargs):
            with patch("os.getpid", return_value=12345), patch("os.getpgrp", return_value=12345):
                request = child.request("training")
            child.release(request, entered=True)
            return process

        with patch.object(campaign, "admission"), patch.object(campaign, "poll"), \
                patch("subprocess.Popen", side_effect=spawn):
            campaign.start("A0", GPUS[0], "train", "A0.toml", trial="A0", resume="E5")
        with child.locked_state(write=False) as state:
            self.assertEqual(state["active"], {})
        campaign.active["A0"][1].close()

    def test_bootstrap_ignores_old_matching_pid_request_and_times_out(self):
        campaign = self.campaign(False, quiet_probes=True)
        campaign.job_timeout = 0
        child = campaign.coordinator("A0", GPUS[0])
        with patch("os.getpid", return_value=12345), patch("os.getpgrp", return_value=12345):
            stale = child.request("training")
        child.release(stale, entered=True)
        process = Mock(pid=12345, poll=Mock(return_value=None))
        with patch.object(campaign, "admission"), patch.object(campaign, "poll"), \
                patch("subprocess.Popen", return_value=process):
            with self.assertRaisesRegex(TimeoutError, "first phase"):
                campaign.start("A0", GPUS[0], "train", "A0.toml", trial="A0", resume="E5")
        with child.locked_state(write=False) as state:
            self.assertTrue(next(iter(state["active"].values()))["failed"])
        campaign.active["A0"][1].close()

    def test_bootstrap_child_failure_preserves_receipt_and_blocks_cpu_lease(self):
        campaign = self.campaign(False, quiet_probes=True)
        process = Mock(pid=12345, poll=Mock(return_value=7))
        with patch.object(campaign, "admission"), patch("subprocess.Popen", return_value=process), \
                patch("os.kill", side_effect=ProcessLookupError), patch("os.killpg", side_effect=ProcessLookupError):
            with self.assertRaisesRegex(RuntimeError, "exited before"):
                campaign.start("A0", GPUS[0], "train", "A0.toml", trial="A0", resume="E5")
        receipt = json.loads((self.root / "jobs/A0/receipt.json").read_text())
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["exit_code"], 7)
        self.assertEqual(campaign.status["failed_jobs"], ["A0"])
        self.assertEqual(campaign.active, {})
        with campaign.coordinator("audit", "cpu").locked_state(write=False) as state:
            self.assertTrue(next(iter(state["active"].values()))["failed"])

    def test_headroom_change_during_bootstrap_wait_defers_without_failed_lease(self):
        campaign = self.campaign()
        campaign.active["A0"] = (Mock(pid=123), Mock(), GPUS[0], self.root / "r.json", 0)
        with patch.object(campaign, "admission"), patch.object(campaign, "poll"), \
                patch.object(campaign, "host_admission", side_effect=[{"passed": True}, {"passed": False}]), \
                patch("subprocess.Popen") as launch:
            with self.assertRaises(density.AdmissionDeferred):
                campaign.start("A2", GPUS[1], "train", "A2.toml", trial="A2", fork="E4")
        launch.assert_not_called()
        with campaign.coordinator("audit", "cpu").locked_state(write=False) as state:
            self.assertEqual(state["active"], {})
            self.assertEqual(state["waiting"], [])
        self.assertIn("A0", campaign.active)

    def test_insufficient_launch_headroom_defers_without_killing_active_jobs(self):
        campaign = self.campaign()
        campaign.active["A0"] = (Mock(pid=123), Mock(), GPUS[0], self.root / "r.json", 0)
        with patch.object(campaign, "admission"), patch.object(campaign, "host_admission", return_value={"passed": False}), \
                patch("subprocess.Popen") as launch:
            with self.assertRaises(density.AdmissionDeferred):
                campaign.start("A2", GPUS[1], "train", "A2.toml", trial="A2", fork="E4")
        launch.assert_not_called()
        self.assertIn("A0", campaign.active)
        self.assertFalse((self.root / "jobs/A2/receipt.json").exists())

    def test_fresh_host_and_storage_admission_not_replaced_by_old_receipt(self):
        campaign = self.campaign()
        with patch("shutil.disk_usage", return_value=SimpleNamespace(free=600_000_000_000)), \
                patch.object(density, "host_available", return_value=139_000_000_000):
            with self.assertRaisesRegex(RuntimeError, "Host memory"):
                campaign.admission(initial=True)
        with patch("shutil.disk_usage", return_value=SimpleNamespace(free=499_000_000_000)):
            with self.assertRaisesRegex(RuntimeError, "Storage"):
                campaign.admission(launching=True)

    def test_cpu_maintenance_excludes_quiet_probe_and_polls_while_waiting(self):
        campaign = self.campaign()
        probe = campaign.coordinator("probe", GPUS[0])
        request = probe.request("serving")
        after = campaign.coordinator("after", GPUS[1])
        calls = []

        def poll():
            calls.append(True)
            if len(calls) == 1:
                probe.release(request, entered=True)

        with patch.object(campaign, "poll", side_effect=poll):
            with campaign.maintenance():
                following = after.request("serving")
                with after.locked_state(write=False) as state:
                    self.assertEqual([row["gpu"] for row in state["active"].values()], ["cpu"])
                    self.assertEqual(state["waiting"][0]["token"], following["token"])
        self.assertTrue(calls)
        with after.locked_state(write=False) as state:
            self.assertIn(following["token"], state["active"])
        after.release(following, entered=True)

    def test_live_child_group_never_loses_failed_worker_lease(self):
        campaign = self.campaign()
        failed = campaign.coordinator("A0", GPUS[0])
        with patch("os.getpid", return_value=123), patch("os.getpgrp", return_value=123):
            request = failed.request("training")
        failed.release(request, entered=True, error=RuntimeError("fixture failure"))
        receipt = self.root / "receipt.json"
        write(receipt, {"status": "failed"})
        campaign.active["A0"] = (Mock(pid=123, poll=Mock(return_value=1)), Mock(), GPUS[0], receipt, 0)
        campaign.phase_workers["A0"] = "A0"
        with patch.object(campaign, "admission"), patch("os.kill", side_effect=ProcessLookupError), \
                patch("os.killpg", return_value=None), patch("psutil.Process", side_effect=psutil.NoSuchProcess(123)):
            campaign.poll()
            self.assertIn("A0", campaign.active)
            self.assertIn("A0", campaign.group_exit_deadlines)
            campaign.group_exit_deadlines["A0"] = 0
            with self.assertRaisesRegex(RuntimeError, "still alive"):
                campaign.poll()
        with failed.locked_state(write=False) as state:
            self.assertIn(request["token"], state["active"])
        with patch.object(campaign, "admission"), patch("os.kill", side_effect=ProcessLookupError), \
                patch("os.killpg", side_effect=ProcessLookupError):
            campaign.poll()
        with failed.locked_state(write=False) as state:
            self.assertEqual(state["active"], {})
        self.assertEqual(campaign.status["failed_jobs"], ["A0"])

    def test_completed_parent_waits_for_child_exit_then_releases_normally(self):
        campaign = self.campaign()
        receipt = self.root / "receipt.json"
        write(receipt, {"status": "completed"})
        campaign.active["A0"] = (Mock(pid=123, poll=Mock(return_value=0)), Mock(), GPUS[0], receipt, 0)
        campaign.phase_workers["A0"] = "A0"
        with patch.object(campaign, "admission"), patch("os.kill", side_effect=ProcessLookupError), \
                patch("os.killpg", return_value=None), patch("psutil.Process", side_effect=psutil.NoSuchProcess(123)):
            campaign.poll()
        self.assertEqual(campaign.status["completed_jobs"], [])
        self.assertEqual(campaign.status["awaiting_process_group_exit"], ["A0"])
        with patch.object(campaign, "admission"), patch("os.kill", side_effect=ProcessLookupError), \
                patch("os.killpg", side_effect=ProcessLookupError):
            campaign.poll()
        self.assertEqual(campaign.status["completed_jobs"], ["A0"])
        self.assertEqual(campaign.status["awaiting_process_group_exit"], [])


if __name__ == "__main__":
    unittest.main()

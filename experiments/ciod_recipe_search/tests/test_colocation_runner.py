"""CPU-only subprocess fixtures for the four-clone qualification supervisor."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.ciod_recipe_search import run_colocation


class DisposableProcess:
    def __init__(self, harness, command, **options):
        self.harness = harness
        self.command = command
        self.options = options
        self.output = Path(command[command.index('--output') + 1])
        self.name = self.output.name
        self.pid = 1000 + len(harness.processes)
        self.returncode = None
        self.wait_calls = []
        self.output.mkdir()
        harness.processes.append(self)
        if self.name == 'concurrent-a':
            (self.output / 'READY.json').write_text('{}')

    def poll(self):
        if self.returncode is not None:
            return self.returncode
        if self.name == self.harness.failed_worker:
            self.returncode = 7
        elif self.harness.hang_serial and self.name == 'serial-a':
            return None
        elif self.name.startswith('serial-'):
            self.returncode = 0
        elif (self.output.parent / 'RELEASE.json').exists():
            self.returncode = 0
        return self.returncode

    def wait(self, timeout):
        self.wait_calls.append(timeout)
        if self.harness.refuse_cleanup:
            raise subprocess.TimeoutExpired(self.command, timeout)
        return self.returncode


class RunnerHarness:
    def __init__(self, root):
        self.root = root
        self.processes = []
        self.commands = []
        self.signals = []
        self.clock = 100.0
        self.failed_worker = None
        self.hang_serial = False
        self.hang_barrier = False
        self.refuse_cleanup = False
        self.comparison_status = 'passed'
        self.comparison_exit = 0
        self.write_comparison = True
        self.saw_waiting_pair = False

    def sleep(self, seconds):
        self.clock += 1000 if self.hang_serial or self.hang_barrier else seconds
        pair = [process for process in self.processes if process.name.startswith('concurrent-')]
        if len(pair) == 2 and not (self.root / 'RELEASE.json').exists():
            self.saw_waiting_pair = True
            if not self.hang_barrier:
                (pair[1].output / 'READY.json').write_text('{}')

    def command(self, command, **options):
        self.commands.append((command, options))
        if 'prepare' in command:
            Path(command[command.index('--output') + 1]).write_text('{}')
            return SimpleNamespace(returncode=0)
        if 'compare' in command:
            if self.write_comparison:
                Path(command[command.index('--output') + 1]).write_text(
                    json.dumps({'status': self.comparison_status}))
            return SimpleNamespace(returncode=self.comparison_exit)
        raise AssertionError(f'Unexpected command: {command}')

    def kill(self, pid, number):
        self.signals.append((pid, number))
        if not self.refuse_cleanup:
            next(process for process in self.processes if process.pid == pid).returncode = -number

    def run(self):
        original_read = Path.read_text

        def read_text(path, *args, **kwargs):
            if path == Path('/proc/meminfo'):
                return 'MemAvailable: 200000000 kB\n'
            return original_read(path, *args, **kwargs)

        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {'CIOD_EXECUTION_COMMIT': 'reviewed-source'}))
            stack.enter_context(patch.object(Path, 'read_text', read_text))
            stack.enter_context(patch.object(run_colocation.shutil, 'disk_usage', return_value=SimpleNamespace(free=10**12)))
            stack.enter_context(patch.object(run_colocation.subprocess, 'check_output', return_value=''))
            stack.enter_context(patch.object(run_colocation.subprocess, 'run', side_effect=self.command))
            stack.enter_context(patch.object(run_colocation.subprocess, 'Popen', side_effect=lambda *args, **kwargs: DisposableProcess(self, *args, **kwargs)))
            stack.enter_context(patch.object(run_colocation.os, 'killpg', side_effect=self.kill))
            stack.enter_context(patch.object(run_colocation.time, 'monotonic', side_effect=lambda: self.clock))
            stack.enter_context(patch.object(run_colocation.time, 'time', side_effect=lambda: 1_800_000_000 + self.clock))
            stack.enter_context(patch.object(run_colocation.time, 'sleep', side_effect=self.sleep))
            run_colocation.run(self.root, Path('/sealed/A0.toml'), Path('/parent/E4'), 'GPU-fixture')

    def receipt(self):
        return json.loads((self.root / 'RUN.json').read_text())


class ColocationRunnerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='ciod-runner-')
        self.addCleanup(temporary.cleanup)
        self.harness = RunnerHarness(Path(temporary.name) / 'attempt')

    def test_commands_use_one_plan_and_real_two_worker_barrier(self):
        harness = self.harness
        harness.run()
        self.assertEqual([worker.name for worker in harness.processes],
                         ['serial-a', 'serial-b', 'concurrent-a', 'concurrent-b'])
        self.assertTrue(harness.saw_waiting_pair)
        for index, worker in enumerate(harness.processes):
            self.assertEqual(worker.command[:3], [run_colocation.sys.executable, '-m',
                                                  'experiments.ciod_recipe_search.colocation'])
            self.assertEqual(worker.command[3], 'worker')
            self.assertEqual(worker.command[worker.command.index('--plan') + 1], str(harness.root / 'PLAN.json'))
            self.assertEqual(worker.command[worker.command.index('--training-slots') + 1], '1' if index < 2 else '2')
            self.assertEqual(worker.options['env']['CUDA_VISIBLE_DEVICES'], 'GPU-fixture')
            self.assertTrue(worker.options['start_new_session'])
            self.assertEqual('--start-file' in worker.command, index >= 2)
            self.assertTrue(worker.options['stdout'].closed)
        prepare = harness.commands[0][0]
        self.assertEqual(prepare[prepare.index('--config') + 1], '/sealed/A0.toml')
        self.assertEqual(prepare[prepare.index('--checkpoint') + 1], '/parent/E4')
        comparison = harness.commands[-1][0]
        self.assertEqual(comparison[comparison.index('--gpu-reserve-mib') + 1], '8192')
        self.assertEqual(comparison[comparison.index('--host-reserve-bytes') + 1], '32000000000')
        receipt = harness.receipt()
        self.assertTrue(receipt['higher_density_admitted'])
        self.assertEqual(receipt['work_budget'], {'presentations': 32, 'temporary_adam_steps': 16,
                                                 'startup_forwards': 8, 'startup_backwards': 8, 'generations': 0})
        self.assertEqual(receipt['cleanup_errors'], [])

    def test_serial_failure_stops_before_any_following_clone(self):
        self.harness.failed_worker = 'serial-a'
        with self.assertRaisesRegex(RuntimeError, 'serial-a failed with exit 7'):
            self.harness.run()
        self.assertEqual(len(self.harness.processes), 1)
        self.assertEqual(len(self.harness.commands), 1)
        self.assertEqual(self.harness.receipt()['status'], 'failed')

    def test_early_concurrent_exit_never_releases_training(self):
        self.harness.failed_worker = 'concurrent-b'
        with self.assertRaisesRegex(RuntimeError, 'exited before'):
            self.harness.run()
        self.assertFalse((self.harness.root / 'RELEASE.json').exists())
        self.assertIn((1002, signal.SIGTERM), self.harness.signals)
        self.assertEqual(len(self.harness.commands), 1)

    def test_startup_timeout_stops_both_owned_workers_and_retains_receipt(self):
        self.harness.hang_barrier = True
        with self.assertRaisesRegex(TimeoutError, 'ten-minute barrier'):
            self.harness.run()
        self.assertEqual(set(self.harness.signals), {(1002, signal.SIGTERM), (1003, signal.SIGTERM)})
        self.assertEqual(self.harness.receipt()['status'], 'failed')
        self.assertGreaterEqual(self.harness.receipt()['elapsed_seconds'], 600)
        self.assertFalse((self.harness.root / 'RELEASE.json').exists())

    def test_training_timeout_does_not_launch_additional_work(self):
        self.harness.hang_serial = True
        with self.assertRaisesRegex(TimeoutError, '15-minute qualification'):
            self.harness.run()
        self.assertEqual(len(self.harness.processes), 1)
        self.assertGreaterEqual(self.harness.receipt()['elapsed_seconds'], 900)

    def test_cleanup_failure_cannot_erase_original_failure_receipt(self):
        self.harness.hang_barrier = True
        self.harness.refuse_cleanup = True
        with self.assertRaisesRegex(TimeoutError, 'ten-minute barrier'):
            self.harness.run()
        receipt = self.harness.receipt()
        self.assertEqual(len(receipt['cleanup_errors']), 2)
        self.assertIn('ten-minute barrier', receipt['error'])
        self.assertEqual(set(self.harness.signals), {(1002, signal.SIGTERM), (1002, signal.SIGKILL),
                                                    (1003, signal.SIGTERM), (1003, signal.SIGKILL)})
        self.assertTrue(all(worker.options['stdout'].closed for worker in self.harness.processes))

    def test_negative_comparison_completes_without_density_admission(self):
        self.harness.comparison_status = 'failed'
        self.harness.comparison_exit = 1
        self.harness.run()
        self.assertEqual(self.harness.receipt()['status'], 'completed')
        self.assertFalse(self.harness.receipt()['higher_density_admitted'])

    def test_abnormal_comparison_exit_cannot_admit_a_saved_pass(self):
        self.harness.comparison_exit = 2
        with self.assertRaisesRegex(RuntimeError, 'exit status disagrees'):
            self.harness.run()
        self.assertEqual(self.harness.receipt()['status'], 'failed')
        self.assertNotIn('higher_density_admitted', self.harness.receipt())

    def test_missing_comparison_preserves_completed_worker_evidence(self):
        self.harness.write_comparison = False
        self.harness.comparison_exit = 2
        with self.assertRaisesRegex(RuntimeError, 'before its report'):
            self.harness.run()
        self.assertEqual(len(self.harness.receipt()['jobs']), 4)
        self.assertEqual(self.harness.receipt()['status'], 'failed')


if __name__ == '__main__':
    unittest.main()

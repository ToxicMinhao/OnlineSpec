"""CPU fixtures for complete-event timing, admission and failed-job evidence."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.ciod_recipe_search import full_colocation


def sample(*, gpu='GPU-fixture', free=9000, host=40_000_000_000):
    return {'epoch': 100.0, 'gpus': [{'uuid': gpu, 'total_mib': 81920, 'used_mib': 81920 - free}],
            'host_available_bytes': host}


class FullProcess:
    def __init__(self, fixture, command, **options):
        self.fixture, self.command, self.options = fixture, command, options
        self.name = command[command.index('--trial') + 1]
        self.pid = 2000 + len(fixture.processes)
        self.returncode = None
        self.finish = fixture.clock + 2
        fixture.processes.append(self)

    def poll(self):
        if self.returncode is None:
            if self.name == self.fixture.fail:
                self.returncode = 9
            elif not self.fixture.hang and self.fixture.clock >= self.finish:
                self.returncode = 0
        return self.returncode

    def wait(self, timeout):
        if self.fixture.refuse_cleanup:
            raise subprocess.TimeoutExpired(self.command, timeout)
        return self.returncode


class FullFixture:
    def __init__(self, root):
        self.root, self.clock = root, 100.0
        self.processes, self.signals, self.comparisons = [], [], []
        self.fail = None
        self.comparison_status = 'passed'
        self.hang = self.refuse_cleanup = False
        self.gpu_processes = ''
        self.host = 200_000_000_000
        self.disk = 800_000_000_000
        self.inputs = root.parent / 'inputs'
        self.inputs.mkdir(parents=True)
        self.parent = self.inputs / 'E4'
        self.parent.mkdir()
        for name in ('model.safetensors', 'recovery.pt', 'config.json'):
            (self.parent / name).write_bytes(b'retained E4 fixture')
        self.config = self.inputs / 'A0.toml'
        self.config.write_text('fixture = true\n')
        self.references = self.inputs / 'references.json'
        self.references.write_text('{}')
        self.baseline = self.inputs / 'baseline.json'
        self.baseline.write_text('{}')

    def compare(self, left, right, output):
        self.comparisons.append((left, right, output))
        return {'status': self.comparison_status}

    def sampler(self, path):
        thread = SimpleNamespace(ident=None)

        def start():
            thread.ident = 1
            path.write_text(json.dumps(sample()) + '\n')

        thread.start = start
        return SimpleNamespace(thread=thread, phase=None, errors=[], close=lambda: None)

    def sleep(self, duration):
        self.clock += 101 if self.hang else duration

    def kill(self, pid, number):
        self.signals.append((pid, number))
        if not self.refuse_cleanup:
            next(process for process in self.processes if process.pid == pid).returncode = -number

    def run(self):
        checks = SimpleNamespace(compare_observer=self.compare)
        full_checks = SimpleNamespace(compare_full_events=self.compare,
            audit_phase_log=lambda path, capacity: {'status': 'passed', 'failures': [],
                                                    'maximum_active_by_gpu': {'GPU-fixture': capacity}})
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {'CIOD_EXECUTION_COMMIT': 'reviewed-fixture'}))
            stack.enter_context(patch.dict(sys.modules, {
                'experiments.ciod_recipe_search.checks': checks,
                'experiments.ciod_recipe_search.full_colocation_checks': full_checks}))
            stack.enter_context(patch.object(full_colocation, 'source_binding', return_value={'fixture': True}))
            stack.enter_context(patch.object(full_colocation, 'ResourceSampler', side_effect=self.sampler))
            stack.enter_context(patch.object(full_colocation, 'host_available', side_effect=lambda: self.host))
            stack.enter_context(patch.object(full_colocation.shutil, 'disk_usage', side_effect=lambda path: SimpleNamespace(free=self.disk)))
            stack.enter_context(patch.object(full_colocation.subprocess, 'check_output', side_effect=lambda *args, **kwargs: self.gpu_processes))
            stack.enter_context(patch.object(full_colocation.subprocess, 'Popen', side_effect=lambda *args, **kwargs: FullProcess(self, *args, **kwargs)))
            stack.enter_context(patch.object(full_colocation.os, 'killpg', side_effect=self.kill))
            stack.enter_context(patch.object(full_colocation.time, 'monotonic', side_effect=lambda: self.clock))
            stack.enter_context(patch.object(full_colocation.time, 'time', side_effect=lambda: 1_800_000_000 + self.clock))
            stack.enter_context(patch.object(full_colocation.time, 'sleep', side_effect=self.sleep))
            full_colocation.run(self.root, self.config, self.parent, self.references,
                                'GPU-fixture', self.baseline, 100)

    def receipt(self):
        return json.loads((self.root / 'RUN.json').read_text())


class FullColocationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='ciod-full-colocation-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def resources(self, rows):
        path = self.root / 'resources.jsonl'
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        return full_colocation.summarize_resources(path, 'GPU-fixture')

    def test_decision_uses_complete_pair_time_not_training_speed(self):
        passed = [{'status': 'passed'}] * 4
        result = full_colocation.decision(100, 90, passed, {'passed': True})
        self.assertEqual(result['status'], 'passed')
        self.assertAlmostEqual(result['completion_time_reduction'], 0.1)
        self.assertFalse(result['training_speed_is_a_gate'])
        for seconds, checks, resources in ((100, passed, {'passed': True}),
                                           (105, passed, {'passed': True}),
                                           (90, [], {'passed': True}),
                                           (90, [{'status': 'failed'}], {'passed': True}),
                                           (90, passed, {'passed': False})):
            self.assertEqual(full_colocation.decision(100, seconds, checks, resources)['status'], 'not_admitted')

    def test_resource_minima_cover_all_phases(self):
        result = self.resources([sample(free=12000), sample(free=8192, host=32_000_000_000)])
        self.assertTrue(result['passed'])
        self.assertEqual(result['minimum_gpu_free_mib'], 8192)
        self.assertEqual(result['minimum_host_available_bytes'], 32_000_000_000)
        for rows in ([], [sample(free=8191)], [sample(host=31_999_999_999)],
                     [sample(), {'error': 'sampler failed'}]):
            self.assertFalse(self.resources(rows)['passed'])

    def test_missing_selected_gpu_in_any_sample_cannot_be_admitted(self):
        self.assertFalse(self.resources([sample(), sample(gpu='GPU-other')])['passed'])

    def test_sampler_shutdown_error_prevents_resource_admission(self):
        self.resources([sample()])
        result = full_colocation.summarize_resources(
            self.root / 'resources.jsonl', 'GPU-fixture', [{'error': 'sampler did not stop'}])
        self.assertFalse(result['passed'])
        self.assertEqual(result['sampling_errors'], [{'error': 'sampler did not stop'}])

    def test_full_pair_timing_includes_every_worker_and_uses_native_cli(self):
        fixture = FullFixture(self.root / 'attempt')
        fixture.run()
        receipt = fixture.receipt()
        self.assertEqual(receipt['serial_pair_seconds'], 4)
        self.assertEqual(receipt['concurrent_pair_seconds'], 2)
        self.assertTrue(receipt['higher_density_admitted'])
        self.assertEqual([process.name for process in fixture.processes],
                         ['serial-a', 'serial-b', 'concurrent-a', 'concurrent-b'])
        for index, process in enumerate(fixture.processes):
            command = process.command
            self.assertEqual(command[:4], [sys.executable, '-m', 'experiments.ciod_recipe_search.worker', 'train'])
            self.assertEqual(command[command.index('--events') + 1], '5')
            self.assertEqual(command[command.index('--fork') + 1], str(fixture.parent))
            self.assertEqual(command[command.index('--training-slots') + 1], '1' if index < 2 else '2')
            self.assertIn('--observe', command)
            self.assertNotIn('--observe-parent', command)
            self.assertEqual(process.options['env']['CUDA_VISIBLE_DEVICES'], 'GPU-fixture')
            self.assertTrue(process.options['start_new_session'])
            self.assertTrue(process.options['stdout'].closed)
        self.assertEqual(len(fixture.comparisons), 4)
        self.assertEqual(fixture.comparisons[0][1], fixture.baseline)
        self.assertEqual(receipt['work_budget']['temporary_adam_steps'], 512)
        self.assertEqual(receipt['work_budget']['training_presentations'], 1024)
        self.assertEqual(receipt['work_budget']['evaluation_generations'], 256)
        self.assertEqual(receipt['work_budget']['expected_feedback_generations'], 512)

    def test_busy_gpu_or_low_admission_resources_launch_no_worker(self):
        for setting, value in (('gpu_processes', 'GPU-other,1234,100'),
                               ('disk', 499_999_999_999), ('host', 121_999_999_999)):
            fixture = FullFixture(self.root / setting / 'attempt')
            setattr(fixture, setting, value)
            with self.assertRaisesRegex(RuntimeError, 'admission failed'):
                fixture.run()
            self.assertEqual(fixture.processes, [])
            self.assertEqual(fixture.receipt()['status'], 'failed')

    def test_first_failure_preserves_receipt_and_prevents_later_work(self):
        fixture = FullFixture(self.root / 'attempt')
        fixture.fail = 'serial-a'
        with self.assertRaisesRegex(RuntimeError, 'worker failed'):
            fixture.run()
        self.assertEqual(len(fixture.processes), 1)
        self.assertEqual(fixture.comparisons, [])
        self.assertEqual(fixture.receipt()['status'], 'failed')

    def test_serial_correctness_failure_prevents_concurrent_work(self):
        fixture = FullFixture(self.root / 'attempt')
        fixture.comparison_status = 'failed'
        with self.assertRaisesRegex(RuntimeError, 'Serial full-event correctness failed'):
            fixture.run()
        self.assertEqual([process.name for process in fixture.processes], ['serial-a', 'serial-b'])
        self.assertEqual(fixture.receipt()['serial_pair_seconds'], 4)
        self.assertEqual(fixture.receipt()['status'], 'failed')

    def test_pair_timeout_preserves_evidence_and_stops_owned_worker(self):
        fixture = FullFixture(self.root / 'attempt')
        fixture.hang = True
        with self.assertRaisesRegex(TimeoutError, 'elapsed bound'):
            fixture.run()
        self.assertEqual(len(fixture.processes), 1)
        self.assertEqual(fixture.signals, [(2000, signal.SIGTERM)])
        self.assertEqual(fixture.receipt()['status'], 'failed')

    def test_concurrent_failure_stops_other_owned_worker_without_comparison(self):
        fixture = FullFixture(self.root / 'attempt')
        fixture.fail = 'concurrent-b'
        with self.assertRaisesRegex(RuntimeError, 'worker failed'):
            fixture.run()
        self.assertEqual(len(fixture.processes), 4)
        self.assertEqual(fixture.signals, [(2002, signal.SIGTERM)])
        self.assertTrue(all('concurrent-' not in str(right) for _, right, _ in fixture.comparisons))
        self.assertEqual(fixture.receipt()['serial_pair_seconds'], 4)
        self.assertEqual(fixture.receipt()['status'], 'failed')

    def test_cleanup_timeout_does_not_erase_original_failure(self):
        fixture = FullFixture(self.root / 'attempt')
        fixture.hang = fixture.refuse_cleanup = True
        with self.assertRaisesRegex(TimeoutError, 'elapsed bound'):
            fixture.run()
        receipt = fixture.receipt()
        self.assertEqual(receipt['status'], 'failed')
        self.assertIn('elapsed bound', receipt['error'])
        self.assertEqual(len(receipt['cleanup_errors']), 1)
        self.assertEqual(fixture.signals, [(2000, signal.SIGTERM), (2000, signal.SIGKILL)])


if __name__ == '__main__':
    unittest.main()

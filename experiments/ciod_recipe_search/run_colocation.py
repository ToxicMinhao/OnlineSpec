"""Run the authorized four-clone check, preserving every attempt and its costs."""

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

from .colocation import read_json, write_json


def run(root, config, checkpoint, gpu):
    root.mkdir(parents=True, exist_ok=False)
    status = {'status': 'running', 'started_epoch': time.time(), 'physical_gpu': gpu,
              'execution_commit': os.environ['CIOD_EXECUTION_COMMIT'], 'jobs': [],
              'work_budget': {'presentations': 32, 'temporary_adam_steps': 16,
                              'startup_forwards': 8, 'startup_backwards': 8, 'generations': 0}}
    write_json(root / 'RUN.json', status)
    active = []
    module = [sys.executable, '-m', 'experiments.ciod_recipe_search.colocation']

    def wait_for(process, log, name, started):
        while process.poll() is None:
            if time.monotonic() - started > 900:
                os.killpg(process.pid, signal.SIGTERM)
                raise TimeoutError(f'{name} exceeded its 15-minute qualification limit')
            time.sleep(1)
        log.close()
        if process.returncode:
            raise RuntimeError(f'{name} failed with exit {process.returncode}; evidence retained')

    def launch(name, phase_directory, capacity, start_file=None):
        command = [*module, 'worker', '--plan', str(root / 'PLAN.json'),
                   '--output', str(root / name), '--phase-directory', str(phase_directory),
                   '--training-slots', str(capacity)]
        if start_file is not None:
            command += ['--start-file', str(start_file)]
        log = (root / f'{name}.log').open('w')
        process = subprocess.Popen(command, env={**os.environ, 'CUDA_VISIBLE_DEVICES': gpu},
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        started = time.monotonic()
        active.append((process, log, name, started))
        status['jobs'].append({'name': name, 'pid': process.pid, 'command': command,
                               'started_epoch': time.time()})
        write_json(root / 'RUN.json', status)
        return process, log, name, started

    try:
        free = shutil.disk_usage(root).free
        available = next(int(line.split()[1]) * 1024
                         for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))
        processes = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
             '--format=csv,noheader,nounits'], text=True).strip()
        status['admission'] = {'disk_free_bytes': free, 'host_available_bytes': available,
                               'active_gpu_processes': processes,
                               'required_disk_bytes': 430_000_000_000,
                               'required_host_bytes': 122_000_000_000}
        write_json(root / 'RUN.json', status)
        if processes or free < 430_000_000_000 or available < 122_000_000_000:
            raise RuntimeError('Quiet-GPU, 30GB temporary disk or two-worker host admission failed')
        subprocess.run([*module, 'prepare', '--config', str(config), '--checkpoint', str(checkpoint),
                        '--output', str(root / 'PLAN.json')], check=True)
        for name in ('serial-a', 'serial-b'):
            wait_for(*launch(name, root / 'serial-leases', 1))
        release = root / 'RELEASE.json'
        pair = [launch(name, root / 'concurrent-leases', 2, release)
                for name in ('concurrent-a', 'concurrent-b')]
        ready_deadline = time.monotonic() + 600
        while not all((root / job[2] / 'READY.json').exists() for job in pair):
            if any(job[0].poll() is not None for job in pair):
                raise RuntimeError('A concurrent worker exited before the shared training barrier')
            if time.monotonic() >= ready_deadline:
                raise TimeoutError('Concurrent startup exceeded the ten-minute barrier limit')
            time.sleep(0.5)
        write_json(release, {'start_epoch': time.time() + 2})
        for job in pair:
            wait_for(*job)
        comparison = subprocess.run(
            [*module, 'compare', '--serial', str(root / 'serial-a'), str(root / 'serial-b'),
             '--concurrent', str(root / 'concurrent-a'), str(root / 'concurrent-b'),
             '--output', str(root / 'COMPARISON.json'), '--gpu-reserve-mib', '8192',
             '--host-reserve-bytes', '32000000000'], check=False)
        if not (root / 'COMPARISON.json').exists():
            raise RuntimeError(f'Comparison failed before its report: exit {comparison.returncode}')
        result = read_json(root / 'COMPARISON.json')
        if (comparison.returncode == 0) != (result['status'] == 'passed'):
            raise RuntimeError('Comparison exit status disagrees with its saved admission decision')
        status.update(status='completed', comparison_status=result['status'],
                      higher_density_admitted=result['status'] == 'passed')
    except BaseException as error:
        status.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        # The bound applies only to these disposable workers, never the campaign.
        cleanup_errors = []
        try:
            for process, log, name, started in active:
                try:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait(timeout=30)
                except (OSError, subprocess.TimeoutExpired) as error:
                    cleanup_errors.append({'job': name, 'error': repr(error)})
                finally:
                    log.close()
        finally:
            status.update(ended_epoch=time.time(), elapsed_seconds=time.time() - status['started_epoch'],
                          cleanup_errors=cleanup_errors)
            write_json(root / 'RUN.json', status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--gpu', required=True)
    arguments = parser.parse_args()
    run(arguments.root, arguments.config, arguments.checkpoint, arguments.gpu)


if __name__ == '__main__':
    main()

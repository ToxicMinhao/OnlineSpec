"""Run the authorized curve, then its sealed paired remeasurement, on GPU0."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from graduate.storage import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    status_path = args.root / 'CAMPAIGN.json'
    if status_path.exists():
        raise FileExistsError('Retained campaign exists; diagnose and resume only its remaining work.')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise ValueError('This campaign is assigned to physical GPU0.')
    state = {'status': 'running', 'started_epoch': time.time(), 'pid': os.getpid(),
             'execution_commit': os.environ['CIOD_EXECUTION_COMMIT'], 'gpu': 0,
             'config': str(args.config), 'completed_phases': []}
    phases = [
        ('training_and_curve', 'runner', ['--config', str(args.config)]),
        ('selection', 'analysis', ['--require-complete']),
        ('paired_remeasurement', 'remeasure', ['--config', str(args.config), '--device', '0']),
        ('final_report', 'analysis', ['--require-complete']),
    ]
    logs = args.root / 'logs'
    logs.mkdir(exist_ok=True)
    try:
        for name, module, options in phases:
            command = [sys.executable, '-m', f'experiments.ciod_full_curve.{module}',
                       '--root', str(args.root), *options]
            state.update(phase=name, command=command, phase_started_epoch=time.time())
            write_json(status_path, state)
            with (logs / f'{name}.log').open('x') as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                state['worker_pid'] = process.pid
                while process.poll() is None:
                    state.update(updated_epoch=time.time(), elapsed_seconds=time.time() - state['started_epoch'])
                    write_json(status_path, state)
                    time.sleep(30)
            if process.returncode != 0:
                raise RuntimeError(f'{name} exited {process.returncode}; see retained phase log.')
            state['completed_phases'].append({
                'phase': name, 'elapsed_seconds': time.time() - state['phase_started_epoch']})
        state['status'] = 'completed'
    except BaseException as error:
        state.update(status='failed', error={'type': type(error).__name__, 'message': str(error)})
        raise
    finally:
        state.update(ended_epoch=time.time(), elapsed_seconds=time.time() - state['started_epoch'])
        write_json(status_path, state)


if __name__ == '__main__':
    main()

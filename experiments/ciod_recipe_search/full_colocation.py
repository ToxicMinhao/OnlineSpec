"""Compare four complete disposable E4-to-E5 workers, serial versus co-located.

The native online workflow owns collection, learning, predictor updates and the
quiet final probe. This controller changes scheduling only. Its two-worker time
includes every phase and lease wait; training speed is not an admission gate.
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

from .colocation import ResourceSampler, identity, read_json, source_binding, verify_identity, write_json


def host_available():
    return next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
                if line.startswith('MemAvailable:'))


def decision(serial_seconds, concurrent_seconds, comparisons, resources):
    correct = bool(comparisons) and all(row['status'] == 'passed' for row in comparisons)
    faster = concurrent_seconds < serial_seconds
    return {'status': 'passed' if correct and resources['passed'] and faster else 'not_admitted',
            'correctness_passed': correct, 'resources_passed': resources['passed'],
            'total_completion_time_improved': faster,
            'serial_pair_seconds': serial_seconds, 'concurrent_pair_seconds': concurrent_seconds,
            'completion_time_reduction': 1 - concurrent_seconds / serial_seconds,
            'training_speed_is_a_gate': False}


def summarize_resources(path, gpu, sampler_errors=()):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    errors = [row for row in rows if 'error' in row]
    valid = [row for row in rows if 'gpus' in row]
    missing = [row['epoch'] for row in valid if not any(item['uuid'] == gpu for item in row['gpus'])]
    devices = [item for row in valid for item in row['gpus'] if item['uuid'] == gpu]
    free_gpu = min((row['total_mib'] - row['used_mib'] for row in devices), default=0)
    free_host = min((row['host_available_bytes'] for row in valid), default=0)
    return {'passed': bool(devices) and not errors and not missing and not sampler_errors
                      and free_gpu >= 8192 and free_host >= 32_000_000_000,
            'sample_count': len(rows), 'sampling_errors': [*errors, *sampler_errors],
            'missing_gpu_sample_epochs': missing,
            'peak_gpu_used_mib': max((row['used_mib'] for row in devices), default=0),
            'peak_process_tree_rss_bytes': max((row.get('process_tree_rss_bytes', 0) for row in valid), default=0),
            'minimum_gpu_free_mib': free_gpu, 'minimum_host_available_bytes': free_host,
            'gpu_reserve_mib': 8192, 'host_reserve_bytes': 32_000_000_000}


def run(root, config, checkpoint, references, gpu, baseline_receipt, timeout):
    root.mkdir(parents=True, exist_ok=False)
    plan = {'schema': 'ciod_full_event_colocation_v1', 'created_epoch': time.time(),
            'configuration': identity(config), 'checkpoint': str(checkpoint),
            'parent_files': [identity(checkpoint / name) for name in
                             ('model.safetensors', 'recovery.pt', 'config.json')],
            'references': identity(references), 'baseline_receipt': str(baseline_receipt),
            'source': source_binding(), 'physical_gpu': gpu,
            'schedule': ['serial-a', 'serial-b', ['concurrent-a', 'concurrent-b']],
            'work_budget': {'eligible_feedback_responses': 512, 'training_presentations': 1024,
                            'temporary_adam_steps': 512, 'startup_forwards': 8, 'startup_backwards': 8,
                            'predictor_response_forwards': 512, 'evaluation_generations': 256,
                            'expected_feedback_generations': 512,
                            'feedback_attempt_rule': 'collect the sealed stream until128 eligible perclone; preserve/count ineligible attempts'},
            'criterion': 'exact scientific results and resources pass; shorter whole-pair wall time',
            'phase_policy': 'exclusive engine startup/probe, atomic shared collection, shared training, exclusive final evaluation',
            'temporary_disk_envelope_bytes': 100_000_000_000,
            'disk_reserve_bytes': 400_000_000_000, 'per_pair_timeout_seconds': timeout}
    write_json(root / 'PLAN.json', plan)
    status = {'status': 'running', 'started_epoch': time.time(), 'jobs': [],
              'execution_commit': os.environ['CIOD_EXECUTION_COMMIT'], 'work_budget': plan['work_budget']}
    write_json(root / 'RUN.json', status)
    active = []
    sampler = ResourceSampler(root / 'resources.jsonl')

    def launch(name, capacity, leases):
        destination = root / name
        destination.mkdir()
        command = [sys.executable, '-m', 'experiments.ciod_recipe_search.worker', 'train',
                   '--root', str(destination), '--config', str(config),
                   '--receipt', str(destination / 'receipt.json'), '--trial', name,
                   '--fork', str(checkpoint), '--events', '5', '--observe',
                   '--references', str(references), '--output-directory', str(destination / 'events'),
                   '--phase-directory', str(leases), '--training-slots', str(capacity)]
        log = (destination / 'console.log').open('w')
        process = subprocess.Popen(command, env={**os.environ, 'CUDA_VISIBLE_DEVICES': gpu},
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        active.append((process, log, name))
        status['jobs'].append({'name': name, 'pid': process.pid, 'command': command,
                               'started_epoch': time.time()})
        write_json(root / 'RUN.json', status)
        return process

    def wait(processes, started):
        while True:
            codes = [process.poll() for process in processes]
            if any(code is not None and code != 0 for code in codes):
                raise RuntimeError(f'A full-event worker failed: {codes}; preserve its receipt/log')
            if all(code is not None for code in codes):
                return
            if time.monotonic() - started > timeout:
                raise TimeoutError('Full-event pair exceeded its declared elapsed bound')
            if shutil.disk_usage(root).free < 400_000_000_000 or host_available() < 32_000_000_000:
                raise RuntimeError('Full-event resource reserve crossed; preserve partial workers')
            time.sleep(0.5)

    try:
        processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
                                             '--format=csv,noheader,nounits'], text=True).strip()
        free = shutil.disk_usage(root).free
        available = host_available()
        status['admission'] = {'gpu_processes': processes, 'disk_free_bytes': free,
                               'host_available_bytes': available, 'required_disk_bytes': 500_000_000_000,
                               'required_host_bytes': 122_000_000_000}
        write_json(root / 'RUN.json', status)
        if processes or free < 500_000_000_000 or available < 122_000_000_000:
            raise RuntimeError('Quiet GPUs or full-event memory/storage admission failed')
        sampler.thread.start()
        sampler.phase = 'serial-pair'
        started = time.monotonic()
        for name in ('serial-a', 'serial-b'):
            wait([launch(name, 1, root / 'serial-leases')], started)
        serial_seconds = time.monotonic() - started
        status['serial_pair_seconds'] = serial_seconds
        write_json(root / 'RUN.json', status)
        sampler.phase = 'serial-correctness-audit'
        from .checks import compare_observer
        from .full_colocation_checks import audit_phase_log, compare_full_events
        comparisons = [compare_observer(root / 'serial-a/receipt.json', baseline_receipt,
                                        root / 'ORIGINAL_PATH_PARITY.json'),
                       compare_full_events(root / 'serial-a/receipt.json', root / 'serial-b/receipt.json',
                                           root / 'COMPARE_serial-b.json')]
        if any(row['status'] != 'passed' for row in comparisons):
            raise RuntimeError('Serial full-event correctness failed before co-location; evidence retained')
        sampler.phase = 'concurrent-pair'
        started = time.monotonic()
        pair = [launch(name, 2, root / 'concurrent-leases') for name in ('concurrent-a', 'concurrent-b')]
        wait(pair, started)
        concurrent_seconds = time.monotonic() - started
        status['concurrent_pair_seconds'] = concurrent_seconds
        write_json(root / 'RUN.json', status)
        sampler.close()

        for name in ('concurrent-a', 'concurrent-b'):
            comparisons.append(compare_full_events(root / 'serial-a/receipt.json', root / name / 'receipt.json',
                                                    root / f'COMPARE_{name}.json'))
        phase_audits = [audit_phase_log(root / directory / 'phase_events.jsonl', capacity)
                        for directory, capacity in (('serial-leases', 1), ('concurrent-leases', 2))]
        if phase_audits[1]['maximum_active_by_gpu'].get(gpu, 0) != 2:
            phase_audits[1]['status'] = 'failed'
            phase_audits[1]['failures'].append({'reason': 'Concurrent pair never exercised two shared slots'})
        write_json(root / 'PHASE_AUDIT.json', phase_audits)
        comparisons.extend(phase_audits)
        resources = summarize_resources(root / 'resources.jsonl', gpu, sampler.errors)
        for item in plan['parent_files']:
            verify_identity(item, contents=True)
        result = {**decision(serial_seconds, concurrent_seconds, comparisons, resources),
                  'resources': resources, 'comparisons': comparisons, 'parent_preserved': True,
                  'sampling_limit': '0.5s resource samples may miss transients; native per-event peaks retained',
                  'scope': 'one complete A0 event perclone; production four-worker admission remains separate'}
        write_json(root / 'COMPARISON.json', result)
        status.update(status='completed', higher_density_admitted=result['status'] == 'passed',
                      comparison_status=result['status'])
    except BaseException as error:
        status.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        cleanup_errors = []
        try:
            for process, log, name in active:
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
            if sampler.thread.ident is not None:
                sampler.close()
        finally:
            status.update(ended_epoch=time.time(), elapsed_seconds=time.time() - status['started_epoch'],
                          sampler_errors=sampler.errors, cleanup_errors=cleanup_errors)
            write_json(root / 'RUN.json', status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'config', 'checkpoint', 'references', 'baseline-receipt'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--pair-timeout-seconds', type=int, default=7200)
    args = parser.parse_args()
    run(args.root, args.config, args.checkpoint, args.references, args.gpu,
        args.baseline_receipt, args.pair_timeout_seconds)


if __name__ == '__main__':
    main()

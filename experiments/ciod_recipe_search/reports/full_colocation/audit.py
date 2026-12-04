"""Independent, read-only CPU audit of four complete CIOD qualification events.

This file does not import Graduate or the experiment's comparison/report helpers.
Only the requested output directory is written; no tensors are copied or retired.
"""

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback


NAMES = ('serial-a', 'serial-b', 'concurrent-a', 'concurrent-b')


class Audit:
    def __init__(self):
        self.checks = []
        self.failures = []
        self.failure_count = 0
        self.counts = Counter()
        self.files = {}

    def file(self, path):
        path = Path(path).resolve()
        if str(path) not in self.files:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    digest.update(block)
            stat = path.stat()
            self.files[str(path)] = {'bytes': stat.st_size, 'sha256': digest.hexdigest()}
        return path

    def read(self, path):
        return json.loads(self.file(path).read_text())

    def lines(self, path):
        return [json.loads(line) for line in self.file(path).read_text().splitlines() if line.strip()]

    def fail(self, path, reason):
        self.failure_count += 1
        if len(self.failures) < 100:
            self.failures.append({'path': path, 'reason': reason})

    def require(self, name, condition):
        self.checks.append({'check': name, 'passed': bool(condition)})
        if not condition:
            self.fail(name, 'condition failed')

    def equal(self, left, right, path):
        """Independent recursive exact comparison with bounded failure output."""
        import torch
        if type(left) is not type(right):
            self.fail(path, f'type {type(left).__name__} != {type(right).__name__}')
        elif isinstance(left, torch.Tensor):
            self.counts['tensors'] += 1
            self.counts['tensor_coordinates'] += left.numel()
            if (left.device.type != 'cpu' or right.device.type != 'cpu'
                    or left.dtype != right.dtype or left.shape != right.shape
                    or not torch.equal(left, right)):
                self.fail(path, 'tensor device/dtype/shape/value mismatch')
        elif isinstance(left, dict):
            if left.keys() != right.keys():
                self.fail(path, 'dictionary key mismatch')
            for key in left.keys() & right.keys():
                self.equal(left[key], right[key], f'{path}/{key}')
        elif isinstance(left, (list, tuple)):
            if len(left) != len(right):
                self.fail(path, f'length {len(left)} != {len(right)}')
            for index, (a, b) in enumerate(zip(left, right)):
                self.equal(a, b, f'{path}/{index}')
        else:
            self.counts['scalars'] += 1
            if left != right:
                self.fail(path, f'value {str(left)[:100]} != {str(right)[:100]}')


def omit(value, names):
    return {key: item for key, item in value.items() if key not in names}


def canonical(value, aliases, ignored=()):
    """Remap only authenticated session IDs; timing exclusions are caller-owned."""
    if isinstance(value, dict):
        return {key: canonical(item, aliases, ignored) for key, item in value.items() if key not in ignored}
    if isinstance(value, (tuple, list)):
        return type(value)(canonical(item, aliases, ignored) for item in value)
    if isinstance(value, str):
        if value in aliases:
            return aliases[value]
        if value.startswith('["D'):
            parts = json.loads(value)
            if len(parts) == 2 and parts[1] in aliases:
                return json.dumps([parts[0], aliases[parts[1]]], separators=(',', ':'))
    return value


def load_job(audit, name, receipt_path):
    receipt = audit.read(receipt_path)
    audit.require(f'{name}.complete', receipt['status'] == 'completed')
    result = receipt['result']
    checkpoint = Path(result['final_draft'])
    event = audit.read(checkpoint.parent / 'result.json')
    training, recipe = event['training'], event['recipe']
    audit.equal({key: training[key] for key in ('responses', 'presentations', 'optimizer_steps',
                'cumulative_presentation', 'cumulative_optimizer_step', 'max_optimizer_steps_per_event')},
                {'responses': 128, 'presentations': 256, 'optimizer_steps': 128,
                 'cumulative_presentation': 1280, 'cumulative_optimizer_step': 640,
                 'max_optimizer_steps_per_event': None}, f'{name}.training_counts')
    audit.require(f'{name}.E5_from_E4', event['event'] == 5 and event['status'] == 'completed'
                  and recipe['starting_optimizer_steps'] == 512 and recipe['starting_presentations'] == 1024)
    audit.require(f'{name}.recipe', recipe['passes_per_event'] == 2
                  and recipe['learning_rate'] == 3e-4 and recipe['effective_learning_rates'] == [3e-4])
    startup = audit.read(event['training_startup_path'])
    audit.equal({key: startup[key] for key in ('forwards', 'backwards', 'optimizer_steps')},
                {'forwards': 2, 'backwards': 2, 'optimizer_steps': 0}, f'{name}.startup')
    collection = audit.read(event['collection_path'])
    outcomes = audit.read(collection['outcomes_path'])
    inputs = audit.read(Path(event['collection_path']).parent / 'inputs.json')
    audit.equal([row['request_id'] for row in outcomes],
                [row['record_id'] for row in inputs['requests'][:len(outcomes)]], f'{name}.sealed_order')
    audit.require(f'{name}.eligible_count', sum(row['training_eligible'] for row in outcomes) == 128)
    audit.require(f'{name}.unique_feedback', len({row['request_id'] for row in outcomes}) == len(outcomes))
    aliases, records = {}, []
    for row in outcomes:
        path = Path(row['generation_path'])
        response, generation = audit.read(path.parent / 'response.json'), audit.read(path)
        source = row['request_id']
        audit.require(f'{name}.{source}.identity', response['record_id'] == response['session_id'] + ':' + source
                      and response['metadata']['request_id'] == source and generation['request_id'] == source)
        audit.equal([response[key] for key in ('prompt_ids', 'response_ids', 'finish_reason')],
                    [generation[key] for key in ('prompt_ids', 'response_ids', 'finish_reason')],
                    f'{name}.{source}.canonical_binding')
        aliases[response['record_id']] = source
        records.append((row, response, generation))
    presentations = audit.lines(checkpoint.parent / 'presentations.jsonl')
    audit.require(f'{name}.presentation_count', len(presentations) == 256)
    eligible = Counter(response['record_id'] for row, response, _ in records if row['training_eligible'])
    for pass_index in (1, 2):
        rows = presentations[(pass_index - 1) * 128:pass_index * 128]
        audit.require(f'{name}.pass{pass_index}', Counter(row['record_id'] for row in rows) == eligible
                      and all(row['pass'] == pass_index for row in rows))
    for index, row in enumerate(presentations, 1):
        audit.require(f'{name}.presentation{index}', row['presentation'] == index
                      and row['cumulative_presentation'] == 1024 + index
                      and row['cumulative_optimizer_step'] == 512 + index // 2
                      and row.get('optimizer_step') == (index // 2 if index % 2 == 0 else None)
                      and math.isfinite(row['loss']))
    predictor = audit.read(event['predictor_training_path'])
    audit.require(f'{name}.predictor_P4_to_P5', predictor['predictor_used'] == 'P4'
                  and predictor['next_predictor_version'] == 'P5')
    for phase in ('before', 'after'):
        audit.require(f'{name}.{phase}_readout_work', predictor[phase + '_work']['response_forwards'] == 64)
    return {'name': name, 'receipt': receipt, 'result': result, 'checkpoint': checkpoint,
            'event': event, 'collection': collection, 'outcomes': outcomes, 'records': records,
            'aliases': aliases, 'presentations': presentations, 'predictor': predictor, 'startup': startup}


def scientific_state(state, aliases):
    result = dict(state)
    result['configuration'] = deepcopy(state['configuration'])
    result['configuration']['online'] = omit(result['configuration']['online'], {'output_dir', 'resume_from'})
    result['progress'] = canonical(state['progress'], aliases, {'published_draft', 'result_path', 'history_path'})
    result['predictor_history'] = canonical(state['predictor_history'], aliases, {'wall_seconds'})
    return result


def compare_checkpoint(audit, reference, candidate):
    import torch
    from safetensors import safe_open
    name = candidate['name']
    with safe_open(str(audit.file(reference['checkpoint'] / 'model.safetensors')), framework='pt', device='cpu') as left, \
            safe_open(str(audit.file(candidate['checkpoint'] / 'model.safetensors')), framework='pt', device='cpu') as right:
        audit.equal(left.keys(), right.keys(), f'{name}.draft_keys')
        for key in set(left.keys()) & set(right.keys()):
            audit.equal(left.get_tensor(key), right.get_tensor(key), f'{name}.draft.{key}')
    states = [torch.load(audit.file(job['checkpoint'] / 'recovery.pt'), map_location='cpu',
                         weights_only=True, mmap=True) for job in (reference, candidate)]
    audit.equal(scientific_state(states[0], reference['aliases']), scientific_state(states[1], candidate['aliases']),
                f'{name}.recovery')
    for job, state in zip((reference, candidate), states):
        audit.require(f"{job['name']}.Adam_counters", {int(item['step']) for item in state['optimizer']['state'].values()} == {640})
        audit.require(f"{job['name']}.empty_accumulation", state['accumulation'] == 0 and state['boundary'] == 'completed_event')
    del states


def compare_jobs(audit, reference, candidate):
    import torch
    name = candidate['name']
    compare_checkpoint(audit, reference, candidate)
    audit.equal(canonical(reference['presentations'], reference['aliases']),
                canonical(candidate['presentations'], candidate['aliases']), f'{name}.presentations')
    for filename in ('bindings.json', 'before.json', 'after.json', 'history.json'):
        values = [canonical(audit.read(job['checkpoint'].parent / 'predictor' / filename), job['aliases'],
                            {'wall_seconds'} if filename == 'history.json' else {'seconds', 'peak_cuda_bytes'})
                  for job in (reference, candidate)]
        audit.equal(*values, f'{name}.predictor.{filename}')
    audit.equal([row['request_id'] for row in reference['outcomes']],
                [row['request_id'] for row in candidate['outcomes']], f'{name}.feedback_order')
    for index, (left, right) in enumerate(zip(reference['records'], candidate['records'])):
        for slot, omitted, label in ((0, {'generation_path', 'preparation_path', 'collection_seconds', 'feedback_preparation_seconds'}, 'outcome'),
                                     (1, {'session_id'}, 'response'),
                                     (2, {'collection_seconds', 'native_generation_seconds'}, 'generation')):
            audit.equal(canonical(omit(left[slot], omitted), reference['aliases']),
                        canonical(omit(right[slot], omitted), candidate['aliases']), f'{name}.feedback{index}.{label}')
        packet_paths = [Path(item[0]['generation_path']).parent / 'features.pt' for item in (left, right)]
        packets = [torch.load(audit.file(path), map_location='cpu', weights_only=True, mmap=True) for path in packet_paths]
        audit.equal(canonical(packets[0], reference['aliases']), canonical(packets[1], candidate['aliases']),
                    f'{name}.feedback{index}.features')
        del packets
        native = [audit.read(job['checkpoint'].parent / 'native' / f"{record[1]['request_index']:06d}.json")
                  for job, record in ((reference, left), (candidate, right))]
        audit.equal(omit(native[0], {'peak_cuda_bytes'}), omit(native[1], {'peak_cuda_bytes'}),
                    f'{name}.feedback{index}.native')
        audit.counts['feedback_packet_pairs'] += 1


def evaluation(audit, job):
    name = job['name']
    result = audit.read(job['result']['final_evaluation_path'])
    audit.require(f'{name}.evaluation_complete', result['status'] == 'completed' and result['metrics_valid']
                  and result['valid_executions'] == result['planned_executions'] == 64
                  and result['invalid_executions'] == result['failed_executions'] == result['unattempted_executions'] == 0)
    records = audit.read(result['records_path'])
    references = audit.read(result['references_path'])
    audit.equal([row['request_ordinal'] for row in records], list(range(64)), f'{name}.evaluation_order')
    raw_rows = []
    for row in records:
        raw = audit.read(row['raw_path'])
        audit.require(f"{name}.{row['record_id']}.valid", row['valid'] and not row['validation_errors'] and row['repeat'] == 1)
        audit.equal({key: raw[key] for key in ('record_id', 'prompt_ids', 'response_ids', 'finish_reason')},
                    {key: references[row['record_id']][key] for key in ('record_id', 'prompt_ids', 'response_ids', 'finish_reason')},
                    f"{name}.{row['record_id']}.canonical")
        audit.require(f"{name}.{row['record_id']}.checkpoint", raw['checkpoint'] == str(job['checkpoint']))
        raw_rows.append(omit(raw, {'checkpoint', 'request_seconds', 'native_generation_seconds'}))
    return raw_rows


def phases(audit, directory, capacity):
    """Rebuild lease intervals independently, then verify pairwise exclusivity."""
    events = audit.lines(directory / 'phase_events.jsonl')
    requests, active, intervals, seen = {}, {}, [], set()
    sequence, peak = 0, 0
    for index, event in enumerate(events):
        action, token = event['action'], event['token']
        label = f'{directory.name}.{index}.{action}'
        if action == 'requested':
            sequence += 1
            audit.require(label, token not in seen and event['sequence'] == sequence)
            seen.add(token)
            requests[token] = event
        elif action == 'granted':
            audit.require(label, token in requests and token not in active)
            request = requests[token]
            audit.equal([event[key] for key in ('worker_id', 'pid', 'gpu', 'sequence', 'phase')],
                        [request[key] for key in ('worker_id', 'pid', 'gpu', 'sequence', 'phase')], label + '.identity')
            active[token] = event
            peak = max(peak, len(active))
            audit.require(label + '.capacity', max(Counter(row['gpu'] for row in active.values()).values()) <= capacity)
        elif action == 'downgraded_to_shared':
            previous = active[token]
            audit.require(label, previous['phase'] == 'serving' and len(active) == 1 and event['phase'] == 'training')
            intervals.append((previous['epoch'], event['epoch'], previous['phase'], token))
            active[token] = event
        elif action == 'released':
            previous = active.pop(token)
            audit.require(label + '.phase', previous['phase'] == event['phase'])
            intervals.append((previous['epoch'], event['epoch'], previous['phase'], token))
            del requests[token]
        else:
            audit.fail(label, 'failed/cancelled/unknown action cannot support successful scheduling')
    audit.require(directory.name + '.all_closed', not active and not requests)
    ledger = audit.read(directory / 'phase_state.json')
    audit.require(directory.name + '.terminal_state', not ledger['active'] and not ledger['waiting'])
    for index, (start, end, phase, token) in enumerate(intervals):
        audit.require(f'{directory.name}.interval{index}.time', end >= start)
        if phase == 'serving':
            overlaps = [other for other in intervals if other[3] != token and max(start, other[0]) < min(end, other[1])]
            audit.require(f'{directory.name}.interval{index}.quiet', not overlaps)
    audit.require(directory.name + '.actual_capacity_used', peak == capacity)
    return {'events': len(events), 'intervals': len(intervals), 'peak_active': peak,
            'exclusive_intervals': sum(row[2] == 'serving' for row in intervals)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--campaign', required=True, type=Path)
    parser.add_argument('--original-clock', type=float, default=1796354842.4341507)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise SystemExit('Mask CUDA explicitly: CUDA_VISIBLE_DEVICES= (CPU audit only).')
    import torch
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    audit = Audit()
    summary = {'status': 'running', 'started_epoch': time.time(), 'root': str(args.root),
               'independence': 'standalone CPU code; no production comparison imports; shared reviewer context',
               'audit_code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    try:
        run, plan = audit.read(args.root / 'RUN.json'), audit.read(args.root / 'PLAN.json')
        if run['status'] != 'completed':
            raise ValueError('Final audit requires a completed native attempt; partial evidence is preserved.')
        reported = audit.read(args.root / 'COMPARISON.json')
        summary['full_check_sha256'] = audit.files[str((args.root / 'COMPARISON.json').resolve())]['sha256']
        summary['qualified_plan_sha256'] = audit.files[str((args.root / 'PLAN.json').resolve())]['sha256']
        campaign = audit.read(args.campaign)
        audit.equal(campaign['started_epoch'], args.original_clock, 'original_campaign_clock')
        audit.require('native_execution_commit', bool(run['execution_commit']))
        for item in [*plan['parent_files'], plan['configuration'], plan['references']]:
            audit.file(item['path'])
            audit.equal(audit.files[str(Path(item['path']).resolve())]['sha256'], item['sha256'], 'parent.' + Path(item['path']).name)
        jobs = [load_job(audit, name, args.root / name / 'receipt.json') for name in NAMES]
        audit.require('same_commit_and_gpu', all(job['receipt']['execution_commit'] == run['execution_commit']
                      and job['receipt']['physical_gpu'] == plan['physical_gpu'] for job in jobs))
        for job in jobs[1:]:
            compare_jobs(audit, jobs[0], job)
        baseline = load_job(audit, 'original_path', Path(plan['baseline_receipt']))
        compare_checkpoint(audit, jobs[0], baseline)
        audit.equal(canonical(jobs[0]['presentations'], jobs[0]['aliases']),
                    canonical(baseline['presentations'], baseline['aliases']), 'original_path.presentations')
        outputs = [evaluation(audit, job) for job in jobs]
        for job, actual in zip(jobs[1:], outputs[1:]):
            audit.equal(outputs[0], actual, job['name'] + '.all_final_outputs')
        phase_results = {name: phases(audit, args.root / (name + '-leases'), capacity)
                         for name, capacity in (('serial', 1), ('concurrent', 2))}
        rows = audit.lines(args.root / 'resources.jsonl')
        audit.require('resource_sampling_complete', bool(rows) and not run['sampler_errors']
                      and not any('error' in row for row in rows))
        devices = [[device for device in row['gpus'] if device['uuid'] == plan['physical_gpu']] for row in rows]
        audit.require('selected_GPU_in_every_sample', all(len(row) == 1 for row in devices))
        minimum_gpu = min(row[0]['total_mib'] - row[0]['used_mib'] for row in devices)
        minimum_host = min(row['host_available_bytes'] for row in rows)
        resource_pass = minimum_gpu >= 8192 and minimum_host >= 32_000_000_000
        audit.equal(reported['resources']['minimum_gpu_free_mib'], minimum_gpu, 'resource.GPU_minimum')
        audit.equal(reported['resources']['minimum_host_available_bytes'], minimum_host, 'resource.host_minimum')
        serial, concurrent = run['serial_pair_seconds'], run['concurrent_pair_seconds']
        audit.require('positive_pair_times', math.isfinite(serial) and math.isfinite(concurrent) and serial > 0 and concurrent > 0)
        audit.equal(reported['serial_pair_seconds'], serial, 'serial_pair_time')
        audit.equal(reported['concurrent_pair_seconds'], concurrent, 'concurrent_pair_time')
        audit.equal(reported['completion_time_reduction'], 1 - concurrent / serial, 'paired_time_reduction')
        bounds = {}
        for names, duration, label in ((jobs[:2], serial, 'serial'), (jobs[2:], concurrent, 'concurrent')):
            lower = max(job['receipt']['ended_epoch'] for job in names) - min(job['receipt']['started_epoch'] for job in names)
            audit.require(label + '.worker_interval_contained', duration + 0.001 >= lower)
            bounds[label] = {'controller_pair_seconds': duration, 'worker_envelope_seconds': lower}
        counts = {'feedback_generations': sum(len(job['outcomes']) for job in jobs),
                  'eligible_feedback': sum(sum(row['training_eligible'] for row in job['outcomes']) for job in jobs),
                  'training_presentations': sum(job['event']['training']['presentations'] for job in jobs),
                  'Adam_steps': sum(job['event']['training']['optimizer_steps'] for job in jobs),
                  'startup_forwards': sum(job['startup']['forwards'] for job in jobs),
                  'startup_backwards': sum(job['startup']['backwards'] for job in jobs),
                  'startup_Adam_steps': sum(job['startup']['optimizer_steps'] for job in jobs),
                  'predictor_response_forwards': sum(job['predictor'][phase + '_work']['response_forwards']
                                                    for job in jobs for phase in ('before', 'after')),
                  'evaluation_generations': sum(len(rows) for rows in outputs)}
        counts['complete_response_generations'] = counts['feedback_generations'] + counts['evaluation_generations']
        audit.equal(counts['evaluation_generations'], 256, 'evaluation_budget')
        audit.equal(run['work_budget'], plan['work_budget'], 'recorded_work_plan')
        observed_correctness = audit.failure_count == 0
        expected_admission = observed_correctness and resource_pass and concurrent < serial
        audit.equal(reported['status'] == 'passed', expected_admission, 'reported_admission')
        audit.equal(run['higher_density_admitted'], expected_admission, 'runner_admission')
        summary.update(metrics={'serial_pair_seconds': serial, 'concurrent_pair_seconds': concurrent,
                                'completion_time_reduction': 1 - concurrent / serial,
                                'minimum_GPU_free_MiB': minimum_gpu, 'minimum_host_available_bytes': minimum_host},
                       accounting=counts, phase_audit=phase_results, timing_bounds=bounds,
                       native_execution_commit=run['execution_commit'], original_campaign_clock=campaign['started_epoch'],
                       independent_admission=expected_admission)
    except Exception as error:
        audit.fail('audit_execution', repr(error))
        summary['traceback'] = traceback.format_exc()
    finally:
        audit.require('CPU_only', not torch.cuda.is_initialized())
        summary.update(status='passed' if audit.failure_count == 0 else 'failed', ended_epoch=time.time(),
                       seconds=time.time() - summary['started_epoch'], checks=len(audit.checks),
                       comparisons=dict(audit.counts), failure_count=audit.failure_count, failures=audit.failures,
                       limits=['One full event per clone; fixed run ordering/cache history, no universal speed guarantee.',
                               'Resource samples can miss transients; native peaks remain in event receipts.',
                               'Pair durations are controller measurements checked against independent worker envelopes.',
                               'Four simultaneous full-pool production admission remains separate.'])
        for name, value in (('AUDIT.json', summary), ('CHECKS.json', audit.checks), ('ARTIFACTS.json', audit.files)):
            (args.output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
        print(json.dumps({key: summary[key] for key in ('status', 'checks', 'failure_count', 'seconds')}))
    return 0 if summary['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())

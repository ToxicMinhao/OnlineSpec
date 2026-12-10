"""Read-only audit of retained native outputs; no model execution."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path('/data/sources/minhao/Graduate-data/ciod_recipe_search_20261203')
REPORT = ROOT / 'continuations/reference-record-20261204/report'
rows = list(csv.DictReader((REPORT / 'ALL_REPEATS.csv').open()))
plan = json.loads((REPORT.parent / 'FINAL_PLAN.json').read_text())
checkpoints = {c['candidate_id']: c['checkpoint'] for c in plan['candidates']}
trajectories, prompts, counts, seen = {}, {}, Counter(), set()
failures, checks = [], 0


def check(condition, description):
    global checks
    checks += 1
    if not condition:
        failures.append(description)


for row in rows:
    raw = json.loads(Path(row['raw_path']).read_text())
    identity = row['candidate_id'], row['record_id']
    occurrence = (*identity, int(row['repeat']))
    check(occurrence not in seen, f'duplicate {occurrence}')
    seen.add(occurrence)
    counts[identity] += 1
    check(raw['checkpoint'] == checkpoints[identity[0]], f'checkpoint {occurrence}')
    check(raw['record_id'] == identity[1], f'request {occurrence}')
    check(raw['valid'] and not raw['validation_errors'], f'native validity {occurrence}')
    check(len(raw['response_ids']) == raw['output_tokens'], f'output length {occurrence}')
    for key in ('verification_calls', 'accepted_draft_tokens', 'output_tokens', 'committed_progress'):
        check(raw[key] == int(row[key]), f'{key} {occurrence}')
    for key in ('request_seconds', 'native_generation_seconds'):
        check(math.isfinite(raw[key]) and raw[key] > 0 and raw[key] == float(row[key]),
              f'{key} {occurrence}')
    check(raw['request_seconds'] >= raw['native_generation_seconds'], f'timer nesting {occurrence}')
    trajectory = (raw['response_ids'], raw['finish_reason'], raw['verification_calls'],
                  raw['accepted_draft_tokens'], raw['committed_progress'])
    check(trajectories.setdefault(identity, trajectory) == trajectory, f'repeat consistency {occurrence}')
    check(prompts.setdefault(identity[1], raw['prompt_ids']) == raw['prompt_ids'],
          f'prompt identity {occurrence}')

check(len(rows) == 9216 and len(trajectories) == 3072 and len(prompts) == 256, 'coverage')
check(all(n == 3 for n in counts.values()), 'three repeats per candidate/request')
canonical_differences = {}
for candidate in checkpoints:
    changed = []
    for request in prompts:
        if trajectories[(candidate, request)][:2] != trajectories[('PARENT_E04', request)][:2]:
            changed.append(request)
    canonical_differences[candidate] = changed

print(json.dumps({
    'status': 'passed' if not failures else 'failed', 'checks': checks, 'failures': failures,
    'rows': len(rows), 'candidate_requests': len(trajectories), 'requests': len(prompts),
    'report_sha256': hashlib.sha256((REPORT / 'ALL_REPEATS.csv').read_bytes()).hexdigest(),
    'canonical_differences_by_candidate': canonical_differences,
    'scope': 'Independent raw token/termination/count consistency, panel/checkpoint identity and report timer equality. '
             'Native trace validity flags are checked; this audit does not reimplement the native verifier or load tensors.',
}, indent=2))

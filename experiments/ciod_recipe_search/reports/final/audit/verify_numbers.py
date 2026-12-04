"""Independent CPU re-aggregation of the received CIOD CSV evidence."""
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'report'
checks = 0
failures = []
max_error = 0.0

def check(ok, label):
    global checks
    checks += 1
    if not ok:
        failures.append(label)

def close(actual, expected, label):
    global max_error
    actual, expected = float(actual), float(expected)
    error = abs(actual - expected)
    max_error = max(max_error, error)
    check(math.isfinite(actual) and math.isfinite(expected) and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-10), label)

def table(name):
    with (REPORT / name).open() as handle:
        return list(csv.DictReader(handle))

repeats = table('ALL_REPEATS.csv')
requests = table('PER_REQUEST.csv')
groups = defaultdict(list)
for row in repeats:
    groups[(row['candidate_id'], row['record_id'])].append(row)
    check(row['valid'] == 'True', 'valid execution')
    check(json.loads(row['validation_errors']) == [], 'no validation errors')
    for field in ['request_seconds', 'native_generation_seconds']:
        check(math.isfinite(float(row[field])) and float(row[field]) > 0, 'positive finite latency')

check(len(repeats) == 9216, '9216 scored executions')
check(len(groups) == 3072, '12 x256 request groups')
check(len(requests) == 3072, '3072 per-request rows')
candidates = sorted({r['candidate_id'] for r in repeats})
check(len(candidates) == 12, '12 candidates')
req_by_key = {(r['candidate_id'], r['record_id']): r for r in requests}
check(len(req_by_key) == len(requests), 'unique per-request keys')
integer_fields = ['verification_calls', 'accepted_draft_tokens', 'output_tokens', 'committed_progress']
metadata_fields = integer_fields + ['finish_reason', 'canonical_match', 'reference_tokens_match', 'reference_termination_match', 'reference_output_tokens', 'reference_finish_reason', 'reference_sha256', 'token_differences', 'differing_token_positions', 'mismatch_positions']
for key, rows in groups.items():
    check(sorted(int(r['repeat']) for r in rows) == [1, 2, 3], f'{key} repeats')
    for field in metadata_fields:
        check(len({r[field] for r in rows}) == 1, f'{key} repeated {field}')
    dst = req_by_key[key]
    for field in integer_fields + ['finish_reason', 'canonical_match']:
        check(dst[field] == rows[0][field], f'{key} request {field}')
    for source, target in [('request_seconds', 'mean_request_seconds'), ('native_generation_seconds', 'mean_native_generation_seconds')]:
        close(sum(float(r[source]) for r in rows)/3, dst[target], f'{key} mean {source}')

sample = {c: sorted([r for r in requests if r['candidate_id'] == c], key=lambda r:r['record_id']) for c in candidates}
ids = [r['record_id'] for r in sample[candidates[0]]]
for c in candidates:
    check([r['record_id'] for r in sample[c]] == ids and len(sample[c]) == 256, f'{c} identical panel')

rng = np.random.default_rng(20261203)
indices = rng.integers(0, len(ids), (10000, len(ids)))

def comparison(a, b, index):
    x = np.asarray([float(r['mean_native_generation_seconds']) for r in a])
    y = np.asarray([float(r['mean_native_generation_seconds']) for r in b])
    ratios = x[index].sum(axis=1)/y[index].sum(axis=1)
    intervals = np.quantile(100*(1-ratios), [.025, .975])
    speed_ci = np.quantile(1/ratios, [.025, .975])
    delta = np.asarray([int(br['verification_calls'])-int(ar['verification_calls']) for ar,br in zip(a,b)])
    return dict(relative_speedup=y.sum()/x.sum(), relative_speedup_ci_low=speed_ci[0], relative_speedup_ci_high=speed_ci[1], latency_reduction_percent=100*(1-x.sum()/y.sum()), latency_reduction_ci_low=intervals[0], latency_reduction_ci_high=intervals[1], call_wins=int(np.sum(delta>0)), call_losses=int(np.sum(delta<0)), call_ties=int(np.sum(delta==0)), gross_calls_saved=int(np.maximum(delta,0).sum()), gross_calls_added=int(np.maximum(-delta,0).sum()))

verified_comparisons = []
for name in ['MATCHED_E12.csv','BEST_MEASURED.csv','E4_CONTEXT.csv']:
    rows = table(name)
    check([float(r['mean_native_generation_seconds']) for r in rows] == sorted(float(r['mean_native_generation_seconds']) for r in rows), f'{name} ordered')
    for row in rows:
        c,b = row['candidate_id'],row['baseline_candidate']
        for field in integer_fields+['mean_request_seconds', 'mean_native_generation_seconds']:
            close(sum(float(r[field]) for r in sample[c]),row[field],f'{name} {c} sum {field}')
        close(sum(int(r['accepted_draft_tokens']) for r in sample[c])/sum(int(r['verification_calls']) for r in sample[c]),row['accepted_draft_tokens_per_call'],f'{c} acceptance')
        close(sum(int(r['output_tokens']) for r in sample[c])/sum(int(r['verification_calls']) for r in sample[c]),row['output_progress_per_call'],f'{c} progress')
        comp=comparison(sample[c],sample[b],indices)
        for field,value in comp.items():close(value,row[field],f'{name} {c} {field}')
        verified_comparisons.append({'table':name,'candidate':c,'baseline':b,**comp})

# Independently select each recipe's best actually measured checkpoint, including E4.
for row in table('BEST_MEASURED.csv'):
    trial=row['selected_for_trial']
    options=[c for c in candidates if c=='PARENT_E04' or c.startswith(trial+'_')]
    chosen=min(options,key=lambda c:(sum(float(r['mean_native_generation_seconds']) for r in sample[c]),int(sample[c][0]['event']),c))
    check(chosen==row['candidate_id'],f'{trial} best checkpoint selection')

subset=json.loads((REPORT/'EXACT_CANONICAL_SUBSET.json').read_text())
common=[rid for j,rid in enumerate(ids) if all(sample[c][j]['canonical_match']=='True' for c in candidates)]
check(common==subset['request_ids'], 'common exact-output IDs')
check(len(common)==252==subset['requests'], '252 exact-output requests')
chosen=set(common)
subsample={c:[r for r in rows if r['record_id'] in chosen] for c,rows in sample.items()}
subindices=np.random.default_rng(20261203).integers(0,len(common),(10000,len(common)))
for row in table('EXACT_CANONICAL_SENSITIVITY.csv'):
    c,b=row['candidate_id'],row['baseline_candidate']
    comp=comparison(subsample[c],subsample[b],subindices)
    for field,value in comp.items():close(value,row[field],f'subset {c} {field}')

for row in table('REPEAT_TOTALS.csv'):
    batch=[r for r in repeats if r['candidate_id']==row['candidate_id'] and r['repeat']==row['repeat']]
    check(len(batch)==256,'repeat total256')
    for field in ['native_generation_seconds','request_seconds']:
        close(sum(float(r[field]) for r in batch),row[field],f'repeat total {field}')
summary=json.loads((REPORT/'SUMMARY.json').read_text())
check(summary['status']=='completed','summary completed')
check(summary['failures']==[],'no failed candidates')
check(summary['reference_evidence_failures']==[],'no reference evidence failures')
result={'status':'passed' if not failures else 'failed','checks':checks,'failures':failures,'maximum_numeric_comparison_error':max_error,'scored_generations':len(repeats),'candidates':len(candidates),'requests_per_candidate':256,'repeats_per_request':3,'common_exact_canonical_requests':len(common),'comparisons':verified_comparisons,'limitations':['CPU audit of received CSV/JSON artifacts; no GPU replay, optimizer replay or SSH.', 'Repeat token evidence compares reference hashes and complete recorded token-difference lists, output lengths and termination; raw output token arrays remain on A800 and were not independently reloaded here.', 'Native validation is represented by each saved valid flag and empty error list; this script does not reimplement native verifier validation.', 'Bootstrap intervals are conditional request-level percentile intervals; they do not correct development selection or establish training-seed robustness.'],'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in REPORT.iterdir() if p.is_file()}}
(ROOT/'audit'/'NUMERICAL_AUDIT.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ['source_hashes','comparisons']},indent=2))
raise SystemExit(bool(failures))

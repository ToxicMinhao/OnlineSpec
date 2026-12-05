"""Seal the retained development panel and enough ordered inputs for 58 events."""

import argparse
import json
from pathlib import Path
import shutil

from graduate.config.settings import load_config
from graduate.feedback.requests import check_request_split, read_requests
from graduate.storage import write_json
from experiments.ciod_recipe_search.prepare import (
    MATCH_FIELDS, PROJECTION_SHA256, checked_source, file_identity, fingerprints,
    input_bindings, prepare_source, request_text_key, runtime_rows,
)


def choose_reserve(prepared, retained, original_rows, evaluation_rows, count=256):
    """Append input-only fallback prompts; use them only after skipped responses."""
    seen = fingerprints(retained)
    seen_text = {request_text_key(row['prompt']) for row in original_rows + evaluation_rows}
    reserve = []
    for row in sorted(prepared, key=lambda item: item['source_identity']['raw_index']):
        if row['pool'] != 'train' or 'exclusion' in row:
            continue
        text = request_text_key(row['raw_input'])
        if text in seen_text or any(row[key] in seen[key] for key in MATCH_FIELDS):
            continue
        reserve.append(row)
        seen_text.add(text)
        for key in MATCH_FIELDS:
            seen[key].add(row[key])
        if len(reserve) == count:
            return reserve
    raise ValueError('The pinned training reservoir cannot supply the declared reserve.')


def prepare(root, prior, projection, template):
    from transformers import AutoTokenizer

    config = load_config(template)
    checked_source(prior / 'adaptation.json',
                   'dcfc4b35303b4df1ce7e97d2e0c68b25833043c68c19c07a36bdea6663f72d82')
    checked_source(prior / 'dev_select.json',
                   '044d3fc59b379a2dd5bb154c58e106590f2adb40cb3bc953773d13958a374e0c')
    original = json.loads((prior / 'adaptation.json').read_text())
    evaluation = json.loads((prior / 'dev_select.json').read_text())
    bindings = json.loads((prior / 'INPUT_BINDINGS.json').read_text())
    if len(original) != 7424 or len(evaluation) != 256:
        raise ValueError('Expected the retained 7,424 inputs and 256 development requests.')
    source = checked_source(projection, PROJECTION_SHA256)
    tokenizer = AutoTokenizer.from_pretrained(config.models.target, local_files_only=True)
    prepared = prepare_source(projection, tokenizer, config.serving.max_prompt_tokens)
    retained = bindings['adaptation'] + bindings['dev_select']
    by_id = {row['source_identity_sha256']: row for row in prepared}
    for runtime, binding in zip(original + evaluation, retained, strict=True):
        rendered = by_id[binding['source_identity_sha256']]
        if (runtime['record_id'] != binding['record_id']
                or runtime['prompt'] != rendered['raw_input']
                or any(binding[key] != rendered[key] for key in MATCH_FIELDS)
                or binding['prompt_ids'] != rendered['prompt_ids']):
            raise ValueError('The retained input binding differs from its pinned source.')
    reserve = choose_reserve(prepared, retained, original, evaluation)
    sealed = root / 'sealed'
    sealed.mkdir(parents=True, exist_ok=False)
    write_json(sealed / 'adaptation.json', original + runtime_rows(reserve, 'feedback'))
    shutil.copy2(prior / 'dev_select.json', sealed / 'dev_select.json')
    write_json(sealed / 'INPUT_BINDINGS.json', {
        'adaptation': bindings['adaptation'] + input_bindings(reserve),
        'dev_select': bindings['dev_select'],
    })
    check_request_split(read_requests(sealed / 'adaptation.json'),
                        read_requests(sealed / 'dev_select.json', role='evaluation'))
    write_json(root / 'INPUT_SEAL.json', {
        'status': 'sealed', 'projection': source,
        'prior_inputs': [file_identity(prior / name) for name in
                         ('adaptation.json', 'dev_select.json', 'INPUT_BINDINGS.json', 'SELECTION.json')],
        'inputs': [file_identity(path) for path in sorted(sealed.glob('*.json'))],
        'configuration': config.model_dump(mode='json'),
        'training_eligible_target': 7424, 'original_ordered_inputs': 7424,
        'reserve_inputs': len(reserve), 'development_requests': 256,
        'reserve_order': 'Unused pinned training-reservoir inputs in ascending raw_index order',
        'reserve_use': 'Only if earlier responses are ineligible; stop if exhausted, never shrink an event',
        'answers_or_model_outputs_used_for_selection': False,
        'exposure': 'Existing study development panel; prior training-input exposure is permitted',
        'prompt_tokens_revalidated': len(retained),
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'prior', 'projection', 'template'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root, args.prior, args.projection, args.template)

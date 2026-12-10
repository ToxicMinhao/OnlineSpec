"""Seal input-only OpenCode manifests and seven configs before creating E4.

The original campaign order is reused exactly. New development inputs use the
same pinned input-column reservoir, chat template and duplicate fingerprints.
This module never opens source answers or generated model results.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import unicodedata

from .recipes import RECIPES, write_configs


DATASET = "nvidia/OpenCodeInstruct"
SOURCE_REVISION = "9819cc0464bf7312883763f93751749007b5bbcf"
ORIGINAL_SHA256 = "df7194e667126f34f8e2ab2f6e22e2e5480cd7921728ceb4f946bd3a0cce6581"
PROJECTION_SHA256 = "6690e15b8e41d5be45c4dd4fcd06e7f3ff1c6ba8347fdf4313fbca763f43677e"
MATCH_FIELDS = ("source_identity_sha256", "normalized_raw_sha256",
                "rendered_prompt_sha256", "prompt_ids_sha256")
SELECTION_SEED = 20261203
SELECTION_ROLE = "ciod_recipe_search_dev_select_v1"


def digest(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def text_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).split())


def request_text_key(value):
    # Graduate also rejects train/evaluation overlap after case folding.
    return " ".join(value.split()).casefold()


def file_identity(path):
    path = Path(path)
    with path.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256}


def checked_source(path, expected_sha256):
    identity = file_identity(path)
    if identity["sha256"] != expected_sha256:
        raise ValueError(f"Pinned input source changed: {path}")
    return identity


def input_rows(document):
    """Read explicit request containers, never recurse into answers or metrics."""
    if isinstance(document, list):
        yield from document
    else:
        for key in ("train_requests", "evaluation_requests", "warmup_requests",
                    "qualification_requests", "requests", "feedback_inputs", "evaluation_inputs"):
            yield from document.get(key, ())


def fingerprints(rows):
    found = {key: set() for key in MATCH_FIELDS}
    for row in rows:
        for key in MATCH_FIELDS:
            if key in row:
                found[key].add(row[key])
        if "source_identity" in row:
            found["source_identity_sha256"].add(digest(row["source_identity"]))
        raw = row.get("raw_input", row.get("prompt"))
        if isinstance(raw, str):
            found["normalized_raw_sha256"].add(text_hash(normalize(raw)))
        if "rendered_prompt" in row:
            found["rendered_prompt_sha256"].add(text_hash(row["rendered_prompt"]))
        if "prompt_ids" in row:
            found["prompt_ids_sha256"].add(digest(row["prompt_ids"]))
    return found


def merge_fingerprints(*inventories):
    return {key: set().union(*(item.get(key, ()) for item in inventories))
            for key in MATCH_FIELDS}


def prepare_source(projection_path, tokenizer, max_prompt_tokens):
    """Render source input only; retain the established non-thinking user prompt."""
    rows, indices = [], set()
    with Path(projection_path).open() as stream:
        for line in stream:
            row = json.loads(line)
            source = row["source_identity"]
            index = source["raw_index"]
            if (set(row) != {"pool", "input", "source_identity"}
                    or source["dataset"] != DATASET or source["revision"] != SOURCE_REVISION
                    or source["split"] != "train" or type(index) is not int
                    or not 0 <= index < 50000 or index in indices
                    or row["pool"] != ("train" if index < 30000 else "evaluation")):
                raise ValueError("Source projection differs from the pinned input-only reservoirs")
            indices.add(index)
            prepared = {"source_identity": source, "source_identity_sha256": digest(source),
                        "pool": row["pool"]}
            raw = row["input"]
            if not isinstance(raw, str) or not raw.strip():
                rows.append(prepared | {"exclusion": "empty_or_nonstring_input"})
                continue
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": raw}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            token_ids = tokenizer.encode(rendered, add_special_tokens=False)
            prepared.update(raw_input=raw, normalized_raw_sha256=text_hash(normalize(raw)),
                            rendered_prompt=rendered, rendered_prompt_sha256=text_hash(rendered),
                            prompt_ids=token_ids, prompt_ids_sha256=digest(token_ids))
            if not token_ids or any(type(token) is not int or token < 0 for token in token_ids):
                prepared["exclusion"] = "invalid_tokenization"
            elif len(token_ids) > max_prompt_tokens:
                prepared["exclusion"] = "prompt_exceeds_native_input_limit"
            rows.append(prepared)
    if indices != set(range(50000)):
        raise ValueError("Source projection does not contain all 50,000 pinned input rows")
    return rows


def rank(row, seed=SELECTION_SEED):
    return digest({"seed": seed, "role": SELECTION_ROLE,
                   "source_identity": row["source_identity"]})


def choose_development(rows, excluded_fingerprints, count=256, probe_count=64,
                       seed=SELECTION_SEED, reserved_prompts=()):
    """Exclude history and cross-pool duplicates before deterministic selection."""
    pool_keys = {pool: fingerprints(row for row in rows if row["pool"] == pool)
                 for pool in ("train", "evaluation")}
    crossed = {key: pool_keys["train"][key] & pool_keys["evaluation"][key]
               for key in MATCH_FIELDS[1:]}
    seen = {key: set() for key in MATCH_FIELDS[1:]}
    reserved_texts = {request_text_key(text) for text in reserved_prompts}
    reserved_texts.update(request_text_key(row["raw_input"]) for row in rows
                          if row["pool"] == "train" and "raw_input" in row)
    seen_texts = set()
    candidates, excluded = [], []
    ordered = sorted((row for row in rows if row["pool"] == "evaluation"),
                     key=lambda row: json.dumps(row["source_identity"], sort_keys=True))
    for row in ordered:
        reasons = [row["exclusion"]] if "exclusion" in row else []
        if any(row.get(key) in excluded_fingerprints[key] for key in MATCH_FIELDS):
            reasons.append("recorded_exposure_or_reserved_input")
        if any(row.get(key) in crossed[key] for key in crossed):
            reasons.append("duplicate_across_source_pools")
        if any(row.get(key) in seen[key] for key in seen):
            reasons.append("duplicate_within_source_pool")
        text_key = request_text_key(row.get("raw_input", ""))
        if text_key in reserved_texts:
            reasons.append("runtime_normalized_reserved_input")
        if text_key in seen_texts:
            reasons.append("runtime_normalized_duplicate")
        if reasons:
            excluded.append({"source_identity": row["source_identity"], "reasons": reasons})
            continue
        candidates.append(row)
        for key in seen:
            seen[key].add(row[key])
        seen_texts.add(text_key)
    if len(candidates) < count or not 0 < probe_count <= count:
        raise ValueError("Not enough disjoint eligible development requests")
    selected = sorted(candidates, key=lambda row: (rank(row, seed), row["source_identity_sha256"]))[:count]
    return selected, selected[:probe_count], {
        "candidate_count": len(candidates), "exclusions": excluded,
        "exclusion_counts": dict(Counter(reason for row in excluded for reason in row["reasons"])),
        "selection_seed": seed, "selection_role": SELECTION_ROLE,
        "probe_rule": f"first {probe_count} requests of the independently ranked dev_select order",
        "answers_used": False, "generated_lengths_used": False, "performance_used": False,
    }


def runtime_rows(rows, role):
    return [{"record_id": row.get("request_id", "opencode:" + row["source_identity_sha256"]),
             "prompt": row["raw_input"], "role": role} for row in rows]


def input_bindings(rows):
    return [{"record_id": row.get("request_id", "opencode:" + row["source_identity_sha256"]),
             "source_identity": row["source_identity"], "prompt_ids": row["prompt_ids"],
             **{key: row[key] for key in MATCH_FIELDS}}
            for row in rows]


def check_original_stream(original, prepared):
    training = original["train_requests"]
    if len(training) != 7424:
        raise ValueError("Expected the complete retained 7,424-input campaign order")
    current = {row["source_identity_sha256"]: row for row in prepared}
    seen_ids, seen_prompts = set(), set()
    for row in training:
        actual = current[row["source_identity_sha256"]]
        if ("exclusion" in actual or row["raw_input"] != actual["raw_input"]
                or row["prompt_ids"] != actual["prompt_ids"]):
            raise ValueError("Original adaptation prompt cannot be preserved by this runtime")
        if row["request_id"] in seen_ids or row["normalized_raw_sha256"] in seen_prompts:
            raise ValueError("Original adaptation stream contains a repeated identity or prompt")
        seen_ids.add(row["request_id"])
        seen_prompts.add(row["normalized_raw_sha256"])
    return training


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def prepare(args):
    from transformers import AutoTokenizer
    from graduate.config.settings import load_config

    root = Path(args.root).resolve()
    sealed = root / "sealed"
    # A completed manifest must never be silently replaced after parent training.
    sealed.mkdir(parents=True, exist_ok=False)
    sources = {"original": checked_source(args.original_inputs, ORIGINAL_SHA256),
               "projection": checked_source(args.projection, PROJECTION_SHA256)}
    original = json.loads(Path(args.original_inputs).read_text())
    template = load_config(Path(args.template))
    tokenizer = AutoTokenizer.from_pretrained(template.models.target, local_files_only=True)
    prepared = prepare_source(args.projection, tokenizer, template.serving.max_prompt_tokens)
    training = check_original_stream(original, prepared)
    history = json.loads(Path(args.exposure).read_text())["fingerprints"]
    sources["exposure"] = file_identity(args.exposure)
    recorded = [json.loads(Path(path).read_text()) for path in args.recorded_inputs]
    known_rows = list(input_rows(original)) + [row for value in recorded for row in input_rows(value)]
    exposure = merge_fingerprints(history, fingerprints(input_rows(original)),
                                  *(fingerprints(input_rows(value)) for value in recorded))
    reserved_prompts = [row.get("raw_input", row.get("prompt")) for row in known_rows]
    selected, probe, selection = choose_development(
        prepared, exposure, seed=args.seed,
        reserved_prompts=[text for text in reserved_prompts if isinstance(text, str)])
    for name, rows, role in (("adaptation", training, "feedback"),
                             ("dev_select", selected, "evaluation"),
                             ("dev_probe", probe, "evaluation"),
                             ("warmup", original["warmup_requests"], "evaluation")):
        write_json(sealed / f"{name}.json", runtime_rows(rows, role))
    write_json(sealed / "INPUT_BINDINGS.json", {
        "adaptation": input_bindings(training), "dev_select": input_bindings(selected),
        "dev_probe_ids": [row["record_id"] for row in runtime_rows(probe, "evaluation")],
        "warmup": input_bindings(original["warmup_requests"]),
    })
    selection.update(
        dataset=DATASET, source_revision=SOURCE_REVISION, sources=sources,
        recorded_input_files=[file_identity(path) for path in args.recorded_inputs],
        adaptation_inputs=7424, stage_a_eligible_responses_per_trajectory=1536,
        input_count_is_not_eligible_response_count=True,
        adaptation_order="Exact retained campaign order; no reselection or appended inputs",
        skipped_input_allowance="7,424 sealed raw inputs for a Stage A target of 1,536 eligible responses",
        prior_exposure="Adaptation stream was used by earlier project campaigns; allowed and disclosed",
        evaluation_scope="Development selection only; exclude this panel from any future paper test",
        unknown_history_excluded=False, semantic_near_duplicate_check=False,
        text_duplicate_rules=["Historical NFKC plus whitespace normalization",
                              "Graduate whitespace plus case-folded split check"],
        prompt_contract={"role": "user", "enable_thinking": False,
                         "add_generation_prompt": True, "max_prompt_tokens": template.serving.max_prompt_tokens},
    )
    write_json(sealed / "SELECTION.json", selection)
    configs = write_configs(args.template, sealed, root, root / "configs")
    plan = {
        "schema": "ciod_recipe_search_inputs_v1", "root": str(root), "configs": configs,
        "adaptation": str(sealed / "adaptation.json"),
        "dev_select": str(sealed / "dev_select.json"), "dev_probe": str(sealed / "dev_probe.json"),
        "warmup": str(sealed / "warmup.json"),
        "input_bindings": str(sealed / "INPUT_BINDINGS.json"),
        "selection": str(sealed / "SELECTION.json"),
        "recipes": [{"trial": r.name, "passes": r.passes, "learning_rate": r.learning_rate,
                     **r.counts()} for r in RECIPES],
        "shared_parent": {"completed_events": 4, "eligible_feedback": 512,
                          "presentations": 1024, "optimizer_updates": 512,
                          "initial_predictor": None},
        "new_branch_optimizer_updates": sum(r.counts()["new_optimizer_updates"] for r in RECIPES),
        "canonical_references": "Establish once from compatible shared E4, then use identical subset maps",
    }
    write_json(sealed / "INPUT_PLAN.json", plan)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--original-inputs", required=True)
    parser.add_argument("--projection", required=True)
    parser.add_argument("--exposure", required=True)
    parser.add_argument("--recorded-inputs", nargs="+", required=True)
    parser.add_argument("--template", required=True)
    parser.add_argument("--seed", type=int, default=SELECTION_SEED)
    args = parser.parse_args()
    print(json.dumps(prepare(args), indent=2))


if __name__ == "__main__":
    main()

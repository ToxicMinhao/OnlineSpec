"""Bind the completed CIOD checkpoints and inputs before the engineering test."""

import argparse
import hashlib
import json
from pathlib import Path
import tomllib

from graduate.storage import write_json


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def prepare(study, output, source):
    output.mkdir(parents=True, exist_ok=False)
    read = lambda path: json.loads(path.read_text())
    probe = read(study / "sealed/dev_probe.json")
    selected = read(study / "continuations/reference-record-20261204/FINAL_PLAN.json")
    original = {}
    checkpoints = {}
    identities = {}
    panel = None
    for trial in ("A0", "A3"):
        candidate = next(row for row in selected["candidates"]
                         if row["candidate_id"] == f"{trial}_E12")
        checkpoint = Path(candidate["checkpoint"])
        evaluation = study / f"jobs/reference-record-20261204-timing-{trial}_E12-r1/evaluation"
        inputs = read(evaluation / "inputs.json")
        by_id = {row["record_id"]: row for row in inputs["requests"]}
        current_panel = [by_id[row["record_id"]] for row in probe]
        if panel is None:
            panel = current_panel
        assert panel == current_panel and len(panel) == 64
        assert [row["prompt"] for row in panel] == [row["prompt"] for row in probe]
        references = {}
        for path in sorted((evaluation / "raw").glob("*.json")):
            row = read(path)
            if row["record_id"] in {item["record_id"] for item in panel}:
                assert row["valid"] and row["checkpoint"] == str(checkpoint)
                assert row["prompt_ids"] == by_id[row["record_id"]]["prompt_ids"]
                references[row["record_id"]] = {**row, "retained_source": str(path)}
                original[str(path)] = digest(path)
        assert len(references) == 64
        ref_path = output / f"{trial}_references.json"
        write_json(ref_path, references)
        checkpoints[f"{trial}E12"] = {"path": str(checkpoint), "references": str(ref_path)}
        for path in sorted(checkpoint.rglob("*")):
            if path.is_file():
                identities[str(path)] = digest(path)
    panel_path = output / "prepared_panel.json"
    write_json(panel_path, panel)
    config = study / "configs/A0.toml"
    target = Path(tomllib.loads(config.read_text())["models"]["target"])
    for name in ("config.json", "generation_config.json", "tokenizer_config.json"):
        identities[str(target / name)] = digest(target / name)
    for path in (panel_path, config, *(Path(row["references"]) for row in checkpoints.values())):
        identities[str(path)] = digest(path)
    schedule = []
    for pair in range(1, 5):
        conditions = ("idle", "busy", "busy", "idle") if pair % 2 else ("busy", "idle", "idle", "busy")
        for checkpoint, condition in zip(("A0E12", "A3E12", "A0E12", "A3E12"), conditions):
            schedule.append({"id": f"b{len(schedule) + 1:02d}", "checkpoint": checkpoint,
                             "pair": pair, "condition": condition})
    plan = {
        "schema_version": 1, "output_root": str(output / "execution"),
        "source_root": str(source), "source_sha256": {}, "input_sha256": identities,
        "config": str(config), "prepared_panel": str(panel_path), "checkpoints": checkpoints,
        "schedule": schedule, "foreground_gpu": "GPU-9986735a-3e68-d1bd-5998-9634ef24341e",
        "background_gpu": "GPU-c6943f33-bcd0-a724-0b35-f77af6b0a3f1",
        "background_checkpoint": "A0E12", "warmups": 2, "foreground_requests": 64,
        "background_max_requests": 128, "timeout_seconds": 7200,
        "telemetry_interval_seconds": 1, "storage_reserve_bytes": 400_000_000_000,
        "peak_write_bytes": 5_000_000_000,
        "original_execution_commit": "d0c39e45a2ef50cbc55ae26a07c5a3340e62edb8",
        "retained_input_sources": original,
        "no_training": True, "foreground_scored_budget": 1024,
        "warmup_budget": 48, "background_generation_cap": 1024,
    }
    write_json(output / "PLAN.json", plan)
    print(json.dumps({"plan": str(output / "PLAN.json"), "panel": len(panel),
                      "checkpoint_files": sum(Path(path).is_relative_to(Path(item["path"]))
                                              for path in identities for item in checkpoints.values()),
                      "source_records": len(original)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.study, args.output, args.source)

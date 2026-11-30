"""The online entry point shared by terminal execution and F5."""

import argparse
import json
from pathlib import Path

from graduate.config.settings import Configuration, load_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--responses-per-event", type=int,
                        help="Eligible responses collected before each training event (at least two).")
    parser.add_argument("--events", type=int, help="Override the online event count.")
    parser.add_argument("--steps-per-event", type=int,
                        help="Stop each training event at this many complete AdamW steps.")
    parser.add_argument("--resume", type=Path,
                        help="Continue from a completed event checkpoint in a new run directory.")
    arguments = parser.parse_args(argv)

    # First breakpoint: configuration, then the complete online loop.
    config = load_config(arguments.config)
    values = config.model_dump()
    if arguments.responses_per_event is not None:
        values["training"]["responses_per_event"] = arguments.responses_per_event
    if arguments.steps_per_event is not None:
        values["training"]["max_optimizer_steps_per_event"] = arguments.steps_per_event
    if arguments.events is not None:
        values["online"]["events"] = arguments.events
    if arguments.resume is not None:
        values["online"]["resume_from"] = arguments.resume.expanduser().resolve()
    config = Configuration.model_validate(values)

    from graduate.online.workflow import run_online

    result = run_online(config)
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

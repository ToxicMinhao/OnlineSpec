"""The seven prespecified Stage A recipes and their ordinary Graduate configs."""

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class Recipe:
    name: str
    passes: int
    learning_rate: float

    @property
    def updates_per_event(self):
        return 128 * self.passes // 2

    def counts(self, completed_event=12):
        new_events = completed_event - 4
        return {
            "completed_event": completed_event,
            "new_feedback_responses": 128 * new_events,
            "total_feedback_responses": 128 * completed_event,
            "new_presentations": 128 * self.passes * new_events,
            "total_presentations": 1024 + 128 * self.passes * new_events,
            "new_optimizer_updates": self.updates_per_event * new_events,
            "total_optimizer_updates": 512 + self.updates_per_event * new_events,
        }


RECIPES = (
    Recipe("A0", 2, 3e-4),
    Recipe("A1", 1, 3e-4),
    Recipe("A2", 4, 3e-4),
    Recipe("A3", 2, 1.5e-4),
    Recipe("A4", 2, 6e-4),
    Recipe("A5", 4, 1.5e-4),
    Recipe("A6", 1, 6e-4),
)


def configuration(template, input_dir, run_root, recipe=None):
    """Build a fresh-parent or explicit-fork config without changing model pins."""
    values = deepcopy(template)
    input_dir, run_root = Path(input_dir), Path(run_root)
    training = values["training"]
    training.update(seed=17, responses_per_event=128, microbatch_size=1,
                    accumulation_steps=2, passes_per_event=recipe.passes if recipe else 2,
                    learning_rate=recipe.learning_rate if recipe else 3e-4,
                    learning_rate_schedule="constant")
    training.pop("max_optimizer_steps_per_event", None)
    values["objective"]["continuation"] = "adapt"
    values["objective"].pop("predictor", None)
    values["objective"].pop("predictor_file", None)
    values["predictor_training"] = {"responses": 64, "anchors": 64, "seed": 20261130}
    values["collection"] = {"requests": str(input_dir / "adaptation.json")}
    values["evaluation"] = {"requests": str(input_dir / "dev_probe.json"), "repeats": 1}
    values["online"] = {
        "events": 12 if recipe else 4,
        "output_dir": str(run_root / (f"trials/{recipe.name}" if recipe else "parent")),
    }
    return values


def render_toml(values):
    """Our configs have one level of named sections and scalar values."""
    sections = []
    for section, entries in values.items():
        lines = [f"[{section}]"]
        for key, value in entries.items():
            encoded = json.dumps(value) if isinstance(value, (str, bool)) else repr(value)
            lines.append(f"{key} = {encoded}")
        sections.append("\n".join(lines))
    return "\n\n".join(sections) + "\n"


def write_configs(template_path, input_dir, run_root, output_dir):
    """The controller supplies the E4 path to the explicit fork, not the initializer."""
    with Path(template_path).open("rb") as stream:
        template = tomllib.load(stream)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    configs = {}
    for recipe in (None, *RECIPES):
        name = recipe.name if recipe else "parent"
        path = output_dir / f"{name}.toml"
        path.write_text(render_toml(configuration(template, input_dir, run_root, recipe)))
        configs[name] = str(path)
    return configs

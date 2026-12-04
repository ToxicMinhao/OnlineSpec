"""Publish and restore complete online event boundaries."""

from contextlib import contextmanager
import os
from pathlib import Path
import random
from shutil import copyfile

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from graduate.config.settings import Configuration


def capture_rng():
    """Keep RNG state portable through Torch's weights-only serializer."""
    algorithm, keys, position, has_gaussian, gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gaussian, gaussian),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    algorithm, keys, position, has_gaussian, gaussian = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32),
                         position, has_gaussian, gaussian))
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


@contextmanager
def preserve_training_rng():
    """Collection, evaluation and publication leave the training sequence alone."""
    state = capture_rng()
    try:
        yield
    finally:
        restore_rng(state)


def publish_checkpoint(model, optimizer, config, progress: dict, destination: Path,
                       *, predictor_history=None) -> Path:
    """Commit draft weights and recovery state together after a complete event.

    The trainer must already be parked on CPU with empty accumulation. The
    serving export holds the only saved copy of draft weights; recovery.pt adds
    Adam, RNG, run history and the next predictor with its complete fitting data.
    A failed write leaves its pending directory.
    """
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise ValueError("Only an event boundary with empty accumulation can be published.")
    if any(parameter.device.type != "cpu" for parameter in model.parameters()):
        raise ValueError("Park training state on CPU before checkpoint publication.")
    if config.predictor_training is not None and predictor_history is None:
        raise ValueError("Online predictor publication requires its complete history.")
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Checkpoint already exists: {destination}")
    pending = destination.with_name(destination.name + ".pending")
    pending.mkdir(parents=True)
    state = {
        "schema_version": 2,
        "boundary": "completed_event",
        "accumulation": 0,
        "optimizer": optimizer.state_dict(),
        "trainable_names": [name for name, parameter in model.named_parameters()
                            if parameter.requires_grad],
        "rng": capture_rng(),
        "training_mode": model.training,
        "configuration": config.model_dump(mode="json"),
        "progress": progress,
        "predictor_history": predictor_history,
    }
    weights = {name: tensor.detach().contiguous()
               for name, tensor in model.draft_model.state_dict().items()}
    save_file(weights, str(pending / "model.safetensors"), metadata={"format": "pt"})
    copyfile(config.models.draft / "config.json", pending / "config.json")
    with (pending / "recovery.pt").open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    pending.rename(destination)
    return destination


def read_checkpoint(path: Path, config):
    """Read a committed boundary, rejecting changed learning or serving recipes."""
    return _read_checkpoint(path, config, recipe_fork=False)


def read_recipe_fork(path: Path, config):
    """Read an explicit experiment fork allowing only LR and pass-count changes.

    Unlike ordinary resume, this deliberately begins a changed recipe from the
    parent's complete state. All data, objective, predictor and serving settings
    must still match. The next publication records the new configuration.
    """
    return _read_checkpoint(path, config, recipe_fork=True)


def _read_checkpoint(path: Path, config, *, recipe_fork):
    path = Path(path)
    if path.name.endswith(".pending"):
        raise ValueError("A pending checkpoint is not a committed event boundary.")
    # Opening the export validates its header and completeness without materializing
    # another model-sized copy. load_model later reads these same draft weights.
    with safe_open(path / "model.safetensors", framework="pt", device="cpu"):
        pass
    if (path / "config.json").read_bytes() != (config.models.draft / "config.json").read_bytes():
        raise ValueError("Checkpoint serving configuration differs from the released draft.")
    state = torch.load(path / "recovery.pt", map_location="cpu", weights_only=True)
    if (state["schema_version"] not in (1, 2) or state["boundary"] != "completed_event"
            or state["accumulation"] != 0):
        raise ValueError("Recovery requires a complete supported event boundary.")
    current = config.model_dump(mode="json")
    # Older Graduate checkpoints predate the explicit TAIL/ADAPT fields.
    # Their defaults remain TAIL; this cannot relabel them as ADAPT.
    saved = Configuration.model_validate(state["configuration"]).model_dump(mode="json")
    # Only the branch destination, stopping horizon and resume pointer may change.
    operational = {"events", "output_dir", "resume_from"}
    saved_recipe = {**saved, "online": {key: value for key, value in saved["online"].items()
                                      if key not in operational}}
    current_recipe = {**current, "online": {key: value for key, value in current["online"].items()
                                          if key not in operational}}
    if recipe_fork:
        saved_recipe["training"] = {
            **saved_recipe["training"],
            **{name: current_recipe["training"][name]
               for name in ("learning_rate", "passes_per_event")},
        }
    if saved_recipe != current_recipe:
        operation = "Recipe fork" if recipe_fork else "Resume"
        raise ValueError(f"{operation} configuration changes the saved training, serving or input contract.")
    if config.predictor_training is not None and (
            state["schema_version"] != 2 or state.get("predictor_history") is None
            or state["predictor_history"]["schema"] != "graduate_predictor_history_v2"):
        raise ValueError("Online predictor resume requires embedded history; Step 2 shadow checkpoints cannot activate it implicitly.")
    return state


def restore_training_state(model, optimizer, state):
    """Restore Adam and RNG after the checkpoint's draft was loaded on CPU."""
    trainable = [(name, parameter) for name, parameter in model.named_parameters()
                 if parameter.requires_grad]
    if [name for name, _ in trainable] != state["trainable_names"]:
        raise ValueError("Trainable parameter order differs from the saved optimizer.")
    owned = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    if len(owned) != len(trainable) or any(actual is not expected
                                       for actual, (_, expected) in zip(owned, trainable)):
        raise ValueError("Optimizer parameter order differs from the restored model.")
    optimizer.load_state_dict(state["optimizer"])
    optimizer.zero_grad(set_to_none=True)
    model.train(state["training_mode"])
    # Model construction and optimizer loading may consume RNG. Restore it last,
    # never reseed: the next shuffle and anchor draw continue the saved sequence.
    restore_rng(state["rng"])


def restore_recipe_fork(model, optimizer, state, training):
    """Keep the parent's Adam moments/counters, then apply the requested LR."""
    restore_training_state(model, optimizer, state)
    # load_state_dict restores the parent's parameter-group LR. Override only
    # after that load; every other optimizer field remains the parent's value.
    for group in optimizer.param_groups:
        group["lr"] = training.learning_rate

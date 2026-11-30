"""Explicit configuration for our single method; no experiment-arm registry."""

from pathlib import Path
import tomllib
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Settings(BaseModel):
    # Validate once at the input boundary. Misspelled options must not be ignored.
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class ModelSettings(Settings):
    target: Path = Field(strict=False)
    draft: Path = Field(strict=False)


class CollectionSettings(Settings):
    requests: Path = Field(strict=False)


class OnlineSettings(Settings):
    output_dir: Path = Field(strict=False)
    events: int = Field(gt=0)
    resume_from: Path | None = Field(default=None, strict=False)


class EvaluationSettings(Settings):
    requests: Path = Field(strict=False)
    repeats: int = Field(gt=0)


class TrainingSettings(Settings):
    seed: int = Field(ge=0)
    responses_per_event: int = Field(ge=2)
    passes_per_event: int = Field(gt=0)
    max_optimizer_steps_per_event: int | None = Field(default=None, gt=0)
    microbatch_size: int = Field(ge=1, le=1)
    accumulation_steps: int = Field(gt=0)
    context_limit: int = Field(gt=0)
    max_anchors_per_response: int = Field(gt=0)
    projection_chunk_blocks: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    max_grad_norm: float = Field(gt=0)
    loss_decay_gamma: float = Field(gt=0)
    shuffle_responses: bool
    parameter_dtype: Literal["bfloat16"]
    probability_dtype: Literal["bfloat16"]
    optimizer: Literal["bf16_adamw"]
    learning_rate_schedule: Literal["constant"]
    attention_backend: Literal["flex_attention"]

    @model_validator(mode="after")
    def check_accumulation(self):
        if self.max_optimizer_steps_per_event is not None:
            if self.max_optimizer_steps_per_event * self.accumulation_steps > self.presentations_per_event:
                raise ValueError("The step limit exceeds the configured response/pass budget.")
        elif self.presentations_per_event % self.accumulation_steps:
            raise ValueError("The complete event must contain whole accumulation windows.")
        return self

    @property
    def presentations_per_event(self):
        return self.responses_per_event * self.passes_per_event


class ObjectiveSettings(Settings):
    # These identify the existing method, rather than introducing tuning options.
    first_error_redistribution_fraction: Literal[0.5]
    prefix_probability_smoothing: Literal[0.5]
    prefix_relative_cap: Literal[0.25]
    denominator_epsilon: Literal[1e-6]


class ServingSettings(Settings):
    runtime: Literal["sglang"]
    context_limit: int = Field(gt=0)
    block_size: Literal[16]
    max_new_tokens: int = Field(gt=0)
    concurrency: int = Field(ge=1, le=1)
    greedy: bool
    parameter_dtype: Literal["bfloat16"]
    attention_backend: Literal["fa3"]
    memory_fraction: float = Field(gt=0, lt=1)
    chunked_prefill_tokens: int = Field(gt=0)
    cuda_graphs: bool
    cuda_graph_max_batch_size: int = Field(gt=0)

    @property
    def max_prompt_tokens(self):
        # SGLang 0.5.18 reserves two slots for the full output budget. Its
        # separate input check also requires prompt length < context_limit - 6.
        return min(self.context_limit - self.max_new_tokens - 2, self.context_limit - 7)


class Configuration(Settings):
    models: ModelSettings
    training: TrainingSettings
    objective: ObjectiveSettings
    serving: ServingSettings
    collection: CollectionSettings
    online: OnlineSettings
    evaluation: EvaluationSettings

    def with_draft(self, checkpoint: Path):
        """Select a published draft without changing the shared run configuration."""
        return self.model_copy(update={
            "models": self.models.model_copy(update={"draft": checkpoint}),
        })

    @model_validator(mode="after")
    def check_consistency(self):
        if not (self.training.shuffle_responses and self.serving.greedy and self.serving.cuda_graphs):
            raise ValueError("This recipe requires response shuffling, greedy decoding and CUDA graphs.")
        if self.training.context_limit != self.serving.context_limit:
            raise ValueError("Training and serving must retain the same full context.")
        if self.serving.max_prompt_tokens < 1:
            raise ValueError("The context must leave room for a prompt within SGLang's native limits.")
        if self.serving.block_size > self.training.context_limit:
            raise ValueError("A draft block must fit within the context limit.")
        return self


def load_config(path: Path) -> Configuration:
    """Read TOML; resolve file paths relative to it, never the working directory."""
    path = path.expanduser().resolve()
    with path.open("rb") as stream:
        config = Configuration.model_validate(tomllib.load(stream))

    def resolve_path(file_path):
        return (path.parent / file_path.expanduser()).resolve()

    updates = {
        "models": ModelSettings(
            target=resolve_path(config.models.target),
            draft=resolve_path(config.models.draft),
        )
    }
    updates["collection"] = CollectionSettings(
        requests=resolve_path(config.collection.requests),
    )
    updates["online"] = config.online.model_copy(update={
        "output_dir": resolve_path(config.online.output_dir),
        "resume_from": resolve_path(config.online.resume_from) if config.online.resume_from else None,
    })
    updates["evaluation"] = config.evaluation.model_copy(update={
        "requests": resolve_path(config.evaluation.requests),
    })
    return config.model_copy(update=updates)

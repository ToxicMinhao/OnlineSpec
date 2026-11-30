"""Request schemas and exact-token input bindings for feedback and evaluation."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class GenerationRequest(BaseModel):
    """The runtime renders this text once and records the resulting exact IDs."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    record_id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    role: Literal["feedback", "evaluation"] = "feedback"


def read_requests(path: Path, *, role="feedback") -> list[GenerationRequest]:
    """Read one explicit data role; feedback and evaluation use separate files."""
    requests = [GenerationRequest.model_validate(row) for row in json.loads(Path(path).read_text())]
    if not requests or len({request.record_id for request in requests}) != len(requests):
        raise ValueError("Request input must be nonempty and contain distinct record IDs.")
    for request in requests:
        if request.role != role:
            raise ValueError(f"Expected {role} requests, received {request.role}.")
        if not request.prompt.strip():
            raise ValueError("Request prompts must contain text.")
    return requests


def check_request_split(feedback, evaluation):
    """Evaluation must not reuse a feedback identity or normalized prompt."""
    feedback_ids = {request.record_id for request in feedback}
    feedback_text = {" ".join(request.prompt.split()).casefold() for request in feedback}
    for request in evaluation:
        if (request.record_id in feedback_ids
                or " ".join(request.prompt.split()).casefold() in feedback_text):
            raise ValueError("Feedback and evaluation requests overlap.")


def serialize_requests(prepared_requests):
    """Use the same exact-token input format for collection, evaluation and recovery."""
    return [dict(request.model_dump(), prompt_ids=prompt)
            for request, prompt in prepared_requests]


def restore_requests(rows):
    """Resume saved rendered inputs without invoking the tokenizer again."""
    return [(GenerationRequest(record_id=row["record_id"], prompt=row["prompt"], role=row["role"]),
             row["prompt_ids"]) for row in rows]



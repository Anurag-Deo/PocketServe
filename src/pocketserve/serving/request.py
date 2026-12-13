"""Request state and per-request decoding progress."""

from dataclasses import dataclass, field
from enum import Enum, auto

from pocketserve.serving.sampling import SamplingParams


class RequestState(Enum):
    """States of a request in the scheduler."""

    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


@dataclass
class Request:
    """A prompt, its generated tokens, and its scheduling state."""

    request_id: int
    prompt_ids: list[int]
    params: SamplingParams
    arrival_step: int = 0
    state: RequestState = RequestState.WAITING
    output_ids: list[int] = field(default_factory=list)
    token_steps: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    computed_tokens: int = 0
    allocated_tokens: int = 0
    cache_row: int = -1

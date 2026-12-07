"""Sandbox timeouts bound to the current rollout worker."""

from contextvars import ContextVar
from typing import NamedTuple


class EpisodeTimeouts(NamedTuple):
    command: int
    tool: float


episode_timeouts: ContextVar[EpisodeTimeouts | None] = ContextVar("episode_timeouts", default=None)

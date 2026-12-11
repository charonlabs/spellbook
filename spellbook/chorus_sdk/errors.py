"""Errors raised by ``chorus_sdk``. Every one is a ``ChorusError``."""

from __future__ import annotations


class ChorusError(Exception):
    """Something went wrong talking to MiniChorus.

    Attributes:
        status: The HTTP status MiniChorus answered with, or ``None`` when it
            could not be reached at all (connection refused, DNS, timeout).
        message: MiniChorus' own explanation (its ``detail``) or the
            transport error, without the status prefix.
    """

    def __init__(self, message: str, *, status: int | None = None) -> None:
        self.status = status
        self.message = message
        super().__init__(message if status is None else f"HTTP {status}: {message}")


class ChorusEntityNotFoundError(ChorusError):
    """MiniChorus has no entity by that name (HTTP 404)."""


class ChorusTimeoutError(ChorusError):
    """``send(..., wait=True)`` gave up before the entity finished its turn.

    The message was still delivered and the entity is still working; only
    the program stopped waiting. Read the reply later with ``last(target)``.
    """

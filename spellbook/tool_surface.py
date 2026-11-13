"""Tool surface framing: which tool schemas a session sends, across restarts.

Tool schemas are part of the prefix that signed thinking is bound to. They
are rendered from code and description files, so a Spellbook deploy changes
them between runs; re-rendering on resume would silently invalidate every
thinking block in the conversation.

The session's active schemas are therefore transcript truth
(``IRToolSurfaceRecord``). On resume the freshly rendered schemas are compared
with the recorded frame and the prefix policy decides:

- ``legacy``: adopt the new schemas (today's behaviour), but record the change
  and tell the entity what changed instead of swapping its tools silently.
- ``epoch``: keep the recorded frame byte-for-byte; the code change waits for
  the next prefix epoch (Sleep), and the entity is told that too.

Pure functions only — ``SessionManager`` composes them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import PrefixPolicy
from .ir_types import (
    IRFooterQueueRecord,
    IRRecord,
    IRToolSurfaceRecord,
    ToolSurfaceReason,
)

TOOL_SURFACE_FOOTER_KEY = "tool_surface_changed"


@dataclass(frozen=True, slots=True)
class ToolSurfaceDiff:
    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    changed: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        return not (self.added or self.removed or self.changed)

    def describe(self) -> str:
        parts: list[str] = []
        if self.added:
            parts.append(f"added {', '.join(self.added)}")
        if self.removed:
            parts.append(f"removed {', '.join(self.removed)}")
        if self.changed:
            parts.append(f"changed {', '.join(self.changed)}")
        return "; ".join(parts) if parts else "no named changes"


@dataclass(frozen=True, slots=True)
class ToolSurfaceResolution:
    """What to send, and what (if anything) to record and disclose."""

    schemas: list[dict[str, Any]]
    record_reason: ToolSurfaceReason | None = None
    diff: ToolSurfaceDiff | None = None
    # True when code has changed but the recorded frame is kept until the
    # next prefix epoch.
    refresh_pending: bool = False

    @property
    def footer_text(self) -> str | None:
        if self.diff is None or self.diff.empty:
            return None
        if self.refresh_pending:
            removed_note = (
                " Removed tools stay listed until then but decline if called."
                if self.diff.removed
                else ""
            )
            return (
                "Your tool definitions changed in code since this session was "
                f"framed ({self.diff.describe()}). You keep the definitions you "
                "have until your next Sleep, which refreshes them — keeping the "
                f"frame stable keeps your reasoning valid.{removed_note}"
            )
        return (
            f"Your tool definitions changed since you last ran: {self.diff.describe()}."
        )


def _schema_name(schema: dict[str, Any]) -> str:
    name = schema.get("name")
    if isinstance(name, str):
        return name
    function = schema.get("function")
    if isinstance(function, dict) and isinstance(function.get("name"), str):
        return function["name"]
    return repr(sorted(schema))


def diff_tool_schemas(
    old: list[dict[str, Any]], new: list[dict[str, Any]]
) -> ToolSurfaceDiff:
    old_by_name = {_schema_name(s): s for s in old}
    new_by_name = {_schema_name(s): s for s in new}
    return ToolSurfaceDiff(
        added=tuple(n for n in new_by_name if n not in old_by_name),
        removed=tuple(n for n in old_by_name if n not in new_by_name),
        changed=tuple(
            n
            for n in new_by_name
            if n in old_by_name and old_by_name[n] != new_by_name[n]
        ),
    )


def resolve_tool_surface(
    *,
    provider: str,
    current: list[dict[str, Any]],
    frozen: IRToolSurfaceRecord | None,
    policy: PrefixPolicy,
    is_new_session: bool,
) -> ToolSurfaceResolution:
    if frozen is None:
        return ToolSurfaceResolution(
            schemas=current,
            record_reason="session_start" if is_new_session else "baseline",
        )
    if frozen.provider != provider:
        # A provider switch re-renders everything anyway; nothing to keep.
        return ToolSurfaceResolution(schemas=current, record_reason="resume_refresh")
    if frozen.schemas == current:
        return ToolSurfaceResolution(schemas=frozen.schemas)
    diff = diff_tool_schemas(frozen.schemas, current)
    if policy == "epoch":
        return ToolSurfaceResolution(
            schemas=frozen.schemas, diff=diff, refresh_pending=True
        )
    return ToolSurfaceResolution(
        schemas=current, record_reason="resume_refresh", diff=diff
    )


def footer_already_queued(records: list[IRRecord], *, key: str, text: str) -> bool:
    """True when the latest footer queued under ``key`` had exactly ``text``.

    A pending refresh is disclosed once, not on every restart until Sleep."""
    for record in reversed(records):
        if isinstance(record, IRFooterQueueRecord) and record.footer.key == key:
            return record.footer.text == text
    return False

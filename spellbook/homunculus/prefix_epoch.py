"""Prefix epochs: append-only provider rendering between Sleeps.

Signed thinking is bound to everything before it. Under
``prefix_policy="epoch"`` the provider-facing context may only change at its
end, except at a **prefix epoch**. Canonical awareness state still changes
the moment the entity acts — a Forget flips a block's mode, a TTL expires, a
facet pin lands, and records are written — but provider rendering follows the
**snapshot taken at the latest epoch**:

- which tool results render collapsed,
- which mode (and facet pins) each semantic block renders in,
- the thinking horizon: thinking recorded before it is never sent again.

An epoch (Sleep, forced Sleep) catches the snapshot up with canonical state in
one step: one cache rewrite and one deliberate thinking reset per epoch,
instead of an invalidation on every TTL expiry.

Blocks crystallized after the snapshot render full, which is what canonical
rendering would also show for a new block — detection never changes what is
sent. ``legacy`` policy bypasses all of this and renders canonical state.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field

from ..ir_types import (
    IRBlock,
    IRBlockRenderState,
    IRPrefixEpochRecord,
    IRProviderBlock,
    IRSemanticBlock,
    IRThinkingBlock,
    PrefixEpochReason,
)

REDACTED_THINKING_KIND = "redacted_thinking"
PREFIX_EPOCH_FOOTER_KEY = "prefix_epoch"
SERVER_CLEARING_FOOTER_KEY = "server_tool_clearing"


def is_thinking(block: IRBlock) -> bool:
    """Thinking in any form that belongs to a signed thinking chain."""
    return isinstance(block, IRThinkingBlock) or (
        isinstance(block, IRProviderBlock) and block.kind == REDACTED_THINKING_KIND
    )


def build_epoch_record(
    *,
    phase: str,
    reason: PrefixEpochReason,
    thinking_horizon: int,
    collapsed_call_ids: Iterable[str],
    semantic_blocks: Sequence[IRSemanticBlock],
) -> IRPrefixEpochRecord:
    """Snapshot canonical render state. Session/turn fields are stamped by the
    recorder when the record is written."""
    return IRPrefixEpochRecord(
        session_id="",
        phase="taken" if phase == "taken" else "requested",
        reason=reason,
        thinking_horizon=thinking_horizon,
        collapsed_call_ids=sorted(set(collapsed_call_ids)),
        block_render=[
            IRBlockRenderState(
                block_id=block.id,
                mode=block.mode,
                facet_pins=list(block.facet_pins),
            )
            for block in semantic_blocks
        ],
        turn=0,
        turn_id="",
    )


@dataclass(frozen=True)
class EpochSnapshot:
    """The rendering contract for the current epoch."""

    record: IRPrefixEpochRecord
    _render: dict[str, IRBlockRenderState] = field(default_factory=dict)

    @classmethod
    def from_record(cls, record: IRPrefixEpochRecord) -> EpochSnapshot:
        return cls(
            record=record,
            _render={state.block_id: state for state in record.block_render},
        )

    @property
    def thinking_horizon(self) -> int:
        return self.record.thinking_horizon

    @property
    def collapsed_call_ids(self) -> frozenset[str]:
        return frozenset(self.record.collapsed_call_ids)

    def view(self, block: IRSemanticBlock) -> IRSemanticBlock:
        """The block as it renders this epoch."""
        state = self._render.get(block.id)
        if state is None:
            # Crystallized since the snapshot: renders full, as it did when it
            # was ordinary tail content. Later Forgets wait for the next epoch.
            if block.mode == "full" and not block.facet_pins:
                return block
            return block.model_copy(update={"mode": "full", "facet_pins": []})
        if state.mode == block.mode and state.facet_pins == block.facet_pins:
            return block
        return block.model_copy(
            update={"mode": state.mode, "facet_pins": list(state.facet_pins)}
        )

    def renders_differently(self, block: IRSemanticBlock) -> bool:
        return self.view(block) is not block

    def pre_horizon_thinking(self, context_blocks: Sequence[IRBlock]) -> set[int]:
        """Identities of thinking blocks below the horizon (rendered blocks
        are the same objects as the canonical context blocks they come from)."""
        horizon = min(self.thinking_horizon, len(context_blocks))
        return {id(block) for block in context_blocks[:horizon] if is_thinking(block)}


def strip_thinking(
    rendered: Sequence[IRBlock], drop_ids: Collection[int]
) -> list[IRBlock]:
    if not drop_ids:
        return list(rendered)
    return [block for block in rendered if id(block) not in drop_ids]


def epoch_disclosure(
    *,
    reason: PrefixEpochReason,
    collapsed_now: int,
    blocks_rerendered: int,
    thinking_dropped: bool,
) -> str | None:
    """What the entity is told when an epoch lands (None when nothing it can
    perceive changed)."""
    if reason == "policy_adopted":
        return (
            "Your context now stays append-only between Sleeps. Sleep is how "
            "your memory settles: older blocks soften to summaries and your "
            "context is re-rendered then. Pins take effect in your memory at "
            "once and are honored at that Sleep. Reflect shows your memory as "
            "it stands, and Recall reaches back into any settled block. Keeping "
            "everything before your reasoning unchanged keeps that reasoning "
            "valid."
        )
    if reason not in ("sleep", "forced_sleep"):
        return None
    parts = ["Your context was re-rendered at this Sleep"]
    details: list[str] = []
    if blocks_rerendered:
        details.append(f"{blocks_rerendered} memory block(s) at new fidelity")
    if collapsed_now:
        details.append(f"{collapsed_now} tool result(s) collapsed")
    if details:
        parts.append(f" ({'; '.join(details)})")
    parts.append(".")
    if thinking_dropped:
        parts.append(
            " Your reasoning traces from before it aren't carried forward; "
            "your words, tool calls and memory are."
        )
    return "".join(parts)

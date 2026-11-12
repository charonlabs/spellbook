"""Server-side tool-result clearing for prefix-epoch sessions.

Between prefix epochs the client may not edit the prefix, so relief from old
tool results comes from Anthropic's ``clear_tool_uses_20250919`` context edit,
which is exempt from the signed-thinking prefix check.

Probed behaviour (docs/signed-thinking-v2-investigation.md, P3):

- with a ``tool_uses`` trigger T and keep K, clearing is **chunked with
  hysteresis**: once more than T tool uses are uncleared, the oldest are
  cleared down to K, so ``cleared = chunk * floor((M - K) / chunk)`` for
  ``M > T`` with ``chunk = T + 1 - K``;
- it is computed afresh per request — **deterministic in M** — so the client
  can know exactly which results the server is clearing;
- it counts tool uses, not rounds, and **excluded tools are invisible** to it;
- between chunk events caching is ~100%; at a chunk event, automatic caching
  alone misses from the top. An explicit breakpoint parked on the tool_use of
  the first uncleared result keeps everything before it cached.
- it is stateless: if M drops (Sleep compacts old tool uses) cleared results
  reappear, so each epoch materializes them as client-side collapses.
- on the request where uncleared tool uses equal the trigger the server
  injects a visible "write down what you need" notice — and that request is
  unreliable (4/4 opaque 400s at T=20 on the first cycle; 4/9 failures at
  T=12). Sending (trigger+1, keep+1) for exactly that request keeps the chunk
  size, so the cleared set is identical (cleared = chunk * floor((M-K-1)/chunk)
  = chunk * n there, since T-K-1 = chunk-2), the rendered prompt is identical
  (full cache read, zero write), and no notice is injected. Probed 4/4 + 1/1.
- results too short to be worth clearing are invisible to it, exactly like
  excluded tools: an all-text result of 1-46 characters (summed across text
  blocks) is neither counted nor cleared; 47+ is. Empty results and results
  carrying an image are counted. (count_tokens bisection, 2026-11-12.) Agentic
  sessions are full of these ("File written"), so the client must skip them too.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .config import SpellbookConfig
from .ir_types import (
    IRBlock,
    IRImageBlock,
    IRToolCallBlock,
    IRToolResultBlock,
    IRToolTextBlock,
)

CONTEXT_MANAGEMENT_BETA = "context-management-2025-06-27"
CLEAR_TOOL_USES = "clear_tool_uses_20250919"
DEFAULT_CLEAR_TRIGGER = 20
DEFAULT_CLEAR_KEEP = 8
# All-text results shorter than this (in characters) are invisible to the
# server's counter (the placeholder that would replace them is 44 characters).
MIN_COUNTED_RESULT_CHARS = 47
# Parity with the client TTL's skip list (homunculus.tool_result_ttl
# AUTO_TTL_SKIP_TOOLS; a test pins them equal). Literal here so backends can
# import this module without importing the Homunculus.
DEFAULT_EXCLUDE_TOOLS: tuple[str, ...] = ("Forget", "ForgetToolResult", "Pin", "Skill")


# The notice the server appends after the final tool result on the request
# where uncleared tool uses equal the trigger (P3, quoted verbatim by the model;
# keep-1 because the model's next call joins the kept window). Spellbook never
# sends that request (see ``edit``); the weekly probe still diffs the live text
# against this and checks that the shift keeps it away.
CLEARING_WARNING_TEMPLATE = (
    "All but the {kept} most recent function calls and results will be cleared "
    "from your context soon. Make sure to write down any information you might "
    "need to remember for the future before that happens, ONLY if you have not "
    "done so already"
)


@dataclass(frozen=True, slots=True)
class ServerToolClearing:
    trigger: int = DEFAULT_CLEAR_TRIGGER
    keep: int = DEFAULT_CLEAR_KEEP
    exclude_tools: tuple[str, ...] = DEFAULT_EXCLUDE_TOOLS

    def __post_init__(self) -> None:
        if not 0 <= self.keep < self.trigger:
            raise ValueError("server tool clearing needs 0 <= keep < trigger")

    @property
    def chunk(self) -> int:
        return self.trigger + 1 - self.keep

    def edit(self, tool_uses: int | None = None) -> dict[str, object]:
        """The context edit for a request carrying ``tool_uses`` counted tool
        uses. At the warning state it shifts trigger and keep by one, which
        clears exactly the same results without the server's notice."""
        trigger, keep = self.trigger, self.keep
        if tool_uses is not None and self.warns(tool_uses):
            trigger, keep = trigger + 1, keep + 1
        edit: dict[str, object] = {
            "type": CLEAR_TOOL_USES,
            "trigger": {"type": "tool_uses", "value": trigger},
            "keep": {"type": "tool_uses", "value": keep},
        }
        if self.exclude_tools:
            edit["exclude_tools"] = list(self.exclude_tools)
        return edit

    def cleared_count(self, tool_uses: int) -> int:
        if tool_uses <= self.trigger:
            return 0
        return self.chunk * ((tool_uses - self.keep) // self.chunk)

    def warns(self, tool_uses: int) -> bool:
        """True on the request where the server injects its "will be cleared
        soon" notice: uncleared tool uses exactly at the trigger (P3)."""
        return tool_uses - self.cleared_count(tool_uses) == self.trigger

    def expected_warning(self) -> str:
        return CLEARING_WARNING_TEMPLATE.format(kept=max(0, self.keep - 1))

    def counted_calls(
        self, blocks: Sequence[IRBlock]
    ) -> list[tuple[int, IRToolCallBlock]]:
        """Tool uses the server counts, in order: not excluded, and with a
        result long enough (or non-text) to be worth clearing."""
        excluded = set(self.exclude_tools)
        counted_results = {
            block.call_id
            for block in blocks
            if isinstance(block, IRToolResultBlock) and server_counts_result(block)
        }
        return [
            (index, block)
            for index, block in enumerate(blocks)
            if isinstance(block, IRToolCallBlock)
            and block.tool not in excluded
            and block.call_id in counted_results
        ]

    def cleared_call_ids(self, blocks: Sequence[IRBlock]) -> list[str]:
        """Call ids whose results the server is clearing for this request."""
        calls = self.counted_calls(blocks)
        return [call.call_id for _, call in calls[: self.cleared_count(len(calls))]]

    def frontier_index(self, blocks: Sequence[IRBlock]) -> int | None:
        """Index of the tool_use whose result is the first not cleared — where
        the cache breakpoint parks so a chunk event only rewrites what follows.
        None before the first chunk event (automatic caching suffices)."""
        calls = self.counted_calls(blocks)
        cleared = self.cleared_count(len(calls))
        if cleared == 0 or cleared >= len(calls):
            return None
        return calls[cleared][0]


def server_counts_result(block: IRToolResultBlock) -> bool:
    """Whether server-side clearing counts (and may clear) this result."""
    if any(isinstance(part, IRImageBlock) for part in block.content):
        return True
    chars = sum(
        len(part.text) for part in block.content if isinstance(part, IRToolTextBlock)
    )
    return chars == 0 or chars >= MIN_COUNTED_RESULT_CHARS


def server_tool_clearing_for(config: SpellbookConfig) -> ServerToolClearing | None:
    """Server clearing applies to Anthropic sessions on the epoch policy."""
    if config.provider != "anthropic" or config.prefix_policy != "epoch":
        return None
    return ServerToolClearing()

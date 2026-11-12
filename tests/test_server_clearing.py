from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from anthropic import AsyncAnthropic
import pytest

from spellbook.backends import build_backend
from spellbook.backends.anthropic import AnthropicBackend, AnthropicGenerationStream
from spellbook.config import SpellbookConfig
from spellbook.homunculus.tool_result_ttl import AUTO_TTL_SKIP_TOOLS
from spellbook.ir_types import (
    IRBlock,
    IRContextEdit,
    IRGeneration,
    IRToolCallBlock,
    IRToolResultBlock,
    IRToolResultTTLRecord,
    IRToolTextBlock,
    IRUserTextBlock,
)
from spellbook.server_clearing import (
    CONTEXT_MANAGEMENT_BETA,
    DEFAULT_EXCLUDE_TOOLS,
    ServerToolClearing,
    server_tool_clearing_for,
)
from tests.test_prefix_epoch import (
    _homunculus,
    _land_sleep,
    _pending_footer_text,
    _rehydrated,
)


def _rounds(
    n: int, *, tool: str = "Read", width: int = 1, start: int = 0
) -> list[IRBlock]:
    blocks: list[IRBlock] = (
        [IRUserTextBlock(text="go", origin="human")] if start == 0 else []
    )
    k = start
    for _ in range(n):
        calls, results = [], []
        for _ in range(width):
            calls.append(IRToolCallBlock(call_id=f"c{k:03d}", tool=tool, input={}))
            results.append(
                IRToolResultBlock(
                    call_id=f"c{k:03d}",
                    tool=tool,
                    content=[
                        IRToolTextBlock(text=f"page {k}: " + "lorem ipsum dolor " * 4)
                    ],
                )
            )
            k += 1
        blocks.extend(calls)
        blocks.extend(results)
    return blocks


# --- the probed algorithm (P3) -------------------------------------------------


def test_chunked_hysteresis_matches_the_p3_probe_table() -> None:
    probe = ServerToolClearing(trigger=12, keep=8, exclude_tools=())
    assert [probe.cleared_count(m) for m in (10, 12, 13, 14, 15, 16, 17, 18)] == [
        0,
        0,
        5,
        5,
        5,
        5,
        5,
        10,
    ]
    # E: parallel width 5 — counted per tool use.
    assert [probe.cleared_count(m) for m in (15, 20)] == [5, 10]
    # The server's "will be cleared soon" warning: uncleared == trigger.
    assert [m for m in range(10, 30) if probe.warns(m)] == [12, 17, 22, 27]


def test_excluded_tools_are_invisible_to_the_counter() -> None:
    probe = ServerToolClearing(trigger=12, keep=8, exclude_tools=("recall",))
    blocks: list[IRBlock] = []
    for k in range(22):  # every 3rd call excluded: 15 counted, 7 recall
        tool = "recall" if k % 3 == 2 else "fetch"
        blocks.append(IRToolCallBlock(call_id=f"c{k}", tool=tool, input={}))
        blocks.append(_result(f"c{k}", "x" * 60, tool=tool))
    assert len(probe.cleared_call_ids(blocks)) == 5
    assert probe.cleared_call_ids(blocks[:16]) == []  # 11 counted <= 12


def _result(call_id: str, text: str | None, *, tool: str = "Read", image: bool = False):
    from spellbook.ir_types import IRImageBase64Source, IRImageBlock

    content: list[Any] = [] if text is None else [IRToolTextBlock(text=text)]
    if image:
        content.append(
            IRImageBlock(
                origin="tool",
                source=IRImageBase64Source(media_type="image/png", data="AAAA"),
            )
        )
    return IRToolResultBlock(call_id=call_id, tool=tool, content=content)


@pytest.mark.parametrize(
    ("text", "image", "counted"),
    [
        ("x" * 46, False, False),  # probed: invisible
        ("x" * 47, False, True),  # probed: counted
        ("File written successfully.", False, False),
        ("", False, True),  # probed: empty results are counted
        (None, False, True),
        ("ok", True, True),  # probed: anything with an image is counted
    ],
)
def test_short_text_results_are_invisible_like_the_server(
    text: str | None, image: bool, counted: bool
) -> None:
    from spellbook.server_clearing import server_counts_result

    assert server_counts_result(_result("c", text, image=image)) is counted


def test_split_text_blocks_sum_their_length() -> None:
    from spellbook.server_clearing import server_counts_result

    block = IRToolResultBlock(
        call_id="c",
        tool="Read",
        content=[IRToolTextBlock(text="x" * 24), IRToolTextBlock(text="x" * 23)],
    )
    assert server_counts_result(block)  # probed: 24 + 23 counted


def test_invisible_results_shift_the_count_like_the_probe() -> None:
    # Probe: 13 short results then 20 long ones -> only 20 counted (warning state).
    clearing = ServerToolClearing()
    blocks: list[IRBlock] = []
    for k in range(33):
        blocks.append(IRToolCallBlock(call_id=f"c{k}", tool="Read", input={}))
        blocks.append(_result(f"c{k}", "short" if k < 13 else "x" * 200))
    calls = clearing.counted_calls(blocks)
    assert len(calls) == 20
    assert clearing.warns(len(calls))
    assert clearing.cleared_call_ids(blocks) == []


def test_frontier_parks_on_first_uncleared_tool_use() -> None:
    clearing = ServerToolClearing()  # T=20, K=8, chunk 13
    blocks = _rounds(21)
    assert clearing.cleared_call_ids(blocks) == [f"c{k:03d}" for k in range(13)]
    index = clearing.frontier_index(blocks)
    assert index is not None
    frontier = blocks[index]
    assert isinstance(frontier, IRToolCallBlock) and frontier.call_id == "c013"
    assert clearing.frontier_index(_rounds(20)) is None


def test_default_exclusions_match_client_ttl_skip_list() -> None:
    assert set(DEFAULT_EXCLUDE_TOOLS) == AUTO_TTL_SKIP_TOOLS


def test_only_anthropic_epoch_sessions_clear(tmp_path: Path) -> None:
    def cfg(**kw: Any) -> SpellbookConfig:
        return SpellbookConfig(cwd=tmp_path, model="claude-opus-5-5", **kw)

    assert server_tool_clearing_for(cfg()) is None
    assert server_tool_clearing_for(cfg(prefix_policy="epoch")) == ServerToolClearing()


# --- backend wire shape ------------------------------------------------------------


def _surface(backend: AnthropicBackend, blocks: list[IRBlock], **kw: Any):
    return backend.build_request_surface(
        model="claude-opus-5-5",
        system="s",
        blocks=blocks,
        tools=[],
        max_output_tokens=1024,
        effort="high",
        **kw,
    )


def _marked_tool_use_ids(messages: list[Any]) -> list[str]:
    return [
        part["id"]
        for message in messages
        for part in message["content"]
        if isinstance(part, dict)
        and part.get("type") == "tool_use"
        and "cache_control" in part
    ]


def test_epoch_backend_sends_context_management_and_parks_breakpoint(
    tmp_path: Path,
) -> None:
    backend = cast(
        AnthropicBackend,
        build_backend(
            SpellbookConfig(
                cwd=tmp_path, model="claude-opus-5-5", prefix_policy="epoch"
            )
        ),
    )
    surface = _surface(backend, _rounds(21))
    assert surface.context_management == {"edits": [ServerToolClearing().edit()]}
    assert CONTEXT_MANAGEMENT_BETA in surface.betas
    assert _marked_tool_use_ids(cast(list[Any], surface.messages)) == ["c013"]
    # Before the first chunk event nothing is parked.
    assert (
        _marked_tool_use_ids(cast(list[Any], _surface(backend, _rounds(20)).messages))
        == []
    )


def test_frontier_breakpoint_coexists_with_fork_breakpoint(tmp_path: Path) -> None:
    backend = AnthropicBackend(
        client=cast(AsyncAnthropic, SimpleNamespace()),
        server_tool_clearing=ServerToolClearing(),
    )
    blocks = _rounds(21)
    surface = _surface(backend, blocks, cache_breakpoint_before=len(blocks))
    marked = [
        part
        for message in cast(list[Any], surface.messages)
        for part in message["content"]
        if isinstance(part, dict) and "cache_control" in part
    ]
    assert len(marked) == 2


def test_legacy_backend_sends_no_context_management(tmp_path: Path) -> None:
    backend = cast(
        AnthropicBackend,
        build_backend(SpellbookConfig(cwd=tmp_path, model="claude-opus-5-5")),
    )
    surface = _surface(backend, _rounds(25))
    assert surface.context_management is None
    assert CONTEXT_MANAGEMENT_BETA not in surface.betas


@pytest.mark.asyncio
async def test_applied_edits_are_parsed_from_message_delta() -> None:
    from tests.test_anthropic_backend import (
        _drain_stream,
        _FakeAnthropicStreamContext,
        _final_text_message,
    )

    events = [
        SimpleNamespace(
            type="message_delta",
            context_management={
                "applied_edits": [
                    {
                        "type": "clear_tool_uses_20250919",
                        "cleared_tool_uses": 13,
                        "cleared_input_tokens": 9000,
                    }
                ]
            },
        )
    ]
    stream = AnthropicGenerationStream(
        cast(Any, _FakeAnthropicStreamContext(events, _final_text_message())),
        model="claude-opus-5-5",
    )
    generation = await _drain_stream(stream)
    assert generation.context_edits == [
        IRContextEdit(
            type="clear_tool_uses_20250919",
            cleared_tool_uses=13,
            cleared_input_tokens=9000,
        )
    ]


# --- homunculus: disclosure + epoch materialization ----------------------------------


def _generation(cleared: int | None) -> IRGeneration:
    edits = (
        []
        if cleared is None
        else [IRContextEdit(type="clear_tool_uses_20250919", cleared_tool_uses=cleared)]
    )
    return IRGeneration(
        model="m", blocks=[], stop_reason="end_turn", usage=None, context_edits=edits
    )


@pytest.mark.asyncio
async def test_restart_does_not_redisclose_existing_clearing(tmp_path: Path) -> None:
    homunculus, _ = _homunculus(tmp_path)
    homunculus._server_tool_clearing = ServerToolClearing()
    await homunculus.rehydrate(_rehydrated(tmp_path, _rounds(21)))
    homunculus.start_epochs()
    await homunculus.integrate_generation(_generation(13))
    assert _pending_footer_text(homunculus, "server_tool_clearing") is None


@pytest.mark.asyncio
async def test_chunk_events_are_disclosed_once_each(tmp_path: Path) -> None:
    homunculus, _ = _homunculus(tmp_path)
    homunculus._server_tool_clearing = ServerToolClearing()
    await homunculus.rehydrate(_rehydrated(tmp_path, []))
    homunculus.start_epochs()

    await homunculus.integrate_generation(_generation(13))
    text = _pending_footer_text(homunculus, "server_tool_clearing")
    assert text is not None and "clears 13" in text and "8 most recent" in text
    homunculus._footer_c._pending.clear()
    await homunculus.integrate_generation(_generation(13))
    assert _pending_footer_text(homunculus, "server_tool_clearing") is None
    await homunculus.integrate_generation(_generation(26))
    assert "clears 26" in (
        _pending_footer_text(homunculus, "server_tool_clearing") or ""
    )


@pytest.mark.asyncio
async def test_sleep_epoch_materializes_server_cleared_results(tmp_path: Path) -> None:
    from pydantic import TypeAdapter

    from spellbook.ir_types import IRRecord

    blocks = _rounds(21)
    homunculus, transcript = _homunculus(tmp_path)
    homunculus._server_tool_clearing = ServerToolClearing()
    await homunculus.rehydrate(_rehydrated(tmp_path, blocks))
    homunculus.start_epochs()

    rendered = await homunculus.render_context([])
    assert rendered == blocks  # client never edits between epochs

    _land_sleep(homunculus)
    rendered = await homunculus.render_context([])
    results = [b for b in rendered if isinstance(b, IRToolResultBlock)]
    original = [b for b in blocks if isinstance(b, IRToolResultBlock)]
    collapsed = [r.call_id for r, o in zip(results, original, strict=True) if r != o]
    assert collapsed == [f"c{k:03d}" for k in range(13)]

    adapter: TypeAdapter[Any] = TypeAdapter(IRRecord)
    records = [
        adapter.validate_json(line)
        for line in transcript.read_text().splitlines()
        if line
    ]
    sources = {r.source for r in records if isinstance(r, IRToolResultTTLRecord)}
    assert sources == {"server_clear"}

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from pydantic import TypeAdapter
import pytest

from spellbook.backends import build_backend
from spellbook.backends.model_backend import RequestSurface, TokenCounter
from spellbook.config import HomunculusConfig, PrefixPolicy, SpellbookConfig
from spellbook.footer import FooterController
from spellbook.fork import ForkRunner
from spellbook.homunculus import Homunculus
from spellbook.inbound import InboundMessageQueue
from spellbook.ir_types import (
    IRAssistantTextBlock,
    IRBlock,
    IRPrefixEpochRecord,
    IRProviderBlock,
    IRRecord,
    IRSemanticBlock,
    IRSemanticBlockRange,
    IRSemanticBlockSummary,
    IRSkillCatalog,
    IRThinkingBlock,
    IRToolCallBlock,
    IRToolResultBlock,
    IRToolTextBlock,
    IRUserTextBlock,
)
from spellbook.nursery import Nursery
from spellbook.recorder import Recorder
from spellbook.rehydrator import RehydrationResult
from spellbook.session_manager import SessionManager
from spellbook.tool_surface import TOOL_SURFACE_FOOTER_KEY
from spellbook.tools.registry import DEFAULT_TOOL_REGISTRY

pytestmark = pytest.mark.asyncio


class _FakeTokenCounter:
    async def count_block_content(self, block: IRBlock) -> int | None:
        return 10

    async def count_blocks(self, blocks: list[IRBlock]) -> int | None:
        return len(blocks) * 10

    async def count_frame(self) -> int | None:
        return 100

    async def count_surface(self, surface: RequestSurface) -> int | None:
        return None


def _homunculus(
    tmp_path: Path, policy: PrefixPolicy = "epoch"
) -> tuple[Homunculus, Path]:
    transcript = tmp_path / "transcript.jsonl"
    config = SpellbookConfig(cwd=tmp_path)
    recorder = Recorder(config, transcript, "session_test", DEFAULT_TOOL_REGISTRY)
    if not transcript.exists():
        recorder.write_session_record(skill_catalog=IRSkillCatalog())
    recorder.start_turn("turn_1", [])
    footer_c = FooterController(inbound_queue=InboundMessageQueue(), recorder=recorder)
    homunculus = Homunculus(
        config=HomunculusConfig(tool_result_ttl_char_threshold=10_000),
        footer_c=footer_c,
        recorder=recorder,
        token_counter=cast(TokenCounter, _FakeTokenCounter()),
        nursery=Nursery(config=config),
        fork_runner=cast(ForkRunner, object()),
        prefix_policy=policy,
    )
    return homunculus, transcript


def _summary_block(start: int, end: int) -> IRSemanticBlock:
    return IRSemanticBlock(
        idx=0,
        title="Early work",
        range=IRSemanticBlockRange(
            title="Early work", start_block=start, end_block=end, completed=True
        ),
        toks=None,
        full_toks=None,
        available_modes=["full", "summary"],
        artifacts=[
            IRSemanticBlockSummary(
                headline="Compact headline",
                text="Compact summary text.",
                facets=[],
                open_thread=None,
                toks=None,
            )
        ],
    )


def _rehydrated(
    tmp_path: Path,
    blocks: list[IRBlock],
    semantic_blocks: list[IRSemanticBlock] | None = None,
    **extra: Any,
) -> RehydrationResult:
    semantic_blocks = semantic_blocks or []
    return RehydrationResult(
        session_id="session_test",
        records=[],
        config=SpellbookConfig(cwd=tmp_path),
        blocks=blocks,
        tools=[],
        last_completed_turn=0,
        pending_footers={},
        completed_semantic_block_ranges=[b.range for b in semantic_blocks],
        buffered_semantic_block_ranges=[],
        semantic_blocks=semantic_blocks,
        plan_proposal=None,
        skill_catalog=IRSkillCatalog(),
        **extra,
    )


def _epoch_records(transcript: Path) -> list[IRPrefixEpochRecord]:
    adapter: TypeAdapter[Any] = TypeAdapter(IRRecord)
    records = [
        adapter.validate_json(line)
        for line in transcript.read_text().splitlines()
        if line
    ]
    return [r for r in records if isinstance(r, IRPrefixEpochRecord)]


def _land_sleep(homunculus: Homunculus) -> None:
    homunculus._request_epoch("sleep")
    homunculus.take_pending_epoch()


def _pending_footer_text(homunculus: Homunculus, key: str) -> str | None:
    footer = homunculus._footer_c._pending.get(key)
    return None if footer is None else footer.text


# --- baselines ---------------------------------------------------------------


async def test_new_epoch_session_takes_a_session_start_baseline(tmp_path: Path) -> None:
    homunculus, transcript = _homunculus(tmp_path)
    await homunculus.rehydrate(_rehydrated(tmp_path, []))
    homunculus.start_epochs()
    [record] = _epoch_records(transcript)
    assert (record.phase, record.reason, record.thinking_horizon) == (
        "taken",
        "session_start",
        0,
    )
    assert _pending_footer_text(homunculus, "prefix_epoch") is None


async def test_legacy_policy_never_takes_epochs(tmp_path: Path) -> None:
    homunculus, transcript = _homunculus(tmp_path, policy="legacy")
    await homunculus.rehydrate(
        _rehydrated(tmp_path, [IRUserTextBlock(text="hi", origin="human")])
    )
    assert homunculus.start_epochs() is None
    homunculus._request_epoch("sleep")
    assert homunculus.take_pending_epoch() is None
    assert _epoch_records(transcript) == []


async def test_adopting_epoch_policy_keeps_thinking_and_discloses(
    tmp_path: Path,
) -> None:
    thinking = IRThinkingBlock(text="t", signature="sig")
    blocks: list[IRBlock] = [
        IRUserTextBlock(text="q", origin="human"),
        thinking,
        IRAssistantTextBlock(text="a"),
    ]
    homunculus, transcript = _homunculus(tmp_path)
    await homunculus.rehydrate(_rehydrated(tmp_path, blocks))
    homunculus.start_epochs()
    [record] = _epoch_records(transcript)
    assert record.reason == "policy_adopted"
    assert record.thinking_horizon == 0
    assert thinking in await homunculus.render_context([])
    text = _pending_footer_text(homunculus, "prefix_epoch")
    assert text is not None and "append-only between Sleeps" in text
    # Forget/ForgetToolResult are legacy-only; the disclosure names what remains.
    assert "Forget" not in text
    for tool in ("Sleep", "Pin", "Reflect", "Recall"):
        assert tool in text


# --- append-only between epochs ------------------------------------------------


async def test_forget_block_waits_for_the_next_sleep(tmp_path: Path) -> None:
    early = IRUserTextBlock(text="Full transcript text.", origin="human")
    tail = IRAssistantTextBlock(text="Tail.")
    homunculus, _ = _homunculus(tmp_path)
    await homunculus.rehydrate(
        _rehydrated(tmp_path, [early, tail], [_summary_block(0, 0)])
    )
    homunculus.start_epochs()

    result = await homunculus.forget(0)
    assert result.compacted
    assert "next Sleep" in result.message
    assert await homunculus.render_context([]) == [early, tail]

    _land_sleep(homunculus)
    rendered = await homunculus.render_context([])
    assert isinstance(rendered[0], IRUserTextBlock) and rendered[0].origin == "memory"
    assert "Compact headline" in rendered[0].text
    disclosure = _pending_footer_text(homunculus, "prefix_epoch")
    assert disclosure is not None and "1 memory block(s) at new fidelity" in disclosure


async def test_forget_tool_result_waits_and_reports_honestly(tmp_path: Path) -> None:
    call = IRToolCallBlock(call_id="toolu_x", tool="Read", input={})
    result = IRToolResultBlock(
        call_id="toolu_x", tool="Read", content=[IRToolTextBlock(text="big\n" * 4)]
    )
    homunculus, _ = _homunculus(tmp_path)
    await homunculus.rehydrate(_rehydrated(tmp_path, [call, result]))
    homunculus.start_epochs()

    message = await homunculus.forget_tool_result("toolu_x")
    assert "until your next Sleep" in message
    assert (await homunculus.render_context([]))[1] == result
    listing, _ = homunculus.render_tool_results(verbose=True)
    assert "expired; collapses at your next Sleep" in listing

    _land_sleep(homunculus)
    collapsed = (await homunculus.render_context([]))[1]
    assert isinstance(collapsed, IRToolResultBlock) and collapsed != result
    disclosure = _pending_footer_text(homunculus, "prefix_epoch")
    assert disclosure is not None and "1 tool result(s) collapsed" in disclosure


async def test_sleep_epoch_strips_only_pre_horizon_thinking(tmp_path: Path) -> None:
    old_thinking = IRThinkingBlock(text="old", signature="s1")
    redacted = IRProviderBlock(
        provider="anthropic",
        kind="redacted_thinking",
        raw={"type": "redacted_thinking", "data": "E"},
    )
    blocks: list[IRBlock] = [
        IRUserTextBlock(text="q", origin="human"),
        old_thinking,
        redacted,
        IRAssistantTextBlock(text="a"),
    ]
    homunculus, transcript = _homunculus(tmp_path)
    await homunculus.rehydrate(_rehydrated(tmp_path, blocks))
    homunculus.start_epochs()
    _land_sleep(homunculus)
    assert _epoch_records(transcript)[-2].phase == "requested"
    assert _epoch_records(transcript)[-1].thinking_horizon == 4

    new_thinking = IRThinkingBlock(text="new", signature="s2")
    rendered = await homunculus.render_context(
        [
            IRUserTextBlock(text="q2", origin="human"),
            new_thinking,
            IRAssistantTextBlock(text="b"),
        ]
    )
    assert old_thinking not in rendered and redacted not in rendered
    assert new_thinking in rendered
    assert [b.text for b in rendered if isinstance(b, IRAssistantTextBlock)] == [
        "a",
        "b",
    ]
    disclosure = _pending_footer_text(homunculus, "prefix_epoch")
    assert disclosure is not None and "reasoning traces" in disclosure


async def test_apply_sleep_frontier_requests_an_epoch(
    tmp_path: Path, monkeypatch
) -> None:
    homunculus, transcript = _homunculus(tmp_path)
    await homunculus.rehydrate(
        _rehydrated(tmp_path, [IRUserTextBlock(text="q", origin="human")])
    )
    homunculus.start_epochs()
    monkeypatch.setattr(
        homunculus._block_manager,
        "apply_frontier_plan",
        lambda plan, source: (object(),),
    )
    homunculus.apply_sleep_frontier(cast(Any, object()), source="planner")
    assert _epoch_records(transcript)[-1].phase == "requested"
    record = homunculus.take_pending_epoch()
    assert record is not None and record.reason == "forced_sleep"
    assert homunculus.take_pending_epoch() is None


# --- persistence ------------------------------------------------------------------


async def test_snapshot_and_requested_epoch_survive_a_restart(tmp_path: Path) -> None:
    early = IRUserTextBlock(text="Full transcript text.", origin="human")
    blocks: list[IRBlock] = [early, IRAssistantTextBlock(text="Tail.")]
    homunculus, transcript = _homunculus(tmp_path)
    await homunculus.rehydrate(_rehydrated(tmp_path, blocks, [_summary_block(0, 0)]))
    homunculus.start_epochs()
    await homunculus.forget(0)
    homunculus._request_epoch("sleep")  # crash before the turn ends

    taken = [r for r in _epoch_records(transcript) if r.phase == "taken"][-1]
    requested = _epoch_records(transcript)[-1]
    assert requested.phase == "requested"

    restarted, _ = _homunculus(tmp_path)
    forgotten = _summary_block(0, 0).model_copy(update={"mode": "summary"})
    await restarted.rehydrate(
        _rehydrated(
            tmp_path,
            blocks,
            [forgotten],
            prefix_epoch=taken,
            prefix_epoch_requested=requested,
        )
    )
    # Until the pending epoch lands, rendering follows the old snapshot.
    assert (await restarted.render_context([]))[0] == early
    record = restarted.start_epochs()
    assert record is not None and record.reason == "sleep"
    rendered = await restarted.render_context([])
    assert isinstance(rendered[0], IRUserTextBlock) and rendered[0].origin == "memory"


# --- session wiring ---------------------------------------------------------------


class _SchemaBackend:
    def __init__(self, schemas: list[dict[str, Any]]):
        self.schemas = schemas

    def build_tool_schemas(self, registry):
        return [dict(s) for s in self.schemas]

    def build_token_counter(self, config, surface_builder):
        return _FakeTokenCounter()


async def test_sleep_epoch_refreshes_the_frozen_tool_surface(
    tmp_path: Path, monkeypatch
) -> None:
    transcript = tmp_path / "t.jsonl"
    a = {"name": "Alpha", "description": "a"}
    b = {"name": "Beta", "description": "b"}
    backend = _SchemaBackend([a])
    monkeypatch.setattr("spellbook.session_manager.build_backend", lambda c: backend)
    config = SpellbookConfig(
        model="claude-opus-5-5", cwd=tmp_path, prefix_policy="epoch"
    )
    await SessionManager.build(transcript_path=transcript, config=config)

    backend.schemas = [a, b]  # a deploy adds a tool
    manager = await SessionManager.build(transcript_path=transcript)
    assert manager.generator.builder.tool_schemas == [a]  # frozen until Sleep

    manager.homunculus._request_epoch("sleep")
    manager.homunculus.take_pending_epoch()
    assert manager.generator.builder.tool_schemas == [a, b]
    rows = [json.loads(line) for line in transcript.read_text().splitlines() if line]
    assert [r["reason"] for r in rows if r.get("ir") == "tool_surface"] == [
        "session_start",
        "epoch",
    ]
    pending = manager.homunculus._footer_c._pending[TOOL_SURFACE_FOOTER_KEY].text
    assert "refreshed at this Sleep: added Beta" in pending


async def test_epoch_policy_backend_sends_drop_block_safety_net(tmp_path: Path) -> None:
    def thinking(policy: PrefixPolicy) -> dict[str, Any] | None:
        backend = build_backend(
            SpellbookConfig(model="claude-opus-5-5", cwd=tmp_path, prefix_policy=policy)
        )
        return backend.build_request_surface(
            model="claude-opus-5-5",
            system="s",
            blocks=[],
            tools=[],
            max_output_tokens=1024,
            effort="high",
        ).thinking

    assert "block_binding" not in (thinking("legacy") or {})
    assert (thinking("epoch") or {})["block_binding"] == {
        "prefix_mismatch_behavior": "drop_block"
    }

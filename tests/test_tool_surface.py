from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from spellbook.config import SpellbookConfig
from spellbook.ir_types import IRFooter, IRFooterQueueRecord, IRToolSurfaceRecord
from spellbook.session_manager import SessionManager
from spellbook.tool_surface import (
    TOOL_SURFACE_FOOTER_KEY,
    diff_tool_schemas,
    footer_already_queued,
    resolve_tool_surface,
)

A = {"name": "Alpha", "description": "a", "input_schema": {"type": "object"}}
B = {"name": "Beta", "description": "b", "input_schema": {"type": "object"}}
B2 = {"name": "Beta", "description": "b, reworded", "input_schema": {"type": "object"}}
C = {"name": "Gamma", "description": "c", "input_schema": {"type": "object"}}


def _frozen(schemas: list[dict[str, Any]], provider: str = "anthropic"):
    return IRToolSurfaceRecord(
        session_id="s",
        provider=provider,
        schemas=schemas,
        reason="session_start",
        turn=0,
        turn_id="",
    )


# --- pure resolution -------------------------------------------------------


def test_diff_names_added_removed_changed() -> None:
    diff = diff_tool_schemas([A, B], [B2, C])
    assert diff.added == ("Gamma",)
    assert diff.removed == ("Alpha",)
    assert diff.changed == ("Beta",)
    assert diff.describe() == "added Gamma; removed Alpha; changed Beta"


def test_new_session_records_session_start() -> None:
    res = resolve_tool_surface(
        provider="anthropic",
        current=[A],
        frozen=None,
        policy="epoch",
        is_new_session=True,
    )
    assert (res.schemas, res.record_reason, res.footer_text) == (
        [A],
        "session_start",
        None,
    )


def test_pre_record_transcript_gets_a_baseline() -> None:
    res = resolve_tool_surface(
        provider="anthropic",
        current=[A],
        frozen=None,
        policy="legacy",
        is_new_session=False,
    )
    assert res.record_reason == "baseline"


def test_unchanged_frame_replays_recorded_schemas_without_a_record() -> None:
    frozen = _frozen([A, B])
    res = resolve_tool_surface(
        provider="anthropic",
        current=[dict(A), dict(B)],
        frozen=frozen,
        policy="epoch",
        is_new_session=False,
    )
    assert res.schemas is frozen.schemas
    assert res.record_reason is None and res.footer_text is None


def test_legacy_adopts_code_change_records_and_discloses() -> None:
    res = resolve_tool_surface(
        provider="anthropic",
        current=[A, B2, C],
        frozen=_frozen([A, B]),
        policy="legacy",
        is_new_session=False,
    )
    assert res.schemas == [A, B2, C]
    assert res.record_reason == "resume_refresh"
    assert res.footer_text is not None
    assert "added Gamma; changed Beta" in res.footer_text


def test_epoch_keeps_frozen_frame_until_next_sleep() -> None:
    frozen = _frozen([A, B])
    res = resolve_tool_surface(
        provider="anthropic",
        current=[A, B2],
        frozen=frozen,
        policy="epoch",
        is_new_session=False,
    )
    assert res.schemas is frozen.schemas
    assert res.record_reason is None
    assert res.refresh_pending is True
    assert res.footer_text is not None and "next Sleep" in res.footer_text
    assert "decline if called" not in res.footer_text


def test_epoch_footer_warns_that_removed_tools_decline() -> None:
    res = resolve_tool_surface(
        provider="anthropic",
        current=[A],
        frozen=_frozen([A, B]),
        policy="epoch",
        is_new_session=False,
    )
    assert res.footer_text is not None
    assert "removed Beta" in res.footer_text
    assert "decline if called" in res.footer_text


def test_provider_switch_rerenders_without_a_misleading_diff() -> None:
    res = resolve_tool_surface(
        provider="openai",
        current=[{"type": "function", "name": "Alpha"}],
        frozen=_frozen([A]),
        policy="epoch",
        is_new_session=False,
    )
    assert res.record_reason == "resume_refresh"
    assert res.footer_text is None


def test_footer_already_queued_checks_latest_with_key() -> None:
    def queued(text: str) -> IRFooterQueueRecord:
        return IRFooterQueueRecord(
            session_id="s",
            footer=IRFooter(
                text=text, type="notif", source="runtime", key=TOOL_SURFACE_FOOTER_KEY
            ),
            turn=0,
            turn_id="",
        )

    records: list[Any] = [queued("old"), queued("new")]
    assert footer_already_queued(records, key=TOOL_SURFACE_FOOTER_KEY, text="new")
    assert not footer_already_queued(records, key=TOOL_SURFACE_FOOTER_KEY, text="old")
    assert not footer_already_queued([], key=TOOL_SURFACE_FOOTER_KEY, text="new")


# --- session build + resume ------------------------------------------------


class _FakeTokenCounter:
    async def count_block_content(self, block):
        return 1

    async def count_blocks(self, blocks):
        return len(blocks)

    async def count_frame(self):
        return 1

    async def count_surface(self, surface):
        return 1


class _SchemaBackend:
    """Renders whatever schemas the test says the code currently produces."""

    def __init__(self, schemas: list[dict[str, Any]]):
        self.schemas = schemas

    def build_tool_schemas(self, registry):
        return [dict(s) for s in self.schemas]

    def build_token_counter(self, config, surface_builder):
        return _FakeTokenCounter()


def _surface_records(transcript: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in transcript.read_text().splitlines() if line]
    return [r for r in rows if r.get("ir") == "tool_surface"]


async def _build(
    transcript: Path, backend: _SchemaBackend, monkeypatch, config=None
) -> SessionManager:
    monkeypatch.setattr("spellbook.session_manager.build_backend", lambda c: backend)
    return await SessionManager.build(transcript_path=transcript, config=config)


def _active_schemas(manager: SessionManager) -> list[dict[str, Any]]:
    return manager.generator.builder._tool_schemas


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["legacy", "epoch"])
async def test_new_session_records_its_frame(
    tmp_path: Path, monkeypatch, policy
) -> None:
    transcript = tmp_path / "t.jsonl"
    config = SpellbookConfig(
        model="claude-opus-5-5", cwd=tmp_path, prefix_policy=policy
    )
    manager = await _build(transcript, _SchemaBackend([A, B]), monkeypatch, config)
    [record] = _surface_records(transcript)
    assert record["reason"] == "session_start"
    assert record["schemas"] == [A, B]
    assert _active_schemas(manager) == [A, B]


@pytest.mark.asyncio
async def test_unchanged_resume_writes_nothing(tmp_path: Path, monkeypatch) -> None:
    transcript = tmp_path / "t.jsonl"
    config = SpellbookConfig(model="claude-opus-5-5", cwd=tmp_path)
    await _build(transcript, _SchemaBackend([A, B]), monkeypatch, config)
    await _build(transcript, _SchemaBackend([A, B]), monkeypatch)
    assert len(_surface_records(transcript)) == 1


@pytest.mark.asyncio
async def test_legacy_resume_adopts_and_records_change(
    tmp_path: Path, monkeypatch
) -> None:
    transcript = tmp_path / "t.jsonl"
    config = SpellbookConfig(
        model="claude-opus-5-5", cwd=tmp_path, prefix_policy="legacy"
    )
    await _build(transcript, _SchemaBackend([A, B]), monkeypatch, config)
    manager = await _build(transcript, _SchemaBackend([A, B2, C]), monkeypatch)

    records = _surface_records(transcript)
    assert [r["reason"] for r in records] == ["session_start", "resume_refresh"]
    assert _active_schemas(manager) == [A, B2, C]
    pending = manager.homunculus._footer_c._pending
    assert TOOL_SURFACE_FOOTER_KEY in pending
    assert "added Gamma; changed Beta" in pending[TOOL_SURFACE_FOOTER_KEY].text


@pytest.mark.asyncio
async def test_epoch_resume_replays_frozen_frame_and_discloses_once(
    tmp_path: Path, monkeypatch
) -> None:
    transcript = tmp_path / "t.jsonl"
    config = SpellbookConfig(
        model="claude-opus-5-5", cwd=tmp_path, prefix_policy="epoch"
    )
    await _build(transcript, _SchemaBackend([A, B]), monkeypatch, config)

    manager = await _build(transcript, _SchemaBackend([A, B2]), monkeypatch)
    assert _active_schemas(manager) == [A, B]
    assert len(_surface_records(transcript)) == 1
    assert TOOL_SURFACE_FOOTER_KEY in manager.homunculus._footer_c._pending

    rows = [json.loads(line) for line in transcript.read_text().splitlines() if line]
    queued = [
        r
        for r in rows
        if r.get("ir") == "footer_queue"
        and r["footer"]["key"] == TOOL_SURFACE_FOOTER_KEY
    ]
    await _build(transcript, _SchemaBackend([A, B2]), monkeypatch)
    rows_after = [
        json.loads(line) for line in transcript.read_text().splitlines() if line
    ]
    queued_after = [
        r
        for r in rows_after
        if r.get("ir") == "footer_queue"
        and r["footer"]["key"] == TOOL_SURFACE_FOOTER_KEY
    ]
    assert len(queued_after) == len(queued) == 1

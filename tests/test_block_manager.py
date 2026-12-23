from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence, cast

import pytest

from spellbook.config import HomunculusConfig, SpellbookConfig
from spellbook.footer import FooterController
from spellbook.fork import (
    BlockDetectorResult,
    BlockSummarizerResult,
    ForkRunner,
    PreparedFork,
)
from spellbook.homunculus.block_detector import BlockDetectorIntegration
from spellbook.homunculus.block_manager import BlockManager
from spellbook.homunculus.token_meter import TokenMeter
from spellbook.ir_types import (
    IRAssistantTextBlock,
    IRBlock,
    IRSemanticBlock,
    IRSemanticBlockFacet,
    IRSemanticBlockPin,
    IRSemanticBlockRange,
    IRSemanticBlockSummary,
    IRSkillCatalog,
    IRTokenRangeCount,
    IRToolCallBlock,
    IRToolResultBlock,
    IRToolTextBlock,
    IRUserTextBlock,
    SemanticBlockApplyModeSource,
)
from spellbook.nursery import Nursery
from spellbook.recorder import Recorder
from spellbook.rehydrator import RehydrationResult, Rehydrator
from spellbook.tools.registry import DEFAULT_TOOL_REGISTRY


def _user(text: str) -> IRUserTextBlock:
    return IRUserTextBlock(text=text, origin="human")


def _tool_call(call_id: str, tool: str = "Bash") -> IRToolCallBlock:
    return IRToolCallBlock(call_id=call_id, tool=tool, input={})


def _tool_result(
    call_id: str,
    tool: str = "Bash",
    text: str = "ok",
) -> IRToolResultBlock:
    return IRToolResultBlock(
        call_id=call_id,
        tool=tool,
        content=[IRToolTextBlock(text=text)],
    )


async def _settle() -> None:
    await asyncio.sleep(0)
    await asyncio.sleep(0)


def _user_blocks(*texts: str) -> list[IRBlock]:
    return [_user(text) for text in texts]


def _semantic_block(
    *,
    idx: int,
    start: int,
    end: int,
    title: str,
) -> IRSemanticBlock:
    semantic_range = IRSemanticBlockRange(
        title=title,
        start_block=start,
        end_block=end,
        completed=True,
    )
    return IRSemanticBlock(
        idx=idx,
        title=title,
        range=semantic_range,
        toks=None,
        full_toks=None,
    )


def _rehydrated(
    *,
    tmp_path: Path,
    blocks: list[IRBlock],
    semantic_blocks: list[IRSemanticBlock],
) -> RehydrationResult:
    return RehydrationResult(
        session_id="session_test",
        records=[],
        config=SpellbookConfig(cwd=tmp_path),
        blocks=blocks,
        tools=[],
        last_completed_turn=0,
        pending_footers={},
        completed_semantic_block_ranges=[block.range for block in semantic_blocks],
        buffered_semantic_block_ranges=[],
        semantic_blocks=semantic_blocks,
        plan_proposal=None,
        skill_catalog=IRSkillCatalog(),
    )


class _FakeMeter:
    def __init__(self) -> None:
        self.tok_counter = self

    async def count_range(
        self, blocks: list[IRBlock], start: int, end: int
    ) -> IRTokenRangeCount | None:
        return IRTokenRangeCount(
            tokens=end - start,
            method="prefix_delta",
            exact=True,
        )

    async def count_slice(
        self, blocks: list[IRBlock], start: int, end: int
    ) -> IRTokenRangeCount | None:
        return IRTokenRangeCount(
            tokens=end - start,
            method="api",
            exact=True,
        )

    async def count_blocks(self, blocks: list[IRBlock]) -> int | None:
        return len(blocks) * 10


class _FakeRecorder:
    def __init__(self, transcript_path: Path | None = None) -> None:
        self.transcript_path = transcript_path
        self.semantic_blocks: list[IRSemanticBlock] = []
        self.applied_modes: list[tuple[str, str]] = []
        self.artifacts: list[tuple[IRSemanticBlockSummary, str]] = []
        self.detected: list[BlockDetectorResult] = []
        self.metrics: list[tuple[IRTokenRangeCount, str]] = []
        self.pins: list[tuple[IRSemanticBlockPin, str]] = []

    def write_semantic_block(self, block: IRSemanticBlock) -> None:
        self.semantic_blocks.append(block)

    def apply_semantic_block_mode(
        self, mode: str, block_id: str, source: SemanticBlockApplyModeSource
    ) -> None:
        self.applied_modes.append((mode, block_id))

    def write_block_artifact(
        self, artifact: IRSemanticBlockSummary, block_id: str
    ) -> None:
        self.artifacts.append((artifact, block_id))

    def detect_blocks(self, result: BlockDetectorResult) -> None:
        self.detected.append(result)

    def write_block_metrics(self, toks: IRTokenRangeCount, block_id: str) -> None:
        self.metrics.append((toks, block_id))

    def apply_block_pin(self, pin: IRSemanticBlockPin, block_id: str) -> None:
        self.pins.append((pin, block_id))


class _FakeFooter:
    def __init__(self) -> None:
        self.queued: list[dict[str, object]] = []

    def queue_footer(self, **kwargs: object) -> None:
        self.queued.append(kwargs)


class _FakeDebugEmitter:
    def __init__(self) -> None:
        self.alerts: list[dict[str, object]] = []
        self.debug_events: list[dict[str, object]] = []

    def alert(self, **kwargs: object) -> None:
        self.alerts.append(kwargs)

    def debug(self, **kwargs: object) -> None:
        self.debug_events.append(kwargs)


class _FakeDetector:
    def __init__(self, completed: list[IRSemanticBlockRange]):
        self.completed = completed
        self.integrated_forks: list[str] = []

    def rehydrate(self, rehydrated: RehydrationResult) -> None:
        return None

    async def maybe_detect(
        self, blocks: Sequence[IRBlock], first_block_id: int
    ) -> PreparedFork:
        async def _run() -> BlockDetectorResult:
            return BlockDetectorResult(completed=self.completed, still_buffered=[])

        return PreparedFork(coro=_run(), fork_id="detector_test")

    def integrate_result(
        self, result: BlockDetectorResult, fork_id: str
    ) -> list[IRSemanticBlockRange]:
        self.integrated_forks.append(fork_id)
        return result.completed

    def simulate_result(self, result: BlockDetectorResult) -> BlockDetectorIntegration:
        return BlockDetectorIntegration(
            result=result,
            completed=result.completed,
            deferred_completed=[],
            discarded_ranges=[],
        )

    def integrate_prepared_result(
        self, integration: BlockDetectorIntegration, fork_id: str
    ) -> list[IRSemanticBlockRange]:
        self.integrated_forks.append(fork_id)
        return integration.completed

    def discard_result(self, fork_id: str) -> None:
        self.integrated_forks.append(fork_id)


class _FakeSummarizer:
    def __init__(self) -> None:
        self.integrated_forks: list[str] = []
        self.calls: list[str] = []
        self.received_slices: list[list[IRBlock]] = []

    async def summarize(
        self,
        *,
        semantic_block: IRSemanticBlock,
        context_block_slice: list[IRBlock],
        prev_semantic_blocks: list[IRSemanticBlock],
    ) -> PreparedFork:
        self.calls.append(semantic_block.id)
        self.received_slices.append(list(context_block_slice))

        async def _run() -> BlockSummarizerResult:
            return BlockSummarizerResult(
                summary=IRSemanticBlockSummary(
                    headline=f"Summary for {semantic_block.title}",
                    text="Summary text.",
                    facets=[],
                    open_thread=None,
                    toks=None,
                )
            )

        return PreparedFork(coro=_run(), fork_id=f"summarizer_{semantic_block.idx}")

    def integrate_result(self, fork_id: str) -> None:
        self.integrated_forks.append(fork_id)


class _FakeForkRunner:
    def __init__(self) -> None:
        self.integrated_forks: list[str] = []

    def integrate_result(self, fork_id: str) -> None:
        self.integrated_forks.append(fork_id)


def _manager(
    *,
    context_projector: Any | None = None,
    debug_emitter: _FakeDebugEmitter | None = None,
    transcript_path: Path | None = None,
) -> tuple[BlockManager, _FakeRecorder, _FakeFooter, _FakeForkRunner]:
    recorder = _FakeRecorder(transcript_path)
    footer = _FakeFooter()
    fork_runner = _FakeForkRunner()
    manager = BlockManager(
        config=HomunculusConfig(),
        fork_runner=cast(ForkRunner, fork_runner),
        footer_c=cast(FooterController, footer),
        nursery=Nursery(
            config=SpellbookConfig(cwd=Path.cwd()),
            debug_emitter=cast(Any, debug_emitter),
        ),
        recorder=cast(Recorder, recorder),
        token_meter=cast(TokenMeter, _FakeMeter()),
        context_projector=context_projector,
        debug_emitter=cast(Any, debug_emitter),
    )
    return manager, recorder, footer, fork_runner


def _prime_detector(
    manager: BlockManager,
    *,
    completed: list[IRSemanticBlockRange] | None = None,
) -> None:
    manager._detector.completed_blocks = list(completed or [])  # noqa: SLF001
    manager._detector._accumulated = list(manager.context_blocks)  # noqa: SLF001
    manager._detector._accumulated_start_block_id = (  # noqa: SLF001
        0 if manager.context_blocks else None
    )
    manager._detector.build_context_buffer()  # noqa: SLF001


def _count(tokens: int) -> IRTokenRangeCount:
    return IRTokenRangeCount(tokens=tokens, method="prefix_delta", exact=True)


def _summary(
    headline: str = "Summary headline",
    text: str = "Summary text.",
    toks: IRTokenRangeCount | None = None,
    facets: list[IRSemanticBlockFacet] | None = None,
) -> IRSemanticBlockSummary:
    return IRSemanticBlockSummary(
        headline=headline,
        text=text,
        facets=facets or [],
        open_thread=None,
        toks=toks,
    )


def _forensics_records(transcript_path: Path) -> list[dict[str, Any]]:
    forensics_path = transcript_path.with_name("detector_forensics.jsonl")
    return [
        json.loads(line)
        for line in forensics_path.read_text(encoding="utf-8").splitlines()
    ]


def _rehydrate_manager(
    tmp_path: Path,
    *,
    blocks: list[IRBlock],
    semantic_blocks: list[IRSemanticBlock],
    context_projector: Any | None = None,
) -> BlockManager:
    manager, _, _, _ = _manager(context_projector=context_projector)
    manager.context_blocks = blocks
    manager.rehydrate(
        _rehydrated(
            tmp_path=tmp_path,
            blocks=blocks,
            semantic_blocks=semantic_blocks,
        )
    )
    return manager


def test_empty_semantic_blocks_render_full_tail(tmp_path: Path) -> None:
    blocks = _user_blocks("a", "b")
    manager = _rehydrate_manager(tmp_path, blocks=blocks, semantic_blocks=[])

    assert manager.render_tail() == blocks


def test_render_block_accepts_zero_idx(tmp_path: Path) -> None:
    blocks = _user_blocks("a", "b")
    semantic_blocks = [
        _semantic_block(idx=0, start=0, end=0, title="First"),
    ]
    manager = _rehydrate_manager(
        tmp_path,
        blocks=blocks,
        semantic_blocks=semantic_blocks,
    )

    assert manager.render_block(idx=0) == [blocks[0]]


def test_gapless_prefix_renders_blocks_then_tail_in_order(tmp_path: Path) -> None:
    blocks = _user_blocks("a", "b", "c", "d")
    semantic_blocks = [
        _semantic_block(idx=0, start=0, end=1, title="First"),
        _semantic_block(idx=1, start=2, end=2, title="Second"),
    ]
    manager = _rehydrate_manager(
        tmp_path,
        blocks=blocks,
        semantic_blocks=semantic_blocks,
    )

    rendered: list[IRBlock] = []
    for block in manager.semantic_blocks:
        rendered.extend(manager.render_block(semantic_block=block))
    rendered.extend(manager.render_tail())

    assert rendered == blocks


def test_rehydrate_rejects_gap_in_semantic_prefix(tmp_path: Path) -> None:
    blocks = _user_blocks("a", "b", "c")
    semantic_blocks = [
        _semantic_block(idx=0, start=0, end=0, title="First"),
        _semantic_block(idx=1, start=2, end=2, title="Gap"),
    ]

    with pytest.raises(ValueError, match="gapless prefix"):
        _rehydrate_manager(tmp_path, blocks=blocks, semantic_blocks=semantic_blocks)


def test_rehydrate_rejects_overlapping_semantic_ranges(tmp_path: Path) -> None:
    blocks = _user_blocks("a", "b", "c")
    semantic_blocks = [
        _semantic_block(idx=0, start=0, end=1, title="First"),
        _semantic_block(idx=1, start=1, end=2, title="Overlap"),
    ]

    with pytest.raises(ValueError, match="gapless prefix"):
        _rehydrate_manager(tmp_path, blocks=blocks, semantic_blocks=semantic_blocks)


def test_rehydrate_rejects_out_of_bounds_semantic_range(tmp_path: Path) -> None:
    blocks = _user_blocks("a", "b")
    semantic_blocks = [
        _semantic_block(idx=0, start=0, end=2, title="Too Far"),
    ]

    with pytest.raises(ValueError, match="within the known context"):
        _rehydrate_manager(tmp_path, blocks=blocks, semantic_blocks=semantic_blocks)


def test_rehydrate_rejects_bad_semantic_idx_order(tmp_path: Path) -> None:
    blocks = _user_blocks("a", "b")
    semantic_blocks = [
        _semantic_block(idx=1, start=0, end=0, title="Wrong Idx"),
    ]

    with pytest.raises(ValueError, match="gapless idx"):
        _rehydrate_manager(tmp_path, blocks=blocks, semantic_blocks=semantic_blocks)


@pytest.mark.asyncio
async def test_detected_blocks_are_validated_before_recording() -> None:
    manager, recorder, footer, _ = _manager()
    manager.context_blocks = _user_blocks("a", "b")
    detector = _FakeDetector(
        [IRSemanticBlockRange(title="Gap", start_block=1, end_block=1)]
    )
    manager._detector = cast(Any, detector)  # noqa: SLF001 - test swaps collaborator

    await manager.maybe_detect([manager.context_blocks[1]], first_block_id=1)
    await _settle()
    await manager.check_nursery()

    assert manager.semantic_blocks == []
    assert recorder.detected == []
    assert recorder.semantic_blocks == []
    assert detector.integrated_forks == ["detector_test"]
    assert footer.queued[0]["text"] == (
        "a detection pass failed validation and was discarded"
    )


@pytest.mark.asyncio
async def test_out_of_order_detection_hole_defers_then_heals(caplog) -> None:
    caplog.set_level(logging.WARNING, logger="spellbook.homunculus.block_manager")
    manager, recorder, footer, _ = _manager()
    manager._summarizer = cast(  # noqa: SLF001 - avoid real fork submission
        Any, _FakeSummarizer()
    )
    manager.context_blocks = _user_blocks(*(f"block {i}" for i in range(1438)))
    earlier = _semantic_block(
        idx=0,
        start=0,
        end=943,
        title="Earlier work",
    )
    manager.semantic_blocks = [earlier]
    _prime_detector(manager, completed=[earlier.range])

    first_completed = IRSemanticBlockRange(
        title="First contiguous completion",
        start_block=944,
        end_block=1007,
        completed=True,
    )
    missing = IRSemanticBlockRange(
        title="Missing middle",
        start_block=1008,
        end_block=1043,
    )
    later = IRSemanticBlockRange(
        title="Later completion",
        start_block=1044,
        end_block=1149,
        completed=True,
    )
    tail = IRSemanticBlockRange(
        title="Tail completion",
        start_block=1150,
        end_block=1437,
        completed=True,
    )

    await manager._integrate_detection(  # noqa: SLF001 - exercise boundary directly
        BlockDetectorResult(
            completed=[first_completed, later, tail],
            still_buffered=[missing],
        ),
        "detector_4",
    )

    assert [
        (b.range.start_block, b.range.end_block) for b in manager.semantic_blocks
    ] == [
        (0, 943),
        (944, 1007),
    ]
    assert recorder.detected[0].completed == [first_completed]
    assert recorder.detected[0].still_buffered == [missing, later, tail]
    assert [b.completed for b in recorder.detected[0].still_buffered] == [
        False,
        True,
        True,
    ]
    assert footer.queued[0]["text"] == (
        "a detection result failed validation and was partially deferred"
    )
    assert any(
        "block_detector.result_partially_deferred" in record.message
        for record in caplog.records
    )

    healed_missing = missing.model_copy(update={"completed": True})
    await manager._integrate_detection(  # noqa: SLF001 - exercise boundary directly
        BlockDetectorResult(
            completed=[healed_missing, later, tail],
            still_buffered=[],
        ),
        "detector_5",
    )

    assert [
        (b.range.start_block, b.range.end_block) for b in manager.semantic_blocks
    ] == [
        (0, 943),
        (944, 1007),
        (1008, 1043),
        (1044, 1149),
        (1150, 1437),
    ]
    assert recorder.detected[1].completed == [healed_missing, later, tail]
    assert recorder.detected[1].still_buffered == []
    await manager._nursery.shutdown(cancel=True)  # noqa: SLF001 - cleanup jobs


@pytest.mark.asyncio
async def test_gap_detection_that_never_heals_is_discarded(caplog) -> None:
    caplog.set_level(logging.ERROR, logger="spellbook.homunculus.block_manager")
    debug = _FakeDebugEmitter()
    manager, recorder, footer, fork_runner = _manager(debug_emitter=debug)
    manager.context_blocks = _user_blocks("a", "b", "c")
    _prime_detector(manager)
    bad_result = BlockDetectorResult(
        completed=[
            IRSemanticBlockRange(
                title="Starts after a hole",
                start_block=1,
                end_block=1,
                completed=True,
            )
        ],
        still_buffered=[],
    )

    await manager._integrate_detection(bad_result, "detector_gap_1")  # noqa: SLF001
    await manager._integrate_detection(bad_result, "detector_gap_2")  # noqa: SLF001

    assert manager.semantic_blocks == []
    assert manager.render_tail() == manager.context_blocks
    assert manager._detector.completed_blocks == []  # noqa: SLF001
    assert manager._detector.buffered_blocks == []  # noqa: SLF001
    assert recorder.detected == []
    assert recorder.semantic_blocks == []
    assert fork_runner.integrated_forks == ["detector_gap_1", "detector_gap_2"]
    assert [queued["text"] for queued in footer.queued] == [
        "a detection pass failed validation and was discarded",
        "a detection pass failed validation and was discarded",
    ]
    assert any(
        "block_detector.result_rejected" in record.message for record in caplog.records
    )
    assert len(debug.alerts) == 2
    assert debug.alerts[0]["subsystem"] == "block_detector"
    assert debug.alerts[0]["event"] == "result_rejected"
    metadata = cast(dict[str, object], debug.alerts[0]["metadata"])
    assert metadata["fork_id"] == "detector_gap_1"


@pytest.mark.asyncio
async def test_overlapping_detection_is_rejected_without_mutation(caplog) -> None:
    caplog.set_level(logging.ERROR, logger="spellbook.homunculus.block_manager")
    manager, recorder, footer, fork_runner = _manager()
    manager.context_blocks = _user_blocks("a", "b", "c")
    existing = _semantic_block(idx=0, start=0, end=1, title="Existing")
    manager.semantic_blocks = [existing]
    _prime_detector(manager, completed=[existing.range])

    await manager._integrate_detection(  # noqa: SLF001 - exercise boundary directly
        BlockDetectorResult(
            completed=[
                IRSemanticBlockRange(
                    title="Overlap",
                    start_block=1,
                    end_block=2,
                    completed=True,
                )
            ],
            still_buffered=[],
        ),
        "detector_overlap",
    )

    assert manager.semantic_blocks == [existing]
    assert manager._detector.completed_blocks == [existing.range]  # noqa: SLF001
    assert recorder.detected == []
    assert recorder.semantic_blocks == []
    assert fork_runner.integrated_forks == ["detector_overlap"]
    assert footer.queued[0]["text"] == (
        "a detection pass failed validation and was discarded"
    )
    assert any(
        "block_detector.result_rejected" in record.message for record in caplog.records
    )


@pytest.mark.asyncio
async def test_contiguous_detection_records_and_mutates_after_validation() -> None:
    manager, recorder, footer, fork_runner = _manager()
    manager._summarizer = cast(  # noqa: SLF001 - avoid real fork submission
        Any, _FakeSummarizer()
    )
    manager.context_blocks = _user_blocks("a", "b", "c", "d")
    _prime_detector(manager)
    completed = IRSemanticBlockRange(
        title="Clean completion",
        start_block=0,
        end_block=1,
        completed=True,
    )
    buffered = IRSemanticBlockRange(
        title="Clean buffer",
        start_block=2,
        end_block=3,
    )
    result = BlockDetectorResult(completed=[completed], still_buffered=[buffered])

    await manager._integrate_detection(result, "detector_happy")  # noqa: SLF001

    assert recorder.detected == [result]
    assert [block.title for block in manager.semantic_blocks] == ["Clean completion"]
    assert [block.title for block in recorder.semantic_blocks] == ["Clean completion"]
    assert manager._detector.completed_blocks == [completed]  # noqa: SLF001
    assert manager._detector.buffered_blocks == [buffered]  # noqa: SLF001
    assert fork_runner.integrated_forks == ["detector_happy"]
    assert [queued["text"] for queued in footer.queued] == [
        'New block crystallized: "Clean completion"'
    ]
    await manager._nursery.shutdown(cancel=True)  # noqa: SLF001 - cleanup jobs


@pytest.mark.asyncio
async def test_detection_rejects_completed_block_that_splits_tool_pair(
    caplog,
) -> None:
    caplog.set_level(logging.ERROR, logger="spellbook.homunculus.block_manager")
    manager, recorder, footer, _ = _manager()
    detector = _FakeDetector(
        [
            IRSemanticBlockRange(
                title="Call side",
                start_block=0,
                end_block=2,
                completed=True,
            )
        ]
    )
    manager._detector = cast(Any, detector)  # noqa: SLF001
    manager.context_blocks = [
        _tool_call("toolu_1"),
        _tool_result("toolu_1"),
        _tool_call("toolu_2"),
        _tool_result("toolu_2"),
    ]

    await manager._integrate_detection(  # noqa: SLF001
        BlockDetectorResult(completed=detector.completed, still_buffered=[]),
        "detector_tool_split",
    )

    assert manager.semantic_blocks == []
    assert recorder.detected == []
    assert recorder.semantic_blocks == []
    assert detector.integrated_forks == ["detector_tool_split"]
    assert len(footer.queued) == 1
    assert footer.queued[0]["text"] == (
        "a detection pass failed validation and was discarded"
    )
    assert any("tool-closure split" in record.message for record in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary_end", [0, 1, 2, 3, 4])
async def test_detection_rejects_internal_parallel_tool_batch_boundaries(
    boundary_end: int,
) -> None:
    manager, recorder, footer, _ = _manager()
    detector = _FakeDetector(
        [
            IRSemanticBlockRange(
                title=f"Parallel split {boundary_end}",
                start_block=0,
                end_block=boundary_end,
                completed=True,
            )
        ]
    )
    manager._detector = cast(Any, detector)  # noqa: SLF001
    manager.context_blocks = [
        _tool_call("toolu_a"),
        _tool_call("toolu_b"),
        _tool_call("toolu_c"),
        _tool_result("toolu_a"),
        _tool_result("toolu_b"),
        _tool_result("toolu_c"),
    ]

    await manager._integrate_detection(  # noqa: SLF001
        BlockDetectorResult(completed=detector.completed, still_buffered=[]),
        f"detector_parallel_{boundary_end}",
    )

    assert manager.semantic_blocks == []
    assert recorder.detected == []
    assert recorder.semantic_blocks == []
    assert detector.integrated_forks == [f"detector_parallel_{boundary_end}"]
    assert len(footer.queued) == 1
    assert footer.queued[0]["text"] == (
        "a detection pass failed validation and was discarded"
    )


@pytest.mark.asyncio
async def test_detection_logs_raw_vs_sanitized_ranges_when_they_differ(
    caplog,
) -> None:
    caplog.set_level(logging.DEBUG, logger="spellbook.homunculus.block_manager")
    manager, recorder, _, _ = _manager()
    manager._summarizer = cast(Any, _FakeSummarizer())  # noqa: SLF001
    manager.context_blocks = [
        _user("start"),
        _tool_call("toolu_1"),
        _tool_result("toolu_1"),
    ]
    _prime_detector(manager)
    raw = BlockDetectorResult(
        completed=[
            IRSemanticBlockRange(
                title="Call side",
                start_block=0,
                end_block=1,
                completed=True,
            ),
            IRSemanticBlockRange(
                title="Result side",
                start_block=2,
                end_block=2,
                completed=True,
            ),
        ],
        still_buffered=[],
    )

    await manager._integrate_detection(raw, "detector_sanitized")  # noqa: SLF001

    assert [(r.start_block, r.end_block) for r in recorder.detected[0].completed] == [
        (0, 2)
    ]
    assert any(
        "block_detector.ranges_sanitized" in record.message
        and record.levelno == logging.DEBUG
        for record in caplog.records
    )
    assert any(
        "block_detector.ranges_changed" in record.message
        and record.levelno == logging.INFO
        for record in caplog.records
    )
    await manager._nursery.shutdown(cancel=True)  # noqa: SLF001


@pytest.mark.asyncio
async def test_accepted_detection_writes_one_forensics_line_beside_transcript(
    tmp_path: Path,
) -> None:
    transcript = tmp_path / "session" / "transcript.jsonl"
    transcript.parent.mkdir()
    manager, recorder, _, fork_runner = _manager(transcript_path=transcript)
    manager._accept_background_work = False  # noqa: SLF001
    manager.context_blocks = _user_blocks("a", "b")
    _prime_detector(manager)
    completed = IRSemanticBlockRange(
        title="Accepted",
        start_block=0,
        end_block=0,
        completed=True,
    )
    buffered = IRSemanticBlockRange(
        title="Buffered",
        start_block=1,
        end_block=1,
    )

    await manager._integrate_detection(  # noqa: SLF001
        BlockDetectorResult(completed=[completed], still_buffered=[buffered]),
        "detector_accepted",
    )

    records = _forensics_records(transcript)
    assert len(records) == 1
    event = records[0]
    assert event["fork_id"] == "detector_accepted"
    assert event["outcome"] == "accepted"
    assert event["raw"]["completed"] == [completed.model_dump(mode="json")]
    assert event["raw"]["still_buffered"] == [buffered.model_dump(mode="json")]
    assert event["sanitized"]["completed"] == [completed.model_dump(mode="json")]
    assert event["sanitized"]["still_buffered"] == [buffered.model_dump(mode="json")]
    assert event["sanitized"]["deferred_completed"] == []
    assert event["sanitized"]["discarded_ranges"] == []
    assert event["validation_errors"] == []
    assert datetime.fromisoformat(event["timestamp"]).tzinfo is not None
    assert set(event["runtime_breadcrumb"]) == {
        "package_path",
        "git_sha",
        "git_state",
    }
    assert recorder.detected
    assert fork_runner.integrated_forks == ["detector_accepted"]
    assert not (transcript.parent.parent / "detector_forensics.jsonl").exists()


@pytest.mark.asyncio
async def test_partially_deferred_detection_writes_one_forensics_line(
    tmp_path: Path,
) -> None:
    transcript = tmp_path / "transcript.jsonl"
    manager, _, _, _ = _manager(transcript_path=transcript)
    manager._accept_background_work = False  # noqa: SLF001
    manager.context_blocks = _user_blocks("a", "b", "c")
    _prime_detector(manager)
    accepted = IRSemanticBlockRange(
        title="Accepted",
        start_block=0,
        end_block=0,
        completed=True,
    )
    missing = IRSemanticBlockRange(
        title="Missing",
        start_block=1,
        end_block=1,
    )
    deferred = IRSemanticBlockRange(
        title="Deferred",
        start_block=2,
        end_block=2,
        completed=True,
    )

    await manager._integrate_detection(  # noqa: SLF001
        BlockDetectorResult(
            completed=[accepted, deferred],
            still_buffered=[missing],
        ),
        "detector_deferred",
    )

    records = _forensics_records(transcript)
    assert len(records) == 1
    event = records[0]
    assert event["outcome"] == "partially_deferred"
    assert event["raw"]["completed"] == [
        accepted.model_dump(mode="json"),
        deferred.model_dump(mode="json"),
    ]
    assert event["sanitized"]["completed"] == [accepted.model_dump(mode="json")]
    assert event["sanitized"]["still_buffered"] == [
        missing.model_dump(mode="json"),
        deferred.model_dump(mode="json"),
    ]
    assert event["sanitized"]["deferred_completed"] == [
        deferred.model_dump(mode="json")
    ]
    assert event["validation_errors"] == []


@pytest.mark.asyncio
async def test_discarded_detection_writes_one_forensics_line_with_error(
    tmp_path: Path,
) -> None:
    transcript = tmp_path / "transcript.jsonl"
    manager, recorder, _, fork_runner = _manager(transcript_path=transcript)
    manager.context_blocks = _user_blocks("a", "b")
    _prime_detector(manager)
    rejected = IRSemanticBlockRange(
        title="Starts after a hole",
        start_block=1,
        end_block=1,
        completed=True,
    )

    await manager._integrate_detection(  # noqa: SLF001
        BlockDetectorResult(completed=[rejected], still_buffered=[]),
        "detector_discarded",
    )

    records = _forensics_records(transcript)
    assert len(records) == 1
    event = records[0]
    assert event["outcome"] == "discarded"
    assert event["raw"]["completed"] == [rejected.model_dump(mode="json")]
    assert event["sanitized"] is None
    assert event["validation_errors"][0]["type"] == "ValueError"
    assert "contiguous semantic range" in event["validation_errors"][0]["message"]
    assert recorder.detected == []
    assert fork_runner.integrated_forks == ["detector_discarded"]


@pytest.mark.asyncio
async def test_boundary_invalid_detection_writes_sanitized_ranges_and_error(
    tmp_path: Path,
) -> None:
    transcript = tmp_path / "transcript.jsonl"
    manager, recorder, _, _ = _manager(transcript_path=transcript)
    split = IRSemanticBlockRange(
        title="Call side",
        start_block=0,
        end_block=0,
        completed=True,
    )
    detector = _FakeDetector([split])
    manager._detector = cast(Any, detector)  # noqa: SLF001
    manager.context_blocks = [_tool_call("toolu_1"), _tool_result("toolu_1")]

    await manager._integrate_detection(  # noqa: SLF001
        BlockDetectorResult(completed=[split], still_buffered=[]),
        "detector_boundary_invalid",
    )

    records = _forensics_records(transcript)
    assert len(records) == 1
    event = records[0]
    assert event["outcome"] == "boundary_invalid"
    assert event["sanitized"]["completed"] == [split.model_dump(mode="json")]
    assert event["validation_errors"][0]["type"] == "ValueError"
    assert "tool-closure split" in event["validation_errors"][0]["message"]
    assert recorder.detected == []
    assert detector.integrated_forks == ["detector_boundary_invalid"]


@pytest.mark.asyncio
async def test_forensics_write_failure_does_not_break_detection_integration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    transcript = tmp_path / "transcript.jsonl"
    manager, recorder, _, fork_runner = _manager(transcript_path=transcript)
    manager._accept_background_work = False  # noqa: SLF001
    manager.context_blocks = _user_blocks("a")
    _prime_detector(manager)
    completed = IRSemanticBlockRange(
        title="Accepted despite diagnostics failure",
        start_block=0,
        end_block=0,
        completed=True,
    )
    caplog.set_level(logging.ERROR, logger="spellbook.homunculus.block_manager")

    def _fail_open(*args: object, **kwargs: object) -> None:
        raise OSError("forensics disk unavailable")

    monkeypatch.setattr(Path, "open", _fail_open)

    await manager._integrate_detection(  # noqa: SLF001
        BlockDetectorResult(completed=[completed], still_buffered=[]),
        "detector_write_failure",
    )

    assert recorder.detected
    assert [block.title for block in manager.semantic_blocks] == [
        "Accepted despite diagnostics failure"
    ]
    assert fork_runner.integrated_forks == ["detector_write_failure"]
    assert any(
        "block_detector.forensics_write_failed" in record.message
        for record in caplog.records
    )


def test_rehydration_ignores_detector_forensics_sidecar(tmp_path: Path) -> None:
    transcript = tmp_path / "transcript.jsonl"
    config = SpellbookConfig(cwd=tmp_path)
    recorder = Recorder(
        config,
        transcript,
        "session_forensics",
        DEFAULT_TOOL_REGISTRY,
    )
    recorder.write_session_record(skill_catalog=IRSkillCatalog())
    transcript.with_name("detector_forensics.jsonl").write_text(
        "not transcript json\n",
        encoding="utf-8",
    )

    rehydrated = Rehydrator(transcript).run()

    assert rehydrated.session_id == "session_forensics"
    assert len(rehydrated.records) == 1


@pytest.mark.asyncio
async def test_detector_jobs_are_best_effort() -> None:
    manager, _, _, _ = _manager()
    manager.context_blocks = _user_blocks("a")
    manager._detector = cast(  # noqa: SLF001 - test swaps collaborator
        Any,
        _FakeDetector(
            [IRSemanticBlockRange(title="First", start_block=0, end_block=0)]
        ),
    )
    manager._summarizer = cast(  # noqa: SLF001 - test swaps collaborator
        Any,
        _FakeSummarizer(),
    )

    await manager.maybe_detect([manager.context_blocks[0]], first_block_id=0)

    jobs = manager._nursery.jobs(  # noqa: SLF001 - assert job handoff metadata
        source="block_manager",
        kind="detect_blocks",
    )
    assert len(jobs) == 1
    assert jobs[0].mode == "best_effort"
    await manager.check_nursery(wait_for_all=True)


@pytest.mark.asyncio
async def test_check_nursery_does_not_wait_for_pending_detection() -> None:
    manager, _, _, _ = _manager()
    manager.context_blocks = _user_blocks("a")
    never = asyncio.Event()

    class _SlowDetector(_FakeDetector):
        async def maybe_detect(
            self, blocks: Sequence[IRBlock], first_block_id: int
        ) -> PreparedFork:
            async def _run() -> BlockDetectorResult:
                await never.wait()
                return BlockDetectorResult(completed=self.completed, still_buffered=[])

            return PreparedFork(coro=_run(), fork_id="detector_slow")

    manager._detector = cast(  # noqa: SLF001 - test swaps collaborator
        Any,
        _SlowDetector(
            [IRSemanticBlockRange(title="First", start_block=0, end_block=0)]
        ),
    )

    await manager.maybe_detect([manager.context_blocks[0]], first_block_id=0)
    await asyncio.wait_for(manager.check_nursery(), timeout=0.1)

    assert manager.semantic_blocks == []
    await manager._nursery.shutdown(cancel=True)  # noqa: SLF001 - cleanup pending job


def test_semantic_block_range_rejects_inverted_bounds() -> None:
    with pytest.raises(ValueError, match="start_block"):
        IRSemanticBlockRange(title="Bad", start_block=2, end_block=1)


@pytest.mark.asyncio
async def test_block_metrics_update_full_mode_toks_and_full_toks() -> None:
    manager, recorder, _, _ = _manager()
    manager.context_blocks = _user_blocks("a")
    block = _semantic_block(idx=0, start=0, end=0, title="First").model_copy(
        update={
            "available_modes": ["full", "summary"],
            "artifacts": [_summary()],
        }
    )
    manager.semantic_blocks = [block]
    count = _count(17)

    async def _count_job() -> IRTokenRangeCount:
        return count

    manager._nursery.submit(  # noqa: SLF001 - exercise boundary integration
        _count_job(),
        kind="block_metrics",
        source="block_manager",
        metadata={"block_id": block.id, "block_idx": block.idx},
    )

    await _settle()
    await manager.check_nursery()

    counted = manager.semantic_blocks[0]
    assert counted.toks == count
    assert counted.full_toks == count
    assert recorder.metrics == [(count, block.id)]


@pytest.mark.asyncio
async def test_completed_detection_starts_summary_generation() -> None:
    debug = _FakeDebugEmitter()
    manager, recorder, footer, _ = _manager(debug_emitter=debug)
    manager.context_blocks = _user_blocks("a")
    summarizer = _FakeSummarizer()
    manager._detector = cast(  # noqa: SLF001 - test swaps collaborator
        Any,
        _FakeDetector(
            [IRSemanticBlockRange(title="First", start_block=0, end_block=0)]
        ),
    )
    manager._summarizer = cast(Any, summarizer)  # noqa: SLF001 - test swaps collaborator

    await manager.maybe_detect([manager.context_blocks[0]], first_block_id=0)
    await _settle()
    await manager.check_nursery()
    await _settle()
    await manager.check_nursery()

    assert [block.title for block in manager.semantic_blocks] == ["First"]
    assert [block.title for block in recorder.semantic_blocks] == ["First"]
    assert footer.queued[0]["text"] == 'New block crystallized: "First"'
    assert summarizer.calls == [manager.semantic_blocks[0].id]
    assert manager.semantic_blocks[0].available_modes == ["full", "summary"]
    events = [
        event["event"]
        for event in debug.debug_events
        if event["subsystem"] in {"block_detector", "summarizer"}
    ]
    assert events == [
        "detection_scheduled",
        "boundaries_proposed",
        "block_crystallized",
        "summary_scheduled",
        "summary_applied",
    ]


@pytest.mark.asyncio
async def test_generated_summary_adds_summary_available_mode(tmp_path: Path) -> None:
    blocks = _user_blocks("a")
    semantic_blocks = [
        _semantic_block(idx=0, start=0, end=0, title="First"),
    ]
    manager = _rehydrate_manager(
        tmp_path,
        blocks=blocks,
        semantic_blocks=semantic_blocks,
    )
    summarizer = _FakeSummarizer()
    manager._summarizer = cast(Any, summarizer)  # noqa: SLF001 - test swaps collaborator

    await manager.generate_next_summary()
    await _settle()
    await manager.check_nursery()

    assert manager.semantic_blocks[0].available_modes == ["full", "summary"]
    assert "summmary" not in manager.semantic_blocks[0].available_modes
    artifact = manager.semantic_blocks[0].artifacts[0]
    assert isinstance(artifact, IRSemanticBlockSummary)
    assert artifact.headline == "Summary for First"
    assert artifact.toks == IRTokenRangeCount(
        tokens=10,
        method="api",
        exact=True,
    )
    assert summarizer.integrated_forks == ["summarizer_0"]
    assert summarizer.calls == [manager.semantic_blocks[0].id]


@pytest.mark.asyncio
async def test_generated_summary_uses_projected_context_slice(tmp_path: Path) -> None:
    blocks = _user_blocks("raw tool result")
    semantic_blocks = [
        _semantic_block(idx=0, start=0, end=0, title="First"),
    ]

    def _project(blocks: Sequence[IRBlock]) -> list[IRBlock]:
        return [_user("collapsed tool result") for _ in blocks]

    manager = _rehydrate_manager(
        tmp_path,
        blocks=blocks,
        semantic_blocks=semantic_blocks,
        context_projector=_project,
    )
    summarizer = _FakeSummarizer()
    manager._summarizer = cast(Any, summarizer)  # noqa: SLF001 - test swaps collaborator

    await manager.generate_next_summary()
    await _settle()
    await manager.check_nursery()

    assert len(summarizer.received_slices) == 1
    received = summarizer.received_slices[0]
    assert len(received) == 1
    assert isinstance(received[0], IRUserTextBlock)
    assert received[0].text == "collapsed tool result"
    assert manager.context_blocks == blocks


@pytest.mark.asyncio
async def test_generate_next_summary_does_not_duplicate_in_flight_summary(
    tmp_path: Path,
) -> None:
    blocks = _user_blocks("a")
    semantic_blocks = [
        _semantic_block(idx=0, start=0, end=0, title="First"),
    ]
    manager = _rehydrate_manager(
        tmp_path,
        blocks=blocks,
        semantic_blocks=semantic_blocks,
    )
    never = asyncio.Event()

    class _SlowSummarizer(_FakeSummarizer):
        async def summarize(
            self,
            *,
            semantic_block: IRSemanticBlock,
            context_block_slice: list[IRBlock],
            prev_semantic_blocks: list[IRSemanticBlock],
        ) -> PreparedFork:
            self.calls.append(semantic_block.id)

            async def _run() -> BlockSummarizerResult:
                await never.wait()
                return BlockSummarizerResult(summary=_summary())

            return PreparedFork(coro=_run(), fork_id=f"summarizer_{semantic_block.idx}")

    summarizer = _SlowSummarizer()
    manager._summarizer = cast(Any, summarizer)  # noqa: SLF001 - test swaps collaborator

    await manager.generate_next_summary()
    await manager.generate_next_summary()

    assert summarizer.calls == [manager.semantic_blocks[0].id]
    never.set()
    await manager.check_nursery(wait_for_all=True)


@pytest.mark.asyncio
async def test_check_nursery_schedules_missing_summary_without_detection_event(
    tmp_path: Path,
) -> None:
    blocks = _user_blocks("a")
    semantic_blocks = [
        _semantic_block(idx=0, start=0, end=0, title="First"),
    ]
    manager = _rehydrate_manager(
        tmp_path,
        blocks=blocks,
        semantic_blocks=semantic_blocks,
    )
    summarizer = _FakeSummarizer()
    manager._summarizer = cast(Any, summarizer)  # noqa: SLF001 - test swaps collaborator

    await manager.check_nursery()

    assert summarizer.calls == [manager.semantic_blocks[0].id]
    jobs = manager._nursery.jobs(  # noqa: SLF001 - assert boundary scheduling
        source="block_manager",
        kind="summarize_block",
    )
    assert len(jobs) == 1
    await manager._nursery.shutdown(cancel=True)  # noqa: SLF001 - cleanup job


@pytest.mark.asyncio
async def test_forget_block_compacts_to_summary_and_records_mode() -> None:
    manager, recorder, _, _ = _manager()
    full_count = _count(40)
    summary_count = _count(7)
    block = _semantic_block(idx=0, start=0, end=0, title="First").model_copy(
        update={
            "toks": full_count,
            "full_toks": full_count,
            "available_modes": ["full", "summary"],
            "artifacts": [_summary(toks=summary_count)],
        }
    )
    manager.context_blocks = _user_blocks("full text")
    manager.semantic_blocks = [block]

    result = await manager.forget_block(0, confirm=False)

    compacted = manager.semantic_blocks[0]
    assert result.status == "compacted"
    assert result.message == "Block 0 successfully compacted."
    assert compacted.mode == "summary"
    assert compacted.toks == summary_count
    assert recorder.applied_modes == [("summary", block.id)]
    rendered = manager.render_block(idx=0)
    assert len(rendered) == 1
    assert isinstance(rendered[0], IRUserTextBlock)
    assert rendered[0].origin == "memory"
    assert "Summary headline" in rendered[0].text


@pytest.mark.asyncio
async def test_forget_refuses_legacy_block_that_would_orphan_tool_result() -> None:
    manager, recorder, footer, _ = _manager()
    summary_count = _count(7)
    block = _semantic_block(
        idx=0,
        start=0,
        end=2,
        title="Legacy split call side",
    ).model_copy(
        update={
            "available_modes": ["full", "summary"],
            "artifacts": [_summary(toks=summary_count)],
        }
    )
    result_side = _semantic_block(
        idx=1,
        start=3,
        end=3,
        title="Legacy split result side",
    )
    manager.context_blocks = [
        _tool_call("toolu_1"),
        _tool_result("toolu_1"),
        _tool_call("toolu_2"),
        _tool_result("toolu_2"),
    ]
    manager.semantic_blocks = [block, result_side]

    result = await manager.forget_block(0, confirm=False)

    assert result.status == "boundary_invalid"
    assert 'Block 0 "Legacy split call side" cannot be compacted' in result.message
    assert "Repair the transcript's semantic block boundaries" in result.message
    assert manager.semantic_blocks[0] == block
    assert recorder.applied_modes == []
    assert len(footer.queued) == 1
    assert footer.queued[0]["text"] == result.message
    assert footer.queued[0]["key"] == f"forget:tool_closure:{block.id}"
    assert manager.render_block(idx=0) == manager.context_blocks[0:3]


@pytest.mark.asyncio
async def test_forget_refuses_parallel_result_block_with_distant_call() -> None:
    manager, recorder, footer, _ = _manager()
    summary_count = _count(7)
    call_side = _semantic_block(
        idx=0,
        start=0,
        end=3,
        title="Legacy parallel call side",
    )
    result_side = _semantic_block(
        idx=1,
        start=4,
        end=5,
        title="Legacy parallel result side",
    ).model_copy(
        update={
            "available_modes": ["full", "summary"],
            "artifacts": [_summary(toks=summary_count)],
        }
    )
    manager.context_blocks = [
        _tool_call("toolu_a"),
        _tool_call("toolu_b"),
        _tool_call("toolu_c"),
        _tool_result("toolu_a"),
        _tool_result("toolu_b"),
        _tool_result("toolu_c"),
    ]
    manager.semantic_blocks = [call_side, result_side]

    result = await manager.forget_block(1, confirm=False)

    assert result.status == "boundary_invalid"
    assert "call_ids=toolu_a,toolu_b,toolu_c" in result.message
    assert "envelope 0-5" in result.message
    assert manager.semantic_blocks[1] == result_side
    assert recorder.applied_modes == []
    assert len(footer.queued) == 1


@pytest.mark.asyncio
async def test_forget_block_queues_missing_summary_then_succeeds(
    tmp_path: Path,
) -> None:
    blocks = _user_blocks("full text")
    semantic_blocks = [_semantic_block(idx=0, start=0, end=0, title="First")]
    manager = _rehydrate_manager(
        tmp_path,
        blocks=blocks,
        semantic_blocks=semantic_blocks,
    )
    manager._summarizer = cast(Any, _FakeSummarizer())  # noqa: SLF001
    block = manager.semantic_blocks[0]

    queued = await manager.forget_block(0, confirm=False)

    assert queued.status == "summary_queued"
    assert "summary is still baking" in queued.message
    assert "queued it just now" in queued.message
    assert manager.semantic_blocks[0].mode == "full"
    assert manager._nursery.get_by_key(f"summary:{block.id}") is not None  # noqa: SLF001

    await _settle()
    await manager.check_nursery()
    compacted = await manager.forget_block(0, confirm=False)

    assert compacted.status == "compacted"
    assert manager.semantic_blocks[0].mode == "summary"


def test_recall_summary_block_returns_full_context_with_original_ids() -> None:
    manager, _, _, _ = _manager()
    first = _semantic_block(idx=0, start=0, end=1, title="First")
    second = _semantic_block(idx=1, start=2, end=3, title="Second").model_copy(
        update={
            "mode": "summary",
            "available_modes": ["full", "summary"],
            "artifacts": [_summary()],
        }
    )
    manager.context_blocks = _user_blocks(
        "first a",
        "first b",
        "second <detail> a",
        "second b",
    )
    manager.semantic_blocks = [first, second]

    result = manager.recall_block(1)

    assert '# Block 1 - "Second"' in result
    assert '<context_block id="2">' in result
    assert '<context_block id="3">' in result
    assert "second &lt;detail&gt; a" in result
    assert "second b" in result
    assert '<context_block id="0">' not in result
    assert "first a" not in result


def test_recall_block_does_not_mutate_mode_or_record_apply_mode() -> None:
    manager, recorder, _, _ = _manager()
    summary_count = _count(7)
    block = _semantic_block(idx=0, start=0, end=0, title="First").model_copy(
        update={
            "mode": "summary",
            "toks": summary_count,
            "available_modes": ["full", "summary"],
            "artifacts": [_summary(toks=summary_count)],
        }
    )
    manager.context_blocks = _user_blocks("full text")
    manager.semantic_blocks = [block]

    result = manager.recall_block(0)

    assert "full text" in result
    assert manager.semantic_blocks[0] == block
    assert recorder.applied_modes == []


def test_recall_full_block_errors_without_recording_mode_change() -> None:
    manager, recorder, _, _ = _manager()
    block = _semantic_block(idx=0, start=0, end=0, title="First")
    manager.context_blocks = _user_blocks("full text")
    manager.semantic_blocks = [block]

    with pytest.raises(ValueError, match="already entirely in context"):
        manager.recall_block(0)

    assert manager.semantic_blocks[0] == block
    assert recorder.applied_modes == []


def test_pin_full_block_records_pin_without_rerendering() -> None:
    manager, recorder, _, _ = _manager()
    block = _semantic_block(idx=0, start=0, end=0, title="First")
    manager.context_blocks = _user_blocks("full text")
    manager.semantic_blocks = [block]

    should_rerender = manager.pin_block(0, "This is important.")

    pinned = manager.semantic_blocks[0]
    assert should_rerender is False
    assert pinned.mode == "full"
    assert pinned.pin is not None
    assert pinned.pin.reason == "This is important."
    assert recorder.pins == [(pinned.pin, block.id)]
    assert recorder.applied_modes == []


def test_pin_summary_block_restores_full_mode_and_records_pin() -> None:
    manager, recorder, _, _ = _manager()
    full_count = _count(40)
    summary_count = _count(7)
    block = _semantic_block(idx=0, start=0, end=0, title="First").model_copy(
        update={
            "mode": "summary",
            "toks": summary_count,
            "full_toks": full_count,
            "available_modes": ["full", "summary"],
            "artifacts": [_summary(toks=summary_count)],
        }
    )
    manager.context_blocks = _user_blocks("full text")
    manager.semantic_blocks = [block]

    should_rerender = manager.pin_block(0, "Needs exact wording.")

    pinned = manager.semantic_blocks[0]
    assert should_rerender is True
    assert pinned.mode == "full"
    assert pinned.toks == full_count
    assert pinned.pin is not None
    assert pinned.pin.reason == "Needs exact wording."
    assert recorder.applied_modes == [("full", block.id)]
    assert recorder.pins == [(pinned.pin, block.id)]


def test_pin_summary_facet_records_facet_pin_without_mode_change() -> None:
    manager, recorder, _, _ = _manager()
    summary_count = _count(7)
    facet = IRSemanticBlockFacet(
        id="facet_design",
        title="Design moment",
        description="They found the shape.",
        start_block=0,
        end_block=1,
        resources=[],
    )
    block = _semantic_block(idx=0, start=0, end=1, title="First").model_copy(
        update={
            "mode": "summary",
            "toks": summary_count,
            "available_modes": ["full", "summary"],
            "artifacts": [_summary(toks=summary_count, facets=[facet])],
        }
    )
    manager.context_blocks = _user_blocks("a", "b")
    manager.semantic_blocks = [block]

    should_rerender = manager.pin_facet(0, "facet_design", "This was the turn.")

    pinned = manager.semantic_blocks[0]
    assert should_rerender is True
    assert pinned.mode == "summary"
    assert pinned.facet_pins == [
        IRSemanticBlockPin(
            kind="facet",
            reason="This was the turn.",
            facet_id="facet_design",
        )
    ]
    assert recorder.applied_modes == []
    assert recorder.pins == [(pinned.facet_pins[0], block.id)]


def test_pin_unknown_summary_facet_errors_without_recording() -> None:
    manager, recorder, _, _ = _manager()
    facet = IRSemanticBlockFacet(
        id="facet_design",
        title="Design moment",
        description="They found the shape.",
        start_block=0,
        end_block=0,
        resources=[],
    )
    block = _semantic_block(idx=0, start=0, end=0, title="First").model_copy(
        update={
            "available_modes": ["full", "summary"],
            "artifacts": [_summary(facets=[facet])],
        }
    )
    manager.context_blocks = _user_blocks("a")
    manager.semantic_blocks = [block]

    with pytest.raises(ValueError, match="no summary facet"):
        manager.pin_facet(0, "facet_missing", "Nope.")

    assert manager.semantic_blocks[0] == block
    assert recorder.pins == []


def test_render_summary_with_pinned_facet_inlines_original_context_blocks() -> None:
    manager, _, _, _ = _manager()
    context_blocks: list[IRBlock] = [
        _user("Ryan asks the key question."),
        IRAssistantTextBlock(text="The answer lands.", origin="model"),
        _user("A later unpinned note."),
    ]
    pinned_facet = IRSemanticBlockFacet(
        id="facet_decision",
        title="Decision moment",
        description="The exact exchange should stay vivid.",
        start_block=0,
        end_block=1,
        resources=[],
    )
    unpinned_facet = IRSemanticBlockFacet(
        id="facet_followup",
        title="Follow-up",
        description="A later note can stay summarized.",
        start_block=2,
        end_block=2,
        resources=[],
    )
    pin = IRSemanticBlockPin(
        kind="facet",
        reason="Keep the original exchange.",
        facet_id="facet_decision",
    )
    block = _semantic_block(idx=0, start=0, end=2, title="First").model_copy(
        update={
            "mode": "summary",
            "available_modes": ["full", "summary"],
            "artifacts": [_summary(facets=[pinned_facet, unpinned_facet])],
            "facet_pins": [pin],
        }
    )
    manager.context_blocks = context_blocks
    manager.semantic_blocks = [block]

    rendered = manager.render_block(idx=0)

    assert rendered[1:3] == context_blocks[0:2]
    assert isinstance(rendered[0], IRUserTextBlock)
    assert (
        'Pinned facets follow as original conversation: "Decision moment"'
        in rendered[0].text
    )
    assert "- Follow-up (blocks 2-2)" in rendered[0].text
    assert "- Decision moment (blocks 0-1)" not in rendered[0].text
    assert isinstance(rendered[-1], IRUserTextBlock)
    assert "End of pinned facets." in rendered[-1].text


def test_render_pinned_facet_expands_to_include_matching_tool_pair() -> None:
    manager, _, _, _ = _manager()
    context_blocks: list[IRBlock] = [
        _user("Please inspect the file."),
        IRToolCallBlock(call_id="toolu_1", tool="Read", input={"file_path": "a.py"}),
        IRToolResultBlock(
            call_id="toolu_1",
            tool="Read",
            content=[IRToolTextBlock(text="file contents")],
        ),
        IRAssistantTextBlock(text="The file matters.", origin="model"),
    ]
    facet = IRSemanticBlockFacet(
        id="facet_tool",
        title="Tool evidence",
        description="The evidence should keep its tool pair.",
        start_block=2,
        end_block=2,
        resources=[],
    )
    pin = IRSemanticBlockPin(
        kind="facet",
        reason="The tool result needs its call.",
        facet_id="facet_tool",
    )
    block = _semantic_block(idx=0, start=0, end=3, title="Tool block").model_copy(
        update={
            "mode": "summary",
            "available_modes": ["full", "summary"],
            "artifacts": [_summary(facets=[facet])],
            "facet_pins": [pin],
        }
    )
    manager.context_blocks = context_blocks
    manager.semantic_blocks = [block]

    rendered = manager.render_block(idx=0)

    assert rendered[1:3] == context_blocks[1:3]
    assert isinstance(rendered[1], IRToolCallBlock)
    assert isinstance(rendered[2], IRToolResultBlock)


@pytest.mark.asyncio
async def test_forget_pinned_block_requires_confirm() -> None:
    manager, recorder, _, _ = _manager()
    summary_count = _count(7)
    block = _semantic_block(idx=0, start=0, end=0, title="First").model_copy(
        update={
            "available_modes": ["full", "summary"],
            "artifacts": [_summary(toks=summary_count)],
            "pin": IRSemanticBlockPin(kind="block", reason="Keep this vivid."),
        }
    )
    manager.context_blocks = _user_blocks("full text")
    manager.semantic_blocks = [block]

    with pytest.raises(ValueError, match="currently pinned"):
        await manager.forget_block(0, confirm=False)

    assert manager.semantic_blocks[0].mode == "full"
    assert recorder.applied_modes == []


@pytest.mark.asyncio
async def test_forget_pinned_block_with_confirm_compacts() -> None:
    manager, recorder, _, _ = _manager()
    summary_count = _count(7)
    pin = IRSemanticBlockPin(kind="block", reason="Keep this vivid.")
    block = _semantic_block(idx=0, start=0, end=0, title="First").model_copy(
        update={
            "available_modes": ["full", "summary"],
            "artifacts": [_summary(toks=summary_count)],
            "pin": pin,
        }
    )
    manager.context_blocks = _user_blocks("full text")
    manager.semantic_blocks = [block]

    result = await manager.forget_block(0, confirm=True)

    compacted = manager.semantic_blocks[0]
    assert result.status == "compacted"
    assert compacted.mode == "summary"
    assert compacted.toks == summary_count
    assert compacted.pin == pin
    assert recorder.applied_modes == [("summary", block.id)]


@pytest.mark.asyncio
async def test_stale_summary_result_is_discarded_but_fork_is_shutdown(
    tmp_path: Path,
) -> None:
    blocks = _user_blocks("a")
    semantic_blocks = [
        _semantic_block(idx=0, start=0, end=0, title="First"),
    ]
    manager = _rehydrate_manager(
        tmp_path,
        blocks=blocks,
        semantic_blocks=semantic_blocks,
    )
    summarizer = _FakeSummarizer()
    manager._summarizer = cast(Any, summarizer)  # noqa: SLF001 - test swaps collaborator

    await manager.generate_next_summary()
    stale_summary = _summary(headline="Already summarized")
    manager.semantic_blocks[0] = manager.semantic_blocks[0].model_copy(
        update={
            "artifacts": [stale_summary],
            "available_modes": ["full", "summary"],
        }
    )
    await _settle()
    await manager.check_nursery()

    summaries = [
        artifact
        for artifact in manager.semantic_blocks[0].artifacts
        if isinstance(artifact, IRSemanticBlockSummary)
    ]
    assert [artifact.headline for artifact in summaries] == ["Already summarized"]
    assert summarizer.integrated_forks == ["summarizer_0"]


@pytest.mark.asyncio
async def test_shutdown_nursery_records_cancelled_fork_shutdown() -> None:
    manager, _, _, fork_runner = _manager()
    never = asyncio.Event()

    async def _wait_forever() -> BlockDetectorResult:
        await never.wait()
        return BlockDetectorResult(completed=[], still_buffered=[])

    manager._nursery.submit(  # noqa: SLF001 - verifies shutdown owner behavior
        _wait_forever(),
        kind="detect_blocks",
        source="block_manager",
        metadata={"fork_id": "detector_shutdown"},
    )

    await manager.shutdown_nursery()

    assert fork_runner.integrated_forks == ["detector_shutdown"]
    assert manager._nursery.jobs() == []  # noqa: SLF001


class _GatedCounter:
    """Token counter whose answer waits for ``gate``."""

    def __init__(self) -> None:
        self.gate = asyncio.Event()
        self.started = asyncio.Event()
        self.calls = 0

    async def count_blocks(self, blocks: list[IRBlock]) -> int | None:
        self.calls += 1
        self.started.set()
        await self.gate.wait()
        return 10


@pytest.mark.asyncio
async def test_round_boundary_never_waits_on_summary_pricing(tmp_path: Path) -> None:
    manager = _rehydrate_manager(
        tmp_path,
        blocks=_user_blocks("a"),
        semantic_blocks=[_semantic_block(idx=0, start=0, end=0, title="First")],
    )
    manager._summarizer = cast(Any, _FakeSummarizer())  # noqa: SLF001
    counter = _GatedCounter()
    cast(Any, manager._meter).tok_counter = counter  # noqa: SLF001

    await manager.generate_next_summary()
    await counter.started.wait()
    await asyncio.wait_for(manager.check_nursery(), timeout=1)
    assert manager.semantic_blocks[0].artifacts == []

    counter.gate.set()
    await _settle()
    await manager.check_nursery()
    artifact = manager.semantic_blocks[0].artifacts[0]
    assert isinstance(artifact, IRSemanticBlockSummary)
    assert artifact.toks == IRTokenRangeCount(tokens=10, method="api", exact=True)
    assert counter.calls == 1


@pytest.mark.asyncio
async def test_shutdown_during_summary_pricing_keeps_the_summary(
    tmp_path: Path,
) -> None:
    manager = _rehydrate_manager(
        tmp_path,
        blocks=_user_blocks("a"),
        semantic_blocks=[_semantic_block(idx=0, start=0, end=0, title="First")],
    )
    manager._summarizer = cast(Any, _FakeSummarizer())  # noqa: SLF001
    counter = _GatedCounter()
    cast(Any, manager._meter).tok_counter = counter  # noqa: SLF001

    await manager.generate_next_summary()
    await counter.started.wait()
    shutdown = asyncio.create_task(manager.shutdown_nursery())
    await _settle()
    counter.gate.set()
    await shutdown

    artifact = manager.semantic_blocks[0].artifacts[0]
    assert isinstance(artifact, IRSemanticBlockSummary)
    assert artifact.toks == IRTokenRangeCount(tokens=10, method="api", exact=True)

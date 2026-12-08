"""Flagship rehearsal: level-2 merges applied to a COPY of meta's real memory.

The live transcript is read exactly once - copied into a temporary directory
with its blobs - and never touched again; every compile, apply, render and
frontier derivation below runs against the copy. The test is skipped where
that transcript does not exist.

Three real merges are compiled through the real compiler and applied through
the real applier: level-2 chapter 01 (chapters 1+2, the opening memory and
two pins), 07 (chapters 13+14) and 30 (chapters 59+60, leaving chapter 61 as
the unpaired level-1 tail). The merged chapter text is synthesized from the
level-1 chapters' own marginalia - this rehearses the machinery, not a dream.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
import shutil
from typing import cast
from pathlib import Path

import pytest
from pydantic import TypeAdapter
from scripts.dreaming.apply_dream_narratives import (
    DreamNarrativeApplyReport,
    apply_dream_narratives,
)
from scripts.dreaming.dream_compiler import SourceContext, compile_chapter
from scripts.dreaming.merge_stats import (
    _apply_tool_result_ttls,
    _build_block_manager,
    _markdown_pin_ranges,
)
from scripts.dreaming.merge_stats_l2 import Level1Source, standing_level1_source
from spellbook.config import HomunculusConfig
from spellbook.dreaming.frontier import (
    FrontierPolicy,
    derive_frontier,
    plan_frontier_advance,
)
from spellbook.dreaming.levels import (
    chapter_block_span,
    level2_narrative_id,
    level2_source_chapters,
)
from spellbook.footer import FooterController
from spellbook.fork import ForkRunner
from spellbook.homunculus.block_manager import BlockManager
from spellbook.homunculus.token_meter import TokenMeter
from spellbook.ir_types import (
    IRAssistantTextBlock,
    IRBlock,
    IRImageBlock,
    IRRecord,
    IRSemanticBlock,
    IRSemanticBlockArtifactRecord,
    IRSemanticBlockPairNarrative,
    IRSemanticBlockPairNarrativeChild,
    IRSystemMessageBlock,
    IRThinkingBlock,
    IRToolCallBlock,
    IRToolResultBlock,
    IRToolTextBlock,
    IRUserTextBlock,
    SemanticBlockApplyModeSource,
    SemanticBlockMode,
)
from spellbook.nursery import Nursery
from spellbook.recorder import Recorder
from spellbook.rehydrator import RehydrationResult, Rehydrator

LIVE_SESSION = Path.home() / ".chorus/spellbook/sessions/meta-claude"
LIVE_TRANSCRIPT = LIVE_SESSION / "transcript.jsonl"
MERGES = (1, 7, 30)

pytestmark = pytest.mark.skipif(
    not LIVE_TRANSCRIPT.exists(),
    reason="meta-Claude's transcript is not on this machine",
)


# ---- a deterministic, additive stand-in for provider counting ----------------


def _block_tokens(block: IRBlock) -> int:
    match block:
        case IRUserTextBlock() | IRAssistantTextBlock() | IRSystemMessageBlock():
            chars = len(block.text)
        case IRThinkingBlock():
            return block.tokens if block.tokens is not None else len(block.text) // 4
        case IRToolCallBlock():
            chars = len(block.tool) + len(json.dumps(block.input))
        case IRToolResultBlock():
            chars = sum(
                len(item.text) if isinstance(item, IRToolTextBlock) else 6_000
                for item in block.content
            )
        case IRImageBlock():
            chars = 6_000
        case _:
            chars = len(block.model_dump_json())
    return chars // 4 + 4


async def _count(blocks: list[IRBlock]) -> int:
    return sum(_block_tokens(block) for block in blocks)


def _rendered(rehydrated: RehydrationResult, blocks: list[IRBlock]) -> list[IRBlock]:
    return _apply_tool_result_ttls(rehydrated, list(blocks))


# ---- the copy and the rehearsal ----------------------------------------------


class _ModeRecorder:
    """Records Sleep's mode batches instead of writing them."""

    def __init__(self) -> None:
        self.batches: list[tuple[tuple[SemanticBlockMode, str], ...]] = []

    def apply_semantic_block_modes(
        self,
        modes: tuple[tuple[SemanticBlockMode, str], ...],
        *,
        source: SemanticBlockApplyModeSource,
    ) -> None:
        self.batches.append(tuple(modes))


def _is_level2_narrative(line: str) -> bool:
    if '"semantic_block_artifact"' not in line:
        return False
    artifact = json.loads(line).get("artifact") or {}
    return (
        artifact.get("type") in ("pair_narrative", "pair_narrative_child")
        and artifact.get("level", 1) >= 2
    )


def _copy_live_session(root: Path) -> Path:
    copy = root / "meta-claude" / "transcript.jsonl"
    copy.parent.mkdir(parents=True)
    shutil.copy2(LIVE_TRANSCRIPT, copy)
    # meta may be mid-write: keep only complete lines. The live tree has since
    # grown its own level-2 ring; the transcript is append-only, so the prefix
    # before the first level-2 artifact is exactly the world this rehearses.
    text = copy.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines = lines[:-1]
    first_level2 = next(
        (i for i, line in enumerate(lines) if _is_level2_narrative(line)), len(lines)
    )
    pre_merge = "".join(lines[:first_level2])
    if pre_merge != text:
        copy.write_text(pre_merge, encoding="utf-8")
    blobs = LIVE_SESSION / "blobs"
    if blobs.exists():
        shutil.copytree(blobs, copy.parent / "blobs")
    assert copy.resolve() != LIVE_TRANSCRIPT.resolve()
    return copy


def _merge_markdown(
    l2_chapter: int, sources: list[Level1Source], pin_titles: list[str]
) -> str:
    """A lean, valid merged chapter built from the sources' own marginalia."""

    titles = " / ".join(
        source.parent.title.split(":", 1)[-1].strip() for source in sources
    )
    lines = [f"# Level-2 Chapter {l2_chapter}: {titles}", ""]
    for source in sources:
        marginalia = [
            block.text.strip()
            for block in source.parent.blocks
            if isinstance(block, IRAssistantTextBlock)
            and block.text.strip().startswith("[")
            and block.text.strip().endswith("]")
            and block.text.count("[") == block.text.count("]")
            and len(block.text) < 900
        ][:3]
        for text in marginalia:
            lines.extend([text, ""])
    for title in pin_titles:
        lines.extend([f"<!-- pin: {title} -->", ""])
    lines.extend(["## Anchors", ""])
    lines.extend(f"- {source.parent.narrative_id}" for source in sources)
    return "\n".join(lines) + "\n"


class _Rehearsal:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.transcript = _copy_live_session(root)
        self.original_text = self.transcript.read_text(encoding="utf-8")
        self.before = Rehydrator(self.transcript).run()
        self.before_manager = _build_block_manager(self.before)
        self.before_renders = [
            self.before_manager.render_block(semantic_block=block)
            for block in self.before_manager.semantic_blocks
        ]
        self.chapter_dir = root / "chapters-l2"
        self.chapter_dir.mkdir()
        self.compiled: dict[int, dict[str, object]] = {}
        self.report: DreamNarrativeApplyReport | None = None

    async def compile_merges(self) -> None:
        source_context = SourceContext(
            transcript_path=self.transcript.resolve(), rehydrated=self.before
        )
        manager = self.before_manager
        for l2_chapter in MERGES:
            sources = [
                standing_level1_source(self.before.semantic_blocks, chapter)
                for chapter in level2_source_chapters(l2_chapter)
            ]
            pin_titles = [
                pin_range.pin.title
                for idx in chapter_block_span(l2_chapter, 2)
                for pin_range in _markdown_pin_ranges(
                    manager, self.before.semantic_blocks[idx]
                )
            ]
            path = self.chapter_dir / f"chapter-{l2_chapter:02d}-rehearsal.md"
            path.write_text(
                _merge_markdown(l2_chapter, sources, pin_titles), encoding="utf-8"
            )
            compiled = await compile_chapter(
                chapter_path=path,
                source_context=source_context,
                out_dir=None,
                token_count_fn=_count,
                level=2,
            )
            self.compiled[l2_chapter] = json.loads(
                compiled.output_path.read_text(encoding="utf-8")
            )

    def apply(self) -> None:
        self.report = apply_dream_narratives(
            transcript_path=self.transcript,
            chapter_dir=self.chapter_dir,
            chapters=MERGES,
            level=2,
            apply=True,
            allow_unfinished=True,
            report_json=self.root / "apply-report.json",
        )
        self.after = Rehydrator(self.transcript).run()
        self.after_manager = _build_block_manager(self.after)


@pytest.fixture(scope="module")
def rehearsal(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rehearsal]:
    root = tmp_path_factory.mktemp("l2-rehearsal")
    try:
        run = _Rehearsal(root)
        asyncio.run(run.compile_merges())
        run.apply()
        yield run
    finally:
        # The copy is a mind's whole memory; it does not outlive the test.
        shutil.rmtree(root, ignore_errors=True)


def _sleep_manager(
    rehydrated: RehydrationResult, recorder: _ModeRecorder
) -> BlockManager:
    manager = BlockManager(
        config=HomunculusConfig(),
        fork_runner=cast(ForkRunner, object()),
        footer_c=cast(FooterController, object()),
        nursery=Nursery(config=rehydrated.config),
        recorder=cast(Recorder, recorder),
        token_meter=cast(TokenMeter, object()),
    )
    manager.context_blocks = list(rehydrated.blocks)
    manager.semantic_blocks = list(rehydrated.semantic_blocks)
    manager.next_block_id = len(manager.context_blocks)
    return manager


def _stable(blocks: list[IRBlock]) -> list[dict[str, object]]:
    """Render output minus wall-clock stamps (summary renders are minted
    fresh, with ``time=now``, on every call)."""

    return [block.model_dump(mode="json", exclude={"time"}) for block in blocks]


def _parent(block: IRSemanticBlock) -> IRSemanticBlockPairNarrative:
    artifact = next(
        artifact
        for artifact in reversed(block.artifacts)
        if isinstance(
            artifact, IRSemanticBlockPairNarrative | IRSemanticBlockPairNarrativeChild
        )
    )
    assert isinstance(artifact, IRSemanticBlockPairNarrative)
    return artifact


# ---- the assertions ------------------------------------------------------------


def test_every_existing_record_still_validates() -> None:
    """Back-compat across the ENTIRE transcript: every record validates under
    the new IR, and every pair-narrative record re-serializes byte-for-byte."""

    adapter: TypeAdapter[IRRecord] = TypeAdapter(IRRecord)
    narrative_records = 0  # level 1; the live level-2 ring validates alongside
    with LIVE_TRANSCRIPT.open(encoding="utf-8") as transcript:
        lines = transcript.readlines()
    if lines and not lines[-1].endswith("\n"):
        lines = lines[:-1]  # meta may be mid-write
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        record = adapter.validate_json(line)
        if isinstance(record, IRSemanticBlockArtifactRecord) and isinstance(
            record.artifact,
            IRSemanticBlockPairNarrative | IRSemanticBlockPairNarrativeChild,
        ):
            assert record.artifact.level in (1, 2)
            narrative_records += record.artifact.level == 1
            assert record.model_dump_json() == line
    assert narrative_records >= 122  # 61 chapters, parent + child each


@pytest.mark.asyncio
async def test_rehearsal_appends_four_artifacts_and_zero_modes_per_merge(
    rehearsal: _Rehearsal,
) -> None:
    report = rehearsal.report
    assert report is not None
    assert [entry.chapter for entry in report.entries] == list(MERGES)
    for entry in report.entries:
        assert (entry.artifact_records, entry.mode_records) == (4, 0)
        assert entry.status == "appended"
        assert entry.projected_relief is not None and entry.projected_relief > 0
    assert report.records_appended == 4 * len(MERGES)
    assert report.backup_path is not None
    assert report.backup_path.parent == rehearsal.transcript.parent
    assert report.backup_path.read_text(encoding="utf-8") == rehearsal.original_text

    appended = rehearsal.transcript.read_text(encoding="utf-8")[
        len(rehearsal.original_text) :
    ]
    adapter: TypeAdapter[IRRecord] = TypeAdapter(IRRecord)
    lines = appended.splitlines()
    assert len(lines) == 4 * len(MERGES)
    for line in lines:  # the Rehydrator round-trip, byte for byte
        record = adapter.validate_json(line)
        assert isinstance(record, IRSemanticBlockArtifactRecord)
        assert record.model_dump_json() == line


@pytest.mark.asyncio
async def test_rehearsal_render_picks_level2_and_nothing_else_moves(
    rehearsal: _Rehearsal,
) -> None:
    manager = rehearsal.after_manager
    merged: set[int] = set()
    for l2_chapter in MERGES:
        span = chapter_block_span(l2_chapter, 2)
        merged.update(span)
        parent = _parent(manager.semantic_blocks[span[0]])
        assert parent.level == 2
        assert parent.narrative_id == level2_narrative_id(l2_chapter)
        compiled = cast(dict[str, object], rehearsal.compiled[l2_chapter]["compiled"])
        assert [block.model_dump(mode="json") for block in parent.blocks] == (
            compiled["ir_blocks"]
        )
        assert manager.render_block(idx=span[0]) == parent.blocks
        for member in span[1:]:
            assert manager.render_block(idx=member) == []
        assert [manager.semantic_blocks[idx].mode for idx in span] == [
            "pair_narrative"
        ] * 4
    if 1 in MERGES:
        opening = manager.render_block(idx=0)[0]
        assert isinstance(opening, IRUserTextBlock)
        assert 'dream_chapter="01" dream_level="2" block_span="0-3"' in opening.text

    for block in manager.semantic_blocks:
        if block.idx in merged:
            continue
        assert _stable(manager.render_block(semantic_block=block)) == _stable(
            rehearsal.before_renders[block.idx]
        ), f"block {block.idx} changed"
    tail_before = rehearsal.before_manager.render_tail()
    assert _stable(manager.render_tail()) == _stable(tail_before)


@pytest.mark.asyncio
async def test_rehearsal_level1_is_recoverable_beneath(rehearsal: _Rehearsal) -> None:
    for l2_chapter in MERGES:
        for chapter in level2_source_chapters(l2_chapter):
            source = standing_level1_source(rehearsal.after.semantic_blocks, chapter)
            assert source.parent.level == 1
            # What rendered before the merge is still there, verbatim.
            assert source.parent.blocks == rehearsal.before_renders[2 * (chapter - 1)]
    # Rollback is the backup: it rehydrates to exactly the world before.
    report = rehearsal.report
    assert report is not None and report.backup_path is not None
    restored = Rehydrator(report.backup_path).run()
    assert restored.semantic_blocks == rehearsal.before.semantic_blocks


@pytest.mark.asyncio
async def test_rehearsal_boundaries_stay_clean(rehearsal: _Rehearsal) -> None:
    """The boundary scan (tiling + no tool pair split across a block edge) and
    the provider-facing invariant: no orphaned tool call or result anywhere in
    the rendered context that was not already there before."""

    def scan(rehydrated: RehydrationResult) -> list[int]:
        context = rehydrated.blocks
        expected = 0
        for block in rehydrated.semantic_blocks:
            assert block.range.start_block == expected, f"tiling at {block.idx}"
            expected = block.range.end_block + 1
        return [
            block.idx
            for block in rehydrated.semantic_blocks
            if block.range.end_block + 1 < len(context)
            and isinstance(context[block.range.end_block], IRToolCallBlock)
            and isinstance(context[block.range.end_block + 1], IRToolResultBlock)
        ]

    def orphans(manager: BlockManager) -> set[str]:
        rendered: list[IRBlock] = []
        for block in manager.semantic_blocks:
            rendered.extend(manager.render_block(semantic_block=block))
        rendered.extend(manager.render_tail())
        calls = {b.call_id for b in rendered if isinstance(b, IRToolCallBlock)}
        results = {b.call_id for b in rendered if isinstance(b, IRToolResultBlock)}
        return calls ^ results

    assert scan(rehearsal.after) == scan(rehearsal.before) == []
    assert orphans(rehearsal.after_manager) == orphans(rehearsal.before_manager)


@pytest.mark.asyncio
async def test_rehearsal_measured_relief_matches_projection(
    rehearsal: _Rehearsal,
) -> None:
    report = rehearsal.report
    assert report is not None
    projected = sum(entry.projected_relief or 0 for entry in report.entries)

    # 1. The runtime's own accounting (Reflect, the frontier baseline) moves by
    #    exactly the applier's projection - block.toks follows the newly
    #    rendering artifact with no mode record.
    def accounted(rehydrated: RehydrationResult) -> int:
        return sum(
            block.toks.tokens for block in rehydrated.semantic_blocks if block.toks
        )

    assert accounted(rehearsal.before) - accounted(rehearsal.after) == projected

    # 2. The provider-facing render, measured whole under one counter, shrinks
    #    by exactly the two chapters swapped out for the merge, per merge.
    async def full_render(manager: BlockManager, rehydrated: RehydrationResult) -> int:
        blocks: list[IRBlock] = []
        for block in manager.semantic_blocks:
            blocks.extend(manager.render_block(semantic_block=block))
        blocks.extend(manager.render_tail())
        return await _count(_rendered(rehydrated, blocks))

    measured = await full_render(
        rehearsal.before_manager, rehearsal.before
    ) - await full_render(rehearsal.after_manager, rehearsal.after)
    swapped = 0
    for entry in report.entries:
        span = chapter_block_span(entry.chapter, 2)
        level1 = rehearsal.before_renders[span[0]] + rehearsal.before_renders[span[2]]
        swapped += await _count(_rendered(rehearsal.before, level1))
        assert entry.token_count == await _count(
            _rendered(
                rehearsal.after,
                _parent(rehearsal.after.semantic_blocks[span[0]]).blocks,
            )
        )
    compiled_total = sum(entry.token_count or 0 for entry in report.entries)
    assert measured == swapped - compiled_total > 0

    # 3. Measured (one heuristic counter) against projected (the level-1
    #    chapters' exact provider counts): the same relief, within counter skew.
    assert measured == pytest.approx(projected, rel=0.25)


@pytest.mark.asyncio
async def test_rehearsal_frontier_and_sleep_guard_on_the_mixed_world(
    rehearsal: _Rehearsal,
) -> None:
    world = rehearsal.after.semantic_blocks
    frontier = derive_frontier(world)
    before = derive_frontier(rehearsal.before.semantic_blocks)

    level2 = [n for n in frontier.narratives if n.level == 2]
    assert [n.block_indices for n in level2] == [
        chapter_block_span(chapter, 2) for chapter in MERGES
    ]
    assert all(n.active for n in level2)
    assert len(frontier.narratives) == len(before.narratives) - len(MERGES)
    superseded = {
        f"dream_chapter_{chapter:02d}_blocks_{2 * chapter - 2}_{2 * chapter - 1}"
        for l2_chapter in MERGES
        for chapter in level2_source_chapters(l2_chapter)
    }
    assert not superseded & {n.narrative_id for n in frontier.narratives}
    # The tree never forces a merge: chapter 61 stays a level-1 chapter.
    tail = next(n for n in frontier.narratives if n.chapter_number == 61)
    assert (tail.level, tail.block_indices) == (1, (120, 121))

    plan = plan_frontier_advance(frontier, FrontierPolicy(recent_full_blocks=4))
    merged = {idx for chapter in MERGES for idx in chapter_block_span(chapter, 2)}
    assert not merged & {transition.block_idx for transition in plan.transitions}

    # Sleep's atomicity guard is indifferent to the standing level-2 groups.
    recorder = _ModeRecorder()
    manager = _sleep_manager(rehearsal.after, recorder)
    landed = manager.apply_frontier_plan(plan)
    assert len(landed) == len(plan.transitions)
    touched = {block_id for batch in recorder.batches for _, block_id in batch}
    assert not touched & {world[idx].id for idx in merged}
    assert [manager.semantic_blocks[idx].mode for idx in sorted(merged)] == [
        "pair_narrative"
    ] * len(merged)

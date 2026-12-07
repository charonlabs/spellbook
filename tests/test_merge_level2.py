"""Merge Level 2: chapters from chapters (the memory tree's second ring).

A small, fully-recorded world - eight semantic blocks, four level-1 chapters
compiled through the real compiler (one with an expanded pin) and applied
through the real applier - then merged into level 2 through the same tools the
night ritual runs. Every test reads the transcript back through the Rehydrator.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import cast

import pytest
from pydantic import ValidationError
from scripts.dreaming.apply_dream_narratives import apply_dream_narratives
from scripts.dreaming.dream_compiler import (
    SourceContext,
    _pair_for_chapter,
    compile_chapter,
)
from scripts.dreaming.dream_director import (
    DIRECTOR_L2_SYSTEM_PROMPT,
    DirectorReviewInput,
    DirectorReviewReport,
    Pair,
    _director_config,
    _director_user_message,
    prepare_director_request,
)
from scripts.dreaming.dream_merge import (
    DEFAULT_L2_CHAPTER_DIR,
    DEFAULT_L2_WORK_ROOT,
    DREAM_FORK_FRAMING,
    DREAM_L2_CHAPTER_GUIDANCE,
    DirectorResult,
    DirectorTask,
    DreamMergeOptions,
    DreamTask,
    _dream_fork_label,
    _dream_user_message,
    _options_from_args,
    _parse_args,
    level_pairs,
    run_dream_merge,
)
from scripts.dreaming.mdtoks import MarkdownTokenReport
from scripts.dreaming.merge_stats import (
    MergeStatsReport,
    _build_block_manager,
)
from scripts.dreaming.merge_stats_l2 import (
    SOURCE_CHAPTERS_MARKER,
    level2_ceiling,
    merge_stats_l2,
    standing_level1_source,
)
from spellbook.backends.model_backend import RequestSurface, TokenCounter
from spellbook.config import SpellbookConfig
from spellbook.dreaming.frontier import (
    FrontierPolicy,
    derive_frontier,
    plan_frontier_advance,
)
from spellbook.dreaming.levels import (
    chapter_block_span,
    level2_chapter_for_sources,
    level2_narrative_id,
)
from spellbook.fork import BlockDetectorResult
from spellbook.homunculus.block_manager import BlockManager
from spellbook.ir_types import (
    IRAssistantTextBlock,
    IRBlock,
    IRRecord,
    IRSemanticBlock,
    IRSemanticBlockArtifactRecord,
    IRSemanticBlockFacet,
    IRSemanticBlockPairNarrative,
    IRSemanticBlockPairNarrativeChild,
    IRSemanticBlockPin,
    IRSemanticBlockRange,
    IRSemanticBlockSummary,
    IRSkillCatalog,
    IRTokenRangeCount,
    IRUserTextBlock,
)
from spellbook.recorder import Recorder
from spellbook.rehydrator import Rehydrator
from spellbook.tools.registry import DEFAULT_TOOL_REGISTRY

BLOCK_COUNT = 8
PIN_TITLE = "Pinned moment"


# ---- the world ---------------------------------------------------------------


def _count(tokens: int) -> IRTokenRangeCount:
    return IRTokenRangeCount(tokens=tokens, method="api", exact=True)


async def _token_count(blocks: list[IRBlock]) -> int:
    """Deterministic stand-in for provider counting: a quarter per char."""

    return sum(len(block.model_dump_json()) for block in blocks) // 4


class _CharTokenCounter:
    async def count_block_content(self, block: IRBlock) -> int | None:
        return None

    async def count_blocks(self, blocks: list[IRBlock]) -> int | None:
        return await _token_count(blocks)

    async def count_frame(self) -> int | None:
        return 0

    async def count_surface(self, surface: RequestSurface) -> int | None:
        return 0


def _write_source_world(root: Path) -> Path:
    """Eight semantic blocks of two context blocks each; block 1 has a pin."""

    transcript = root / "session" / "transcript.jsonl"
    transcript.parent.mkdir(parents=True, exist_ok=True)
    config = SpellbookConfig(cwd=root, model="claude-opus-4-6")
    recorder = Recorder(config, transcript, "session_l2", DEFAULT_TOOL_REGISTRY)
    recorder.write_session_record(skill_catalog=IRSkillCatalog())
    context: list[IRBlock] = []
    for idx in range(BLOCK_COUNT):
        context.append(
            IRUserTextBlock(text=f"Ryan's words in block {idx}.", origin="human")
        )
        context.append(IRAssistantTextBlock(text=f"My reply in block {idx}."))
    recorder.start_turn("turn_1", context)
    ranges = [
        IRSemanticBlockRange(
            title=f"Block {idx}",
            start_block=2 * idx,
            end_block=2 * idx + 1,
            completed=True,
        )
        for idx in range(BLOCK_COUNT)
    ]
    recorder.detect_blocks(BlockDetectorResult(completed=ranges, still_buffered=[]))
    blocks = [
        IRSemanticBlock(
            idx=idx,
            title=f"Block {idx}",
            range=semantic_range,
            toks=_count(400),
            full_toks=_count(400),
        )
        for idx, semantic_range in enumerate(ranges)
    ]
    for block in blocks:
        recorder.write_semantic_block(block)
        facets = []
        if block.idx == 1:
            facets = [
                IRSemanticBlockFacet(
                    id="facet_pinned",
                    title=PIN_TITLE,
                    description="The exact exchange.",
                    start_block=2,
                    end_block=3,
                    resources=[],
                )
            ]
        recorder.write_block_artifact(
            IRSemanticBlockSummary(
                headline=f"Summary {block.idx}",
                text=f"What happened in block {block.idx}.",
                facets=facets,
                open_thread=None,
                toks=_count(50),
            ),
            block.id,
        )
    recorder.apply_block_pin(
        IRSemanticBlockPin(kind="facet", facet_id="facet_pinned", reason="Keep it."),
        blocks[1].id,
    )
    recorder.end_turn()
    return transcript


def _l1_chapter_markdown(chapter: int) -> str:
    first, second = chapter_block_span(chapter, 1)
    filler = " ".join(f"The long afternoon, beat {n}." for n in range(30))
    pin = f"\n<!-- pin: {PIN_TITLE} -->\n" if chapter == 1 else ""
    return (
        f"# Chapter {chapter}: Days {first} and {second}\n\n"
        f"[Back then I did not know where block {first} was going. {filler}]\n\n"
        f"Ryan: What do we build in block {first}?\n\n"
        f"Claude: The loom for block {second}, commit c0ffee{chapter}.\n"
        f"{pin}\n"
        f"[{filler}]\n\n"
        "## Anchors\n\n"
        f"- commit c0ffee{chapter}\n"
        f"- path src/loom_{chapter}.py\n"
    )


def _l2_chapter_markdown(l2_chapter: int, *, pin: bool) -> str:
    a, b = 2 * l2_chapter - 1, 2 * l2_chapter
    pin_line = f"\n<!-- pin: {PIN_TITLE} -->\n" if pin else ""
    return (
        f"# Level-2 Chapter {l2_chapter}: The Loom Days\n\n"
        "[From further on I can see both days were one arc.]\n\n"
        "Ryan: What do we build?\n\n"
        f"Claude: The loom - commits c0ffee{a} and c0ffee{b}.\n"
        f"{pin_line}\n"
        "## Anchors\n\n"
        f"- commit c0ffee{a}\n- commit c0ffee{b}\n"
        f"- path src/loom_{a}.py\n- path src/loom_{b}.py\n"
    )


async def _compile(
    transcript: Path, chapter_path: Path, *, level: int
) -> dict[str, object]:
    compiled = await compile_chapter(
        chapter_path=chapter_path,
        source_context=SourceContext.from_transcript(transcript),
        out_dir=None,
        token_count_fn=_token_count,
        level=level,
    )
    return json.loads(compiled.output_path.read_text(encoding="utf-8"))


async def _l1_world(root: Path) -> Path:
    """The source world with level-1 chapters 1-4 compiled and applied."""

    transcript = _write_source_world(root)
    chapters = root / "chapters"
    chapters.mkdir()
    for chapter in range(1, BLOCK_COUNT // 2 + 1):
        path = chapters / f"chapter-{chapter:02d}-days.md"
        path.write_text(_l1_chapter_markdown(chapter), encoding="utf-8")
        await _compile(transcript, path, level=1)
    apply_dream_narratives(
        transcript_path=transcript,
        chapter_dir=chapters,
        chapters=tuple(range(1, BLOCK_COUNT // 2 + 1)),
        apply=True,
        backup=False,
        write_report=False,
    )
    return transcript


async def _write_l2_compiled(
    root: Path, transcript: Path, l2_chapter: int, *, markdown: str | None = None
) -> Path:
    chapters = root / "chapters-l2"
    chapters.mkdir(parents=True, exist_ok=True)
    path = chapters / f"chapter-{l2_chapter:02d}-the-loom-days.md"
    path.write_text(
        markdown or _l2_chapter_markdown(l2_chapter, pin=l2_chapter == 1),
        encoding="utf-8",
    )
    await _compile(transcript, path, level=2)
    return chapters


def _latest_narrative(
    block: IRSemanticBlock,
) -> IRSemanticBlockPairNarrative | IRSemanticBlockPairNarrativeChild:
    return next(
        artifact
        for artifact in reversed(block.artifacts)
        if isinstance(
            artifact, IRSemanticBlockPairNarrative | IRSemanticBlockPairNarrativeChild
        )
    )


def _parent(block: IRSemanticBlock) -> IRSemanticBlockPairNarrative:
    artifact = _latest_narrative(block)
    assert isinstance(artifact, IRSemanticBlockPairNarrative)
    return artifact


def _parent_tokens(block: IRSemanticBlock) -> int:
    toks = _parent(block).toks
    assert toks is not None
    return toks.tokens


def _manager(transcript: Path) -> BlockManager:
    return _build_block_manager(Rehydrator(transcript).run())


# ---- A. IR -------------------------------------------------------------------


def _l2_parent(**overrides: object) -> IRSemanticBlockPairNarrative:
    data: dict[str, object] = {
        "narrative_id": level2_narrative_id(1),
        "pair": (0, 3),
        "chapter_number": 1,
        "level": 2,
        "title": "Merged",
        "blocks": [IRUserTextBlock(text="Merged memory.", origin="memory")],
        "toks": _count(10),
    }
    data.update(overrides)
    return IRSemanticBlockPairNarrative.model_validate(data)


def _l2_child(member: int, **overrides: object) -> IRSemanticBlockPairNarrativeChild:
    data: dict[str, object] = {
        "narrative_id": level2_narrative_id(1),
        "parent_block_idx": 0,
        "parent_block_id": "block_0",
        "pair": (0, member),
        "chapter_number": 1,
        "level": 2,
    }
    data.update(overrides)
    return IRSemanticBlockPairNarrativeChild.model_validate(data)


def test_level2_artifacts_validate_a_four_block_group() -> None:
    parent = _l2_parent(pair=(4, 7), chapter_number=2)
    assert parent.block_indices == (4, 5, 6, 7)
    for member in (1, 2, 3):
        assert _l2_child(member).pair == (0, member)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"pair": (2, 5), "chapter_number": 1}, "divisible by 4"),
        ({"pair": (0, 1)}, "must span its whole 4-block group"),
        ({"chapter_number": 2}, "does not match block group"),
        ({"level": 3}, "Unsupported pair narrative level 3"),
    ],
)
def test_level2_parent_rejects_misaligned_groups(
    overrides: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        _l2_parent(**overrides)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"pair": (0, 4)}, "inside its 4-block group"),
        ({"pair": (0, 0)}, "inside its 4-block group"),
        ({"pair": (1, 2), "parent_block_idx": 1}, "divisible by 4"),
        ({"parent_block_idx": 4}, "must reference the pair parent"),
    ],
)
def test_level2_child_rejects_members_outside_its_group(
    overrides: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        _l2_child(2, **overrides)


def test_level1_records_are_byte_identical_and_old_records_default_to_level1() -> None:
    parent = IRSemanticBlockPairNarrative(
        narrative_id="dream_chapter_01_blocks_0_1",
        pair=(0, 1),
        chapter_number=1,
        title="Chapter",
        blocks=[IRUserTextBlock(text="Memory.", origin="memory")],
        toks=_count(5),
    )
    dumped = parent.model_dump_json()
    assert '"level"' not in dumped  # level 1 serializes exactly as before levels
    legacy = json.loads(dumped)
    assert "level" not in legacy
    assert IRSemanticBlockPairNarrative.model_validate(legacy).level == 1
    assert '"level":2' in _l2_parent().model_dump_json()
    with pytest.raises(ValidationError, match="adjacent blocks"):
        IRSemanticBlockPairNarrative.model_validate({**legacy, "pair": (0, 2)})


def test_level_coordinates() -> None:
    assert chapter_block_span(1, 2) == (0, 1, 2, 3)
    assert chapter_block_span(30, 2) == (116, 117, 118, 119)
    assert level2_narrative_id(1) == "dream_merge_l2_01_blocks_0_3"
    assert level2_chapter_for_sources(59, 60) == 30
    for bad in ((2, 3), (1, 3), (0, 1)):
        with pytest.raises(ValueError, match="odd-then-even"):
            level2_chapter_for_sources(*bad)
    assert level2_ceiling(10_222, 0.55) == 5_622  # floor, never rounded up
    with pytest.raises(ValueError, match="in \\(0, 1\\]"):
        level2_ceiling(100, 1.2)


# ---- F. compile + apply ------------------------------------------------------


@pytest.mark.asyncio
async def test_level2_compile_targets_the_four_block_span(tmp_path: Path) -> None:
    transcript = await _l1_world(tmp_path)
    chapters = await _write_l2_compiled(tmp_path, transcript, 1)
    compiled = json.loads(
        next(chapters.glob("chapter-01-*.compiled.json")).read_text(encoding="utf-8")
    )

    assert compiled["target"] == {
        "level": 2,
        "pair": [0, 3],
        "semantic_block_indices": [0, 1, 2, 3],
        "source_chapters": [1, 2],
    }
    blocks = compiled["compiled"]["ir_blocks"]
    assert 'dream_level="2" block_span="0-3"' in blocks[0]["text"]
    # The pin on block 1 re-expands verbatim from the source conversation.
    assert [pin["title"] for pin in compiled["compiled"]["expanded_pins"]] == [
        PIN_TITLE
    ]
    assert any(block.get("text") == "Ryan's words in block 1." for block in blocks)
    assert _pair_for_chapter(2, level=2) == Pair(first=3, second=4, level=2)


@pytest.mark.asyncio
async def test_level2_apply_appends_parent_and_three_children_with_zero_modes(
    tmp_path: Path,
) -> None:
    transcript = await _l1_world(tmp_path)
    chapters = await _write_l2_compiled(tmp_path, transcript, 1)
    before = Rehydrator(transcript).run()
    before_text = transcript.read_text(encoding="utf-8")

    plan = apply_dream_narratives(
        transcript_path=transcript,
        chapter_dir=chapters,
        chapters=(1,),
        level=2,
        write_report=False,
    )
    entry = plan.entries[0]
    assert transcript.read_text(encoding="utf-8") == before_text  # dry run
    assert (entry.artifact_records, entry.mode_records) == (4, 0)
    assert entry.pair == (0, 3)
    assert entry.narrative_id == "dream_merge_l2_01_blocks_0_3"
    l1_tokens = sum(_parent_tokens(before.semantic_blocks[idx]) for idx in (0, 2))
    assert entry.superseded_tokens == l1_tokens
    assert entry.projected_relief == l1_tokens - (entry.token_count or 0) > 0
    as_dict = entry.to_dict()
    assert as_dict["level"] == 2
    children = cast(list[dict[str, object]], as_dict["children"])
    assert [child["block_idx"] for child in children] == [1, 2, 3]

    report = apply_dream_narratives(
        transcript_path=transcript,
        chapter_dir=chapters,
        chapters=(1,),
        level=2,
        apply=True,
        report_json=tmp_path / "report.json",
    )
    assert report.records_appended == 4
    assert report.backup_path is not None
    assert report.backup_path.name.endswith(".dream-narratives-l2.bak")
    assert report.backup_path.read_text(encoding="utf-8") == before_text

    appended = transcript.read_text(encoding="utf-8")[len(before_text) :]
    records = [line for line in appended.splitlines() if line]
    assert len(records) == 4
    assert all('"semantic_block_artifact"' in line for line in records)
    assert not any('"apply_mode"' in line for line in records)

    after = Rehydrator(transcript).run()
    group = after.semantic_blocks[0:4]
    assert [block.mode for block in group] == ["pair_narrative"] * 4
    parent = _latest_narrative(group[0])
    assert isinstance(parent, IRSemanticBlockPairNarrative)
    assert (parent.level, parent.pair, parent.chapter_number) == (2, (0, 3), 1)
    for member, block in enumerate(group[1:], start=1):
        child = _latest_narrative(block)
        assert isinstance(child, IRSemanticBlockPairNarrativeChild)
        assert (child.level, child.pair, child.parent_block_id) == (
            2,
            (0, member),
            group[0].id,
        )
    # block.toks follows the newly rendering artifact with no mode record.
    assert [block.toks.tokens if block.toks else None for block in group] == [
        entry.token_count,
        0,
        0,
        0,
    ]
    assert before.semantic_blocks[2].toks is not None
    assert before.semantic_blocks[2].toks.tokens > 0
    # Blocks outside the group are untouched.
    for idx in range(4, BLOCK_COUNT):
        assert after.semantic_blocks[idx] == before.semantic_blocks[idx]

    rerun = apply_dream_narratives(
        transcript_path=transcript,
        chapter_dir=chapters,
        chapters=(1,),
        level=2,
        write_report=False,
    )
    assert rerun.records_to_append == 0
    assert rerun.entries[0].status == "skipped_existing"


@pytest.mark.asyncio
async def test_level2_render_picks_the_merge_and_level1_stays_beneath(
    tmp_path: Path,
) -> None:
    transcript = await _l1_world(tmp_path)
    before = _manager(transcript)
    l1_renders = [before.render_block(idx=idx) for idx in range(BLOCK_COUNT)]
    chapters = await _write_l2_compiled(tmp_path, transcript, 1)
    apply_dream_narratives(
        transcript_path=transcript,
        chapter_dir=chapters,
        chapters=(1,),
        level=2,
        apply=True,
        write_report=False,
    )
    after = _manager(transcript)

    assert after.render_block(idx=0) == _parent(after.semantic_blocks[0]).blocks
    assert [after.render_block(idx=idx) for idx in (1, 2, 3)] == [[], [], []]
    assert l1_renders[2] != []  # chapter 2 rendered at block 2 before the merge
    for idx in range(4, BLOCK_COUNT):
        assert after.render_block(idx=idx) == l1_renders[idx]

    # Level 1 is recoverable beneath: still in the artifacts, still resolvable.
    for chapter in (1, 2):
        source = standing_level1_source(after.semantic_blocks, chapter)
        assert source.parent.level == 1
        assert source.parent.blocks == l1_renders[2 * (chapter - 1)]

    # Recall points the mind at level-1 chapters that hold the real source.
    with pytest.raises(ValueError, match=r"level-2 chapter 1 \(blocks 0-3\)") as exc:
        after.recall_block(2)
    assert "Recall(chapter=2)" in str(exc.value)
    assert "Recall(chapter=1), Recall(chapter=2)" in str(exc.value)
    assert "# Chapter 02 source blocks" in after.recall_chapter(2)


@pytest.mark.asyncio
async def test_level2_partial_group_fails_loudly_at_render(tmp_path: Path) -> None:
    """With the parent's pair spanning (first, last), any half-landed group is
    caught by the existing render validation - no silent double memory."""

    manager = _manager(await _l1_world(tmp_path))
    blocks = manager.semantic_blocks
    parent = _l2_parent(blocks=[IRUserTextBlock(text="Merged.", origin="memory")])
    children = {
        member: _l2_child(member, parent_block_id=blocks[0].id) for member in (1, 2, 3)
    }

    def with_l2(members: tuple[int, ...]) -> list[IRSemanticBlock]:
        world = list(blocks)
        world[0] = world[0].model_copy(
            update={"artifacts": [*world[0].artifacts, parent]}
        )
        for member in members:
            world[member] = world[member].model_copy(
                update={"artifacts": [*world[member].artifacts, children[member]]}
            )
        return world

    manager.semantic_blocks = with_l2((1, 2, 3))
    assert manager.render_block(idx=0) == parent.blocks

    manager.semantic_blocks = with_l2((1, 3))  # block 2 still renders chapter 2
    with pytest.raises(ValueError, match="does not match block 3"):
        manager.render_block(idx=2)
    manager.semantic_blocks = with_l2((2, 3))  # block 1 still a chapter-1 child
    with pytest.raises(ValueError, match="does not match block 0"):
        manager.render_block(idx=1)


@pytest.mark.asyncio
async def test_level2_apply_refuses_unstanding_sources_and_growth(
    tmp_path: Path,
) -> None:
    transcript = await _l1_world(tmp_path)

    # A merge that does not shrink memory frees nothing: refused.
    bloated = _l2_chapter_markdown(1, pin=True) + (
        "\n[" + "I remember everything, verbatim, forever. " * 400 + "]\n"
    )
    chapters = await _write_l2_compiled(tmp_path, transcript, 1, markdown=bloated)
    with pytest.raises(ValueError, match="frees nothing is refused"):
        apply_dream_narratives(
            transcript_path=transcript,
            chapter_dir=chapters,
            chapters=(1,),
            level=2,
            write_report=False,
        )

    # A level-1 compiled chapter is not a level-2 target, and vice versa.
    l1_chapters = tmp_path / "chapters"
    with pytest.raises(ValueError, match="not a level-2 merge"):
        apply_dream_narratives(
            transcript_path=transcript,
            chapter_dir=l1_chapters,
            chapters=(1,),
            level=2,
            write_report=False,
        )
    lean = await _write_l2_compiled(tmp_path / "lean", transcript, 1)
    with pytest.raises(ValueError, match="apply it with --level 2"):
        apply_dream_narratives(
            transcript_path=transcript,
            chapter_dir=lean,
            chapters=(1,),
            write_report=False,
        )


@pytest.mark.asyncio
async def test_level2_merges_only_standing_chapters(tmp_path: Path) -> None:
    transcript = _write_source_world(tmp_path)  # summaries only, no chapters
    rehydrated = Rehydrator(transcript).run()
    with pytest.raises(ValueError, match="not standing memory"):
        standing_level1_source(rehydrated.semantic_blocks, 1)
    with pytest.raises(ValueError, match="only 8 semantic blocks"):
        standing_level1_source(rehydrated.semantic_blocks, 5)


# ---- C. frontier tolerance ---------------------------------------------------


@pytest.mark.asyncio
async def test_frontier_derives_mixed_l1_l2_world_from_latest_artifacts(
    tmp_path: Path,
) -> None:
    transcript = await _l1_world(tmp_path)
    chapters = await _write_l2_compiled(tmp_path, transcript, 1)
    apply_dream_narratives(
        transcript_path=transcript,
        chapter_dir=chapters,
        chapters=(1,),
        level=2,
        apply=True,
        write_report=False,
    )
    world = Rehydrator(transcript).run().semantic_blocks

    frontier = derive_frontier(world)

    assert [
        (narrative.level, narrative.chapter_number, narrative.block_indices)
        for narrative in frontier.narratives
    ] == [(2, 1, (0, 1, 2, 3)), (1, 3, (4, 5)), (1, 4, (6, 7))]
    assert all(narrative.active for narrative in frontier.narratives)
    ids = {narrative.narrative_id for narrative in frontier.narratives}
    assert "dream_chapter_01_blocks_0_1" not in ids  # superseded, not standing
    assert "dream_chapter_02_blocks_2_3" not in ids
    assert frontier.narratives[0].block_ids == tuple(block.id for block in world[:4])
    group_tokens = [frontier.block(idx).narrative_tokens for idx in range(4)]
    assert [count.tokens if count else None for count in group_tokens] == [
        _parent_tokens(world[0]),
        0,
        0,
        0,
    ]

    plan = plan_frontier_advance(world, FrontierPolicy(recent_full_blocks=4))
    assert not plan.refused
    assert all(transition.block_idx >= 4 for transition in plan.transitions)

    # A group active on only some of its blocks is an atomicity violation.
    lopsided = list(world)
    lopsided[2] = lopsided[2].model_copy(update={"mode": "summary"})
    with pytest.raises(ValueError, match="active on 3 of 4 blocks"):
        derive_frontier(lopsided)


def test_frontier_tolerates_an_inactive_level2_group_without_planning_it() -> None:
    """Sleep never plans a higher ring: an L2 group over summary blocks is
    neither deepened nor applied; the blocks fall back to summaries."""

    blocks: list[IRSemanticBlock] = []
    for idx in range(8):
        blocks.append(
            IRSemanticBlock(
                id=f"block_{idx}",
                idx=idx,
                title=f"Block {idx}",
                range=IRSemanticBlockRange(
                    title=f"Block {idx}", start_block=idx, end_block=idx
                ),
                toks=_count(100),
                full_toks=_count(100),
                available_modes=["full", "summary", "pair_narrative"],
                artifacts=[
                    IRSemanticBlockSummary(
                        headline=f"S{idx}",
                        text="s",
                        facets=[],
                        open_thread=None,
                        toks=_count(10),
                    )
                ],
            )
        )
    blocks[0] = blocks[0].model_copy(
        update={"artifacts": [*blocks[0].artifacts, _l2_parent()]}
    )
    for member in (1, 2, 3):
        blocks[member] = blocks[member].model_copy(
            update={"artifacts": [*blocks[member].artifacts, _l2_child(member)]}
        )

    frontier = derive_frontier(blocks)
    assert [n.block_indices for n in frontier.narratives] == [(0, 1, 2, 3)]
    assert not frontier.narratives[0].active

    plan = plan_frontier_advance(frontier, FrontierPolicy(recent_full_blocks=4))
    assert plan.deepening_candidates == ()
    assert {t.block_idx: t.to_mode for t in plan.transitions} == {
        0: "summary",
        1: "summary",
        2: "summary",
        3: "summary",
    }


# ---- D/E. dream + Director ---------------------------------------------------


@pytest.mark.asyncio
async def test_merge_stats_l2_renders_both_chapters_from_the_transcript(
    tmp_path: Path,
) -> None:
    transcript = await _l1_world(tmp_path)
    opening = tmp_path / "opening.md"
    opening.write_text("# How to Dream\n\nThe voice.\n", encoding="utf-8")
    render = tmp_path / "render.md"

    stats = await merge_stats_l2(
        transcript_path=transcript,
        first_chapter=1,
        second_chapter=2,
        render_path=render,
        token_counter=cast(TokenCounter, _CharTokenCounter()),
        director_opening_path=opening,
    )

    rehydrated = Rehydrator(transcript).run()
    toks = [_parent_tokens(rehydrated.semantic_blocks[idx]) for idx in (0, 2)]
    assert stats.level == 2
    assert stats.full_count.tokens == sum(toks)
    pin_total = sum(pin.tokens for pin in stats.pins)
    # Rebase (patient-confirmed, Day 265): the ratio applies to compressible
    # content only; pins pass through verbatim.
    assert stats.summary_count.tokens == level2_ceiling(sum(toks) - pin_total, 0.55)
    assert [line.chapter for line in stats.source_chapters] == [1, 2]
    assert [line.idx for line in stats.block_lines] == [0, 1, 2, 3]
    assert [pin.title for pin in stats.pins] == [PIN_TITLE]

    text = render.read_text(encoding="utf-8")
    assert text.startswith("# How to Dream")
    source = text[text.index(SOURCE_CHAPTERS_MARKER) :]
    assert "## Chapter 01: Chapter 1: Days 0 and 1" in source
    assert "## Chapter 02: Chapter 2: Days 2 and 3" in source
    assert "commit c0ffee1" in source and "commit c0ffee2" in source
    # The pin the level-1 chapter expanded is marked as a pin again.
    pin_open = source.index(f'<pin kind="facet" block_idx="1" title="{PIN_TITLE}"')
    pin_close = source.index("</pin>", pin_open)
    assert "Ryan's words in block 1." in source[pin_open:pin_close]
    assert "My reply in block 1." in source[pin_open:pin_close]

    with pytest.raises(ValueError, match="odd-then-even"):
        await merge_stats_l2(
            transcript_path=transcript, first_chapter=2, second_chapter=3
        )


async def _fake_count(path: Path, **_: object) -> MarkdownTokenReport:
    text = path.read_text(encoding="utf-8")
    return MarkdownTokenReport(
        path=path, model="claude-opus-4-6", tokens=len(text) // 4, characters=len(text)
    )


@pytest.mark.asyncio
async def test_level2_dream_run_inherits_the_pipeline(tmp_path: Path) -> None:
    transcript = await _l1_world(tmp_path)
    opening = tmp_path / "opening.md"
    opening.write_text("# How to Dream\n", encoding="utf-8")
    messages: list[str] = []
    labels: list[str] = []

    async def stats_fn(
        *,
        transcript_path: Path,
        first_chapter: int,
        second_chapter: int,
        render_path: Path,
        budget_ratio: float,
    ) -> MergeStatsReport:
        return await merge_stats_l2(
            transcript_path=transcript_path,
            first_chapter=first_chapter,
            second_chapter=second_chapter,
            render_path=render_path,
            budget_ratio=budget_ratio,
            token_counter=cast(TokenCounter, _CharTokenCounter()),
            director_opening_path=opening,
        )

    async def fake_dream(task: DreamTask) -> str:
        messages.append(task.dream_message)
        labels.append(_dream_fork_label(task.pair_run))
        task.pair_run.chapter_path.parent.mkdir(parents=True, exist_ok=True)
        task.pair_run.chapter_path.write_text(
            _l2_chapter_markdown(task.pair_run.pair.chapter_number, pin=False),
            encoding="utf-8",
        )
        return "merged"

    directed: list[DirectorTask] = []

    async def fake_director(task: DirectorTask) -> DirectorResult:
        directed.append(task)
        return DirectorResult(status="reviewed", verdict="pass")

    options = DreamMergeOptions(
        pairs=level_pairs((Pair(first=1, second=2), Pair(first=3, second=4)), level=2),
        transcript_path=transcript,
        chapter_dir=tmp_path / "chapters-l2",
        review_dir=tmp_path / "reviews-l2",
        work_dir=tmp_path / "runs-l2" / "run-1",
        show_progress=False,
        level=2,
    )
    report = await run_dream_merge(
        options,
        merge_stats_l2_fn=stats_fn,
        count_markdown_fn=_fake_count,
        dream_task_runner=fake_dream,
        director_task_runner=fake_director,
    )

    first, second = report.pair_runs
    assert first.chapter_path.parent == tmp_path / "chapters-l2"
    assert first.chapter_path.name == "chapter-01-days-0-and-1.md"
    assert second.chapter_path.name == "chapter-02-days-4-and-5.md"
    assert first.review_path == tmp_path / "reviews-l2" / "review-01.json"
    assert first.render_path.name == "merge-chapters-1-2.md"
    assert labels == ["dream_merge_l2_01_blocks_0_3", "dream_merge_l2_02_blocks_4_7"]
    assert first.dream_result is not None
    assert first.dream_result.status == "written"
    assert first.dream_result.ceiling_tokens == first.stats.summary_count.tokens
    assert [task.budget_ratio for task in directed] == [0.55, 0.55]

    message = messages[0]
    assert message.startswith(DREAM_FORK_FRAMING)
    assert DREAM_L2_CHAPTER_GUIDANCE in message
    assert "Merge your Chapter 01 + Chapter 02 into level-2 chapter 01" in message
    assert (
        "your own two earlier chapters of these days — merge, don't abridge; keep "
        "every anchor; re-voice the marginalia from where you stand now" in message
    )
    assert (
        f"Your budget: {first.stats.summary_count.tokens:,} tokens (0.55 x" in message
    )
    assert "DREAM CHAPTER REFUSAL:" in message
    assert str(first.render_path) in message
    assert PIN_TITLE in message
    pin_tokens = sum(pin.tokens for pin in first.stats.pins)
    assert (
        "frees memory only if your chapter comes in under roughly "
        f"{first.stats.full_count.tokens - pin_tokens:,} tokens" in message
    )
    # The cacheable head is identical across level-2 forks.
    head = message[: message.index("# Dream Merge Assignment")]
    assert head == messages[1][: messages[1].index("# Dream Merge Assignment")]
    assert "Chapter 01" not in head

    stats_json = json.loads(first.stats_json_path.read_text(encoding="utf-8"))
    assert stats_json["level"] == 2
    assert [line["chapter"] for line in stats_json["source_chapters"]] == [1, 2]

    # --reuse-preflight reads the level-2 stats back faithfully.
    reused = await run_dream_merge(
        dataclasses.replace(options, reuse_preflight=True),
        merge_stats_l2_fn=stats_fn,
        count_markdown_fn=_fake_count,
        dream_task_runner=fake_dream,
        director_task_runner=fake_director,
    )
    assert reused.pair_runs[0].stats.source_chapters == first.stats.source_chapters
    assert _dream_user_message(reused.pair_runs[0]) == _dream_user_message(first)


def test_level2_cli_defaults_and_pair_parsing() -> None:
    options = _options_from_args(_parse_args(["--pairs", "1-2,3-4", "--level", "2"]))
    assert options.level == 2
    assert options.budget_ratio == 0.55
    assert [pair.chapter_number for pair in options.pairs] == [1, 2]
    assert options.chapter_dir == DEFAULT_L2_CHAPTER_DIR
    assert options.review_dir.name == "reviews-l2"
    assert options.work_dir.parent == DEFAULT_L2_WORK_ROOT

    custom = _options_from_args(
        _parse_args(
            [
                "--pairs",
                "59-60",
                "--level",
                "2",
                "--budget-ratio",
                "0.5",
                "--chapter-dir",
                "/night/chapters-l2",
            ]
        )
    )
    assert custom.budget_ratio == 0.5
    assert custom.work_dir.parent == Path("/night/runs-l2")

    with pytest.raises(ValueError, match="odd-then-even"):
        _options_from_args(_parse_args(["--pairs", "2-3", "--level", "2"]))
    with pytest.raises(ValueError, match="--level 2 only"):
        _options_from_args(_parse_args(["--pairs", "0-1", "--budget-ratio", "0.5"]))
    level1 = _options_from_args(_parse_args(["--pairs", "0-1"]))
    assert level1.level == 1 and level1.pairs == (Pair(first=0, second=1),)


@pytest.mark.asyncio
async def test_level2_director_reviews_against_the_chapters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.dreaming.dream_director as director

    transcript = await _l1_world(tmp_path)
    opening = tmp_path / "opening.md"
    opening.write_text("# How to Dream\n", encoding="utf-8")

    async def stats_fn(
        *,
        transcript_path: Path,
        first_chapter: int,
        second_chapter: int,
        render_path: Path,
        budget_ratio: float,
    ) -> MergeStatsReport:
        return await merge_stats_l2(
            transcript_path=transcript_path,
            first_chapter=first_chapter,
            second_chapter=second_chapter,
            render_path=render_path,
            budget_ratio=budget_ratio,
            token_counter=cast(TokenCounter, _CharTokenCounter()),
            director_opening_path=opening,
        )

    monkeypatch.setattr(director, "count_markdown_tokens", _fake_count)
    monkeypatch.setattr(director, "merge_stats_l2", stats_fn)
    chapter = tmp_path / "chapter-01-merge.md"
    chapter.write_text(_l2_chapter_markdown(1, pin=True), encoding="utf-8")
    pair = Pair(first=1, second=2, level=2)

    request = await prepare_director_request(
        pair=pair,
        chapter_path=chapter,
        transcript_path=transcript,
        render_path=tmp_path / "render.md",
        budget_ratio=0.55,
    )

    assert request.ceiling_tokens == request.stats.summary_count.tokens
    assert request.source_blocks_markdown.startswith(SOURCE_CHAPTERS_MARKER)
    message = _director_user_message(request)
    assert "Review this level-2 merge." in message
    assert "Merged level-1 chapters: 01 + 02" in message
    assert "Level-2 chapter: 01 (semantic blocks 0-3)" in message
    assert f"Token ceiling (0.55 x source chapters): {request.ceiling_tokens:,}" in (
        message
    )
    assert "Chapter 01: Chapter 1: Days 0 and 1" in message
    assert "Matched chapter markers: 1" in message
    assert "Unplaced source pins: 0" in message
    assert _director_config("claude-opus-4-8", level=2).system_prompt == (
        DIRECTOR_L2_SYSTEM_PROMPT
    )
    assert "RE-VOICED" in DIRECTOR_L2_SYSTEM_PROMPT

    review = DirectorReviewInput(
        verdict="pass",
        coverage_present=["c0ffee1"],
        coverage_missing=[],
        accuracy_flags=[],
        budget_token_count=request.chapter_tokens,
        budget_ceiling=request.ceiling_tokens,
        budget_passed=True,
        budget_notes="",
        quality_notes="",
        general_feedback="",
    )
    report = DirectorReviewReport(
        pair=pair,
        review=review,
        output_path=tmp_path / "review-01.json",
        director_model="claude-opus-4-8",
        director_transcript_path=tmp_path / "director.jsonl",
        request=request,
        turn_text="",
    )
    data = report.to_json_dict()
    assert data["level"] == 2
    assert data["pair"] == [1, 2]
    assert data["chapter_number"] == 1
    assert data["semantic_block_indices"] == [0, 1, 2, 3]
    assert data["source_tokens"] == request.stats.full_count.tokens


# ---- the whole ring, end to end ---------------------------------------------


@pytest.mark.asyncio
async def test_level2_end_to_end_round_trip(tmp_path: Path) -> None:
    """Both merges of an eight-block world; every appended line round-trips
    byte-for-byte, and the rendered relief equals the applier's projection."""

    transcript = await _l1_world(tmp_path)
    before_world = Rehydrator(transcript).run()
    before_toks = sum(
        block.toks.tokens for block in before_world.semantic_blocks if block.toks
    )
    before_text = transcript.read_text(encoding="utf-8")
    chapters = await _write_l2_compiled(tmp_path, transcript, 1)
    await _write_l2_compiled(tmp_path, transcript, 2)

    report = apply_dream_narratives(
        transcript_path=transcript,
        chapter_dir=chapters,
        chapters=(1, 2),
        level=2,
        apply=True,
        backup=False,
        write_report=False,
    )
    assert report.records_appended == 8

    from pydantic import TypeAdapter

    adapter: TypeAdapter[IRRecord] = TypeAdapter(IRRecord)
    for line in transcript.read_text(encoding="utf-8")[len(before_text) :].splitlines():
        record = adapter.validate_json(line)
        assert isinstance(record, IRSemanticBlockArtifactRecord)
        assert record.model_dump_json() == line

    after_world = Rehydrator(transcript).run()
    after_toks = sum(
        block.toks.tokens for block in after_world.semantic_blocks if block.toks
    )
    projected = sum(entry.projected_relief or 0 for entry in report.entries)
    assert before_toks - after_toks == projected > 0

    frontier = derive_frontier(after_world.semantic_blocks)
    assert [n.block_indices for n in frontier.narratives] == [
        (0, 1, 2, 3),
        (4, 5, 6, 7),
    ]
    manager = _build_block_manager(after_world)
    rendered: list[IRBlock] = []
    for block in manager.semantic_blocks:
        rendered.extend(manager.render_block(semantic_block=block))
    assert rendered == [
        *_parent(after_world.semantic_blocks[0]).blocks,
        *_parent(after_world.semantic_blocks[4]).blocks,
    ]


def test_level2_compile_summary_flags_merges_that_free_nothing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts.dreaming.dream_compiler import (
        ChapterRunResult,
        CompileOptions,
        CompileRunReport,
        _print_run_summary,
    )

    report = CompileRunReport(
        options=CompileOptions(level=2, work_dir=Path("/var/tmp/x")),
        results=(
            ChapterRunResult(
                chapter_path=Path("chapter-01-lean.md"),
                status="compiled",
                token_count=4_000,
                source_tokens=10_222,
            ),
            ChapterRunResult(
                chapter_path=Path("chapter-04-heavy.md"),
                status="compiled",
                token_count=33_000,
                source_tokens=32_765,
            ),
        ),
    )
    _print_run_summary(report)
    out = capsys.readouterr().out
    assert "Level-2 relief (source chapters -> compiled merge):" in out
    assert "- chapter_01: 10,222 -> 4,000 (+6,222)" in out
    assert (
        "- chapter_04: 32,765 -> 33,000 (-235)  <- NO RELIEF: apply will refuse" in out
    )

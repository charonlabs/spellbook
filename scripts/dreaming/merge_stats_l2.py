"""Stats and source render for a level-2 merge (two chapters -> one).

The level-1 sibling of this module (``merge_stats``) measures two semantic
blocks of raw life. A level-2 merge's source is different: the mind's own two
standing level-1 chapters, read from the TRANSCRIPT (the applied, canonical
memory, including any later title corrections) rather than from chapter
``.md`` build artifacts. This module is read-only against the transcript.

Budget: ``ceiling = floor(budget_ratio * (toks_a + toks_b))`` where ``toks``
is each source chapter's applied artifact count (exact provider counts taken
at compile time).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from scripts.dreaming.merge_stats import (
    DEFAULT_TRANSCRIPT,
    DIRECTOR_OPENING_PATH,
    ChapterLine,
    MarkdownPinRange,
    MergeStatsReport,
    PinCount,
    _apply_tool_result_ttls,
    _block_line,
    _build_block_manager,
    _build_token_counter,
    _count_blocks,
    _count_config,
    _display_title,
    _fenced,
    _markdown_pin_ranges,
    _pin_open_tag,
    _render_image_markdown,
)
from spellbook.backends.model_backend import TokenCounter
from spellbook.dreaming.levels import (
    LEVEL2_DEFAULT_BUDGET_RATIO,
    chapter_block_span,
    level2_chapter_for_sources,
    level2_narrative_id,
)
from spellbook.ir_types import (
    IRAssistantTextBlock,
    IRBlock,
    IRImageBlock,
    IRProviderBlock,
    IRRefusalBlock,
    IRSemanticBlock,
    IRSemanticBlockPairNarrative,
    IRSemanticBlockPairNarrativeChild,
    IRSystemMessageBlock,
    IRThinkingBlock,
    IRTokenRangeCount,
    IRToolCallBlock,
    IRToolResultBlock,
    IRToolTextBlock,
    IRUserTextBlock,
    RangeCountMethod,
)
from spellbook.refusal import RefusalRenderer
from spellbook.rehydrator import RehydrationResult, Rehydrator

SOURCE_CHAPTERS_MARKER = "# Source Chapters"


@dataclass(frozen=True)
class Level1Source:
    """A standing level-1 chapter as it lives in the transcript."""

    chapter: int
    parent_block: IRSemanticBlock
    child_block: IRSemanticBlock
    parent: IRSemanticBlockPairNarrative
    child: IRSemanticBlockPairNarrativeChild

    @property
    def block_indices(self) -> tuple[int, int]:
        return self.parent_block.idx, self.child_block.idx


@dataclass(frozen=True)
class _PlacedPin:
    pin_range: MarkdownPinRange
    blocks: tuple[IRBlock, ...]
    position: int | None  # index into the L1 parent's blocks; None = unplaced


def validate_budget_ratio(budget_ratio: float) -> float:
    if not 0 < budget_ratio <= 1:
        raise ValueError(
            f"--budget-ratio must be in (0, 1]; got {budget_ratio}. A merge that "
            "is allowed to grow is not a merge."
        )
    return budget_ratio


def level2_ceiling(source_tokens: int, budget_ratio: float) -> int:
    """The merge's hard ceiling: never rounded up past the patient's ratio."""

    return math.floor(validate_budget_ratio(budget_ratio) * source_tokens)


def standing_level1_source(
    semantic_blocks: Sequence[IRSemanticBlock],
    chapter: int,
) -> Level1Source:
    """Resolve level-1 ``chapter`` as the mind's memory currently holds it.

    The chapter must be applied and rendering (both blocks in pair_narrative
    mode, the latest narrative artifacts its own), or already superseded by the
    one level-2 merge that covers it - re-dreaming a merge reads the level-1
    chapters beneath it, never the merge itself.
    """

    first_idx, second_idx = chapter_block_span(chapter, 1)
    if second_idx >= len(semantic_blocks):
        raise ValueError(
            f"Level-1 chapter {chapter} maps to blocks {first_idx}-{second_idx}, but "
            f"there are only {len(semantic_blocks)} semantic blocks."
        )
    parent_block = semantic_blocks[first_idx]
    child_block = semantic_blocks[second_idx]
    if parent_block.idx != first_idx or child_block.idx != second_idx:
        raise ValueError(
            f"Semantic block indices do not match level-1 chapter {chapter} "
            f"({first_idx}-{second_idx})."
        )
    for block in (parent_block, child_block):
        if block.mode != "pair_narrative":
            raise ValueError(
                f"Level-1 chapter {chapter} is not standing memory: block "
                f"{block.idx} is in {block.mode} mode. A level-2 merge only "
                "merges chapters the mind is currently holding."
            )

    parent = next(
        (
            artifact
            for artifact in reversed(parent_block.artifacts)
            if isinstance(artifact, IRSemanticBlockPairNarrative)
            and artifact.level == 1
            and artifact.pair == (first_idx, second_idx)
        ),
        None,
    )
    if parent is None:
        raise ValueError(
            f"Block {first_idx} has no level-1 parent artifact for chapter {chapter}."
        )
    child = next(
        (
            artifact
            for artifact in reversed(child_block.artifacts)
            if isinstance(artifact, IRSemanticBlockPairNarrativeChild)
            and artifact.level == 1
            and artifact.narrative_id == parent.narrative_id
        ),
        None,
    )
    if child is None:
        raise ValueError(
            f"Block {second_idx} has no level-1 child artifact matching "
            f"{parent.narrative_id}."
        )

    merge_id = level2_narrative_id(first_idx // 4 + 1)
    for block, expected in ((parent_block, parent), (child_block, child)):
        latest = _latest_narrative_artifact(block)
        if latest is None:
            raise ValueError(f"Block {block.idx} has no narrative artifact.")
        if latest.id == expected.id:
            continue
        if latest.level == 2 and latest.narrative_id == merge_id:
            continue
        raise ValueError(
            f"Level-1 chapter {chapter} is not what block {block.idx} renders: its "
            f"latest narrative is {latest.narrative_id} (level {latest.level})."
        )
    return Level1Source(
        chapter=chapter,
        parent_block=parent_block,
        child_block=child_block,
        parent=parent,
        child=child,
    )


async def merge_stats_l2(
    *,
    transcript_path: Path = DEFAULT_TRANSCRIPT,
    first_chapter: int,
    second_chapter: int,
    render_path: Path | None = None,
    budget_ratio: float = LEVEL2_DEFAULT_BUDGET_RATIO,
    token_counter: TokenCounter | None = None,
    model: str | None = None,
    director_opening_path: Path = DIRECTOR_OPENING_PATH,
) -> MergeStatsReport:
    """Measure and (optionally) render one level-2 merge of two L1 chapters."""

    l2_chapter = level2_chapter_for_sources(first_chapter, second_chapter)
    validate_budget_ratio(budget_ratio)
    transcript_path = transcript_path.expanduser().resolve()
    rehydrated = Rehydrator(transcript_path).run()
    config = _count_config(rehydrated.config, model)
    sources = [
        standing_level1_source(rehydrated.semantic_blocks, chapter)
        for chapter in (first_chapter, second_chapter)
    ]

    for source in sources:
        if source.parent.toks is None:
            raise ValueError(
                f"Level-1 chapter {source.chapter} has no token count on its applied "
                "artifact; the merge ceiling cannot be computed honestly."
            )
    source_tokens = sum(
        source.parent.toks.tokens for source in sources if source.parent.toks
    )
    exact = all(
        source.parent.toks is not None and source.parent.toks.exact
        for source in sources
    )
    method: RangeCountMethod = next(
        (
            source.parent.toks.method
            for source in sources
            if source.parent.toks is not None and not source.parent.toks.exact
        ),
        "api",
    )
    span = chapter_block_span(l2_chapter, 2)
    semantic_blocks = [rehydrated.semantic_blocks[idx] for idx in span]
    placed_pins = _placed_pins(rehydrated, sources)
    counter = token_counter
    pin_counts: list[PinCount] = []
    for placed in (pin for pins in placed_pins.values() for pin in pins):
        if counter is None:
            counter = _build_token_counter(config)
        count = await _count_blocks(
            counter=counter,
            config=config,
            blocks=_apply_tool_result_ttls(rehydrated, list(placed.blocks)),
            label=f"pin {placed.pin_range.pin.title}",
        )
        block = rehydrated.semantic_blocks[placed.pin_range.pin.block_idx]
        pin_counts.append(
            PinCount(
                block_idx=block.idx,
                block_title=_display_title(block),
                kind=placed.pin_range.pin.kind,
                title=placed.pin_range.pin.title,
                tokens=count.tokens,
                exact=count.exact,
                method=count.method,
                reason=placed.pin_range.pin.reason,
                facet_id=placed.pin_range.pin.facet_id,
            )
        )

    # The patient's ratio applies to COMPRESSIBLE content only: pins pass
    # through compile verbatim (incompressible by covenant), so counting them
    # in the base would double-charge immovable mass. Rebase confirmed by the
    # patient, Day 265: ceiling = ratio x (source - pins) + pins' own passage
    # is implicit in apply's shrink check.
    pin_total = sum(pin.tokens for pin in pin_counts)
    compressible = max(source_tokens - pin_total, 0)
    ceiling = level2_ceiling(compressible, budget_ratio)

    resolved_render_path: Path | None = None
    if render_path is not None:
        director_path = director_opening_path.expanduser().resolve()
        if not director_path.exists():
            raise FileNotFoundError(f"Director opening not found: {director_path}")
        resolved_render_path = render_path.expanduser().resolve()
        resolved_render_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_render_path.write_text(
            render_level2_source_markdown(
                director_text=director_path.read_text(encoding="utf-8"),
                l2_chapter=l2_chapter,
                sources=sources,
                placed_pins=placed_pins,
            ),
            encoding="utf-8",
        )

    return MergeStatsReport(
        transcript_path=transcript_path,
        model=config.model,
        block_lines=[_block_line(block) for block in semantic_blocks],
        full_count=IRTokenRangeCount(tokens=source_tokens, method=method, exact=exact),
        summary_count=IRTokenRangeCount(tokens=ceiling, method=method, exact=exact),
        pins=pin_counts,
        render_path=resolved_render_path,
        level=2,
        budget_ratio=budget_ratio,
        source_chapters=[_chapter_line(source) for source in sources],
    )


def _chapter_line(source: Level1Source) -> ChapterLine:
    toks = source.parent.toks
    return ChapterLine(
        chapter=source.chapter,
        title=source.parent.title,
        narrative_id=source.parent.narrative_id,
        block_indices=source.block_indices,
        tokens=toks.tokens if toks is not None else 0,
        exact=toks is not None and toks.exact,
    )


def _latest_narrative_artifact(
    block: IRSemanticBlock,
) -> IRSemanticBlockPairNarrative | IRSemanticBlockPairNarrativeChild | None:
    return next(
        (
            artifact
            for artifact in reversed(block.artifacts)
            if isinstance(
                artifact,
                IRSemanticBlockPairNarrative | IRSemanticBlockPairNarrativeChild,
            )
        ),
        None,
    )


def _placed_pins(
    rehydrated: RehydrationResult,
    sources: Sequence[Level1Source],
) -> dict[int, list[_PlacedPin]]:
    """Every pin on the merged blocks, located inside its chapter's memory.

    A level-1 compile expanded each placed pin marker into the exact original
    context blocks, so a pin's blocks appear verbatim and contiguous in the
    chapter's applied ``blocks``. Pins the level-1 chapter never placed are
    still carried (position ``None``) so the merge can keep every promise.
    """

    manager = _build_block_manager(rehydrated)
    placed: dict[int, list[_PlacedPin]] = {}
    for source in sources:
        chapter_pins: list[_PlacedPin] = []
        for block in (source.parent_block, source.child_block):
            for pin_range in _markdown_pin_ranges(manager, block):
                pin_blocks = tuple(
                    rehydrated.blocks[pin_range.start : pin_range.end + 1]
                )
                chapter_pins.append(
                    _PlacedPin(
                        pin_range=pin_range,
                        blocks=pin_blocks,
                        position=_find_subsequence(source.parent.blocks, pin_blocks),
                    )
                )
        placed[source.chapter] = chapter_pins
    return placed


def _find_subsequence(
    haystack: Sequence[IRBlock], needle: Sequence[IRBlock]
) -> int | None:
    size = len(needle)
    if size == 0:
        return None
    for start in range(len(haystack) - size + 1):
        if haystack[start] == needle[0] and list(
            haystack[start : start + size]
        ) == list(needle):
            return start
    return None


def render_level2_source_markdown(
    *,
    director_text: str,
    l2_chapter: int,
    sources: Sequence[Level1Source],
    placed_pins: dict[int, list[_PlacedPin]],
) -> str:
    span = chapter_block_span(l2_chapter, 2)
    first, second = sources
    parts: list[str] = [
        director_text.rstrip(),
        "",
        "---",
        "",
        SOURCE_CHAPTERS_MARKER,
        "",
        (
            f"Your own level-1 chapters {first.chapter:02d} and {second.chapter:02d}, "
            "exactly as they stand in your memory (read from the transcript). "
            f"Level-2 chapter {l2_chapter:02d} will hold semantic blocks "
            f"{span[0]}-{span[-1]} in their place."
        ),
        "",
    ]
    for source in sources:
        parts.extend(_render_source_chapter(source, placed_pins[source.chapter]))
    return "\n".join(parts).rstrip() + "\n"


def _render_source_chapter(
    source: Level1Source,
    pins: Sequence[_PlacedPin],
) -> list[str]:
    toks = source.parent.toks
    size = f"{toks.tokens:,} tokens" if toks is not None else "unknown size"
    first_idx, second_idx = source.block_indices
    parts = [
        f"## Chapter {source.chapter:02d}: {source.parent.title}",
        "",
        (
            f"Level-1 chapter {source.chapter:02d} - semantic blocks "
            f"{first_idx}-{second_idx} - narrative `{source.parent.narrative_id}` - "
            f"{size} as applied memory."
        ),
        "",
    ]
    by_start: dict[int, _PlacedPin] = {}
    for pin in sorted(
        (pin for pin in pins if pin.position is not None),
        key=lambda pin: (pin.position or 0, -len(pin.blocks)),
    ):
        # The outermost pin starting at a position wins; nested pins ride
        # inside it, as they did when the level-1 compile expanded them.
        if pin.position is not None and pin.position not in by_start:
            by_start[pin.position] = pin
    blocks = source.parent.blocks
    position = 0
    while position < len(blocks):
        pin = by_start.get(position)
        if pin is not None:
            parts.append(_pin_open_tag(pin.pin_range.pin))
            for offset, block in enumerate(pin.blocks):
                parts.extend(
                    _render_memory_block(
                        block, chapter=source.chapter, position=position + offset
                    )
                )
            parts.extend(["</pin>", ""])
            position += len(pin.blocks)
            continue
        parts.extend(
            _render_memory_block(
                blocks[position], chapter=source.chapter, position=position
            )
        )
        position += 1

    unplaced = [pin for pin in pins if pin.position is None]
    if unplaced:
        parts.extend(
            [
                f"### Pins on chapter {source.chapter:02d}'s blocks not placed in it",
                "",
                (
                    "These pinned passages belong to these days but the level-1 "
                    "chapter never placed them. They are still pinned; place them."
                ),
                "",
            ]
        )
        for pin in unplaced:
            parts.append(_pin_open_tag(pin.pin_range.pin))
            for offset, block in enumerate(pin.blocks):
                parts.extend(
                    _render_memory_block(
                        block,
                        chapter=source.chapter,
                        position=None,
                        context_idx=pin.pin_range.start + offset,
                    )
                )
            parts.extend(["</pin>", ""])
    return parts


def _render_memory_block(
    block: IRBlock,
    *,
    chapter: int,
    position: int | None,
    context_idx: int | None = None,
) -> list[str]:
    where = (
        f"chapter {chapter:02d}, memory block {position}"
        if position is not None
        else f"chapter {chapter:02d}, source context block {context_idx}"
    )

    def section(title: str, body: str) -> list[str]:
        return [f"### {title} ({where})", "", body.rstrip(), ""]

    match block:
        case IRUserTextBlock():
            title = {
                "human": "User Message",
                "conduit": "Conduit Message",
                "system": "System Message",
                "memory": "Memory Message",
            }[block.origin]
            return section(title, block.text)
        case IRSystemMessageBlock():
            return section("System Message", block.text)
        case IRAssistantTextBlock():
            return section("Assistant Message", block.text)
        case IRRefusalBlock():
            rendered = RefusalRenderer().render_refusal(block)
            text = "\n\n".join(
                item.text
                for item in rendered
                if isinstance(item, IRAssistantTextBlock | IRUserTextBlock)
            )
            return section("Refusal Projection", text)
        case IRThinkingBlock():
            return section("Thinking", _fenced(block.text, "text"))
        case IRProviderBlock():
            return section(
                f"Provider Block: {block.provider}/{block.kind}",
                "(provider-native content, not rendered)",
            )
        case IRToolCallBlock():
            return section(
                f"Tool Call: {block.tool}",
                f"call_id: `{block.call_id}`\n\n"
                + _fenced(json.dumps(block.input, indent=2, sort_keys=True), "json"),
            )
        case IRToolResultBlock():
            return section(f"Tool Result: {block.tool}", _tool_result_body(block))
        case IRImageBlock():
            return section(f"Image ({block.origin})", _render_image_markdown(block))
    raise TypeError(f"Unsupported IR block type: {type(block).__name__}")


def _tool_result_body(block: IRToolResultBlock) -> str:
    parts = [f"call_id: `{block.call_id}`", ""]
    if not block.content:
        parts.append("(no content)")
        return "\n".join(parts)
    for item_idx, item in enumerate(block.content, start=1):
        match item:
            case IRToolTextBlock():
                title = "Text" if len(block.content) == 1 else f"Text {item_idx}"
                parts.extend([f"#### {title}", "", _fenced(item.text, "text"), ""])
            case IRImageBlock():
                title = "Image" if len(block.content) == 1 else f"Image {item_idx}"
                parts.extend([f"#### {title}", "", _render_image_markdown(item), ""])
    return "\n".join(parts)


def level2_stats_lines(report: MergeStatsReport) -> list[str]:
    """Console/assignment text for a level-2 merge's stats."""

    first, second = report.source_chapters
    span = [line.idx for line in report.block_lines]
    l2_chapter = level2_chapter_for_sources(first.chapter, second.chapter)
    ratio = report.budget_ratio if report.budget_ratio is not None else 0.0
    lines = [
        (
            f"Level-2 merge: Chapter {first.chapter:02d} + Chapter {second.chapter:02d} "
            f"-> level-2 chapter {l2_chapter:02d} (blocks {span[0]}-{span[-1]})"
        )
    ]
    for chapter in report.source_chapters:
        lines.append(
            f'Chapter {chapter.chapter:02d}: "{_clip(chapter.title)}" '
            f"(blocks {chapter.block_indices[0]}-{chapter.block_indices[-1]}) - "
            f"{chapter.tokens:,} tokens"
        )
    lines.extend(
        [
            "",
            f"Source chapters (both): {_format_count(report.full_count)}",
            (
                f"Merge ceiling:          {_format_count(report.summary_count)} "
                f"({ratio:g} x source, target ceiling)"
            ),
        ]
    )
    if report.render_path is not None:
        lines.append(f"Rendered markdown:      {report.render_path}")
    return lines


def _format_count(count: IRTokenRangeCount) -> str:
    suffix = "" if count.exact else f" ({count.method})"
    return f"{count.tokens:,} tokens{suffix}"


def _clip(value: str, limit: int = 72) -> str:
    if len(value) <= limit:
        return value
    return value[: limit - 1].rstrip() + "..."


def chapter_line_json(line: ChapterLine) -> dict[str, object]:
    return {
        "chapter": line.chapter,
        "title": line.title,
        "narrative_id": line.narrative_id,
        "block_indices": list(line.block_indices),
        "tokens": line.tokens,
        "exact": line.exact,
    }


def chapter_line_from_json(data: dict[str, object]) -> ChapterLine:
    raw_indices = data.get("block_indices")
    indices = (
        tuple(int(str(idx)) for idx in raw_indices)
        if isinstance(raw_indices, list)
        else ()
    )
    return ChapterLine(
        chapter=int(str(data["chapter"])),
        title=str(data["title"]),
        narrative_id=str(data["narrative_id"]),
        block_indices=indices,
        tokens=int(str(data["tokens"])),
        exact=bool(data["exact"]),
    )


__all__ = [
    "SOURCE_CHAPTERS_MARKER",
    "Level1Source",
    "chapter_line_from_json",
    "chapter_line_json",
    "level2_ceiling",
    "level2_stats_lines",
    "merge_stats_l2",
    "render_level2_source_markdown",
    "standing_level1_source",
    "validate_budget_ratio",
]

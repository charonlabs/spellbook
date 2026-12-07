"""Coordinates for the memory tree's rings.

Level-1 chapters pair adjacent semantic blocks: chapter ``k`` covers blocks
``2k-2`` and ``2k-1``. Level-2 chapters merge adjacent level-1 chapters: L2
chapter ``n`` merges L1 chapters ``2n-1`` and ``2n`` and so covers blocks
``4n-4`` through ``4n-1``. Groups nest exactly; a tail chapter with no partner
simply stays at its own level (the tree never forces a merge).
"""

from __future__ import annotations

from spellbook.ir_types import pair_narrative_group_size

LEVEL2_DEFAULT_BUDGET_RATIO = 0.55


def chapter_block_span(chapter: int, level: int) -> tuple[int, ...]:
    """Semantic block indices covered by ``chapter`` at ``level``."""

    if chapter < 1:
        raise ValueError(f"Chapter number must be positive: {chapter}.")
    size = pair_narrative_group_size(level)
    first = (chapter - 1) * size
    return tuple(range(first, first + size))


def level1_narrative_id(chapter: int) -> str:
    first, second = chapter_block_span(chapter, 1)
    return f"dream_chapter_{chapter:02d}_blocks_{first}_{second}"


def level2_narrative_id(chapter: int) -> str:
    span = chapter_block_span(chapter, 2)
    return f"dream_merge_l2_{chapter:02d}_blocks_{span[0]}_{span[-1]}"


def level2_source_chapters(chapter: int) -> tuple[int, int]:
    """The two level-1 chapters a level-2 chapter merges."""

    if chapter < 1:
        raise ValueError(f"Chapter number must be positive: {chapter}.")
    return 2 * chapter - 1, 2 * chapter


def level2_chapter_for_sources(first: int, second: int) -> int:
    """The level-2 chapter that merges L1 chapters ``first`` and ``second``.

    Only odd-even adjacent pairs merge (1-2, 3-4, ...): that is what keeps the
    four-block groups aligned to multiples of four.
    """

    if first < 1 or second != first + 1 or first % 2 != 1:
        raise ValueError(
            f"Level-2 merges pair adjacent level-1 chapters odd-then-even "
            f'(e.g. "1-2", "3-4"); got {first}-{second}.'
        )
    return second // 2

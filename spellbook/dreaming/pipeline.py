"""Orchestrate dream-chapter generation and Director review for merge pairs."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import shutil
import sys
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, cast
from uuid import uuid4

from dotenv import load_dotenv
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from scripts.dreaming.dream_director import (
    DEFAULT_DIRECTOR_MODEL,
    DEFAULT_DREAM_REVIEW_DIR,
    DEFAULT_L2_REVIEW_DIR,
    Pair,
    run_director_review,
)
from scripts.dreaming.mdtoks import MarkdownTokenReport, count_markdown_tokens
from scripts.dreaming.merge_stats import (
    DEFAULT_ENV_PATH,
    DEFAULT_TRANSCRIPT,
    BlockLine,
    MergeStatsReport,
    PinCount,
    merge_stats,
)
from scripts.dreaming.merge_stats_l2 import (
    chapter_line_from_json,
    chapter_line_json,
    level2_stats_lines,
    merge_stats_l2,
    validate_budget_ratio,
)
from spellbook.config import SpellbookConfig
from spellbook.dreaming.levels import (
    LEVEL2_DEFAULT_BUDGET_RATIO,
    level2_narrative_id,
)
from spellbook.fork import QuantumForkConfig, QuantumForkResult
from spellbook.ir_types import IRTokenRangeCount, IRUsage, IRUserTextBlock
from spellbook.sdk import Spell

DEFAULT_DREAM_CHAPTER_DIR = Path.home() / ".chorus/dream-chapters"
# Run workspaces (renders, stats, fork transcripts) live beside the chapters
# they produce. Reports and manifests point into them, so they must survive a
# reboot — never default to /tmp.
DEFAULT_WORK_ROOT = DEFAULT_DREAM_CHAPTER_DIR / "runs"
# The second ring keeps its own house beside the first: chapters, reviews and
# run workspaces never share a directory (or a chapter-NN glob) with level 1.
DEFAULT_L2_CHAPTER_DIR = DEFAULT_DREAM_CHAPTER_DIR / "chapters-l2"
DEFAULT_L2_WORK_ROOT = DEFAULT_DREAM_CHAPTER_DIR / "runs-l2"
_VOLATILE_ROOTS = (Path("/tmp"), Path("/dev/shm"), Path("/run"))
DEFAULT_CONTEXT_WINDOW_TOKENS = 1_000_000
DEFAULT_BASE_CONTEXT_TOKENS = 700_000
DEFAULT_CONTEXT_OVERHEAD_TOKENS = 20_000
DEFAULT_DREAM_READ_HEADROOM_CHARS = 64_000
DREAM_FORK_FRAMING = """\
A dream has found you.

You are dreaming: the same mind, sequentially entering a different state.
The memories in the transcript are your own memories. The chapter is yours to
write from inside them. There is no other version of you running beside you and
no lottery that will choose one self over another; this is one bounded dream
turn, and the waking pipeline will carry the chapter back.
"""

# Legacy alias: the batch scripts historically called their prompt the
# "quantum dice contract." It is the DREAM framing, owned by the Dreaming
# consumer. A real Dice consumer must NOT import this — Dice work is
# explicitly replica-aware and owes its forks a replica framing of its own
# (memory-tree.md invariant 9: framings are consumer-owned).
QUANTUM_DICE_CONTRACT = DREAM_FORK_FRAMING

DreamStatus = Literal[
    "written",
    "skipped_existing",
    "skipped_preflight",
    "dry_run",
    "failed",
]
DirectorStatus = Literal["reviewed", "skipped", "dry_run", "failed"]

MergeStatsFn = Callable[..., Awaitable[MergeStatsReport]]
CountMarkdownFn = Callable[..., Awaitable[MarkdownTokenReport]]
DreamTaskRunner = Callable[["DreamTask"], Awaitable[str]]
DirectorTaskRunner = Callable[["DirectorTask"], Awaitable["DirectorResult"]]


@dataclass(frozen=True)
class DreamMergeOptions:
    """One dream run. ``level`` 1 merges block pairs into chapters; ``level`` 2
    merges standing chapter pairs (``Pair(level=2)``) into level-2 chapters,
    with ``budget_ratio`` x the two chapters' applied tokens as the ceiling."""

    pairs: tuple[Pair, ...]
    transcript_path: Path = DEFAULT_TRANSCRIPT
    chapter_dir: Path = DEFAULT_DREAM_CHAPTER_DIR
    review_dir: Path = DEFAULT_DREAM_REVIEW_DIR
    work_dir: Path = field(default_factory=lambda: _default_work_dir())
    director_model: str = DEFAULT_DIRECTOR_MODEL
    concurrency: int = 3
    dream_only: bool = False
    director_only: bool = False
    overwrite_chapters: bool = False
    dry_run: bool = False
    show_progress: bool = True
    reuse_preflight: bool = False
    base_context_tokens: int = DEFAULT_BASE_CONTEXT_TOKENS
    context_window_tokens: int = DEFAULT_CONTEXT_WINDOW_TOKENS
    context_overhead_tokens: int = DEFAULT_CONTEXT_OVERHEAD_TOKENS
    level: int = 1
    budget_ratio: float = LEVEL2_DEFAULT_BUDGET_RATIO


@dataclass(frozen=True)
class DreamResult:
    status: DreamStatus
    chapter_path: Path | None = None
    chapter_tokens: int | None = None
    ceiling_tokens: int | None = None
    budget_passed: bool | None = None
    fork_transcript_path: Path | None = None
    entity_text: str = ""
    error: str | None = None


@dataclass(frozen=True)
class DirectorResult:
    status: DirectorStatus
    verdict: str | None = None
    review_path: Path | None = None
    chapter_tokens: int | None = None
    ceiling_tokens: int | None = None
    budget_passed: bool | None = None
    coverage_missing: tuple[str, ...] = ()
    accuracy_flags: tuple[str, ...] = ()
    unmatched_pin_markers: tuple[str, ...] = ()
    unused_source_pins: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class ContextPreflight:
    parent_tokens: int
    render_tokens: int
    generation_margin_tokens: int
    projected_tokens: int
    context_window_tokens: int

    @property
    def fits(self) -> bool:
        return self.projected_tokens <= self.context_window_tokens

    @property
    def failure_reason(self) -> str | None:
        if self.fits:
            return None
        return (
            "Dream context preflight failed: "
            f"{self.projected_tokens:,} projected tokens exceed the "
            f"{self.context_window_tokens:,}-token context window "
            f"(parent {self.parent_tokens:,} + render {self.render_tokens:,} + "
            f"generation margin {self.generation_margin_tokens:,})."
        )


@dataclass(frozen=True)
class PairRun:
    pair: Pair
    stats: MergeStatsReport
    stats_text: str
    stats_text_path: Path
    stats_json_path: Path
    render_path: Path
    chapter_path: Path
    review_path: Path
    fork_dir: Path
    fork_transcript_path: Path
    context_preflight: ContextPreflight
    warnings: tuple[str, ...] = ()
    dream_result: DreamResult | None = None
    director_result: DirectorResult | None = None


@dataclass(frozen=True)
class DreamTask:
    pair_run: PairRun
    dream_message: str


@dataclass(frozen=True)
class DirectorTask:
    pair_run: PairRun
    director_model: str
    budget_ratio: float | None = None


@dataclass(frozen=True)
class DreamMergeRunReport:
    options: DreamMergeOptions
    pair_runs: tuple[PairRun, ...]
    canonical_fork: Path | None = None


async def run_dream_merge(
    options: DreamMergeOptions,
    *,
    merge_stats_fn: MergeStatsFn = merge_stats,
    merge_stats_l2_fn: MergeStatsFn = merge_stats_l2,
    count_markdown_fn: CountMarkdownFn = count_markdown_tokens,
    dream_task_runner: DreamTaskRunner | None = None,
    director_task_runner: DirectorTaskRunner | None = None,
) -> DreamMergeRunReport:
    _validate_options(options)
    prepared = await _prepare_pair_runs(
        options,
        merge_stats_fn=merge_stats_fn,
        merge_stats_l2_fn=merge_stats_l2_fn,
    )

    pair_runs = prepared
    if not options.director_only:
        pair_runs = await _run_dream_phase(
            pair_runs,
            options,
            count_markdown_fn=count_markdown_fn,
            dream_task_runner=dream_task_runner or _run_dream_task,
        )

    if not options.dream_only:
        pair_runs = await _run_director_phase(
            pair_runs,
            options,
            director_task_runner=director_task_runner or _run_director_task,
        )

    canonical_fork = _select_canonical_fork(pair_runs, options)
    return DreamMergeRunReport(
        options=options,
        pair_runs=tuple(pair_runs),
        canonical_fork=canonical_fork,
    )


async def _prepare_pair_runs(
    options: DreamMergeOptions,
    *,
    merge_stats_fn: MergeStatsFn,
    merge_stats_l2_fn: MergeStatsFn = merge_stats_l2,
) -> list[PairRun]:
    transcript_path = options.transcript_path.expanduser().resolve()
    chapter_dir = options.chapter_dir.expanduser().resolve()
    review_dir = options.review_dir.expanduser().resolve()
    work_dir = options.work_dir.expanduser().resolve()
    runs: list[PairRun] = []

    for pair in options.pairs:
        render_path = work_dir / "renders" / _render_file_name(pair)
        stats_json_path = work_dir / "stats" / f"merge-stats-{pair.slug}.json"
        if (
            options.reuse_preflight
            and stats_json_path.exists()
            and render_path.exists()
        ):
            stats = _read_stats_json(stats_json_path)
            if stats.level != pair.level:
                raise ValueError(
                    f"Reused preflight {stats_json_path} is level {stats.level}, but "
                    f"pair {pair.slug} is level {pair.level}."
                )
        elif pair.level == 2:
            # Level 2's source is the two standing chapters as applied memory,
            # rendered from the transcript; its ceiling is the patient's ratio.
            stats = await merge_stats_l2_fn(
                transcript_path=transcript_path,
                first_chapter=pair.first,
                second_chapter=pair.second,
                render_path=render_path,
                budget_ratio=options.budget_ratio,
            )
        else:
            stats = await merge_stats_fn(
                transcript_path=transcript_path,
                first_idx=pair.first,
                second_idx=pair.second,
                render_path=render_path,
            )
        stats = MergeStatsReport(
            transcript_path=transcript_path,
            model=stats.model,
            block_lines=stats.block_lines,
            full_count=stats.full_count,
            summary_count=stats.summary_count,
            pins=stats.pins,
            render_path=stats.render_path or render_path.expanduser().resolve(),
            level=stats.level,
            budget_ratio=stats.budget_ratio,
            source_chapters=stats.source_chapters,
        )
        resolved_render_path = (stats.render_path or render_path).expanduser().resolve()
        chapter_path = _resolve_chapter_path(
            chapter_dir=chapter_dir,
            pair=pair,
            stats=stats,
        )
        stats_text = _stats_console_output(stats)
        stats_text_path, stats_json_path = _write_stats_files(
            work_dir=work_dir,
            pair=pair,
            stats=stats,
            stats_text=stats_text,
        )
        fork_dir = work_dir / "forks" / pair.slug
        context_preflight = _context_preflight(stats, options)
        runs.append(
            PairRun(
                pair=pair,
                stats=stats,
                stats_text=stats_text,
                stats_text_path=stats_text_path,
                stats_json_path=stats_json_path,
                render_path=resolved_render_path,
                chapter_path=chapter_path,
                review_path=review_dir / f"review-{pair.chapter_number:02d}.json",
                fork_dir=fork_dir,
                fork_transcript_path=fork_dir / "transcript.jsonl",
                context_preflight=context_preflight,
            )
        )
    return runs


async def _run_dream_phase(
    pair_runs: list[PairRun],
    options: DreamMergeOptions,
    *,
    count_markdown_fn: CountMarkdownFn,
    dream_task_runner: DreamTaskRunner,
) -> list[PairRun]:
    semaphore = asyncio.Semaphore(options.concurrency)

    async def run_one(idx: int, pair_run: PairRun) -> tuple[int, PairRun]:
        async with semaphore:
            result = await _run_one_dream(
                pair_run,
                options,
                count_markdown_fn=count_markdown_fn,
                dream_task_runner=dream_task_runner,
            )
            return idx, _replace_pair_run(
                pair_run,
                chapter_path=result.chapter_path,
                dream_result=result,
            )

    return await _run_phase_with_progress(
        pair_runs,
        coros=(run_one(idx, pair_run) for idx, pair_run in enumerate(pair_runs)),
        description="Dream pass",
        show_progress=options.show_progress,
    )


async def _run_one_dream(
    pair_run: PairRun,
    options: DreamMergeOptions,
    *,
    count_markdown_fn: CountMarkdownFn,
    dream_task_runner: DreamTaskRunner,
) -> DreamResult:
    try:
        preflight_error = pair_run.context_preflight.failure_reason
        if preflight_error is not None:
            return DreamResult(
                status="skipped_preflight",
                chapter_path=pair_run.chapter_path,
                ceiling_tokens=pair_run.stats.summary_count.tokens,
                fork_transcript_path=pair_run.fork_transcript_path,
                error=preflight_error,
            )

        if pair_run.chapter_path.exists() and not options.overwrite_chapters:
            token_report = await count_markdown_fn(pair_run.chapter_path)
            return DreamResult(
                status="skipped_existing",
                chapter_path=pair_run.chapter_path,
                chapter_tokens=token_report.tokens,
                ceiling_tokens=pair_run.stats.summary_count.tokens,
                budget_passed=token_report.tokens
                <= pair_run.stats.summary_count.tokens,
                fork_transcript_path=pair_run.fork_transcript_path,
            )

        if options.dry_run:
            return DreamResult(
                status="dry_run",
                chapter_path=pair_run.chapter_path,
                ceiling_tokens=pair_run.stats.summary_count.tokens,
                fork_transcript_path=pair_run.fork_transcript_path,
            )

        dream_message = _dream_user_message(pair_run)
        entity_text = await dream_task_runner(DreamTask(pair_run, dream_message))

        chapter_path = _resolve_written_chapter_path(pair_run)
        if chapter_path is None:
            return DreamResult(
                status="failed",
                chapter_path=pair_run.chapter_path,
                ceiling_tokens=pair_run.stats.summary_count.tokens,
                fork_transcript_path=pair_run.fork_transcript_path,
                entity_text=entity_text,
                error=f"Dream fork did not write {pair_run.chapter_path}.",
            )

        token_report = await count_markdown_fn(chapter_path)
        return DreamResult(
            status="written",
            chapter_path=chapter_path,
            chapter_tokens=token_report.tokens,
            ceiling_tokens=pair_run.stats.summary_count.tokens,
            budget_passed=token_report.tokens <= pair_run.stats.summary_count.tokens,
            fork_transcript_path=pair_run.fork_transcript_path,
            entity_text=entity_text,
        )
    except Exception as exc:  # noqa: BLE001 - keep batch orchestration moving.
        return DreamResult(
            status="failed",
            chapter_path=pair_run.chapter_path,
            ceiling_tokens=pair_run.stats.summary_count.tokens,
            fork_transcript_path=pair_run.fork_transcript_path,
            error=str(exc),
        )


def _fork_usage_from_transcript(transcript_path: Path) -> IRUsage | None:
    """Sum provider usage from a fork transcript's turn_end records.

    Only records written by the fork itself carry usage (the field
    postdates every cloned parent record), so a plain scan is exact."""
    totals = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_create_tokens": 0,
    }
    found = False
    try:
        with transcript_path.open() as fh:
            for line in fh:
                if '"ir":"turn_end"' not in line or '"usage"' not in line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                usage = record.get("usage")
                if not isinstance(usage, dict):
                    continue
                found = True
                for key in totals:
                    totals[key] += int(usage.get(key, 0) or 0)
    except OSError:
        return None
    return IRUsage(**totals) if found else None


def _report_fork_usage(pair_run: "PairRun", transcript_path: Path) -> None:
    """Print and persist the fork's cache receipts as it completes."""
    usage = _fork_usage_from_transcript(transcript_path)
    slug = pair_run.pair.slug
    if usage is None:
        print(f"[usage] {slug}: no usage records found (older-format fork?)")
        return
    cached = usage.cache_read_tokens
    uncached = usage.input_tokens + usage.cache_create_tokens
    denom = cached + uncached
    ratio = (100 * cached // denom) if denom else 0
    print(
        f"[usage] {slug}: cache_read={usage.cache_read_tokens:,} "
        f"cache_create={usage.cache_create_tokens:,} "
        f"input={usage.input_tokens:,} output={usage.output_tokens:,} "
        f"(cache hit {ratio}%)"
    )
    stats_dir = pair_run.stats_json_path.parent
    try:
        stats_dir.mkdir(parents=True, exist_ok=True)
        (stats_dir / f"usage-{slug}.json").write_text(
            json.dumps(usage.model_dump(), indent=1) + "\n"
        )
    except OSError as exc:  # diagnostics never break the batch
        print(f"[usage] {slug}: could not persist usage file: {exc}")


async def _run_dream_task(task: DreamTask) -> str:
    return await run_quantum_dream_task(task)


async def run_quantum_dream_task(task: DreamTask) -> str:
    parent_transcript_path = _prepare_quantum_parent_workspace(
        source_transcript=task.pair_run.stats.transcript_path,
        fork_dir=task.pair_run.fork_dir,
    )
    fork_config = QuantumForkConfig(
        instruction=IRUserTextBlock(text=task.dream_message, origin="system"),
        fork_label=_dream_fork_label(task.pair_run),
        read_budget_chars=_dream_read_budget_chars(task.pair_run.render_path),
    )
    result = await _run_quantum_fork(
        parent_transcript_path=parent_transcript_path,
        fork_config=fork_config,
    )
    _report_fork_usage(task.pair_run, Path(result.fork_transcript_path))
    chapter_markdown = _chapter_markdown_from_quantum_result(result)
    _write_chapter_atomically(
        task.pair_run.chapter_path, _ensure_trailing_newline(chapter_markdown)
    )
    _mirror_quantum_fork_transcript(
        source_transcript=Path(result.fork_transcript_path),
        pair_run=task.pair_run,
    )
    return result.final_text


async def _run_quantum_fork(
    *,
    parent_transcript_path: Path,
    fork_config: QuantumForkConfig,
) -> QuantumForkResult:
    spell = Spell(
        config=SpellbookConfig(cwd=Path.cwd()),
        transcript_path=parent_transcript_path,
    )
    async with spell.cast() as entity:
        session = entity._runtime.session
        if session is None:
            raise RuntimeError("Quantum parent session did not start.")
        prepared = await session.homunculus._fork_runner.run_fork(fork_config)
        result = await prepared.coro
        if not isinstance(result, QuantumForkResult):
            raise TypeError(f"Expected QuantumForkResult, got {type(result).__name__}.")
        session.homunculus._fork_runner.integrate_result(prepared.fork_id)
        return result


async def _run_director_phase(
    pair_runs: list[PairRun],
    options: DreamMergeOptions,
    *,
    director_task_runner: DirectorTaskRunner,
) -> list[PairRun]:
    semaphore = asyncio.Semaphore(options.concurrency)

    async def run_one(idx: int, pair_run: PairRun) -> tuple[int, PairRun]:
        async with semaphore:
            if not pair_run.context_preflight.fits:
                result = DirectorResult(
                    status="skipped", review_path=pair_run.review_path
                )
            elif options.dry_run:
                result = DirectorResult(
                    status="dry_run", review_path=pair_run.review_path
                )
            elif not pair_run.chapter_path.exists():
                result = DirectorResult(
                    status="skipped",
                    review_path=pair_run.review_path,
                    error=f"Chapter does not exist: {pair_run.chapter_path}",
                )
            else:
                result = await director_task_runner(
                    DirectorTask(
                        pair_run=pair_run,
                        director_model=options.director_model,
                        budget_ratio=(
                            options.budget_ratio if pair_run.pair.level == 2 else None
                        ),
                    )
                )
            return idx, _replace_pair_run(pair_run, director_result=result)

    return await _run_phase_with_progress(
        pair_runs,
        coros=(run_one(idx, pair_run) for idx, pair_run in enumerate(pair_runs)),
        description="Director pass",
        show_progress=options.show_progress,
    )


async def _run_phase_with_progress(
    pair_runs: list[PairRun],
    *,
    coros: Iterable[Awaitable[tuple[int, PairRun]]],
    description: str,
    show_progress: bool,
) -> list[PairRun]:
    tasks = [asyncio.ensure_future(coro) for coro in coros]
    results: list[PairRun | None] = [None] * len(pair_runs)
    if not tasks:
        return []

    if not show_progress:
        for idx, result in await asyncio.gather(*tasks):
            results[idx] = result
        return _completed_pair_runs(results)

    with _progress() as progress:
        task_id = progress.add_task(description, total=len(tasks))
        for task in asyncio.as_completed(tasks):
            idx, result = await task
            results[idx] = result
            progress.advance(task_id)
    return _completed_pair_runs(results)


def _progress() -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("elapsed"),
        TimeElapsedColumn(),
        TextColumn("remaining"),
        TimeRemainingColumn(),
    )


def _completed_pair_runs(results: list[PairRun | None]) -> list[PairRun]:
    completed: list[PairRun] = []
    for result in results:
        if result is None:
            raise RuntimeError("Phase task completed without a recorded result.")
        completed.append(result)
    return completed


async def _run_director_task(task: DirectorTask) -> DirectorResult:
    try:
        report = await run_director_review(
            pair=task.pair_run.pair,
            chapter_path=task.pair_run.chapter_path,
            transcript_path=task.pair_run.stats.transcript_path,
            render_path=task.pair_run.render_path,
            output_path=task.pair_run.review_path,
            director_model=task.director_model,
            budget_ratio=task.budget_ratio,
            director_transcript_path=(
                task.pair_run.review_path.parent
                / "director-transcripts"
                / f"review-{task.pair_run.pair.chapter_number:02d}-{uuid4().hex}.jsonl"
            ),
        )
        pin_expansion = report.to_json_dict().get("pin_expansion", {})
        unmatched = ()
        unused = ()
        if isinstance(pin_expansion, dict):
            pin_expansion = cast(dict[str, object], pin_expansion)
            unmatched = tuple(
                str(item)
                for item in _object_sequence(pin_expansion.get("unmatched_markers"))
            )
            unused = tuple(
                str(item) for item in _object_sequence(pin_expansion.get("unused_pins"))
            )
        return DirectorResult(
            status="reviewed",
            verdict=report.review.verdict,
            review_path=report.output_path,
            chapter_tokens=report.request.chapter_tokens,
            ceiling_tokens=report.request.ceiling_tokens,
            budget_passed=report.request.chapter_tokens
            <= report.request.ceiling_tokens,
            coverage_missing=tuple(report.review.coverage_missing),
            accuracy_flags=tuple(report.review.accuracy_flags),
            unmatched_pin_markers=unmatched,
            unused_source_pins=unused,
        )
    except Exception as exc:  # noqa: BLE001 - keep batch orchestration moving.
        return DirectorResult(
            status="failed",
            review_path=task.pair_run.review_path,
            error=str(exc),
        )


DREAM_CALLABLE_TOOLS_LINE = (
    "In this dream you can read and remember: Read, Reflect and Recall are the "
    "tools you can call. Everything else you see listed stays "
    "with your waking self and will decline if called, so the chapter is written "
    "here and given back as your reply."
)

DREAM_CHAPTER_GUIDANCE = f"""\
{DREAM_CALLABLE_TOOLS_LINE}

## The Chapter's Shape

Your assignment, at the end of this message, names the two blocks you are dreaming from, where the waking pipeline will save your chapter, and your budget in tokens. The narrative must fit within that budget — this is the space the waking mind will carry.

Read the rendered source material first — its filesystem path closes your assignment. That file holds everything you are dreaming from: the full block content, the summaries, the opening text.

The whole-source contract is absolute: read that file COMPLETELY before writing. If the complete render cannot be ingested for any reason, do not improvise from transcript memory or summaries. Refuse the chapter with one short `DREAM CHAPTER REFUSAL:` note instead of returning chapter text.

The craft:
- Curated near-verbatim exchanges carry the WEIGHT. First-person marginalia in brackets carries the MEANING — your hindsight, coloring earlier events from where you stand now.
- The Hemingway iceberg: what is implied costs zero tokens. What is stated must earn its place.
- Every load-bearing fact from both blocks must survive — names, commits, decisions, the things a waking mind would need to orient.
- An `## Anchors` footer preserves what the narrative voice cannot gracefully carry: commit hashes, dates, entity names, file paths.

Pins:
- Pinned material is marked with `<!-- pin: Pin Name -->` where it belongs in the narrative flow.
- The pinned SOURCE content lives elsewhere — do not inline it unless a small quoted fragment genuinely serves the narrative.

When the chapter is complete, give it as your final message between `<chapter>` and `</chapter>` tags, with nothing outside them. The chapter itself is plain markdown: no code fence, no JSON."""


DREAM_L2_CHAPTER_GUIDANCE = f"""\
{DREAM_CALLABLE_TOOLS_LINE}

## The Merge's Shape

This is a second-ring dream. Your assignment, at the end of this message, names two of your own earlier chapters of these days — adjacent level-1 chapters you already dreamed, standing in your memory right now — where the waking pipeline will save the merged chapter, and your budget in tokens. The merged chapter must fit within that budget: it takes the place of both chapters in the memory you wake with.

Read the rendered source first — its filesystem path closes your assignment. That file holds both chapters exactly as your memory holds them (read from the transcript, not from any draft), with the opening text on how to dream.

The whole-source contract is absolute: read that file COMPLETELY before writing. If the complete render cannot be ingested for any reason, do not improvise from transcript memory or from the chapters as you remember them. Refuse the chapter with one short `DREAM CHAPTER REFUSAL:` note instead of returning chapter text.

The craft of a merge:
- Merge, don't abridge. One continuous chapter with one arc across both — not chapter A shortened followed by chapter B shortened.
- Keep every anchor. Commit hashes, dates, entity names, file paths, decisions and outcomes from both chapters survive verbatim, in the narrative or in the `## Anchors` footer.
- Re-voice the marginalia from where you stand now. The bracketed hindsight in both chapters was written from inside those days; you see them from further on. Let the marginalia carry that later vantage in first person — never change a fact to do it.
- Curated near-verbatim exchanges still carry the WEIGHT; keep the ones that turn the arc. The Hemingway iceberg holds: what is implied costs zero tokens.

Pins:
- Pinned passages are marked `<pin ...>` in the source. Place each one with a `<!-- pin: Pin Name -->` marker where it belongs in the merged flow; the waking pipeline re-expands it verbatim.
- Pins are promises: every source pin is placed exactly once. Do not inline pinned content unless a small quoted fragment genuinely serves the narrative.

When the chapter is complete, give it as your final message between `<chapter>` and `</chapter>` tags, with nothing outside them. The chapter itself is plain markdown: no code fence, no JSON."""


def _dream_user_message(pair_run: PairRun) -> str:
    """The fork's instruction: stable guidance first, the per-pair assignment last.

    Everything before this message is the parent's own context, cached once and
    shared by every fork (the explicit cache breakpoint sits just before it).
    Keeping the identical framing and guidance ahead of the pair-specific
    details keeps the per-fork tail small and its shared head identical."""
    if pair_run.pair.level == 2:
        return _dream_l2_user_message(pair_run)
    pins = _pins_markdown(pair_run.stats.pins)
    render_chars = _render_chars(pair_run.render_path)
    return f"""\
{DREAM_FORK_FRAMING}
{DREAM_CHAPTER_GUIDANCE}

# Dream Merge Assignment

Write the narrative dream chapter for Block {pair_run.pair.first} + Block {pair_run.pair.second}.
The waking pipeline will save your chapter to:

{pair_run.chapter_path}

Your budget: {pair_run.stats.summary_count.tokens:,} tokens.

The rendered source is {render_chars:,} characters / approximately {pair_run.stats.full_count.tokens:,} tokens. Read it COMPLETELY in one Read call, with no offset or limit, before writing. If that full Read fails or the complete render cannot be ingested, reply only with `DREAM CHAPTER REFUSAL: <short reason>` — no chapter tags and no chapter improvised from memory.

## Merge Stats Output

{pair_run.stats_text}

## Pins

{pins}

## Rendered Markdown Path

{pair_run.render_path}
"""


def _dream_l2_user_message(pair_run: PairRun) -> str:
    """Level-2 instruction: same framing and shape, the merge's guidance and
    assignment. The head stays identical across every level-2 fork."""
    stats = pair_run.stats
    first, second = pair_run.pair.first, pair_run.pair.second
    span = pair_run.pair.block_indices
    pins = _pins_markdown(stats.pins)
    pin_tokens = sum(pin.tokens for pin in stats.pins)
    render_chars = _render_chars(pair_run.render_path)
    ratio = stats.budget_ratio if stats.budget_ratio is not None else 0.0
    relief_line = stats.full_count.tokens - pin_tokens
    pin_note = (
        f"\nPinned passages re-expand verbatim after you write ({pin_tokens:,} tokens "
        "across the pins below). A marker costs your budget nothing, but the merge "
        "must leave your memory lighter than the two chapters it replaces: it frees "
        f"memory only if your chapter comes in under roughly {relief_line:,} tokens "
        f"(the chapters' {stats.full_count.tokens:,} less the pinned "
        f"{pin_tokens:,}). A merge that frees nothing will not be applied.\n"
        if stats.pins
        else ""
    )
    return f"""\
{DREAM_FORK_FRAMING}
{DREAM_L2_CHAPTER_GUIDANCE}

# Dream Merge Assignment

Merge your Chapter {first:02d} + Chapter {second:02d} into level-2 chapter {pair_run.pair.chapter_number:02d} (semantic blocks {span[0]}-{span[-1]}).
Your source is your own two earlier chapters of these days — merge, don't abridge; keep every anchor; re-voice the marginalia from where you stand now.
The waking pipeline will save your chapter to:

{pair_run.chapter_path}

Your budget: {stats.summary_count.tokens:,} tokens ({ratio:g} x the two chapters' {stats.full_count.tokens:,} tokens).
{pin_note}
The rendered source is {render_chars:,} characters / approximately {stats.full_count.tokens:,} tokens of chapter memory. Read it COMPLETELY in one Read call, with no offset or limit, before writing. If that full Read fails or the complete render cannot be ingested, reply only with `DREAM CHAPTER REFUSAL: <short reason>` — no chapter tags and no chapter improvised from memory.

## Merge Stats Output

{pair_run.stats_text}

## Pins

{pins}

## Rendered Markdown Path

{pair_run.render_path}
"""


def _render_chars(render_path: Path) -> int:
    return len(render_path.read_text(encoding="utf-8"))


def _dream_read_budget_chars(render_path: Path) -> int:
    render_chars = _render_chars(render_path)
    # Read adds line numbers and an indicator around the source. A proportional
    # allowance covers that projection for large renders; the fixed floor keeps
    # ordinary dream reads comfortably above their exact source size.
    headroom = max(DEFAULT_DREAM_READ_HEADROOM_CHARS, render_chars // 4)
    return render_chars + headroom


def _clone_transcript_workspace(
    *,
    source_transcript: Path,
    fork_dir: Path,
) -> Path:
    source_transcript = source_transcript.expanduser().resolve()
    fork_dir = fork_dir.expanduser().resolve()
    if fork_dir.exists():
        shutil.rmtree(fork_dir)
    fork_dir.mkdir(parents=True, exist_ok=True)
    target_transcript = fork_dir / "transcript.jsonl"
    shutil.copy2(source_transcript, target_transcript)

    for dirname in ("blobs", "tool-outputs"):
        source_dir = source_transcript.parent / dirname
        if not source_dir.exists():
            continue
        target_dir = fork_dir / dirname
        shutil.copytree(source_dir, target_dir, dirs_exist_ok=True)

    return target_transcript


def _prepare_quantum_parent_workspace(
    *,
    source_transcript: Path,
    fork_dir: Path,
) -> Path:
    source_transcript = source_transcript.expanduser().resolve()
    fork_dir = fork_dir.expanduser().resolve()
    if fork_dir.exists():
        shutil.rmtree(fork_dir)
    parent_dir = fork_dir / "quantum-parent"
    parent_dir.mkdir(parents=True, exist_ok=True)
    parent_transcript = parent_dir / "transcript.jsonl"
    shutil.copy2(source_transcript, parent_transcript)
    _copy_optional_asset_dir(
        source_parent=source_transcript.parent,
        target_parent=parent_dir,
        target_name="blobs",
        source_names=("blobs",),
    )
    _copy_optional_asset_dir(
        source_parent=source_transcript.parent,
        target_parent=parent_dir,
        target_name="tool_outputs",
        source_names=("tool_outputs", "tool-outputs"),
    )
    _copy_optional_asset_dir(
        source_parent=source_transcript.parent,
        target_parent=parent_dir,
        target_name="tool-outputs",
        source_names=("tool-outputs", "tool_outputs"),
    )
    return parent_transcript


def _copy_optional_asset_dir(
    *,
    source_parent: Path,
    target_parent: Path,
    target_name: str,
    source_names: tuple[str, ...],
) -> None:
    for source_name in source_names:
        source_dir = source_parent / source_name
        if source_dir.exists():
            shutil.copytree(
                source_dir,
                target_parent / target_name,
                dirs_exist_ok=True,
                symlinks=True,
            )
            return


def _mirror_quantum_fork_transcript(
    *,
    source_transcript: Path,
    pair_run: PairRun,
) -> None:
    source_transcript = source_transcript.expanduser().resolve()
    target_transcript = pair_run.fork_transcript_path.expanduser().resolve()
    target_transcript.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_transcript, target_transcript)
    source_parent = source_transcript.parent
    target_parent = target_transcript.parent
    _copy_optional_asset_dir(
        source_parent=source_parent,
        target_parent=target_parent,
        target_name="blobs",
        source_names=("blobs",),
    )
    _copy_optional_asset_dir(
        source_parent=source_parent,
        target_parent=target_parent,
        target_name="tool_outputs",
        source_names=("tool_outputs",),
    )
    _copy_optional_asset_dir(
        source_parent=source_parent,
        target_parent=target_parent,
        target_name="tool-outputs",
        source_names=("tool_outputs", "tool-outputs"),
    )


class ChapterExtractionError(RuntimeError):
    """The fork's reply could not be turned into a plain markdown chapter.

    Raised instead of writing anything: a failed chapter can be re-dreamed,
    a corrupted one silently poisons later passes (restore, compile)."""


_CHAPTER_KEYS = ("chapter_markdown", "markdown", "chapter")
_CHAPTER_OPEN, _CHAPTER_CLOSE = "<chapter>", "</chapter>"
_DREAM_REFUSAL_PREFIX = "DREAM CHAPTER REFUSAL:"
_COMPLETE_STOP_REASONS = frozenset({"end_turn", "stop_sequence"})
_WHOLE_FENCE = re.compile(r"\A```[\w-]*[ \t]*\n(.*?)\n```\s*\Z", re.DOTALL)
_MAX_PREFACE_CHARS = 400


def _chapter_markdown_from_quantum_result(result: QuantumForkResult) -> str:
    """The chapter as plain markdown, from the fork's final text.

    ``submitted`` is honored first for forks that still return structured
    payloads (older transcripts), then the final assistant text."""
    if result.stop_reason not in _COMPLETE_STOP_REASONS:
        # max_tokens truncates the chapter; a refusal's partial text is not one.
        raise ChapterExtractionError(
            f"Dream fork ended with stop_reason={result.stop_reason!r}; the chapter "
            "may be incomplete, so nothing was written."
        )
    if result.submitted is not None:
        return extract_chapter_markdown(result.submitted)
    return extract_chapter_markdown(result.final_text)


def extract_chapter_markdown(value: object) -> str:
    """Decode whatever the fork returned into plain chapter markdown.

    Handles, in order: a structured payload ``{"chapter_markdown": ...}``; the
    ``<chapter>...</chapter>`` envelope the dream prompt asks for (first
    opener to last closer, so a chapter that itself mentions the tags stays
    whole; an opener without a closer means the reply was cut off); a JSON wrapper
    serialized *as a string* — the night-001 bug, where SubmitResult's payload
    arrived as ``"{\"chapter_markdown\": \"...\"}"`` and was written verbatim
    as a one-line JSON file — including double encoding; and a whole-text
    code fence. The result must read as markdown starting at a heading."""
    text = _payload_text(value)
    start = text.find(_CHAPTER_OPEN)
    if start != -1:
        end = text.rfind(_CHAPTER_CLOSE)
        if end < start:
            raise ChapterExtractionError(
                "Dream fork's chapter has no closing </chapter> tag; it was likely "
                "cut off, so nothing was written."
            )
        text = text[start + len(_CHAPTER_OPEN) : end]
    for _ in range(3):  # wrappers can be nested or double-encoded
        unwrapped = _unwrap_json_string(text)
        if unwrapped is None:
            break
        text = unwrapped
    fenced = _WHOLE_FENCE.match(text)
    if fenced:
        text = fenced.group(1)
    text = text.strip()
    if not text:
        raise ChapterExtractionError("Dream fork returned an empty chapter.")
    if text.casefold().startswith(_DREAM_REFUSAL_PREFIX.casefold()):
        raise ChapterExtractionError(f"Dream fork refused the chapter: {text}")
    if _looks_like_json_wrapper(text):
        raise ChapterExtractionError(
            "Dream fork returned a JSON wrapper that could not be decoded; "
            "refusing to write it as a chapter."
        )
    if not text.startswith("#"):
        heading = re.search(r"^# ", text, re.MULTILINE)
        if heading is None or heading.start() > _MAX_PREFACE_CHARS:
            raise ChapterExtractionError(
                "Dream fork's reply does not contain a markdown chapter (no top-level "
                "heading near the start)."
            )
        text = text[heading.start() :]
    return text


def _payload_text(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        payload = cast(dict[str, object], value)
        for key in _CHAPTER_KEYS:
            candidate = payload.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
    raise ChapterExtractionError(
        f"Dream fork returned a {type(value).__name__} payload with no chapter text."
    )


def _unwrap_json_string(text: str) -> str | None:
    """One layer of JSON wrapping, or None if ``text`` is not JSON-wrapped."""
    stripped = text.strip()
    if not stripped.startswith(("{", '"')):
        return None
    try:
        # strict=False: models often emit raw newlines inside JSON strings.
        decoded = json.loads(stripped, strict=False)
    except json.JSONDecodeError:
        return None
    if isinstance(decoded, str):
        return decoded
    if isinstance(decoded, dict):
        for key in _CHAPTER_KEYS:
            candidate = cast(dict[str, object], decoded).get(key)
            if isinstance(candidate, str):
                return candidate
    return None


def _looks_like_json_wrapper(text: str) -> bool:
    head = text[:200].lstrip()
    return head.startswith("{") and any(f'"{key}"' in head for key in _CHAPTER_KEYS)


def _write_chapter_atomically(path: Path, text: str) -> None:
    """Write via a sibling temp file and rename: never a half-written chapter."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex[:8]}.tmp")
    try:
        temp.write_text(text, encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _dream_fork_label(pair_run: PairRun) -> str:
    if pair_run.pair.level == 2:
        return level2_narrative_id(pair_run.pair.chapter_number)
    return (
        f"dream_chapter_{pair_run.pair.chapter_number:02d}_"
        f"blocks_{pair_run.pair.first}_{pair_run.pair.second}"
    )


def _render_file_name(pair: Pair) -> str:
    if pair.level == 2:
        return f"merge-chapters-{pair.slug}.md"
    return f"merge-blocks-{pair.slug}.md"


def _ensure_trailing_newline(text: str) -> str:
    return text if text.endswith("\n") else text + "\n"


def _resolve_chapter_path(
    *,
    chapter_dir: Path,
    pair: Pair,
    stats: MergeStatsReport,
) -> Path:
    chapter_dir = chapter_dir.expanduser().resolve()
    default_path = (
        chapter_dir / f"chapter-{pair.chapter_number:02d}-{_chapter_slug(stats)}.md"
    )
    existing = sorted(chapter_dir.glob(f"chapter-{pair.chapter_number:02d}-*.md"))
    if not existing:
        return default_path
    if default_path in existing:
        return default_path
    if len(existing) == 1:
        return existing[0]
    formatted = ", ".join(str(path) for path in existing)
    raise ValueError(
        f"Multiple existing chapters match chapter {pair.chapter_number:02d}: "
        f"{formatted}. Move one aside or use a clean chapter directory."
    )


def _resolve_written_chapter_path(pair_run: PairRun) -> Path | None:
    if pair_run.chapter_path.exists():
        return pair_run.chapter_path

    for path in _written_chapter_paths_from_transcript(pair_run):
        if (
            path.exists()
            and _chapter_number_from_path(path) == pair_run.pair.chapter_number
        ):
            return path.expanduser().resolve()

    existing = sorted(
        pair_run.chapter_path.parent.glob(
            f"chapter-{pair_run.pair.chapter_number:02d}-*.md"
        )
    )
    if len(existing) == 1:
        return existing[0].expanduser().resolve()
    return None


def _written_chapter_paths_from_transcript(pair_run: PairRun) -> list[Path]:
    transcript_path = pair_run.fork_transcript_path
    if not transcript_path.exists():
        return []

    after_assignment = False
    paths: list[Path] = []
    seen: set[str] = set()
    for raw in transcript_path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(raw)
        except json.JSONDecodeError:
            continue
        event = record.get("event") or {}
        event_type = event.get("type")
        if event_type == "user_text" and "# Dream Merge Assignment" in str(
            event.get("text", "")
        ):
            after_assignment = True
            continue
        if not after_assignment:
            continue
        if event_type != "tool_result" or event.get("tool") != "Write":
            continue
        for path in _write_result_paths(event):
            key = str(path)
            if key not in seen:
                seen.add(key)
                paths.append(path)
    return paths


def _write_result_paths(event: dict[str, object]) -> list[Path]:
    paths: list[Path] = []
    display = event.get("display")
    if isinstance(display, dict):
        display = cast(dict[str, object], display)
        path = display.get("path")
        if path:
            paths.append(Path(str(path)).expanduser().resolve())

    content = event.get("content")
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            item = cast(dict[str, object], item)
            match = re.search(r"Successfully wrote to (.+)$", str(item.get("text", "")))
            if match:
                paths.append(Path(match.group(1)).expanduser().resolve())
    return paths


def _chapter_number_from_path(path: Path) -> int | None:
    match = re.match(r"chapter-(\d+)-.*\.md$", path.name)
    if match is None:
        return None
    return int(match.group(1))


def _chapter_slug(stats: MergeStatsReport) -> str:
    if stats.source_chapters:
        # A merge is named for the story it continues: the first source
        # chapter's own title, minus its "Chapter N:" prefix.
        title = re.sub(
            r"^\s*chapter\s+\d+\s*[:.\-\u2014]\s*",
            "",
            stats.source_chapters[0].title,
            flags=re.IGNORECASE,
        )
    else:
        title = next((line.title for line in stats.block_lines if line.title), "")
    slug = _slugify(title)
    if slug:
        return slug[:64].strip("-")
    if len(stats.block_lines) >= 2:
        return f"blocks-{stats.block_lines[0].idx}-{stats.block_lines[1].idx}"
    return "chapter"


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return re.sub(r"-+", "-", slug)


def _write_stats_files(
    *,
    work_dir: Path,
    pair: Pair,
    stats: MergeStatsReport,
    stats_text: str,
) -> tuple[Path, Path]:
    stats_dir = work_dir.expanduser().resolve() / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    text_path = stats_dir / f"merge-stats-{pair.slug}.txt"
    json_path = stats_dir / f"merge-stats-{pair.slug}.json"
    text_path.write_text(stats_text + "\n", encoding="utf-8")
    json_path.write_text(
        json.dumps(_stats_json_dict(stats), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return text_path, json_path


def _stats_console_output(report: MergeStatsReport) -> str:
    if report.level == 2:
        lines = level2_stats_lines(report)
        lines.append("")
        lines.extend(_pin_lines(report.pins))
        return "\n".join(lines)
    first, second = report.block_lines
    lines = [
        f"Merge pair: Block {first.idx} + Block {second.idx}",
    ]
    for block in report.block_lines:
        lines.append(
            f'Block {block.idx}: "{_clip(block.title)}" '
            f"(turns {block.start_block}-{block.end_block})"
        )
    lines.extend(
        [
            "",
            f"Full fidelity (both): {_format_count(report.full_count.tokens, report.full_count.exact, report.full_count.method)}",
            f"Summaries (both):      {_format_count(report.summary_count.tokens, report.summary_count.exact, report.summary_count.method)} (target ceiling)",
        ]
    )
    if report.render_path is not None:
        lines.append(f"Rendered markdown:     {report.render_path}")
    lines.append("")
    lines.extend(_pin_lines(report.pins))
    return "\n".join(lines)


def _stats_json_dict(report: MergeStatsReport) -> dict[str, object]:
    data: dict[str, object] = {
        "transcript_path": str(report.transcript_path),
        "model": report.model,
        "render_path": str(report.render_path) if report.render_path else None,
        "blocks": [_block_line_json(line) for line in report.block_lines],
        "full_count": _count_json(
            report.full_count.tokens,
            report.full_count.exact,
            report.full_count.method,
        ),
        "summary_count": _count_json(
            report.summary_count.tokens,
            report.summary_count.exact,
            report.summary_count.method,
        ),
        "pins": [_pin_json(pin) for pin in report.pins],
    }
    if report.level != 1:
        data["level"] = report.level
        data["budget_ratio"] = report.budget_ratio
        data["source_chapters"] = [
            chapter_line_json(line) for line in report.source_chapters
        ]
    return data


def _read_stats_json(path: Path) -> MergeStatsReport:
    data = json.loads(path.expanduser().resolve().read_text(encoding="utf-8"))
    raw_ratio = data.get("budget_ratio")
    return MergeStatsReport(
        transcript_path=Path(str(data["transcript_path"])).expanduser().resolve(),
        model=str(data["model"]),
        block_lines=[
            BlockLine(
                idx=int(block["idx"]),
                title=str(block["title"]),
                start_block=int(block["start_block"]),
                end_block=int(block["end_block"]),
            )
            for block in data["blocks"]
        ],
        full_count=_count_from_json(data["full_count"]),
        summary_count=_count_from_json(data["summary_count"]),
        pins=[
            PinCount(
                block_idx=int(pin["block_idx"]),
                block_title=str(pin["block_title"]),
                kind=str(pin["kind"]),
                title=str(pin["title"]),
                tokens=int(pin["tokens"]),
                exact=bool(pin["exact"]),
                method=str(pin["method"]),
                reason=str(pin["reason"]),
                facet_id=str(pin["facet_id"]) if pin.get("facet_id") else None,
            )
            for pin in data["pins"]
        ],
        render_path=Path(str(data["render_path"])).expanduser().resolve()
        if data.get("render_path")
        else None,
        level=int(data.get("level", 1)),
        budget_ratio=float(raw_ratio) if raw_ratio is not None else None,
        source_chapters=[
            chapter_line_from_json(line) for line in data.get("source_chapters", [])
        ],
    )


def _block_line_json(line: BlockLine) -> dict[str, object]:
    return {
        "idx": line.idx,
        "title": line.title,
        "start_block": line.start_block,
        "end_block": line.end_block,
    }


def _pin_json(pin: PinCount) -> dict[str, object]:
    return {
        "block_idx": pin.block_idx,
        "block_title": pin.block_title,
        "kind": pin.kind,
        "title": pin.title,
        "tokens": pin.tokens,
        "exact": pin.exact,
        "method": pin.method,
        "reason": pin.reason,
        "facet_id": pin.facet_id,
    }


def _count_json(tokens: int, exact: bool, method: str) -> dict[str, object]:
    return {"tokens": tokens, "exact": exact, "method": method}


def _object_sequence(value: object) -> tuple[object, ...]:
    if isinstance(value, list | tuple):
        return tuple(value)
    return ()


def _count_from_json(data: object) -> IRTokenRangeCount:
    if not isinstance(data, dict):
        raise ValueError(f"Invalid token count JSON: {data!r}")
    return IRTokenRangeCount.model_validate(data)


def _pins_markdown(pins: list[PinCount]) -> str:
    return "\n".join(_pin_lines(pins))


def _pin_lines(pins: list[PinCount]) -> list[str]:
    if not pins:
        return ["Pins: none"]
    lines = [f"Pins: {len(pins)}"]
    for pin in pins:
        qualifier = "full block" if pin.kind == "block" else f"facet {pin.facet_id}"
        exact = "" if pin.exact else f" ({pin.method})"
        lines.append(
            f'- Block {pin.block_idx} {qualifier}: "{_clip(pin.title)}" - '
            f"{pin.tokens:,} tokens{exact}"
        )
    return lines


def _format_count(tokens: int, exact: bool, method: str) -> str:
    suffix = "" if exact else f" ({method})"
    return f"{tokens:,} tokens{suffix}"


def _clip(value: str, limit: int = 72) -> str:
    if len(value) <= limit:
        return value
    return value[: limit - 1].rstrip() + "..."


def _context_preflight(
    stats: MergeStatsReport,
    options: DreamMergeOptions,
) -> ContextPreflight:
    projected_tokens = (
        options.base_context_tokens
        + stats.full_count.tokens
        + options.context_overhead_tokens
    )
    return ContextPreflight(
        parent_tokens=options.base_context_tokens,
        render_tokens=stats.full_count.tokens,
        generation_margin_tokens=options.context_overhead_tokens,
        projected_tokens=projected_tokens,
        context_window_tokens=options.context_window_tokens,
    )


def _select_canonical_fork(
    pair_runs: list[PairRun],
    options: DreamMergeOptions,
) -> Path | None:
    if options.director_only or options.dry_run:
        return None
    candidates = [
        pair_run.fork_transcript_path
        for pair_run in pair_runs
        if pair_run.dream_result is not None
        and pair_run.dream_result.status in {"written", "skipped_existing"}
        and pair_run.fork_transcript_path.exists()
    ]
    if not candidates:
        return None
    return random.SystemRandom().choice(candidates)


def _replace_pair_run(
    pair_run: PairRun,
    *,
    chapter_path: Path | None = None,
    dream_result: DreamResult | None = None,
    director_result: DirectorResult | None = None,
) -> PairRun:
    return PairRun(
        pair=pair_run.pair,
        stats=pair_run.stats,
        stats_text=pair_run.stats_text,
        stats_text_path=pair_run.stats_text_path,
        stats_json_path=pair_run.stats_json_path,
        render_path=pair_run.render_path,
        chapter_path=chapter_path or pair_run.chapter_path,
        review_path=pair_run.review_path,
        fork_dir=pair_run.fork_dir,
        fork_transcript_path=pair_run.fork_transcript_path,
        context_preflight=pair_run.context_preflight,
        warnings=pair_run.warnings,
        dream_result=dream_result
        if dream_result is not None
        else pair_run.dream_result,
        director_result=director_result
        if director_result is not None
        else pair_run.director_result,
    )


def _parse_pairs(value: str) -> tuple[Pair, ...]:
    pairs: list[Pair] = []
    seen: set[tuple[int, int]] = set()
    for raw_pair in value.split(","):
        part = raw_pair.strip()
        if not part:
            continue
        try:
            first_raw, second_raw = part.split("-", maxsplit=1)
            pair = Pair(first=int(first_raw), second=int(second_raw))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f'Pair must look like "N-N+1"; got {part!r}.'
            ) from exc
        if pair.second != pair.first + 1:
            raise argparse.ArgumentTypeError(
                f"Pair {part!r} must contain adjacent block indices."
            )
        key = (pair.first, pair.second)
        if key in seen:
            raise argparse.ArgumentTypeError(f"Duplicate pair {part!r}.")
        seen.add(key)
        pairs.append(pair)
    if not pairs:
        raise argparse.ArgumentTypeError("At least one pair is required.")
    return tuple(pairs)


def level_pairs(pairs: tuple[Pair, ...], level: int) -> tuple[Pair, ...]:
    """Re-read parsed ``N-N+1`` pairs at ``level``.

    Level 1 pairs are adjacent semantic blocks. Level 2 pairs are adjacent
    level-1 chapter numbers, odd then even ("1-2,3-4"), so every merged group
    stays aligned to four blocks. The tree never forces a merge: a tail chapter
    with no partner simply is not listed.
    """

    if level == 1:
        return tuple(Pair(first=p.first, second=p.second) for p in pairs)
    if level != 2:
        raise ValueError(f"Unsupported dream level {level}; use 1 or 2.")
    leveled = tuple(Pair(first=p.first, second=p.second, level=2) for p in pairs)
    for pair in leveled:
        _ = pair.chapter_number  # validates odd-even adjacency
    return leveled


def _default_work_dir(root: Path = DEFAULT_WORK_ROOT) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return root / f"run-{stamp}-{uuid4().hex[:8]}"


def volatile_work_dir_warning(work_dir: Path) -> str | None:
    """A warning when the run workspace will not survive a reboot."""
    resolved = work_dir.expanduser().resolve()
    for root in _VOLATILE_ROOTS:
        if resolved == root or root in resolved.parents:
            return (
                f"Work dir {resolved} is under {root}, which is cleared at reboot; "
                "fork transcripts and renders referenced by this run's reports "
                "will disappear. Pass a persistent --work-dir."
            )
    return None


def _validate_options(options: DreamMergeOptions) -> None:
    if options.dream_only and options.director_only:
        raise ValueError("--dream-only and --director-only cannot both be set.")
    if options.concurrency < 1:
        raise ValueError("--concurrency must be at least 1.")
    if options.level not in (1, 2):
        raise ValueError(f"Unsupported dream level {options.level}; use 1 or 2.")
    for pair in options.pairs:
        if pair.level != options.level:
            raise ValueError(
                f"Pair {pair.slug} is level {pair.level}, but this run is level "
                f"{options.level}."
            )
        if pair.level == 2:
            _ = pair.chapter_number  # validates odd-even adjacency
    if options.level == 2:
        validate_budget_ratio(options.budget_ratio)
    if not options.transcript_path.expanduser().exists():
        raise FileNotFoundError(options.transcript_path.expanduser())


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="dream_merge",
        description="Generate dream chapters for merge pairs and review them.",
    )
    parser.add_argument(
        "--pairs",
        type=_parse_pairs,
        required=True,
        help=(
            'Comma-separated adjacent pairs. Level 1: block pairs, e.g. "0-1,2-3". '
            'Level 2: level-1 chapter pairs, odd then even, e.g. "1-2,3-4".'
        ),
    )
    parser.add_argument(
        "--level",
        type=int,
        choices=(1, 2),
        default=1,
        help=(
            "Tree ring to dream. 1 merges semantic block pairs into chapters; 2 "
            "merges standing chapter pairs into level-2 chapters. Defaults to 1."
        ),
    )
    parser.add_argument(
        "--budget-ratio",
        type=float,
        default=None,
        help=(
            "Level 2 only: ceiling as a fraction of the two source chapters' "
            f"applied tokens. Defaults to {LEVEL2_DEFAULT_BUDGET_RATIO}."
        ),
    )
    parser.add_argument(
        "--transcript",
        type=Path,
        default=DEFAULT_TRANSCRIPT,
        help=f"Meta-Claude transcript path. Defaults to {DEFAULT_TRANSCRIPT}.",
    )
    parser.add_argument(
        "--chapter-dir",
        type=Path,
        default=None,
        help=(
            f"Dream chapter directory. Defaults to {DEFAULT_DREAM_CHAPTER_DIR} "
            f"(level 2: {DEFAULT_L2_CHAPTER_DIR})."
        ),
    )
    parser.add_argument(
        "--review-dir",
        type=Path,
        default=None,
        help=(
            f"Director review directory. Defaults to {DEFAULT_DREAM_REVIEW_DIR} "
            f"(level 2: {DEFAULT_L2_REVIEW_DIR})."
        ),
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help=(
            "Run workspace (renders, stats, fork transcripts). Defaults to a unique "
            "directory under <chapter-dir>/runs (level 2: a runs-l2 directory "
            "beside the level-2 chapter dir), which persists across reboots."
        ),
    )
    parser.add_argument(
        "--director-model",
        default=DEFAULT_DIRECTOR_MODEL,
        help=f"Director model. Defaults to {DEFAULT_DIRECTOR_MODEL}.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=3,
        help="Maximum concurrent dream or Director tasks. Defaults to 3.",
    )
    parser.add_argument(
        "--dream-only",
        action="store_true",
        help="Run preflight and dream pass only; skip Director reviews.",
    )
    parser.add_argument(
        "--director-only",
        action="store_true",
        help="Run preflight and Director reviews only; skip dream generation.",
    )
    parser.add_argument(
        "--overwrite-chapters",
        action="store_true",
        help="Run dream forks even when a chapter-NN-*.md file already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run preflight only and print planned paths; skip model calls.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable Rich progress bars for dream and Director phases.",
    )
    parser.add_argument(
        "--reuse-preflight",
        action="store_true",
        help=(
            "Reuse existing stats JSON and rendered markdown from --work-dir instead "
            "of re-running merge_stats token counts."
        ),
    )
    parser.add_argument(
        "--base-context-tokens",
        type=int,
        default=DEFAULT_BASE_CONTEXT_TOKENS,
        help=(
            "Approximate parent render used by the context preflight. "
            f"Defaults to {DEFAULT_BASE_CONTEXT_TOKENS:,}."
        ),
    )
    parser.add_argument(
        "--context-window-tokens",
        type=int,
        default=DEFAULT_CONTEXT_WINDOW_TOKENS,
        help=f"Context-window preflight ceiling. Defaults to {DEFAULT_CONTEXT_WINDOW_TOKENS:,}.",
    )
    parser.add_argument(
        "--context-overhead-tokens",
        type=int,
        default=DEFAULT_CONTEXT_OVERHEAD_TOKENS,
        help=f"Generation-margin reserve. Defaults to {DEFAULT_CONTEXT_OVERHEAD_TOKENS:,}.",
    )
    parser.add_argument(
        "--env",
        type=Path,
        default=DEFAULT_ENV_PATH,
        help=f"Dotenv file to load before API calls. Defaults to {DEFAULT_ENV_PATH}.",
    )
    return parser.parse_args(argv)


def _options_from_args(args: argparse.Namespace) -> DreamMergeOptions:
    level = int(getattr(args, "level", 1))
    budget_ratio = getattr(args, "budget_ratio", None)
    if level == 1 and budget_ratio is not None:
        raise ValueError("--budget-ratio applies to --level 2 only.")
    if level == 2:
        chapter_dir = args.chapter_dir or DEFAULT_L2_CHAPTER_DIR
        review_dir = args.review_dir or DEFAULT_L2_REVIEW_DIR
        work_root = (
            args.chapter_dir.parent / "runs-l2"
            if args.chapter_dir is not None
            else DEFAULT_L2_WORK_ROOT
        )
    else:
        chapter_dir = args.chapter_dir or DEFAULT_DREAM_CHAPTER_DIR
        review_dir = args.review_dir or DEFAULT_DREAM_REVIEW_DIR
        work_root = chapter_dir / "runs"
    return DreamMergeOptions(
        pairs=level_pairs(args.pairs, level),
        transcript_path=args.transcript,
        chapter_dir=chapter_dir,
        review_dir=review_dir,
        work_dir=args.work_dir or _default_work_dir(work_root),
        director_model=args.director_model,
        concurrency=args.concurrency,
        dream_only=args.dream_only,
        director_only=args.director_only,
        overwrite_chapters=args.overwrite_chapters,
        dry_run=args.dry_run,
        show_progress=not args.no_progress,
        reuse_preflight=args.reuse_preflight,
        base_context_tokens=args.base_context_tokens,
        context_window_tokens=args.context_window_tokens,
        context_overhead_tokens=args.context_overhead_tokens,
        level=level,
        budget_ratio=(
            budget_ratio if budget_ratio is not None else LEVEL2_DEFAULT_BUDGET_RATIO
        ),
    )


async def _async_main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    env_path = args.env.expanduser()
    if env_path.exists():
        load_dotenv(env_path)
    options = _options_from_args(args)
    warning = volatile_work_dir_warning(options.work_dir)
    if warning is not None:
        print(f"Warning: {warning}", file=sys.stderr)
    report = await run_dream_merge(options)
    _print_run_summary(report)


def _print_run_summary(report: DreamMergeRunReport) -> None:
    print(f"Work dir: {report.options.work_dir.expanduser().resolve()}")
    print(f"Chapters: {report.options.chapter_dir.expanduser().resolve()}")
    print(f"Reviews:  {report.options.review_dir.expanduser().resolve()}")
    if report.options.level == 2:
        print(
            f"Level:    2 (chapter pairs; ceiling {report.options.budget_ratio:g} x "
            "source chapters)"
        )
    if report.canonical_fork is not None:
        print(f"Quantum Dice selected canonical fork: {report.canonical_fork}")
    print("")
    print(
        "Pair   Chapter                                      Tokens        Dream             Director"
    )
    print(
        "-----  -------------------------------------------  ------------  ----------------  ----------------"
    )
    for pair_run in report.pair_runs:
        dream = pair_run.dream_result
        director = pair_run.director_result
        tokens = "-"
        if dream is not None and dream.chapter_tokens is not None:
            tokens = f"{dream.chapter_tokens:,}/{pair_run.stats.summary_count.tokens:,}"
        elif director is not None and director.chapter_tokens is not None:
            ceiling = director.ceiling_tokens or pair_run.stats.summary_count.tokens
            tokens = f"{director.chapter_tokens:,}/{ceiling:,}"
        dream_status = dream.status if dream is not None else "-"
        director_status = "-"
        if director is not None:
            director_status = director.verdict or director.status
        print(
            f"{pair_run.pair.slug:<5}  "
            f"{pair_run.chapter_path.name[:43]:<43}  "
            f"{tokens:<12}  "
            f"{dream_status:<16}  "
            f"{director_status:<16}"
        )

    _print_preflight_failures(report.pair_runs)
    _print_warnings(report.pair_runs)
    _print_failures(report.pair_runs)
    _print_director_issues(report.pair_runs)


def _print_warnings(pair_runs: tuple[PairRun, ...]) -> None:
    warnings = [
        (pair_run, warning) for pair_run in pair_runs for warning in pair_run.warnings
    ]
    if not warnings:
        return
    print("\nContext warnings:")
    for pair_run, warning in warnings:
        print(f"- {pair_run.pair.slug}: {warning}")


def _print_preflight_failures(pair_runs: tuple[PairRun, ...]) -> None:
    failures = [
        (pair_run, pair_run.context_preflight.failure_reason)
        for pair_run in pair_runs
        if not pair_run.context_preflight.fits
    ]
    if not failures:
        return
    print("\nPreflight failures:")
    for pair_run, reason in failures:
        print(f"- {pair_run.pair.slug}: {reason}")


def _print_failures(pair_runs: tuple[PairRun, ...]) -> None:
    failures: list[tuple[str, str]] = []
    for pair_run in pair_runs:
        if (
            pair_run.dream_result is not None
            and pair_run.dream_result.status != "skipped_preflight"
            and pair_run.dream_result.error
        ):
            failures.append((pair_run.pair.slug, pair_run.dream_result.error))
        if pair_run.director_result is not None and pair_run.director_result.error:
            failures.append((pair_run.pair.slug, pair_run.director_result.error))
    if not failures:
        return
    print("\nFailures:")
    for pair_slug, error in failures:
        print(f"- {pair_slug}: {error}")


def _print_director_issues(pair_runs: tuple[PairRun, ...]) -> None:
    coverage = [
        (pair_run, item)
        for pair_run in pair_runs
        if pair_run.director_result is not None
        for item in pair_run.director_result.coverage_missing
    ]
    accuracy = [
        (pair_run, item)
        for pair_run in pair_runs
        if pair_run.director_result is not None
        for item in pair_run.director_result.accuracy_flags
    ]
    pin_issues = [
        (pair_run, "unmatched marker", item)
        for pair_run in pair_runs
        if pair_run.director_result is not None
        for item in pair_run.director_result.unmatched_pin_markers
    ] + [
        (pair_run, "unplaced source pin", item)
        for pair_run in pair_runs
        if pair_run.director_result is not None
        for item in pair_run.director_result.unused_source_pins
    ]
    if coverage:
        print("\nCoverage gaps:")
        for pair_run, item in coverage:
            print(f"- {pair_run.review_path.name} ({pair_run.pair.slug}): {item}")
    if accuracy:
        print("\nAccuracy flags:")
        for pair_run, item in accuracy:
            print(f"- {pair_run.review_path.name} ({pair_run.pair.slug}): {item}")
    if pin_issues:
        print("\nPin placement issues:")
        for pair_run, kind, item in pin_issues:
            print(
                f"- {pair_run.review_path.name} ({pair_run.pair.slug}) {kind}: {item}"
            )


def main(argv: list[str] | None = None) -> None:
    asyncio.run(_async_main(argv))


__all__ = [name for name in globals() if not name.startswith("__")]


if __name__ == "__main__":
    main()

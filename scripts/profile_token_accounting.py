"""Profile per-round token accounting on a scripted (or copied) session.

Runs the real loop — Generator, AnthropicBackend, SDK, Homunculus lifecycle —
with only the HTTP socket stubbed, so nothing leaves the machine. The session
sits above the soft threshold with Sleep enabled, where every round prices a
Sleep dry-run.

    uv run python scripts/profile_token_accounting.py
    uv run python scripts/profile_token_accounting.py --transcript PATH

``--transcript`` works on a temp copy and prints aggregates only, never content.
The script uses only APIs older than the change it measures, so
``PYTHONPATH=<other checkout>`` profiles that checkout with the same workload.
``outputs`` is a digest of everything the entity would see (footers, Sleep
plan, gauge); it must match across checkouts.
"""

import argparse
import asyncio
import hashlib
import json
import shutil
import statistics
import tempfile
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, cast

import anthropic
import anthropic.resources.messages.messages as sdk_messages
import httpx

import spellbook
from spellbook.backends.anthropic import AnthropicBackend
from spellbook.cancel_token import CancelToken
from spellbook.config import SpellbookConfig
from spellbook.executor import Executor
from spellbook.footer import FooterController
from spellbook.fork import BlockDetectorResult, ForkRunner
from spellbook.generator import Generator
from spellbook.homunculus import Homunculus
from spellbook.homunculus.homunculus import HomunculusRoundLifecycle
from spellbook.inbound import InboundMessageQueue
from spellbook.ir_types import (
    IRAssistantTextBlock,
    IRBlock,
    IRExecution,
    IRSemanticBlock,
    IRSemanticBlockRange,
    IRSemanticBlockSummary,
    IRSkillCatalog,
    IRTokenRangeCount,
    IRToolCallBlock,
    IRToolResultBlock,
    IRToolTextBlock,
    IRUserTextBlock,
)
from spellbook.loop import run_loop
from spellbook.nursery import Nursery
from spellbook.recorder import Recorder
from spellbook.rehydrator import Rehydrator
from spellbook.surface_builder import RequestSurfaceBuilder
from spellbook.tools.registry import DEFAULT_TOOL_REGISTRY

MODEL = "claude-opus-4-6"
WORDS = "the lantern keeps its own slow count of every hour it has burned "


class Probe:
    """Timers and counters shared by the stub server and the SDK wrapper."""

    def __init__(self) -> None:
        self.count_calls = 0
        self.transform_s = 0.0
        self.round_boundary_s: list[float] = []
        self.round_boundary_cpu_s: list[float] = []
        self.round_counts: list[int] = []


def _sse(event: dict[str, Any]) -> bytes:
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()


class StubTransport(httpx.AsyncBaseTransport):
    """Answers the two Anthropic endpoints the loop uses."""

    def __init__(
        self, probe: Probe, *, rounds: int, count_ms: float, deltas: int, tokens: int
    ) -> None:
        self._probe = probe
        self._rounds = rounds
        self._count_ms = count_ms
        self._deltas = deltas
        self._tokens = tokens
        self._generations = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = await request.aread()
        if request.url.path.endswith("/count_tokens"):
            self._probe.count_calls += 1
            await asyncio.sleep(self._count_ms / 1000)
            # Deterministic in the message content, independent of key order.
            size = len(json.dumps(json.loads(body)["messages"], sort_keys=True))
            return httpx.Response(200, json={"input_tokens": size // 4})
        self._generations += 1
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=self._stream(self._generations),
        )

    def _stream(self, n: int) -> bytes:
        last = n >= self._rounds
        usage = {"input_tokens": self._tokens, "output_tokens": 1}
        events: list[dict[str, Any]] = [
            {
                "type": "message_start",
                "message": {
                    "id": f"msg_{n}",
                    "type": "message",
                    "role": "assistant",
                    "model": MODEL,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": usage,
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            *(
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": WORDS[:16]},
                }
                for _ in range(self._deltas)
            ),
            {"type": "content_block_stop", "index": 0},
        ]
        if not last:
            events += [
                {
                    "type": "content_block_start",
                    "index": 1,
                    "content_block": {
                        "type": "tool_use",
                        "id": f"toolu_live_{n}",
                        "name": "Bash",
                        "input": {},
                    },
                },
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": '{"command": "ls"}',
                    },
                },
                {"type": "content_block_stop", "index": 1},
            ]
        events += [
            {
                "type": "message_delta",
                "delta": {
                    "stop_reason": "end_turn" if last else "tool_use",
                    "stop_sequence": None,
                },
                "usage": {"output_tokens": self._deltas},
            },
            {"type": "message_stop"},
        ]
        return b"".join(_sse(event) for event in events)


class StubExecutor:
    async def run(self, blocks: list[IRBlock], *_: Any, **__: Any) -> IRExecution:
        return IRExecution(
            blocks=[
                IRToolResultBlock(
                    call_id=b.call_id,
                    tool=b.tool,
                    content=[IRToolTextBlock(text="ok\n" * 40)],
                )
                for b in blocks
                if isinstance(b, IRToolCallBlock)
            ]
        )


class TimedLifecycle(HomunculusRoundLifecycle):
    """The real lifecycle, with its round-boundary work timed."""

    def __init__(self, homunculus: Homunculus, probe: Probe) -> None:
        super().__init__(homunculus)
        self._probe = probe

    async def _timed(self, work: Callable[[], Awaitable[None]]) -> None:
        calls = self._probe.count_calls
        wall, cpu = time.perf_counter(), time.process_time()
        await work()
        self._probe.round_boundary_s.append(time.perf_counter() - wall)
        self._probe.round_boundary_cpu_s.append(time.process_time() - cpu)
        self._probe.round_counts.append(self._probe.count_calls - calls)

    async def between_rounds(self, ctx: Any) -> None:
        await self._timed(lambda: super(TimedLifecycle, self).between_rounds(ctx))

    async def on_loop_exit(self, ctx: Any, stop_reason: Any) -> None:
        await self._timed(
            lambda: super(TimedLifecycle, self).on_loop_exit(ctx, stop_reason)
        )


def _scripted_blocks(
    n_blocks: int, n_rounds: int
) -> tuple[list[IRBlock], list[IRSemanticBlock]]:
    """Tool-heavy blocks: big results that collapse, small ones that don't."""
    context: list[IRBlock] = []
    semantic: list[IRSemanticBlock] = []
    for idx in range(n_blocks):
        start = len(context)
        context.append(IRUserTextBlock(text=f"Ask {idx}. " + WORDS * 6, origin="human"))
        for r in range(n_rounds):
            call_id = f"toolu_{idx}_{r}"
            context += [
                IRAssistantTextBlock(text=f"Step {r}. " + WORDS * 12),
                IRToolCallBlock(
                    call_id=call_id,
                    tool="Bash",
                    input={"command": f"grep -rn {idx} src/{r}", "timeout": 30000},
                ),
                IRToolResultBlock(
                    call_id=call_id,
                    tool="Bash",
                    content=[IRToolTextBlock(text=WORDS * (100 if r % 2 else 40))],
                ),
            ]
        context.append(IRAssistantTextBlock(text="Done. " + WORDS * 10))
        toks = IRTokenRangeCount(tokens=24_000, method="api", exact=True)
        semantic.append(
            IRSemanticBlock(
                id=f"block_{idx}",
                idx=idx,
                title=f"Block {idx}",
                range=IRSemanticBlockRange(
                    id=f"range_{idx}",
                    title=f"Block {idx}",
                    start_block=start,
                    end_block=len(context) - 1,
                    completed=True,
                ),
                toks=toks,
                full_toks=toks,
                available_modes=["full", "summary"],
                artifacts=[
                    IRSemanticBlockSummary(
                        id=f"summary_{idx}",
                        headline=f"Summary {idx}",
                        text=WORDS * 8,
                        facets=[],
                        open_thread=None,
                        toks=IRTokenRangeCount(tokens=400, method="api", exact=True),
                    )
                ],
            )
        )
    return context, semantic


def _write_scripted_session(
    recorder: Recorder, n_blocks: int, n_rounds: int
) -> list[IRBlock]:
    context, semantic = _scripted_blocks(n_blocks, n_rounds)
    recorder.write_session_record(skill_catalog=IRSkillCatalog())
    recorder.start_turn("turn_1", context)
    recorder.detect_blocks(
        BlockDetectorResult(completed=[b.range for b in semantic], still_buffered=[])
    )
    for block in semantic:
        recorder.write_semantic_block(block)
        for artifact in block.artifacts:
            recorder.write_block_artifact(artifact, block.id)
    recorder.end_turn()
    return context


async def _run(args: argparse.Namespace, workdir: Path) -> dict[str, Any]:
    config = SpellbookConfig(cwd=workdir, sleep_enabled=True, model=MODEL)
    transcript = workdir / "transcript.jsonl"
    recorder = Recorder(config, transcript, "session_profile", DEFAULT_TOOL_REGISTRY)
    scripted: list[IRBlock] = []
    if args.transcript is None:
        scripted = _write_scripted_session(recorder, args.blocks, args.tool_rounds)
    else:
        shutil.copy2(args.transcript, transcript)
        blobs = args.transcript.parent / "blobs"
        if blobs.is_dir():
            shutil.copytree(blobs, workdir / "blobs")
    rehydrated = Rehydrator(transcript).run()
    recorder.start_turn("turn_profile", [])

    probe = Probe()
    transform = sdk_messages.async_maybe_transform

    async def timed_transform(*a: Any, **k: Any) -> Any:
        started = time.perf_counter()
        try:
            return await transform(*a, **k)
        finally:
            probe.transform_s += time.perf_counter() - started

    cast(Any, sdk_messages).async_maybe_transform = timed_transform

    tokens = config.hom_config.soft_threshold + (-200_000 if args.calm else 20_000)
    backend = AnthropicBackend(
        client=anthropic.AsyncAnthropic(
            api_key="stub",
            http_client=httpx.AsyncClient(
                transport=StubTransport(
                    probe,
                    rounds=args.rounds,
                    count_ms=args.count_ms,
                    deltas=args.deltas,
                    tokens=tokens,
                )
            ),
        )
    )
    builder = RequestSurfaceBuilder(
        model=MODEL, system_provider=lambda: "", tool_schemas=[], backend=backend
    )
    footers = FooterController(inbound_queue=InboundMessageQueue(), recorder=recorder)
    homunculus = Homunculus(
        config=config.hom_config,
        footer_c=footers,
        recorder=recorder,
        token_counter=backend.build_token_counter(config, builder),
        nursery=Nursery(config=config),
        fork_runner=cast(ForkRunner, object()),
        enable_block_detection=False,
        sleep_enabled=True,
    )
    await homunculus.rehydrate(rehydrated)
    if scripted:
        # Age the big results out exactly as live turns would.
        await homunculus.integrate_execution(
            IRExecution(
                blocks=[b for b in scripted if isinstance(b, IRToolResultBlock)]
            )
        )
        for _ in range(4):
            homunculus.tick_end_turn_ttls()

    blocks = await homunculus.render_context([])
    probe.count_calls, probe.transform_s = 0, 0.0
    wall, cpu = time.perf_counter(), time.process_time()
    await run_loop(
        generator=Generator(backend=backend, config=config, surface_builder=builder),
        executor=cast(Executor, StubExecutor()),
        lifecycle=TimedLifecycle(homunculus, probe),
        initial_blocks=blocks,
        cancel_token=CancelToken(),
    )
    total_wall, total_cpu = time.perf_counter() - wall, time.process_time() - cpu
    loop_counts, loop_transform = probe.count_calls, probe.transform_s

    plan = await homunculus.plan_sleep_frontier()
    seen = {
        "footers": [f.text for f in footers.collect_and_drain()],
        "plan": repr(plan),
        "gauge": homunculus._gas_gauge.input_tokens,  # noqa: SLF001 - read-only probe
    }
    steady = slice(1, None)
    return {
        "spellbook": str(Path(spellbook.__file__).parent),
        "context_blocks": len(blocks),
        "semantic_blocks": len(rehydrated.semantic_blocks),
        "rounds": args.rounds,
        "count_latency_ms": args.count_ms,
        "count_round_trips": loop_counts,
        "count_round_trips_by_round": probe.round_counts,
        "transform_ms": round(loop_transform * 1000, 1),
        "loop_wall_ms": round(total_wall * 1000, 1),
        "loop_cpu_ms": round(total_cpu * 1000, 1),
        "transform_share_of_cpu": round(loop_transform / total_cpu, 4),
        "boundary_first_ms": round(probe.round_boundary_s[0] * 1000, 1),
        "boundary_steady_median_ms": round(
            statistics.median(probe.round_boundary_s[steady]) * 1000, 1
        ),
        "boundary_steady_cpu_median_ms": round(
            statistics.median(probe.round_boundary_cpu_s[steady]) * 1000, 1
        ),
        "sleep_relief_tokens": plan.tokens_freed,
        "footers_seen": len(seen["footers"]),
        "outputs": hashlib.sha256(
            json.dumps(seen, sort_keys=True, default=str).encode()
        ).hexdigest()[:16],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--transcript", type=Path)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--blocks", type=int, default=30)
    parser.add_argument("--tool-rounds", type=int, default=20)
    parser.add_argument("--deltas", type=int, default=300)
    parser.add_argument("--count-ms", type=float, default=80.0)
    parser.add_argument("--calm", action="store_true", help="stay below soft threshold")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="spellbook-profile-") as tmp:
        print(json.dumps(asyncio.run(_run(args, Path(tmp))), indent=2))


if __name__ == "__main__":
    main()

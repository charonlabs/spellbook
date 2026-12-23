"""Record exactly what a session does, so two source trees can be compared.

Built for refactors that must not change behavior: run ``capture`` under each
tree, then ``compare`` the two outputs byte for byte.

    # 1. Copy a live transcript. Endpoints in its config are blanked, so the
    #    replay can never act as the entity it came from.
    python scripts/wiring_replay.py snapshot ~/.chorus/.../transcript.jsonl SNAP

    # 2. Capture each tree. WORK must be the same path both times, because
    #    paths end up inside records.
    PYTHONPATH=OLD PYTHONHASHSEED=0 python scripts/wiring_replay.py \\
        capture OUT_OLD --work WORK --transcript meta=SNAP
    PYTHONPATH=NEW PYTHONHASHSEED=0 python scripts/wiring_replay.py \\
        capture OUT_NEW --work WORK --transcript meta=SNAP

    # 3. Compare.
    python scripts/wiring_replay.py compare OUT_OLD OUT_NEW

Scenarios:

- ``synthetic``: a scripted session that reaches every lifecycle hook
- ``crash``: a provider error that kills the session mid-round
- ``resume:<name>``: rehydrate a real transcript, render it, and keep living on it
- ``relive:<name>``: feed real history through the full loop into a new session

Everything runs for real except the model stream, tool side effects, sockets,
uuids, and the clock. Uuids and the clock are counters: one extra, missing, or
reordered call changes every value after it. For each scenario the capture keeps
the transcript, every fork transcript, every app event in publish order, and a
hash of every request surface.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as datetime_module
import filecmp
import hashlib
import json
import os
import random
import shutil
import socket
import sys
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

RealDatetime = datetime_module.datetime
ROUND_HOOKS = (
    "before_round",
    "on_stream_event",
    "after_generate",
    "after_execute",
    "between_rounds",
    "on_loop_exit",
)
SESSION_HOOKS = (
    "on_enter_idle",
    "on_exit_idle",
    "on_turn_started",
    "on_turn_ended",
    "on_enter_dreaming",
    "on_exit_dreaming",
    "on_system_response",
    "on_shutdown",
)
ENDPOINT_FIELDS = (
    "minecraft_url",
    "chorus_url",
    "body_url",
    "provider_url",
    "provider_auth_url",
    "base_url",
)


class Counters:
    """Deterministic replacements for uuid4 and the clock."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.uuids = 0
        self.now = RealDatetime(2030, 1, 1, 15, tzinfo=datetime_module.timezone.utc)

    def uuid4(self) -> uuid.UUID:
        self.uuids += 1
        return uuid.UUID(int=self.uuids, version=4)

    def tick(self) -> datetime_module.datetime:
        self.now += datetime_module.timedelta(milliseconds=1)
        return self.now

    def advance(self, **delta: float) -> None:
        self.now += datetime_module.timedelta(**delta)


COUNTERS = Counters()


class _DatetimeMeta(type):
    def __instancecheck__(cls, instance: object) -> bool:
        return isinstance(instance, RealDatetime)


class CountingDatetime(RealDatetime, metaclass=_DatetimeMeta):
    @classmethod
    def now(cls, tz: datetime_module.tzinfo | None = None) -> RealDatetime:
        current = COUNTERS.tick()
        return current.astimezone(tz) if tz else current.replace(tzinfo=None)


def _no_network(*args: Any, **kwargs: Any) -> None:
    raise RuntimeError("wiring_replay blocks all network access")


def install_determinism() -> None:
    """Must run before spellbook is imported: modules bind uuid4 by name."""
    assert not any(m.startswith("spellbook") for m in sys.modules)
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("Run with PYTHONHASHSEED=0: configs contain sets.")
    setattr(uuid, "uuid4", COUNTERS.uuid4)
    setattr(socket.socket, "connect", _no_network)
    setattr(socket.socket, "connect_ex", _no_network)
    random.seed(0)
    os.environ["ANTHROPIC_API_KEY"] = "not-a-key"
    os.environ.pop("SPELLTRACE", None)


def freeze_clock() -> None:
    for name, module in list(sys.modules.items()):
        if name.startswith("spellbook") and (
            getattr(module, "datetime", None) is RealDatetime
        ):
            setattr(module, "datetime", CountingDatetime)


# Capture


class Capture:
    """What one scenario did."""

    def __init__(self, out: Path) -> None:
        self.out = out
        self.out.mkdir(parents=True)
        self.surfaces: list[str] = []
        self.events: list[str] = []
        self.hooks: Counter[str] = Counter()

    def surface(self, session_type: str, surface: Any) -> None:
        body = json.dumps(
            {
                "system": surface.system,
                "tools": surface.tools,
                "messages": surface.messages,
                "context_management": surface.context_management,
            },
            sort_keys=True,
            default=str,
        ).encode()
        digest = hashlib.sha256(body).hexdigest()
        self.surfaces.append(f"{session_type} {len(body)} {digest}")

    def finish(self, workdir: Path) -> dict[str, Any]:
        self.write("surfaces.txt", self.surfaces)
        self.write("events.jsonl", self.events)
        shutil.copy(workdir / "transcript.jsonl", self.out / "transcript.jsonl")
        forks = [p for p in sorted(workdir.rglob("forks/**/*.jsonl")) if p.is_file()]
        for path in forks:
            target = self.out / path.relative_to(workdir)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(path, target)
        kinds = Counter(
            json.loads(line)["ir"]
            for line in (workdir / "transcript.jsonl").read_text().splitlines()
            if line.strip()
        )
        return {
            "hooks_fired": dict(self.hooks),
            "surfaces": len(self.surfaces),
            "events": len(self.events),
            "event_kinds": dict(
                Counter(json.loads(e).get("kind", "?") for e in self.events)
            ),
            "forks": len(forks),
            "record_kinds": dict(kinds),
        }

    def write(self, name: str, lines: Iterable[str]) -> None:
        (self.out / name).write_text("".join(line + "\n" for line in lines))


# Scripted model and tools


class Script:
    """What the model and its tools will do, in order."""

    def __init__(self, capture: Capture) -> None:
        self.capture = capture
        self.generations: list[Any] = []
        self.executions: list[Any] = []
        self.on_execute: list[Callable[[], Any] | None] = []
        self.fork_config: Any = None
        self.on_stream: Callable[[], None] | None = None


class ScriptedStream:
    def __init__(self, generation: Any, script: Script | None) -> None:
        from spellbook.ir_types import (
            IRStreamTextDeltaEvent,
            IRStreamTextEndEvent,
            IRStreamTextStartEvent,
        )

        self._generation = generation
        self._script = script
        self._events = [
            IRStreamTextStartEvent(),
            IRStreamTextDeltaEvent(text="..."),
            IRStreamTextEndEvent(),
        ]

    async def __aenter__(self) -> ScriptedStream:
        if isinstance(self._generation, Exception):
            raise self._generation
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def __aiter__(self) -> ScriptedStream:
        return self

    async def __anext__(self) -> Any:
        await asyncio.sleep(0)
        if self._script is not None and self._script.on_stream is not None:
            hook, self._script.on_stream = self._script.on_stream, None
            hook()
        if not self._events:
            raise StopAsyncIteration
        return self._events.pop(0)

    async def get_final_response(self) -> Any:
        return self._generation

    def get_current_response(self, *, stop_reason: Any) -> Any:
        # Real backends drop partial tool calls from a cancelled generation.
        kept = [b for b in self._generation.blocks if not hasattr(b, "call_id")]
        return self._generation.model_copy(
            update={"stop_reason": stop_reason, "blocks": kept}
        )


class CharCounter:
    async def count_block_content(self, block: Any) -> int:
        return len(block.model_dump_json()) // 4

    async def count_blocks(self, blocks: list[Any]) -> int:
        return sum(len(b.model_dump_json()) for b in blocks) // 4

    async def count_frame(self) -> int:
        return 1000

    async def count_surface(self, surface: Any) -> int:
        return len(json.dumps(surface.messages, default=str)) // 4


def install_script(script: Script) -> None:
    """Route model streams through ``script`` and keep real surface building."""
    from spellbook import session_manager
    from spellbook.backends import build_backend
    from spellbook.fork import ForkRunner

    real_run_fork = _original(ForkRunner, "run_fork")

    async def run_fork(self: Any, fork_config: Any) -> Any:
        script.fork_config = fork_config
        return await real_run_fork(self, fork_config)

    setattr(ForkRunner, "run_fork", run_fork)

    def scripted_backend(config: Any) -> Any:
        backend: Any = build_backend(config)
        kind = config.session_type
        queue = (
            script.generations if kind == "main" else fork_script(script.fork_config)
        )
        build_surface = backend.build_request_surface

        def build_request_surface(**kwargs: Any) -> Any:
            surface = build_surface(**kwargs)
            script.capture.surface(kind, surface)
            return surface

        def stream(surface: Any, cancel_token: Any) -> ScriptedStream:
            generation = queue.pop(0)
            if getattr(generation, "usage", False) is None:
                generation = generation.model_copy(
                    update={"usage": measured_usage(surface)}
                )
            return ScriptedStream(generation, script if kind == "main" else None)

        backend.build_request_surface = build_request_surface
        backend.stream = stream
        backend.build_token_counter = lambda **_: CharCounter()
        return backend

    setattr(session_manager, "build_backend", scripted_backend)


_ORIGINALS: dict[tuple[type, str], Any] = {}


def _original(cls: type, name: str) -> Any:
    return _ORIGINALS.setdefault((cls, name), getattr(cls, name))


def measured_usage(surface: Any) -> Any:
    from spellbook.ir_types import IRUsage

    size = len(json.dumps(surface.messages, default=str))
    return IRUsage(input_tokens=size // 4, output_tokens=50)


def generation(blocks: Sequence[Any], stop: Any = "end_turn", **kw: Any) -> Any:
    """``usage`` left unset is measured from the surface; pass ``usage=`` to pin it."""
    from spellbook.ir_types import IRGeneration

    return IRGeneration(
        model="scripted",
        blocks=list(blocks),
        stop_reason=stop,
        usage=kw.pop("usage", None),
        **kw,
    )


def text(value: str) -> Any:
    from spellbook.ir_types import IRAssistantTextBlock

    return IRAssistantTextBlock(text=value, origin="model")


def call(tool: str, call_id: str, **tool_input: Any) -> Any:
    from spellbook.ir_types import IRToolCallBlock

    return IRToolCallBlock(origin="model", call_id=call_id, tool=tool, input=tool_input)


def fork_script(config: Any) -> list[Any]:
    """Detector: finish the oldest buffered block, propose the rest. Summarizer:
    summarize."""
    if config.type == "block_summarizer":
        steps = [
            call(
                "Summarize",
                "sum_1",
                headline="A headline",
                summary="What happened, plainly.",
                facets=[],
            )
        ]
    else:
        buffered = config.semantic_block_buffer
        start = config.context_block_start_id
        last = start + len(config.context_block_buffer) - 1
        steps = [
            call("CompleteBlock", f"done_{i}", existing_title=block.title)
            for i, block in enumerate(buffered)
        ]
        if not buffered or buffered[-1].end_block < last:
            steps.append(
                call("ProposeBlock", "propose", title=f"Through {last}", end_block=last)
            )
    return [
        generation(steps, "tool_use"),
        generation([text("done")]),
        generation([text("done")]),
    ]


# Driving a session


class Driver:
    def __init__(self, workdir: Path, config: Any, script: Script) -> None:
        from spellbook.app.runtime import CoreAppRuntime

        self.script = script
        self.runtime = CoreAppRuntime(
            transcript_path=workdir / "transcript.jsonl", config=config
        )
        self._events = self.runtime.bus.subscribe()

    @property
    def session(self) -> Any:
        session = self.runtime.session
        assert session is not None
        return session

    async def start(self) -> None:
        # Unbounded: a stale-subscriber disconnect would hide events.
        self._events.queue = asyncio.Queue()
        await self.runtime.startup()
        scheduler = self.runtime._hearth_scheduler
        if scheduler is not None:
            scheduler.cancel()  # ticked by hand, so wall time can't matter
        self.count_hooks()
        executor = self.session.executor
        real_run = executor.run

        async def run(calls: Any, cancel_token: Any) -> Any:
            script = self.script
            hook = script.on_execute.pop(0) if script.on_execute else None
            if hook is not None:
                await hook()
            if script.executions:
                execution = script.executions.pop(0)
                if execution is not None:
                    return execution
            return await real_run(calls, cancel_token)

        executor.run = run

    def count_hooks(self) -> None:
        """Count fired hooks, so a scenario can show what it actually reached."""
        fired = self.script.capture.hooks

        def counted(name: str, fire: Any) -> Any:
            def call_through(*args: Any, **kwargs: Any) -> Any:
                fired[name] += 1
                return fire(*args, **kwargs)

            return call_through

        for name in ROUND_HOOKS:
            lifecycle = self.session.round_lifecycle
            setattr(lifecycle, name, counted(name, getattr(lifecycle, name)))
        for name in SESSION_HOOKS:
            lifecycle = self.session.session_lifecycle
            setattr(lifecycle, name, counted(name, getattr(lifecycle, name)))

    async def settle(self, extra: int = 0) -> None:
        while (
            self.session.state != "idle"
            or self.session.inbound_queue.has_pending_turn()
        ):
            if not self.runtime.running:
                await self.runtime.shutdown()  # raises what killed the session
                raise RuntimeError("the session stopped early")
            await asyncio.sleep(0)
        for _ in range(extra):
            await asyncio.sleep(0)
        self.drain()

    def drain(self) -> None:
        while not self._events.queue.empty():
            event: Any = self._events.queue.get_nowait()
            if hasattr(event, "model_dump_json"):
                self.script.capture.events.append(event.model_dump_json())

    async def say(self, message: str, delivery: Any = "turn", **metadata: Any) -> None:
        from spellbook.ir_types import IRInboundMessage, IRUserTextBlock

        await self.runtime.submit_message(
            IRInboundMessage(
                blocks=[IRUserTextBlock(text=message, origin="human")],
                delivery=delivery,
                source_metadata=metadata,
            )
        )

    async def finish(self, workdir: Path) -> dict[str, Any]:
        self.drain()
        await self.runtime.shutdown()
        self.drain()
        return self.script.capture.finish(workdir)


def big_result(call_id: str, tool: str = "Bash", chars: int = 9000) -> Any:
    from spellbook.ir_types import IRExecution, IRToolResultBlock, IRToolTextBlock

    return IRExecution(
        blocks=[
            IRToolResultBlock(
                call_id=call_id, tool=tool, content=[IRToolTextBlock(text="x" * chars)]
            )
        ]
    )


async def keep_living(driver: Driver, *, turns: int, prefix: str) -> None:
    """Ordinary turns: big tool results that expire, footers, injections, cancels,
    slash commands, hearth crackles, memory tools."""
    script = driver.script

    async def inject() -> None:
        await driver.say("one more thing", delivery="inject", source="imessage")

    async def conduit() -> None:
        await driver.runtime.handle_conduit(
            conduit_type="notification", source="friend", content="hello from a friend"
        )

    for turn in range(turns):
        tag = f"{prefix}_{turn}"
        rounds: list[tuple[Any, Any, Any]] = [
            (call("Bash", f"{tag}_a", command="big"), big_result(f"{tag}_a"), None),
            (call("Reflect", f"{tag}_b"), None, inject if turn % 3 == 0 else None),
            (
                call("Configure", f"{tag}_c", key="ttl_turns", value=turn % 3),
                None,
                conduit if turn % 4 == 1 else None,
            ),
        ]
        if turn % 5 == 2:
            rounds.append((call("Forget", f"{tag}_d", block_idx=turn // 5), None, None))
        if turn % 5 == 3:
            rounds.append(
                (call("Pin", f"{tag}_e", block_idx=0, reason="r"), None, None)
            )
        if turn % 6 == 4:
            rounds.append(
                (call("Sleep", f"{tag}_f", dry_run=turn % 12 == 4), None, None)
            )
        for step, execution, hook in rounds:
            script.generations.append(generation([text("working"), step], "tool_use"))
            script.executions.append(execution)
            script.on_execute.append(hook)
        script.generations.append(generation([text(f"answer {turn} " + "y" * 400)]))
        if turn % 7 == 5:
            # Interrupt from inside the first round's stream.
            script.on_stream = lambda: driver.session.interrupt()
        await driver.say(
            f"question {turn} " + "z" * 200,
            source="web" if turn % 2 else "terminal",
        )
        await driver.settle(extra=0 if turn % 2 else 200)
        script.generations.clear()
        script.executions.clear()
        script.on_execute.clear()
        if turn == 1:
            await driver.say("/debug on")
        if turn == turns - 3:
            await driver.say("/debug off")
        if turn % 4 == 3:
            await driver.say("/status")
            COUNTERS.advance(hours=2)
            script.generations.append(generation([text("a quiet moment")]))
            scheduler = driver.runtime._hearth_scheduler
            if scheduler is not None:
                await scheduler.tick()
            await asyncio.sleep(0)
            await driver.settle()
            script.generations.clear()


# Scenarios


async def synthetic(workdir: Path, script: Script) -> dict[str, Any]:
    from spellbook.config import HomunculusConfig, SpellbookConfig
    from spellbook.ir_types import IRContextEdit, IRUsage

    skill = workdir / "skills-root" / ".skills" / "skills" / "compose" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: compose\ndescription: Prose.\n---\n\nBe crisp.\n")
    config = SpellbookConfig(
        model="claude-opus-4-6",
        cwd=workdir / "skills-root",
        skill_discovery_dirs=[".skills"],
        system_prompt="You are a test.",
        sleep_enabled=True,
        hearth_enabled=True,
        hom_config=HomunculusConfig(
            soft_threshold=20_000,
            medium_threshold=26_000,
            hard_threshold=32_000,
            max_tokens=40_000,
            detect_interval=12,
            tool_result_ttl_turns=1,
            tool_result_ttl_char_threshold=1000,
        ),
    )
    driver = Driver(workdir, config, script)
    await driver.start()
    await keep_living(driver, turns=20, prefix="early")

    # A skill changes, a message arrives, and a clock footer comes due, all before
    # the same round.
    async def edit_skill_and_inject() -> None:
        skill.write_text("---\nname: compose\ndescription: Better.\n---\n\nCrisper.\n")
        COUNTERS.advance(hours=1)
        await driver.say("did you see the skill?", delivery="inject", source="web")

    script.generations += [
        generation([call("Reflect", "skill_edit")], "tool_use"),
        generation([text("I did")]),
    ]
    script.on_execute.append(edit_skill_and_inject)
    await driver.say("editing a skill")
    await driver.settle(extra=200)
    # The provider clears results on its side while the gas gauge moves to a new
    # reading, so both queue a footer at once. Then pressure forces a Sleep.
    script.generations.append(
        generation(
            [text("cleared")],
            context_edits=[
                IRContextEdit(type="clear_tool_uses_20250919", cleared_tool_uses=3)
            ],
            usage=IRUsage(input_tokens=50_500, output_tokens=9),
        )
    )
    await driver.say("server clearing")
    await driver.settle(extra=200)
    for tokens in (36_500, 39_500):
        script.generations.append(
            generation(
                [text("full")], usage=IRUsage(input_tokens=tokens, output_tokens=9)
            )
        )
        await driver.say(f"{tokens} tokens in")
        await driver.settle(extra=200)
    await keep_living(driver, turns=20, prefix="late")
    return await driver.finish(workdir)


async def crash(workdir: Path, script: Script) -> dict[str, Any]:
    from spellbook.config import SpellbookConfig

    driver = Driver(workdir, SpellbookConfig(cwd=workdir, system_prompt="t"), script)
    await driver.start()
    script.generations += [
        generation([text("hm"), call("Reflect", "c1")], "tool_use"),
        ValueError("provider exploded"),
    ]
    await driver.say("go")
    while driver.runtime.running:
        await asyncio.sleep(0)
    with suppress(ValueError):  # shutdown re-raises what killed the session
        await driver.runtime.shutdown()
    driver.drain()
    return script.capture.finish(workdir)


async def resume(workdir: Path, script: Script) -> dict[str, Any]:
    driver = Driver(workdir, None, script)
    await driver.start()
    await keep_living(driver, turns=24, prefix="resumed")
    return await driver.finish(workdir)


async def relive(workdir: Path, script: Script, *, turns: int) -> dict[str, Any]:
    """The opening ``turns`` turns of a real transcript, as if happening now."""
    from spellbook.config import HomunculusConfig
    from spellbook.image_blobs import hydrate_image_blobs_in_block
    from spellbook.ir_types import (
        IRBlockRecord,
        IRExecution,
        IRInboundMessage,
        IRToolCallBlock,
        IRToolResultBlock,
        IRUserTextBlock,
    )
    from spellbook.rehydrator import Rehydrator

    source = workdir / "source" / "transcript.jsonl"
    source.parent.mkdir()
    (workdir / "transcript.jsonl").rename(source)
    for name in ("blobs", "tool-outputs", "tool_outputs"):
        if (workdir / name).is_dir():
            (source.parent / name).symlink_to(workdir / name)
    history = Rehydrator(source).run()
    by_turn: dict[int, list[Any]] = {}
    for record in history.records:
        if isinstance(record, IRBlockRecord):
            block = hydrate_image_blobs_in_block(record.event, source)
            by_turn.setdefault(record.turn, []).append(block)
    config = history.config.model_copy(
        update={
            "hom_config": HomunculusConfig(
                soft_threshold=60_000,
                medium_threshold=80_000,
                hard_threshold=95_000,
                max_tokens=110_000,
                detect_interval=60,
                tool_result_ttl_turns=3,
                tool_result_ttl_char_threshold=2000,
            )
        }
    )
    driver = Driver(workdir, config, script)
    await driver.start()
    for turn in sorted(by_turn)[:turns]:
        inbound: list[Any] = []
        rounds: list[tuple[list[Any], list[Any]]] = []
        injected: dict[int, list[Any]] = {}
        for block in by_turn[turn]:
            if isinstance(block, IRToolResultBlock):
                if rounds:
                    rounds[-1][1].append(block)
            elif getattr(block, "origin", None) == "model":
                if not rounds or rounds[-1][1]:
                    rounds.append(([], []))
                rounds[-1][0].append(block)
            elif isinstance(block, IRUserTextBlock):
                if rounds:
                    injected.setdefault(len(rounds) - 1, []).append(block)
                else:
                    inbound.append(block)
        if not inbound or not rounds:
            continue

        def injector(blocks: list[Any]) -> Callable[[], Any]:
            async def inject() -> None:
                await driver.runtime.submit_message(
                    IRInboundMessage(blocks=blocks, delivery="inject")
                )

            return inject

        for index, (produced, results) in enumerate(rounds):
            calls = {b.call_id for b in produced if isinstance(b, IRToolCallBlock)}
            results = [r for r in results if r.call_id in calls]
            if calls and len(results) == len(calls) and index < len(rounds) - 1:
                script.generations.append(generation(produced, "tool_use"))
                script.executions.append(IRExecution(blocks=results))
                extra = injected.get(index)
                script.on_execute.append(injector(extra) if extra else None)
            else:
                kept = [b for b in produced if not isinstance(b, IRToolCallBlock)]
                script.generations.append(generation(kept or [text("...")]))
                break
        await driver.runtime.submit_message(
            IRInboundMessage(blocks=inbound, delivery="turn")
        )
        COUNTERS.advance(minutes=turn % 90)
        await driver.settle(extra=turn % 40)
        script.generations.clear()
        script.executions.clear()
        script.on_execute.clear()
    return await driver.finish(workdir)


def capture(out: Path, work: Path, transcripts: list[str], turns: int) -> None:
    install_determinism()
    import spellbook
    import spellbook.app.runtime  # noqa: F401
    import spellbook.tools.sleep  # noqa: F401

    freeze_clock()
    print(f"spellbook from {spellbook.__path__[0]}")
    if out.exists():
        shutil.rmtree(out)

    def run(
        name: str, scenario: Callable[..., Any], source: Path | None = None
    ) -> None:
        if work.exists():
            shutil.rmtree(work)
        if source is not None:
            shutil.copytree(source, work)
        else:
            work.mkdir(parents=True)
        COUNTERS.reset()
        script = Script(Capture(out / name.replace(":", "_")))
        install_script(script)
        kwargs = {"turns": turns} if scenario is relive else {}
        summary = asyncio.run(scenario(work, script, **kwargs))
        summary["uuids_drawn"] = COUNTERS.uuids
        summary["clock"] = COUNTERS.now.isoformat()
        (out / f"{name.replace(':', '_')}.json").write_text(
            json.dumps(summary, indent=1, sort_keys=True)
        )
        print(name, json.dumps(summary, sort_keys=True))

    run("synthetic", synthetic)
    run("crash", crash)
    for item in transcripts:
        name, _, path = item.partition("=")
        run(f"resume:{name}", resume, Path(path))
        run(f"relive:{name}", relive, Path(path))
    shutil.rmtree(work)
    (out / "COMPLETE").touch()


def snapshot(transcript: Path, out: Path) -> None:
    out.mkdir(parents=True)
    raw = transcript.read_bytes()
    lines = raw[: raw.rindex(b"\n") + 1].decode().splitlines()
    kept: list[str] = []
    for line in lines:
        if '"minecraft_url"' in line or '"python_enabled"' in line:
            record = json.loads(line)
            for target in (record.get("config"), record.get("updates")):
                if isinstance(target, dict):
                    for field in ENDPOINT_FIELDS:
                        if field in target:
                            target[field] = None
                    if "python_enabled" in target:
                        target["python_enabled"] = False
            line = json.dumps(record)
        kept.append(line)
    (out / "transcript.jsonl").write_text("\n".join(kept) + "\n")
    for name in ("blobs", "tool-outputs", "tool_outputs"):
        if (transcript.parent / name).is_dir():
            shutil.copytree(transcript.parent / name, out / name)


def compare(left: Path, right: Path) -> int:
    for side in (left, right):
        if not (side / "COMPLETE").is_file():
            raise SystemExit(f"{side} is not a finished capture")
    names = sorted(
        {p.relative_to(left) for p in left.rglob("*") if p.is_file()}
        | {p.relative_to(right) for p in right.rglob("*") if p.is_file()}
    )
    different = [
        name
        for name in names
        if not (left / name).is_file()
        or not (right / name).is_file()
        or not filecmp.cmp(left / name, right / name, shallow=False)
    ]
    for name in different:
        print(f"DIFFERS {name}")
    print(f"{len(names) - len(different)}/{len(names)} files byte-identical")
    return 1 if different or not names else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    snap = commands.add_parser("snapshot")
    snap.add_argument("transcript", type=Path)
    snap.add_argument("out", type=Path)
    cap = commands.add_parser("capture")
    cap.add_argument("out", type=Path)
    cap.add_argument("--work", type=Path, required=True)
    cap.add_argument("--transcript", action="append", default=[], metavar="NAME=SNAP")
    cap.add_argument("--turns", type=int, default=150, help="turns to relive")
    comp = commands.add_parser("compare")
    comp.add_argument("left", type=Path)
    comp.add_argument("right", type=Path)
    args = parser.parse_args()
    match args.command:
        case "snapshot":
            snapshot(args.transcript, args.out)
        case "capture":
            capture(args.out, args.work, args.transcript, args.turns)
        case "compare":
            return compare(args.left, args.right)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

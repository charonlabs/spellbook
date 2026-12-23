"""HookBus delivery, and the firing order of a real session."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, cast, get_args

import pytest

from spellbook.app.runtime import CoreAppRuntime
from spellbook.cancel_token import CancelToken
from spellbook.config import SpellbookConfig
from spellbook.homunculus import Homunculus
from spellbook.homunculus.homunculus import HomunculusRoundLifecycle
from spellbook.hookbus import (
    AfterExecute,
    AfterGenerate,
    BeforeRound,
    BetweenRounds,
    HookBus,
    HookEvent,
    OnEnterDreaming,
    OnEnterIdle,
    OnExitDreaming,
    OnExitIdle,
    OnLoopExit,
    OnShutdown,
    OnStreamEvent,
    OnSystemResponse,
    OnTurnEnded,
    OnTurnStarted,
    RoundEvent,
    SessionEvent,
)
from spellbook.ir_types import IRExecution, IRGeneration, IRUsage
from spellbook.round_lifecycle import (
    CompositeRoundLifecycle,
    RoundContext,
    RoundLifecycle,
)
from spellbook.session_lifecycle import CompositeSessionLifecycle, SessionLifecycle


def _round_ctx() -> RoundContext:
    return RoundContext(
        blocks=[], blocks_this_round=[], round_number=1, cancel_token=CancelToken()
    )


def _recorder(calls: list[str], name: str) -> Any:
    async def handler(event: Any) -> None:
        calls.append(name)

    return handler


class TestDelivery:
    @pytest.mark.asyncio
    async def test_handlers_run_one_at_a_time_in_subscription_order(self) -> None:
        calls: list[str] = []
        bus = HookBus()

        async def slow(event: BetweenRounds) -> None:
            calls.append("slow starts")
            await asyncio.sleep(0)
            calls.append("slow ends")

        bus.subscribe(BetweenRounds, slow, name="slow")
        bus.subscribe(BeforeRound, _recorder(calls, "other event"), name="other")
        bus.subscribe(BetweenRounds, _recorder(calls, "fast"), name="fast")

        await bus.between_rounds(_round_ctx())

        assert calls == ["slow starts", "slow ends", "fast"]

    @pytest.mark.asyncio
    async def test_a_raising_handler_stops_the_rest_and_reaches_the_caller(
        self,
    ) -> None:
        calls: list[str] = []
        bus = HookBus()

        async def broken(event: BeforeRound) -> None:
            raise RuntimeError("disk full")

        bus.subscribe(BeforeRound, broken, name="broken")
        bus.subscribe(BeforeRound, _recorder(calls, "after"), name="after")

        with pytest.raises(RuntimeError, match="disk full"):
            await bus.before_round(_round_ctx())
        assert calls == []

    @pytest.mark.asyncio
    async def test_unsubscribing_mid_event_takes_effect_from_the_next_one(self) -> None:
        calls: list[str] = []
        bus = HookBus()

        async def drop_second(event: BeforeRound) -> None:
            calls.append("first")
            if second in bus.subscriptions:
                bus.unsubscribe(second)

        bus.subscribe(BeforeRound, drop_second, name="first")
        second = bus.subscribe(BeforeRound, _recorder(calls, "second"), name="second")

        await bus.before_round(_round_ctx())
        await bus.before_round(_round_ctx())

        assert calls == ["first", "second", "first"]

    def test_unsubscribing_something_not_on_the_bus_raises(self) -> None:
        subscription = HookBus().subscribe(BeforeRound, _recorder([], "x"), name="x")
        with pytest.raises(ValueError, match="x is not subscribed"):
            HookBus().unsubscribe(subscription)


# Each event, the hook that fires it, and that hook's arguments. The arguments
# are opaque to the bus, so plain markers are enough to prove they arrive.
FIRINGS: list[tuple[type[HookEvent], str, tuple[Any, ...]]] = [
    (BeforeRound, "before_round", ("ctx",)),
    (OnStreamEvent, "on_stream_event", ("event",)),
    (AfterGenerate, "after_generate", ("ctx", "generation")),
    (AfterExecute, "after_execute", ("ctx", "execution")),
    (BetweenRounds, "between_rounds", ("ctx",)),
    (OnLoopExit, "on_loop_exit", ("ctx", "end_turn")),
    (OnEnterIdle, "on_enter_idle", ("ctx",)),
    (OnExitIdle, "on_exit_idle", ("ctx", "message")),
    (OnTurnStarted, "on_turn_started", ("ctx", "turn_id")),
    (OnTurnEnded, "on_turn_ended", ("ctx", "result", "turn_id")),
    (OnEnterDreaming, "on_enter_dreaming", ("ctx",)),
    (OnExitDreaming, "on_exit_dreaming", ("ctx", "completed")),
    (OnSystemResponse, "on_system_response", ("ctx", "response")),
    (OnShutdown, "on_shutdown", ("ctx",)),
]


class TestAttach:
    def test_firings_cover_every_event(self) -> None:
        assert {event for event, _, _ in FIRINGS} == {
            *get_args(RoundEvent),
            *get_args(SessionEvent),
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("event_type", "hook", "args"), FIRINGS)
    async def test_an_overridden_hook_gets_its_event_and_nothing_else(
        self, event_type: type[HookEvent], hook: str, args: tuple[Any, ...]
    ) -> None:
        received: list[tuple[Any, ...]] = []

        async def record(self: object, *hook_args: Any) -> None:
            received.append(hook_args)

        bus = HookBus()
        if event_type in get_args(RoundEvent):
            bus.attach_round(type("Listener", (RoundLifecycle,), {hook: record})())
        else:
            bus.attach_session(type("Listener", (SessionLifecycle,), {hook: record})())

        assert [(s.event_type, s.name) for s in bus.subscriptions] == [
            (event_type, "Listener")
        ]
        await getattr(bus, hook)(*args)
        assert received == [args]

    def test_composites_attach_their_members_in_place(self) -> None:
        async def ignore(self: object, ctx: object) -> None:
            return None

        def round_lifecycle(name: str) -> RoundLifecycle:
            return type(name, (RoundLifecycle,), {"before_round": ignore})()

        def session_lifecycle(name: str) -> SessionLifecycle:
            return type(name, (SessionLifecycle,), {"on_shutdown": ignore})()

        bus = HookBus()
        bus.attach_round(round_lifecycle("A"))
        bus.attach_round(
            CompositeRoundLifecycle(
                [
                    round_lifecycle("B"),
                    CompositeRoundLifecycle([round_lifecycle("C")]),
                ]
            )
        )
        bus.attach_round(round_lifecycle("D"))
        bus.attach_session(
            CompositeSessionLifecycle([session_lifecycle("E"), session_lifecycle("F")])
        )

        assert bus.subscribers(BeforeRound) == ("A", "B", "C", "D")
        assert bus.subscribers(OnShutdown) == ("E", "F")


class TestFiringOrder:
    @pytest.mark.asyncio
    async def test_app_session_matches_the_documented_map(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The table in hookbus.py."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
        runtime = CoreAppRuntime(
            transcript_path=tmp_path / "transcript.jsonl",
            config=SpellbookConfig(cwd=tmp_path, system_prompt="test"),
        )
        await runtime.startup()
        try:
            assert runtime.session is not None
            bus = runtime.session.round_lifecycle
            assert isinstance(bus, HookBus)
            assert runtime.session.session_lifecycle is bus
            order = {event.__name__: bus.subscribers(event) for event, _, _ in FIRINGS}
        finally:
            await runtime.shutdown()

        assert order == {
            "BeforeRound": (
                "MinecraftRoundLifecycle",
                "SkillManagerRoundLifecycle",
                "InboundInjectionRoundLifecycle",
                "TimekeeperRoundLifecycle",
                "FooterControllerRoundLifecycle",
            ),
            "OnStreamEvent": ("AppRoundLifecycle",),
            "AfterGenerate": (
                "MinecraftRoundLifecycle",
                "AppRoundLifecycle",
                "RecordingRoundLifecycle",
                "ContextHistoryRoundLifecycle",
                "GasGaugeRoundLifecycle",
                "ContextEditRoundLifecycle",
            ),
            "AfterExecute": (
                "AppRoundLifecycle",
                "RecordingRoundLifecycle",
                "ContextHistoryRoundLifecycle",
                "ToolResultTTLRoundLifecycle",
            ),
            "BetweenRounds": (
                "NurseryRoundLifecycle",
                "ToolResultTTLRoundLifecycle",
                "PlannerRoundLifecycle",
                "RerenderRoundLifecycle",
            ),
            "OnLoopExit": (
                "NurseryRoundLifecycle",
                "ToolResultTTLRoundLifecycle",
                "PlannerRoundLifecycle",
            ),
            "OnEnterIdle": ("TimekeeperSessionLifecycle", "AppEventSessionLifecycle"),
            "OnExitIdle": ("AppEventSessionLifecycle",),
            "OnTurnStarted": (
                "TimekeeperSessionLifecycle",
                "ActiveSurfaceSessionLifecycle",
                "AppEventSessionLifecycle",
            ),
            "OnTurnEnded": (
                "ActivityClockSessionLifecycle",
                "AppEventSessionLifecycle",
            ),
            "OnEnterDreaming": ("AppEventSessionLifecycle",),
            "OnExitDreaming": ("AppEventSessionLifecycle",),
            "OnSystemResponse": ("AppEventSessionLifecycle",),
            "OnShutdown": ("AppEventSessionLifecycle",),
        }

    @pytest.mark.asyncio
    async def test_direct_integration_runs_the_same_steps_as_the_subscribers(
        self,
    ) -> None:
        """``integrate_*`` and the round subscribers each state the order once.
        They must not drift apart."""

        class StepLog(Homunculus):
            def __init__(self) -> None:
                self.steps: list[str] = []

            async def integrate_context_blocks(self, blocks: Any, usage: Any = None):
                self.steps.append(f"history usage={usage is not None}")

            def observe_usage(self, generation: IRGeneration) -> None:
                self.steps.append("gas gauge")

            def observe_context_edits(self, generation: IRGeneration) -> None:
                self.steps.append("context edits")

            def observe_tool_results(self, execution: IRExecution) -> None:
                self.steps.append("ttl")

        generation = IRGeneration(
            model="m",
            blocks=[],
            stop_reason="end_turn",
            usage=IRUsage(input_tokens=1, output_tokens=1),
        )
        execution = IRExecution(blocks=[])

        direct = StepLog()
        await direct.integrate_generation(generation)
        await direct.integrate_execution(execution)

        subscribed = StepLog()
        bus = HookBus()
        bus.attach_round(HomunculusRoundLifecycle(cast(Homunculus, subscribed)))
        await bus.after_generate(_round_ctx(), generation)
        await bus.after_execute(_round_ctx(), execution)

        assert direct.steps == subscribed.steps
        assert direct.steps == [
            "history usage=True",
            "gas gauge",
            "context edits",
            "history usage=False",
            "ttl",
        ]

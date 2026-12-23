"""HookBus: one session's lifecycle events, and who hears them in what order.

Every session owns one bus. ``SessionManager.build()`` subscribes each
subsystem to it, and that sequence of subscriptions is the firing order: there
are no priorities and no other place where order is decided.

The bus has two sides:

- **Firing.** ``HookBus`` is a ``RoundLifecycle`` and a ``SessionLifecycle``.
  The loop, the generator, the session manager, and the debug emitter call
  those narrow interfaces and don't know a bus is behind them. Each call becomes
  one typed event.
- **Subscribing.** ``subscribe(EventType, handler, name=...)`` registers one
  handler. ``attach_round`` / ``attach_session`` subscribe every hook that a
  lifecycle object overrides, under its class name.

Important invariants:

- handlers for an event run one at a time, in subscription order, and the
  firing point waits for all of them
- a handler that raises stops the ones after it, and the error reaches the
  firing point. The bus never swallows errors: a recorder that failed must not
  be followed by a subsystem that assumes the record exists
- the bus adds no suspension points. Only a handler can yield to the event loop
- subscribing or unsubscribing during an event takes effect from the next event

Firing points, and what listens to them in a ``main`` session run by the app
server. Rows run left to right. Other profiles drop subscribers but never
reorder them.

========================  ====================================================
event                     fires, then subscribers in order
========================  ====================================================
``BeforeRound``           top of each round, before generate:
                          Minecraft, SkillManager, InboundInjection,
                          Timekeeper, FooterController
``OnStreamEvent``         each provider stream event: AppRound
``AfterGenerate``         generation added to ``ctx.blocks``, tools not yet
                          run: Minecraft, AppRound, Recording, ContextHistory
                          (appends blocks, triggers block detection),
                          GasGauge, ContextEdit
``AfterExecute``          tool results added to ``ctx.blocks``: AppRound,
                          Recording, ContextHistory (same), ToolResultTTL
``BetweenRounds``         round complete and another will follow: Nursery,
                          ToolResultTTL, Planner, Rerender
``OnLoopExit``            loop is about to return: Nursery, ToolResultTTL
                          (``end_turn`` only), Planner
``OnEnterIdle``           state is now idle: Timekeeper, AppEvent
``OnExitIdle``            woken by a message, or shutting down; state has not
                          changed yet: AppEvent
``OnTurnStarted``         turn-start record and inbound blocks written, loop
                          not yet called: Timekeeper, ActiveSurface, AppEvent
``OnTurnEnded``           turn-end record written: ActivityClock (the hearth's
                          idle timer), AppEvent
``OnEnterDreaming``       state is now dreaming: AppEvent
``OnExitDreaming``        state is running again: AppEvent
``OnSystemResponse``      system response recorded. Debug visibility fires this
                          from its own task, so it can land between two
                          subscribers of another event: AppEvent
``OnShutdown``            Homunculus and debug emitter already closed: AppEvent
========================  ====================================================

``pre_round_lifecycle`` subscribes ahead of everything (this is how the app and
Minecraft come before the recorder). ``post_round_lifecycle`` subscribes after
the footer controller, and ``HumanContext`` (provider bash only) after that.

Some between-turn work is not on the bus. The session manager calls it directly,
after every ``OnTurnEnded`` subscriber has finished: a forced Sleep, then any
pending prefix epoch.

If you add an event, define it here, fire it from ``HookBus`` through the
lifecycle interface, and add its row to the table.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from .ir_types import (
    IRExecution,
    IRGeneration,
    IRLoopResult,
    IRStreamEvent,
    StopReason,
)
from .round_lifecycle import CompositeRoundLifecycle, RoundContext, RoundLifecycle
from .session_lifecycle import (
    CompositeSessionLifecycle,
    DreamingOutcome,
    SessionContext,
    SessionLifecycle,
)
from .system_response import SystemResponse


@dataclass(frozen=True, slots=True)
class BeforeRound:
    ctx: RoundContext


@dataclass(frozen=True, slots=True)
class OnStreamEvent:
    event: IRStreamEvent


@dataclass(frozen=True, slots=True)
class AfterGenerate:
    ctx: RoundContext
    generation: IRGeneration


@dataclass(frozen=True, slots=True)
class AfterExecute:
    ctx: RoundContext
    execution: IRExecution


@dataclass(frozen=True, slots=True)
class BetweenRounds:
    ctx: RoundContext


@dataclass(frozen=True, slots=True)
class OnLoopExit:
    ctx: RoundContext
    stop_reason: StopReason


@dataclass(frozen=True, slots=True)
class OnEnterIdle:
    ctx: SessionContext


@dataclass(frozen=True, slots=True)
class OnExitIdle:
    ctx: SessionContext
    reason: str


@dataclass(frozen=True, slots=True)
class OnTurnStarted:
    ctx: SessionContext
    turn_id: str


@dataclass(frozen=True, slots=True)
class OnTurnEnded:
    ctx: SessionContext
    result: IRLoopResult
    turn_id: str


@dataclass(frozen=True, slots=True)
class OnEnterDreaming:
    ctx: SessionContext


@dataclass(frozen=True, slots=True)
class OnExitDreaming:
    ctx: SessionContext
    outcome: DreamingOutcome


@dataclass(frozen=True, slots=True)
class OnSystemResponse:
    ctx: SessionContext
    response: SystemResponse


@dataclass(frozen=True, slots=True)
class OnShutdown:
    ctx: SessionContext


RoundEvent = (
    BeforeRound
    | OnStreamEvent
    | AfterGenerate
    | AfterExecute
    | BetweenRounds
    | OnLoopExit
)
SessionEvent = (
    OnEnterIdle
    | OnExitIdle
    | OnTurnStarted
    | OnTurnEnded
    | OnEnterDreaming
    | OnExitDreaming
    | OnSystemResponse
    | OnShutdown
)
HookEvent = RoundEvent | SessionEvent


@dataclass(frozen=True, slots=True, eq=False)
class Subscription:
    """One handler's place in the firing order. Compared by identity."""

    event_type: type[HookEvent]
    name: str
    handler: Callable[[Any], Awaitable[None]]


class HookBus(RoundLifecycle, SessionLifecycle):
    """Ordered, typed fan-out of one session's lifecycle events."""

    def __init__(self) -> None:
        self._subscriptions: tuple[Subscription, ...] = ()

    @property
    def subscriptions(self) -> tuple[Subscription, ...]:
        """Everything subscribed, in firing order."""
        return self._subscriptions

    def subscribe[E: HookEvent](
        self,
        event_type: type[E],
        handler: Callable[[E], Awaitable[None]],
        *,
        name: str,
    ) -> Subscription:
        """Add ``handler`` after everything already subscribed to the event."""
        subscription = Subscription(event_type=event_type, name=name, handler=handler)
        self._subscriptions = (*self._subscriptions, subscription)
        return subscription

    def unsubscribe(self, subscription: Subscription) -> None:
        """Remove one subscription. Raises if it isn't on this bus."""
        if subscription not in self._subscriptions:
            raise ValueError(f"{subscription.name} is not subscribed to this bus.")
        self._subscriptions = tuple(
            s for s in self._subscriptions if s is not subscription
        )

    def subscribers(self, event_type: type[HookEvent]) -> tuple[str, ...]:
        """Subscriber names for one event, in firing order."""
        return tuple(s.name for s in self._subscriptions if s.event_type is event_type)

    async def emit(self, event: HookEvent) -> None:
        """Run the event's handlers one by one, in subscription order."""
        for subscription in self._subscriptions:
            if subscription.event_type is type(event):
                await subscription.handler(event)

    def attach_round(self, lifecycle: RoundLifecycle) -> None:
        """Subscribe every round hook ``lifecycle`` overrides.

        A composite's children are attached one by one, so each is named in the
        firing order. That order is the same one the composite would give."""
        if isinstance(lifecycle, CompositeRoundLifecycle):
            for child in lifecycle.lifecycles:
                self.attach_round(child)
            return
        lc = lifecycle
        name = type(lc).__name__

        def overrides(hook: str) -> bool:
            return _overrides(lc, RoundLifecycle, hook)

        if overrides("before_round"):
            self.subscribe(BeforeRound, lambda e: lc.before_round(e.ctx), name=name)
        if overrides("on_stream_event"):
            self.subscribe(
                OnStreamEvent, lambda e: lc.on_stream_event(e.event), name=name
            )
        if overrides("after_generate"):
            self.subscribe(
                AfterGenerate,
                lambda e: lc.after_generate(e.ctx, e.generation),
                name=name,
            )
        if overrides("after_execute"):
            self.subscribe(
                AfterExecute,
                lambda e: lc.after_execute(e.ctx, e.execution),
                name=name,
            )
        if overrides("between_rounds"):
            self.subscribe(BetweenRounds, lambda e: lc.between_rounds(e.ctx), name=name)
        if overrides("on_loop_exit"):
            self.subscribe(
                OnLoopExit, lambda e: lc.on_loop_exit(e.ctx, e.stop_reason), name=name
            )

    def attach_session(self, lifecycle: SessionLifecycle) -> None:
        """Subscribe every session hook ``lifecycle`` overrides.

        Composites are attached child by child, as in ``attach_round``."""
        if isinstance(lifecycle, CompositeSessionLifecycle):
            for child in lifecycle.lifecycles:
                self.attach_session(child)
            return
        lc = lifecycle
        name = type(lc).__name__

        def overrides(hook: str) -> bool:
            return _overrides(lc, SessionLifecycle, hook)

        if overrides("on_enter_idle"):
            self.subscribe(OnEnterIdle, lambda e: lc.on_enter_idle(e.ctx), name=name)
        if overrides("on_exit_idle"):
            self.subscribe(
                OnExitIdle, lambda e: lc.on_exit_idle(e.ctx, e.reason), name=name
            )
        if overrides("on_turn_started"):
            self.subscribe(
                OnTurnStarted,
                lambda e: lc.on_turn_started(e.ctx, e.turn_id),
                name=name,
            )
        if overrides("on_turn_ended"):
            self.subscribe(
                OnTurnEnded,
                lambda e: lc.on_turn_ended(e.ctx, e.result, e.turn_id),
                name=name,
            )
        if overrides("on_enter_dreaming"):
            self.subscribe(
                OnEnterDreaming, lambda e: lc.on_enter_dreaming(e.ctx), name=name
            )
        if overrides("on_exit_dreaming"):
            self.subscribe(
                OnExitDreaming,
                lambda e: lc.on_exit_dreaming(e.ctx, e.outcome),
                name=name,
            )
        if overrides("on_system_response"):
            self.subscribe(
                OnSystemResponse,
                lambda e: lc.on_system_response(e.ctx, e.response),
                name=name,
            )
        if overrides("on_shutdown"):
            self.subscribe(OnShutdown, lambda e: lc.on_shutdown(e.ctx), name=name)

    # Firing side: RoundLifecycle

    async def before_round(self, ctx: RoundContext) -> None:
        await self.emit(BeforeRound(ctx))

    async def on_stream_event(self, event: IRStreamEvent) -> None:
        await self.emit(OnStreamEvent(event))

    async def after_generate(self, ctx: RoundContext, generation: IRGeneration) -> None:
        await self.emit(AfterGenerate(ctx, generation))

    async def after_execute(self, ctx: RoundContext, execution: IRExecution) -> None:
        await self.emit(AfterExecute(ctx, execution))

    async def between_rounds(self, ctx: RoundContext) -> None:
        await self.emit(BetweenRounds(ctx))

    async def on_loop_exit(self, ctx: RoundContext, stop_reason: StopReason) -> None:
        await self.emit(OnLoopExit(ctx, stop_reason))

    # Firing side: SessionLifecycle

    async def on_enter_idle(self, ctx: SessionContext) -> None:
        await self.emit(OnEnterIdle(ctx))

    async def on_exit_idle(self, ctx: SessionContext, reason: str) -> None:
        await self.emit(OnExitIdle(ctx, reason))

    async def on_turn_started(self, ctx: SessionContext, turn_id: str) -> None:
        await self.emit(OnTurnStarted(ctx, turn_id))

    async def on_turn_ended(
        self, ctx: SessionContext, result: IRLoopResult, turn_id: str
    ) -> None:
        await self.emit(OnTurnEnded(ctx, result, turn_id))

    async def on_enter_dreaming(self, ctx: SessionContext) -> None:
        await self.emit(OnEnterDreaming(ctx))

    async def on_exit_dreaming(
        self, ctx: SessionContext, outcome: DreamingOutcome
    ) -> None:
        await self.emit(OnExitDreaming(ctx, outcome))

    async def on_system_response(
        self, ctx: SessionContext, response: SystemResponse
    ) -> None:
        await self.emit(OnSystemResponse(ctx, response))

    async def on_shutdown(self, ctx: SessionContext) -> None:
        await self.emit(OnShutdown(ctx))


def _overrides(
    lifecycle: RoundLifecycle | SessionLifecycle,
    base: type[RoundLifecycle] | type[SessionLifecycle],
    hook: str,
) -> bool:
    """Whether calling ``hook`` would do anything beyond the base class no-op."""
    method = getattr(lifecycle, hook)
    return getattr(method, "__func__", None) is not getattr(base, hook)

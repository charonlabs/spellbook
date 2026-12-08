"""Runtime owner for the core app server.

`CoreAppRuntime` is the app-server control plane around one long-lived
`SessionManager`. It owns live event fanout, starts the session loop, accepts
inbound messages, and builds simple transcript-backed snapshots.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from spellbook.app.conduits import (
    conduit_key,
    conduit_priority,
    format_conduit_footer,
    frame_conduit,
    surface_for_inbound,
)
from spellbook.app.event_bus import AppEventBus
from spellbook.app.lifecycle import AppRoundLifecycle, AppSessionLifecycle
from spellbook.app.protocol import (
    AwarenessResponse,
    AwarenessSnapshot,
    CatchupLiteResponse,
    CatchupResponse,
    ConduitResponse,
    HealthResponse,
    MessageQueuedEvent,
    SubmitMessageResponse,
    session_to_runtime_state,
)
from spellbook.config import SpellbookConfig
from spellbook.custom import CustomSurface
from spellbook.hearth import HearthScheduler
from spellbook.ir_types import (
    IRConfigOverrideRecord,
    IRInboundMessage,
    IRLoopResult,
    IRUserTextBlock,
)
from spellbook.minecraft_surface import MinecraftRoundLifecycle, MinecraftSurface
from spellbook.rehydrator import Rehydrator
from spellbook.round_lifecycle import CompositeRoundLifecycle
from spellbook.session_lifecycle import SessionContext
from spellbook.session_manager import SessionBuilder, SessionManager
from spellbook.tools.python import PYTHON_CONDUIT_SOURCE, PythonRuntime

logger = logging.getLogger(__name__)


class CoreAppRuntime:
    """Own one core session and expose app-server operations."""

    def __init__(
        self,
        *,
        transcript_path: Path,
        config: SpellbookConfig | None = None,
        session_builder: SessionBuilder = SessionManager.build,
        bus: AppEventBus | None = None,
        custom_surface: CustomSurface | None = None,
    ) -> None:
        self.transcript_path = transcript_path
        self.config = config
        self.bus = bus or AppEventBus()
        self._custom_surface = custom_surface
        self._session_builder = session_builder
        self._session: SessionManager | None = None
        self._session_task: asyncio.Task[None] | None = None
        self._hearth_scheduler: HearthScheduler | None = None
        self._command_lock = asyncio.Lock()
        self._shutdown_lock = asyncio.Lock()
        self._shutdown_complete = False
        self._last_activity_time = datetime.now(timezone.utc)
        self._last_active_surface: str | None = None
        self._last_surface_time: datetime | None = None
        self._last_reported_surface: str | None = None
        self._minecraft_surface: MinecraftSurface | None = None
        self._python_runtime: PythonRuntime | None = None

    @property
    def session(self) -> SessionManager | None:
        return self._session

    @property
    def running(self) -> bool:
        task = self._session_task
        return task is not None and not task.done()

    @property
    def last_activity_time(self) -> datetime:
        return self._last_activity_time

    async def startup(self) -> None:
        """Build and start the owned session loop."""
        if self._session is not None:
            raise RuntimeError("CoreAppRuntime has already been started.")

        app_round_lifecycle = AppRoundLifecycle(self.bus)
        minecraft_round_lifecycle = MinecraftRoundLifecycle(
            lambda: self._minecraft_surface
        )
        session = await self._session_builder(
            transcript_path=self.transcript_path,
            config=self.config,
            lifecycle=AppSessionLifecycle(
                self.bus,
                before_turn_started=self._before_turn_started,
                after_turn_ended=self._after_turn_ended,
            ),
            pre_round_lifecycle=CompositeRoundLifecycle(
                [minecraft_round_lifecycle, app_round_lifecycle]
            ),
            record_tap=self.bus.record_tap,
            custom_surface=self._custom_surface,
        )
        self._session = session
        self._bind_minecraft_surface(session)
        self._bind_python_runtime(session)
        self._session_task = asyncio.create_task(session.run())
        self._session_task.add_done_callback(self._on_session_task_done)
        if session.config.profile.hearth:
            self._hearth_scheduler = HearthScheduler(self)
            self._hearth_scheduler.start()
        await asyncio.sleep(0)

    def build_awareness(self) -> AwarenessResponse:
        hom = self._require_session().homunculus.build_awareness()
        nursery = self._require_session().nursery.build_awareness()
        return AwarenessResponse(
            snapshot=AwarenessSnapshot(
                homunculus=hom,
                nursery=nursery,
                surface=self._last_active_surface,
                surface_time=self._last_surface_time,
            )
        )

    async def submit_message(self, message: IRInboundMessage) -> SubmitMessageResponse:
        """Submit a turn or injection message to the owned session.

        `started=True` means the message should become the next active turn.
        `queued=True` means the message was queued behind active work or queued input.
        """
        if message.delivery == "footer":
            raise ValueError("`submit_message` only accepts turn/inject messages.")

        async with self._command_lock:
            return await self._submit_message_unlocked(message)

    async def submit_hearth_crackle(self, message: IRInboundMessage) -> bool:
        """Submit a scheduler crackle only if the session is still fully idle."""
        async with self._command_lock:
            session = self._require_session()
            if session.state != "idle" or session.inbound_queue.has_pending():
                return False
            await self._submit_message_unlocked(message)
            return True

    async def handle_conduit(
        self,
        *,
        conduit_type: str,
        source: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> ConduitResponse:
        """Route an inbound conduit based on type and runtime state."""
        metadata_keys = sorted(metadata.keys()) if metadata is not None else None
        logger.info(
            "runtime.conduit.start type=%s source=%s content_chars=%s metadata_keys=%s",
            conduit_type,
            source,
            len(content),
            metadata_keys,
        )
        async with self._command_lock:
            session = self._require_session()
            if not session.config.profile.conduit_surfaces:
                raise RuntimeError(
                    f"Conduit surfaces are disabled for profile "
                    f"{session.config.profile.name!r}."
                )
            if conduit_type == "context":
                logger.info(
                    "runtime.conduit.route type=%s source=%s action=%s",
                    conduit_type,
                    source,
                    "queued_as_context",
                )
                await self._queue_conduit_footer(
                    conduit_type=conduit_type,
                    source=source,
                    content=content,
                    metadata=metadata,
                )
                response = ConduitResponse(
                    delivered=True,
                    action="queued_as_context",
                    source=source,
                )
                logger.info(
                    "runtime.conduit.complete type=%s source=%s action=%s delivered=%s",
                    conduit_type,
                    source,
                    response.action,
                    response.delivered,
                )
                return response

            if conduit_type == "message":
                logger.info(
                    "runtime.conduit.route type=%s source=%s action=%s",
                    conduit_type,
                    source,
                    "submit_inject",
                )
                response = await self._submit_message_unlocked(
                    IRInboundMessage(
                        blocks=[IRUserTextBlock(text=content, origin="conduit")],
                        source_metadata={
                            "source": source,
                            "origin": "conduit",
                            "conduit_type": conduit_type,
                            "metadata": dict(metadata or {}),
                        },
                        delivery="inject",
                    )
                )
                conduit_response = ConduitResponse(
                    delivered=True,
                    action="queued_as_message" if response.queued else "started_turn",
                    source=source,
                )
                logger.info(
                    "runtime.conduit.complete type=%s source=%s action=%s delivered=%s started=%s queued=%s",
                    conduit_type,
                    source,
                    conduit_response.action,
                    conduit_response.delivered,
                    response.started,
                    response.queued,
                )
                return conduit_response

            if conduit_type == "notification":
                session = self._require_session()
                pending_turn = session.inbound_queue.has_pending_turn()
                should_wake = session.state == "idle" and not pending_turn
                logger.info(
                    "runtime.conduit.notification_decision source=%s state=%s pending_turn=%s should_wake=%s",
                    source,
                    session.state,
                    pending_turn,
                    should_wake,
                )
                if should_wake:
                    logger.info(
                        "runtime.conduit.route type=%s source=%s action=%s",
                        conduit_type,
                        source,
                        "wake_as_message",
                    )
                    response = await self._submit_message_unlocked(
                        IRInboundMessage(
                            blocks=[
                                IRUserTextBlock(
                                    text=frame_conduit(source, content, metadata),
                                    origin="conduit",
                                )
                            ],
                            source_metadata={
                                "source": source,
                                "origin": "conduit",
                                "conduit_type": conduit_type,
                                "metadata": dict(metadata or {}),
                            },
                            delivery="inject",
                        )
                    )
                    conduit_response = ConduitResponse(
                        delivered=True,
                        action=(
                            "queued_as_message" if response.queued else "started_turn"
                        ),
                        source=source,
                    )
                    logger.info(
                        "runtime.conduit.complete type=%s source=%s action=%s delivered=%s started=%s queued=%s",
                        conduit_type,
                        source,
                        conduit_response.action,
                        conduit_response.delivered,
                        response.started,
                        response.queued,
                    )
                    return conduit_response

                logger.info(
                    "runtime.conduit.route type=%s source=%s action=%s",
                    conduit_type,
                    source,
                    "queued_as_context",
                )
                await self._queue_conduit_footer(
                    conduit_type=conduit_type,
                    source=source,
                    content=content,
                    metadata=metadata,
                )
                response = ConduitResponse(
                    delivered=True,
                    action="queued_as_context",
                    source=source,
                )
                logger.info(
                    "runtime.conduit.complete type=%s source=%s action=%s delivered=%s",
                    conduit_type,
                    source,
                    response.action,
                    response.delivered,
                )
                return response

            logger.warning(
                "runtime.conduit.invalid_type type=%s source=%s", conduit_type, source
            )
            raise ValueError(f"invalid conduit type: {conduit_type!r}")

    async def interrupt(self) -> bool:
        """Request cancellation of the active turn."""
        async with self._command_lock:
            session = self._require_session()
            return session.interrupt()

    def append_config_override(
        self,
        *,
        updates: dict[str, object],
        source: str,
        actor: str,
        note: str | None = None,
    ) -> IRConfigOverrideRecord:
        """Append an override without changing the live session config."""

        session = self._require_session()
        return session.recorder.write_config_override(
            updates=updates,
            source=source,
            actor=actor,
            note=note,
        )

    def build_catchup(self) -> CatchupResponse:
        """Build a transcript-backed catchup snapshot."""
        self._require_session()
        custom_tools = (
            self._custom_surface.tools if self._custom_surface is not None else None
        )
        return CatchupResponse(
            rehydrated=Rehydrator(
                self.transcript_path,
                custom_tools=custom_tools,
            ).run(),
            surface=self._last_active_surface,
            surface_time=self._last_surface_time,
        )

    def build_catchup_lite(self) -> CatchupLiteResponse:
        """Build a lightweight websocket catchup snapshot."""
        return CatchupLiteResponse(
            health=self.build_health(),
            awareness=self.build_awareness(),
        )

    def build_health(self) -> HealthResponse:
        """Build a small runtime health snapshot."""
        session = self._require_session()
        return HealthResponse(
            model=session.config.model,
            cwd=str(session.config.cwd.expanduser().resolve()),
            transcript_path=str(self.transcript_path.expanduser().resolve()),
            state=session_to_runtime_state(session.state),
            turns=session.recorder.current_turn_idx,
            gauge_input_tokens=None,
            surface=self._last_active_surface,
            surface_time=self._last_surface_time,
        )

    async def _submit_message_unlocked(
        self, message: IRInboundMessage
    ) -> SubmitMessageResponse:
        if message.delivery == "footer":
            raise ValueError("`submit_message` only accepts turn/inject messages.")
        session = self._require_session()
        self._note_activity()
        if session.is_slash_command_message(message):
            await self._note_surface_for_inbound(message)
            response = await session.submit_message(message)
            assert response is not None
            return SubmitMessageResponse(action="handled_system")
        if message.delivery == "inject" and session.state == "running":
            await self._note_surface_for_inbound(message)
        queued = session.state == "running" or session.inbound_queue.has_pending_turn()
        await session.submit_message(message)
        if queued:
            self.bus.publish(MessageQueuedEvent(message=message))
        return SubmitMessageResponse(
            action="queued" if queued else "started_turn",
        )

    async def _before_turn_started(
        self,
        ctx: SessionContext,
        turn_id: str,
    ) -> None:
        if ctx.inbound is None:
            logger.debug("runtime.turn_started_no_inbound turn=%s", turn_id)
            return
        logger.debug(
            "runtime.turn_started_callback turn=%s delivery=%s metadata_keys=%s",
            turn_id,
            ctx.inbound.delivery,
            sorted(ctx.inbound.source_metadata.keys()),
        )
        await self._note_surface_for_inbound(ctx.inbound)

    async def _after_turn_ended(
        self,
        ctx: SessionContext,
        result: IRLoopResult,
        turn_id: str,
    ) -> None:
        del ctx, result, turn_id
        self._note_activity()

    def _note_activity(self) -> None:
        self._last_activity_time = datetime.now(timezone.utc)

    async def _note_surface_for_inbound(self, inbound: IRInboundMessage) -> None:
        session = self._require_session()
        surface = surface_for_inbound(inbound)
        if surface is None:
            logger.debug(
                "runtime.surface.skipped reason=no_surface delivery=%s metadata_keys=%s",
                inbound.delivery,
                sorted(inbound.source_metadata.keys()),
            )
            return
        if (
            inbound.source_metadata.get("origin") == "conduit"
            and surface == "terminal TUI"
        ):
            logger.debug(
                "runtime.surface.skipped reason=conduit_terminal_tui delivery=%s",
                inbound.delivery,
            )
            return

        previous_surface = self._last_active_surface
        self._last_active_surface = surface
        self._last_surface_time = datetime.now(timezone.utc)
        logger.debug(
            "runtime.surface.observed surface=%s previous=%s delivery=%s",
            surface,
            previous_surface,
            inbound.delivery,
        )
        if surface == self._last_reported_surface:
            logger.debug("runtime.surface.report_skipped surface=%s", surface)
            return

        if self._last_reported_surface is None:
            text = f"Current human surface: {surface}."
        else:
            text = f"{session.config.user_name} is now on {surface}."
        self._last_reported_surface = surface
        logger.info(
            "runtime.surface.transition surface=%s previous_reported=%s",
            surface,
            previous_surface,
        )
        await self._queue_footer(
            text=text,
            footer_type="surface",
            footer_source="runtime",
            key="surface_transition",
        )

    async def _queue_conduit_footer(
        self,
        *,
        conduit_type: str,
        source: str,
        content: str,
        metadata: dict[str, Any] | None,
    ) -> None:
        key = conduit_key(conduit_type, source, content, metadata)
        priority = conduit_priority(metadata)
        logger.info(
            "runtime.conduit.footer_queue type=%s source=%s key=%s priority=%s",
            conduit_type,
            source,
            key,
            priority,
        )
        await self._queue_footer(
            text=format_conduit_footer(source, content, metadata),
            footer_type="conduit",
            footer_source="conduit",
            key=key,
            priority=priority,
            wake_on_idle=conduit_type == "notification",
            source_metadata={
                "source": source,
                "origin": "conduit",
                "conduit_type": conduit_type,
                "metadata": dict(metadata or {}),
            },
        )

    async def _queue_footer(
        self,
        *,
        text: str,
        footer_type: str,
        footer_source: str,
        key: str,
        priority: int = 50,
        wake_on_idle: bool = False,
        source_metadata: dict[str, Any] | None = None,
    ) -> None:
        await self._require_session().submit_message(
            IRInboundMessage(
                blocks=[IRUserTextBlock(text=text, origin="system")],
                source_metadata={
                    **dict(source_metadata or {}),
                    "footer_type": footer_type,
                    "footer_source": footer_source,
                    "footer_key": key,
                    "footer_priority": priority,
                },
                delivery="footer",
                wake_on_idle=wake_on_idle,
            )
        )

    def _bind_minecraft_surface(self, session: SessionManager) -> None:
        executor = getattr(session, "executor", None)
        meta = getattr(executor, "meta", None)
        surface = getattr(meta, "minecraft_surface", None)
        if not isinstance(surface, MinecraftSurface):
            return
        self._minecraft_surface = surface
        surface.bind_runtime(
            submit_message=self.submit_message,
            queue_footer=self._queue_minecraft_footer,
        )

    async def _queue_minecraft_footer(
        self,
        *,
        text: str,
        key: str,
        priority: int,
        wake_on_idle: bool,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        await self._queue_footer(
            text=text,
            footer_type="notif",
            footer_source="minecraft",
            key=key,
            priority=priority,
            wake_on_idle=wake_on_idle,
            source_metadata={
                "source": "minecraft",
                "origin": "minecraft",
                "metadata": dict(metadata or {}),
            },
        )

    def _bind_python_runtime(self, session: SessionManager) -> None:
        executor = getattr(session, "executor", None)
        meta = getattr(executor, "meta", None)
        python_runtime = getattr(meta, "python_runtime", None)
        if not isinstance(python_runtime, PythonRuntime):
            return
        self._python_runtime = python_runtime
        python_runtime.bind_delivery(self._deliver_python_output)

    async def _deliver_python_output(
        self, content: str, metadata: dict[str, Any]
    ) -> None:
        # The same routing POST /conduit uses: a notification wakes an idle
        # entity and becomes a footer while it is mid-turn.
        await self.handle_conduit(
            conduit_type="notification",
            source=PYTHON_CONDUIT_SOURCE,
            content=content,
            metadata=metadata,
        )

    async def shutdown(self) -> None:
        """Stop the session loop and close live subscriptions."""
        async with self._shutdown_lock:
            if self._shutdown_complete:
                return

            session = self._session
            task = self._session_task
            hearth_scheduler = self._hearth_scheduler
            self._session_task = None
            self._hearth_scheduler = None

            if hearth_scheduler is not None:
                await hearth_scheduler.stop()

            if self._minecraft_surface is not None:
                await self._minecraft_surface.close()

            if self._python_runtime is not None:
                await self._python_runtime.close()

            if session is not None:
                await session.shutdown()

            if task is not None:
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    self.bus.close()
                    raise

            self.bus.close()
            self._shutdown_complete = True

    def _on_session_task_done(self, task: asyncio.Task[None]) -> None:
        if self._session_task is not task:
            return

        if self._hearth_scheduler is not None:
            self._hearth_scheduler.cancel()

        if task.cancelled():
            logger.info("Core session task was cancelled.")
            return

        exc = task.exception()
        if exc is None:
            logger.error("Core session task exited unexpectedly without an exception.")
            return

        logger.critical(
            "Core session task crashed.", exc_info=(type(exc), exc, exc.__traceback__)
        )

    def _require_session(self) -> SessionManager:
        if self._session is None:
            raise RuntimeError("CoreAppRuntime has not been started.")
        return self._session

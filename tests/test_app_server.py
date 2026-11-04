from __future__ import annotations

import logging
from pathlib import Path
from typing import cast

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from spellbook.app.event_bus import AppEventBus
from spellbook.app.protocol import (
    AwarenessResponse,
    AwarenessSnapshot,
    CatchupLiteResponse,
    CatchupResponse,
    ConduitResponse,
    HealthResponse,
    MessageQueuedEvent,
    SubmitMessageResponse,
)
from spellbook.app.runtime import CoreAppRuntime
from spellbook.app.server import (
    APP_LOG_HANDLER_NAME,
    APP_LOGGER_NAME,
    configure_app_logging,
    create_app,
)
from spellbook.config import SpellbookConfig
from spellbook.config_override import validate_override
from spellbook.custom import CustomSurface
from spellbook.homunculus.common import (
    AwarenessBudgetSnapshot,
    AwarenessHomunculusSnapshot,
    AwarenessTailSnapshot,
)
from spellbook.ir_types import IRInboundMessage, IRSkillCatalog
from spellbook.nursery import AwarenessNurserySnapshot
from spellbook.rehydrator import RehydrationResult


def _config(tmp_path: Path) -> SpellbookConfig:
    return SpellbookConfig(model="claude-sonnet-4-6", cwd=tmp_path)


def _rehydrated(tmp_path: Path) -> RehydrationResult:
    return RehydrationResult(
        session_id="session_fake",
        records=[],
        blocks=[],
        config=_config(tmp_path),
        tools=[],
        last_completed_turn=0,
        pending_footers={},
        completed_semantic_block_ranges=[],
        buffered_semantic_block_ranges=[],
        semantic_blocks=[],
        plan_proposal=None,
        skill_catalog=IRSkillCatalog(),
    )


class _FakeRuntime:
    def __init__(self, tmp_path: Path) -> None:
        self.bus = AppEventBus()
        self.started = False
        self.shutdown_called = False
        self.shutdown_calls = 0
        self.interrupt_called = False
        self.submitted: list[IRInboundMessage] = []
        self.conduits: list[dict] = []
        self.full_catchup_calls = 0
        self.lite_catchup_calls = 0
        self.config_overrides: list[dict[str, object]] = []
        self._tmp_path = tmp_path

    async def startup(self) -> None:
        self.started = True

    async def shutdown(self) -> None:
        self.shutdown_called = True
        self.shutdown_calls += 1
        self.bus.close()

    def build_health(self) -> HealthResponse:
        return HealthResponse(
            model="claude-sonnet-4-6",
            cwd=str(self._tmp_path),
            transcript_path=str(self._tmp_path / "transcript.jsonl"),
            state="idle",
            turns=0,
            gauge_input_tokens=None,
        )

    def build_catchup(self) -> CatchupResponse:
        self.full_catchup_calls += 1
        return CatchupResponse(rehydrated=_rehydrated(self._tmp_path))

    def build_catchup_lite(self) -> CatchupLiteResponse:
        self.lite_catchup_calls += 1
        return CatchupLiteResponse(
            health=self.build_health(),
            awareness=self.build_awareness(),
        )

    def build_awareness(self) -> AwarenessResponse:
        return AwarenessResponse(
            snapshot=AwarenessSnapshot(
                homunculus=AwarenessHomunculusSnapshot(
                    budget=AwarenessBudgetSnapshot(
                        max_tokens=1_000_000,
                        reserve_output_tokens=67_000,
                        current_input_tokens=None,
                        current_slack_tokens=None,
                        regime="unknown",
                        warning_threshold=700_000,
                        forced_threshold=850_000,
                        critical_threshold=933_000,
                    ),
                    semantic_blocks=[],
                    proposed_blocks=[],
                    tail=AwarenessTailSnapshot(
                        tail_start=0,
                        tail_end=-1,
                        toks=None,
                    ),
                    plan_proposal=None,
                ),
                nursery=AwarenessNurserySnapshot(jobs=[]),
                surface="Telegram",
                surface_time=None,
            )
        )

    def append_config_override(
        self,
        *,
        updates: dict[str, object],
        source: str,
        actor: str,
        note: str | None = None,
    ) -> None:
        normalized = validate_override(updates)
        self.config_overrides.append(
            {
                "updates": normalized,
                "source": source,
                "actor": actor,
                "note": note,
            }
        )

    async def submit_message(self, message: IRInboundMessage) -> SubmitMessageResponse:
        self.submitted.append(message)
        self.bus.publish(MessageQueuedEvent(message=message))
        return SubmitMessageResponse(started=False, queued=True)

    async def handle_conduit(self, **kwargs) -> ConduitResponse:
        self.conduits.append(kwargs)
        return ConduitResponse(
            delivered=True,
            action="queued_as_context",
            source=kwargs.get("source", ""),
        )

    async def interrupt(self) -> bool:
        self.interrupt_called = True
        return True


def _make_app(
    tmp_path: Path,
    *,
    shutdown_requester=None,
) -> tuple[TestClient, _FakeRuntime]:
    runtime = _FakeRuntime(tmp_path)

    def _factory(
        transcript_path: Path,
        config: SpellbookConfig | None,
        custom_surface: CustomSurface | None = None,
    ) -> CoreAppRuntime:
        return cast(CoreAppRuntime, runtime)

    app = create_app(
        transcript_path=tmp_path / "transcript.jsonl",
        config=_config(tmp_path),
        runtime_factory=_factory,
        shutdown_requester=shutdown_requester,
        log_level=None,
    )
    return TestClient(app), runtime


def test_configure_app_logging_enables_app_info_logs() -> None:
    logger = logging.getLogger(APP_LOGGER_NAME)
    old_level = logger.level
    old_propagate = logger.propagate
    old_handlers = list(logger.handlers)
    logger.handlers.clear()
    try:
        configure_app_logging("info")

        handler = next(
            (
                handler
                for handler in logger.handlers
                if handler.get_name() == APP_LOG_HANDLER_NAME
            ),
            None,
        )
        assert logger.isEnabledFor(logging.INFO)
        assert logger.propagate is False
        assert handler is not None
        assert handler.level == logging.INFO
        assert logging.getLogger("spellbook.backends.anthropic").isEnabledFor(
            logging.INFO
        )
    finally:
        logger.handlers[:] = old_handlers
        logger.setLevel(old_level)
        logger.propagate = old_propagate


def test_create_app_configures_app_logging_by_default(tmp_path: Path) -> None:
    logger = logging.getLogger(APP_LOGGER_NAME)
    old_level = logger.level
    old_propagate = logger.propagate
    old_handlers = list(logger.handlers)
    logger.handlers.clear()
    try:
        create_app(
            transcript_path=tmp_path / "transcript.jsonl",
            config=_config(tmp_path),
            log_level="debug",
        )

        handler = next(
            (
                handler
                for handler in logger.handlers
                if handler.get_name() == APP_LOG_HANDLER_NAME
            ),
            None,
        )
        assert logger.isEnabledFor(logging.DEBUG)
        assert logger.propagate is False
        assert handler is not None
        assert handler.level == logging.DEBUG
    finally:
        logger.handlers[:] = old_handlers
        logger.setLevel(old_level)
        logger.propagate = old_propagate


def test_create_app_can_skip_app_logging_configuration(tmp_path: Path) -> None:
    logger = logging.getLogger(APP_LOGGER_NAME)
    old_level = logger.level
    old_propagate = logger.propagate
    old_handlers = list(logger.handlers)
    logger.handlers.clear()
    logger.setLevel(logging.WARNING)
    logger.propagate = True
    try:
        create_app(
            transcript_path=tmp_path / "transcript.jsonl",
            config=_config(tmp_path),
            log_level=None,
        )

        assert logger.handlers == []
        assert logger.level == logging.WARNING
        assert logger.propagate is True
    finally:
        logger.handlers[:] = old_handlers
        logger.setLevel(old_level)
        logger.propagate = old_propagate


def test_lifespan_starts_and_stops_runtime(tmp_path: Path) -> None:
    client, runtime = _make_app(tmp_path)

    with client:
        assert runtime.started is True
        assert runtime.shutdown_called is False

    assert runtime.shutdown_called is True


def test_lifespan_threads_custom_surface_to_runtime_factory(tmp_path: Path) -> None:
    runtime = _FakeRuntime(tmp_path)
    custom_surface = CustomSurface(tools=[])
    seen: dict[str, object | None] = {}

    def _factory(
        transcript_path: Path,
        config: SpellbookConfig | None,
        custom_surface: CustomSurface | None = None,
    ) -> CoreAppRuntime:
        seen["transcript_path"] = transcript_path
        seen["config"] = config
        seen["custom_surface"] = custom_surface
        return cast(CoreAppRuntime, runtime)

    app = create_app(
        transcript_path=tmp_path / "transcript.jsonl",
        config=_config(tmp_path),
        custom_surface=custom_surface,
        runtime_factory=_factory,
        log_level=None,
    )

    with TestClient(app):
        pass

    assert seen["transcript_path"] == tmp_path / "transcript.jsonl"
    assert seen["custom_surface"] is custom_surface


def test_health_catchup_message_and_interrupt_routes(tmp_path: Path) -> None:
    client, runtime = _make_app(tmp_path)

    with client:
        health = client.get("/health")
        catchup = client.get("/catchup")
        awareness = client.get("/awareness")
        message = client.post(
            "/message",
            json={
                "text": "hello",
                "metadata": {"source": "web"},
                "inject": True,
            },
        )
        interrupt = client.post("/interrupt")

    assert health.status_code == 200
    assert health.json()["model"] == "claude-sonnet-4-6"
    assert catchup.status_code == 200
    assert catchup.json()["rehydrated"]["session_id"] == "session_fake"
    assert awareness.status_code == 200
    assert awareness.json()["kind"] == "awareness"
    assert awareness.json()["snapshot"]["homunculus"]["budget"]["regime"] == "unknown"
    assert awareness.json()["snapshot"]["surface"] == "Telegram"
    assert message.status_code == 200
    assert message.json()["queued"] is True
    assert interrupt.status_code == 200
    assert interrupt.json()["interrupted"] is True
    assert runtime.interrupt_called is True
    assert len(runtime.submitted) == 1
    assert runtime.submitted[0].delivery == "inject"
    assert runtime.submitted[0].source_metadata == {"source": "web"}


def test_shutdown_route_stops_runtime_and_requests_process_shutdown(
    tmp_path: Path,
) -> None:
    shutdown_requests: list[str] = []
    client, runtime = _make_app(
        tmp_path,
        shutdown_requester=lambda: shutdown_requests.append("requested"),
    )

    with client:
        response = client.post("/shutdown")

    assert response.status_code == 200
    assert response.json()["kind"] == "shutdown"
    assert response.json()["shutdown"] is True
    assert runtime.shutdown_called is True
    assert runtime.shutdown_calls >= 1
    assert shutdown_requests == ["requested"]


def test_config_override_route_freezes_success_and_validation_contract(
    tmp_path: Path,
) -> None:
    client, runtime = _make_app(tmp_path)

    with client:
        accepted = client.post(
            "/config-override",
            json={
                "updates": {"hearth_interval_minutes": 40},
                "source": "configurator",
                "actor": "Ryan",
                "note": "shorter cadence",
            },
        )
        denied = client.post(
            "/config-override",
            json={
                "updates": {"model": "different-model"},
                "source": "configurator",
                "actor": "Ryan",
            },
        )
        unknown = client.post(
            "/config-override",
            json={
                "updates": {"hearth_intervl_minutes": 40},
                "source": "configurator",
                "actor": "Ryan",
            },
        )

    assert accepted.status_code == 200
    assert accepted.json() == {"applies_at": "next_resume"}
    assert runtime.config_overrides == [
        {
            "updates": {"hearth_interval_minutes": 40},
            "source": "configurator",
            "actor": "Ryan",
            "note": "shorter cadence",
        }
    ]
    assert denied.status_code == 400
    assert "frozen identity field(s): model" in denied.json()["detail"]
    assert unknown.status_code == 400
    assert (
        "unknown SpellbookConfig field(s): hearth_intervl_minutes"
        in unknown.json()["detail"]
    )


def test_message_rejects_empty_and_unknown_fields(tmp_path: Path) -> None:
    client, runtime = _make_app(tmp_path)

    with client:
        empty = client.post("/message", json={"text": "   "})
        footer = client.post(
            "/message",
            json={"text": "ambient context", "delivery": "footer"},
        )

    assert empty.status_code == 400
    assert footer.status_code == 422
    assert runtime.submitted == []


def test_local_web_origins_are_cors_allowed(tmp_path: Path) -> None:
    client, _runtime = _make_app(tmp_path)

    with client:
        response = client.options(
            "/message",
            headers={
                "origin": "http://localhost:3000",
                "access-control-request-method": "POST",
                "access-control-request-headers": "content-type",
            },
        )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "POST" in response.headers["access-control-allow-methods"]


def test_conduit_route_validates_and_normalizes_metadata(tmp_path: Path) -> None:
    client, runtime = _make_app(tmp_path)

    with client:
        invalid_type = client.post(
            "/conduit",
            json={"type": "nope", "source": "telegram", "content": "hello"},
        )
        empty = client.post(
            "/conduit",
            json={"type": "context", "source": "telegram", "content": "   "},
        )
        valid = client.post(
            "/conduit",
            json={
                "type": "context",
                "source": "chorus.notification",
                "content": "Disk pressure warning",
                "metadata": ["not", "a", "dict"],
            },
        )

    assert invalid_type.status_code == 400
    assert invalid_type.json()["detail"] == "invalid conduit type: 'nope'"
    assert empty.status_code == 400
    assert empty.json()["detail"] == "empty content"
    assert valid.status_code == 200
    assert valid.json()["action"] == "queued_as_context"
    assert runtime.conduits == [
        {
            "conduit_type": "context",
            "source": "chorus.notification",
            "content": "Disk pressure warning",
            "metadata": None,
        }
    ]


def test_websocket_full_catchup_then_live_events(tmp_path: Path) -> None:
    client, runtime = _make_app(tmp_path)

    with client:
        with client.websocket_connect("/ws?catchup=full") as ws:
            catchup = ws.receive_json()
            assert catchup["kind"] == "catchup"
            assert catchup["rehydrated"]["session_id"] == "session_fake"

            response = client.post("/message", json={"text": "hello websocket"})
            assert response.status_code == 200

            event = ws.receive_json()
            assert event["kind"] == "message_queued"
            assert event["message"]["blocks"][0]["text"] == "hello websocket"

    assert runtime.shutdown_called is True
    assert runtime.full_catchup_calls == 1
    assert runtime.lite_catchup_calls == 0
    assert runtime.submitted[-1].delivery == "turn"


def test_websocket_defaults_to_lite_catchup(tmp_path: Path) -> None:
    client, runtime = _make_app(tmp_path)

    with client:
        with client.websocket_connect("/ws") as ws:
            catchup = ws.receive_json()
            assert catchup["kind"] == "catchup_lite"
            assert catchup["health"]["model"] == "claude-sonnet-4-6"
            assert catchup["awareness"]["snapshot"]["surface"] == "Telegram"

    assert runtime.full_catchup_calls == 0
    assert runtime.lite_catchup_calls == 1


def test_websocket_can_skip_catchup(tmp_path: Path) -> None:
    client, runtime = _make_app(tmp_path)

    with client:
        with client.websocket_connect("/ws?catchup=none") as ws:
            response = client.post("/message", json={"text": "hello websocket"})
            assert response.status_code == 200

            event = ws.receive_json()
            assert event["kind"] == "message_queued"
            assert event["message"]["blocks"][0]["text"] == "hello websocket"

    assert runtime.full_catchup_calls == 0
    assert runtime.lite_catchup_calls == 0


def test_shutdown_route_closes_websocket_subscriptions(tmp_path: Path) -> None:
    shutdown_requests: list[str] = []
    client, runtime = _make_app(
        tmp_path,
        shutdown_requester=lambda: shutdown_requests.append("requested"),
    )

    with client:
        with client.websocket_connect("/ws?catchup=none") as ws:
            response = client.post("/shutdown")
            assert response.status_code == 200
            with pytest.raises(WebSocketDisconnect):
                ws.receive_json()

    assert runtime.shutdown_called is True
    assert shutdown_requests == ["requested"]


def test_blob_route_serves_only_transcript_blobs(tmp_path: Path) -> None:
    client, _ = _make_app(tmp_path)
    (tmp_path / "blobs").mkdir()
    (tmp_path / "blobs" / "0123456789ab.png").write_bytes(b"\x89PNG-bytes")
    (tmp_path / "secret.png").write_bytes(b"nope")

    with client:
        served = client.get("/blobs/0123456789ab.png")
        missing = client.get("/blobs/ffffffffffff.png")
        bad_name = client.get("/blobs/secret.png")
        traversal = client.get("/blobs/..%2Fsecret.png")

    assert served.status_code == 200
    assert served.content == b"\x89PNG-bytes"
    assert served.headers["content-type"] == "image/png"
    assert missing.status_code == 404
    assert bad_name.status_code == 404
    assert traversal.status_code == 404

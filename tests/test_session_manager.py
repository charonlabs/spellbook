from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Never, Sequence, cast, get_args

import pytest
from pydantic import BaseModel

from spellbook.backends.model_backend import RequestSurface, TokenCounter
from spellbook.cancel_token import CancelToken
from spellbook.config import HomunculusConfig, SpellbookConfig
from spellbook.custom import CustomSurface
from spellbook.executor import Executor
from spellbook.footer import FooterController, FooterControllerRoundLifecycle
from spellbook.fork import (
    BlockDetectorConfig,
    BlockDetectorResult,
    BlockSummarizerConfig,
    ForkRunner,
)
from spellbook.generator import Generator
from spellbook.homunculus import Homunculus
from spellbook.homunculus.homunculus import HomunculusRoundLifecycle
from spellbook.hookbus import HookBus, RoundEvent, SessionEvent
from spellbook.inbound import InboundInjectionRoundLifecycle, InboundMessageQueue
from spellbook.ir_types import (
    InboundDelivery,
    IRAssistantTextBlock,
    IRBlock,
    IRBlockRecord,
    IRExecution,
    IRFooter,
    IRFooterDrainRecord,
    IRFooterQueueRecord,
    IRGeneration,
    IRInboundMessage,
    IRLoopResult,
    IRRefusalBlock,
    IRRuntimeConfigRecord,
    IRSemanticBlockRange,
    IRSkillCatalog,
    IRSkillCatalogUpdateRecord,
    IRSystemResponseRecord,
    IRTurnStartRecord,
    IRTurnEndRecord,
    IRToolCallBlock,
    IRToolResultBlock,
    IRToolTextBlock,
    IRUsage,
    IRSystemMessageBlock,
    IRUserTextBlock,
    StopReason,
)
from spellbook.nursery import Nursery
from spellbook.recorder import Recorder, RecordingRoundLifecycle
from spellbook.rehydrator import RehydrationResult, Rehydrator
from spellbook.refusal import (
    DEFAULT_REFUSAL_RENDER_POLICY,
    LEGACY_REFUSAL_RENDER_POLICY,
    REFUSAL_RUNTIME_CONFIG_NAMESPACE,
    SYSTEM_INTERRUPTION_TEXT,
    refusal_policy_from_runtime_config_records,
    refusal_policy_runtime_values,
)
from spellbook.round_lifecycle import (
    CompositeRoundLifecycle,
    RoundContext,
    RoundLifecycle,
)
from spellbook.loop import run_loop
from spellbook.serve import build_spellbook_config, load_entity_file
from spellbook.session_lifecycle import (
    DreamingOutcome,
    SessionContext,
    SessionLifecycle,
)
from spellbook.session_manager import SessionManager
from spellbook.skills.manager import SkillManager
from spellbook.system_response import SystemResponse
from spellbook.tools.common import (
    BlockDetectorToolMetadata,
    BlockSummarizerToolMetadata,
    QuantumForkToolMetadata,
    Tool,
    ToolError,
    ToolExecutionResult,
    ToolMetadata,
)
from spellbook.tools.registry import DEFAULT_TOOL_REGISTRY, ToolRegistry
from spellbook.tools.skills import SkillInput, exec_skill


def _config(tmp_path: Path) -> SpellbookConfig:
    return SpellbookConfig(model="claude-sonnet-4-6", cwd=tmp_path)


def _user_msg(text: str, delivery: InboundDelivery = "turn") -> IRInboundMessage:
    return IRInboundMessage(
        blocks=[IRUserTextBlock(text=text, origin="human")],
        delivery=delivery,
    )


def _wake_footer(
    text: str, *, key: str = "wake-footer", priority: int = 50
) -> IRInboundMessage:
    return IRInboundMessage(
        blocks=[IRUserTextBlock(text=text, origin="system")],
        source_metadata={
            "source": "test-conduit",
            "origin": "conduit",
            "conduit_type": "notification",
            "footer_type": "conduit",
            "footer_source": "conduit",
            "footer_key": key,
            "footer_priority": priority,
        },
        delivery="footer",
        wake_on_idle=True,
    )


def _gen(
    blocks: list[IRBlock] | None = None,
    stop_reason: StopReason = "end_turn",
) -> IRGeneration:
    return IRGeneration(
        model="test-model",
        blocks=blocks or [],
        stop_reason=stop_reason,
        usage=IRUsage(),
    )


def _tool_call(call_id: str, tool: str = "Bash") -> IRToolCallBlock:
    return IRToolCallBlock(
        origin="model",
        call_id=call_id,
        tool=tool,
        input={"command": "echo hi"},
    )


def _tool_result(call_id: str, text: str = "ok") -> IRToolResultBlock:
    return IRToolResultBlock(
        call_id=call_id,
        tool="Bash",
        content=[IRToolTextBlock(text=text)],
    )


class _FakeGenerator:
    def __init__(self, responses: list[IRGeneration]):
        self._queue = list(responses)
        self.calls_seen: list[list[IRBlock]] = []

    async def run(
        self,
        blocks: list[IRBlock],
        cancel_token: CancelToken,
        lifecycle: RoundLifecycle,
    ) -> IRGeneration:
        self.calls_seen.append(list(blocks))
        if not self._queue:
            raise RuntimeError("FakeGenerator ran out of responses")
        return self._queue.pop(0)


class _CancelAwareGenerator:
    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def run(
        self,
        blocks: list[IRBlock],
        cancel_token: CancelToken,
        lifecycle: RoundLifecycle,
    ) -> IRGeneration:
        self.started.set()
        await cancel_token.wait_cancelled()
        return _gen(
            blocks=[IRAssistantTextBlock(text="partial", origin="model")],
            stop_reason="cancelled",
        )


class _FakeExecutor:
    def __init__(self, responses: list[IRExecution]):
        self._queue = list(responses)
        self.calls_received: list[list[IRToolCallBlock]] = []

    async def run(self, calls, cancel_token) -> IRExecution:
        self.calls_received.append(list(calls))
        if not self._queue:
            raise RuntimeError("FakeExecutor ran out of responses")
        return self._queue.pop(0)


class _RecordingRoundLifecycle(RoundLifecycle):
    def __init__(self, label: str):
        self.label = label
        self.events: list[tuple[str, int]] = []

    async def before_round(self, ctx: RoundContext) -> None:
        self.events.append((f"{self.label}:before_round", ctx.round_number))

    async def after_generate(self, ctx: RoundContext, generation: IRGeneration) -> None:
        self.events.append((f"{self.label}:after_generate", ctx.round_number))

    async def after_execute(self, ctx: RoundContext, execution: IRExecution) -> None:
        self.events.append((f"{self.label}:after_execute", ctx.round_number))

    async def between_rounds(self, ctx: RoundContext) -> None:
        self.events.append((f"{self.label}:between_rounds", ctx.round_number))

    async def on_loop_exit(self, ctx: RoundContext, stop_reason: StopReason) -> None:
        self.events.append((f"{self.label}:on_loop_exit", ctx.round_number))


class _RecordingSessionLifecycle(SessionLifecycle):
    def __init__(self) -> None:
        self.events: list[tuple[str, str | None]] = []

    async def on_enter_idle(self, ctx: SessionContext) -> None:
        self.events.append(("on_enter_idle", None))

    async def on_exit_idle(self, ctx: SessionContext, reason: str) -> None:
        self.events.append(("on_exit_idle", reason))

    async def on_turn_started(self, ctx: SessionContext, turn_id: str) -> None:
        self.events.append(("on_turn_started", turn_id))

    async def on_turn_ended(
        self, ctx: SessionContext, result: IRLoopResult, turn_id: str
    ) -> None:
        self.events.append(("on_turn_ended", result.stop_reason))

    async def on_enter_dreaming(self, ctx: SessionContext) -> None:
        self.events.append(("on_enter_dreaming", None))

    async def on_exit_dreaming(
        self,
        ctx: SessionContext,
        outcome: DreamingOutcome,
    ) -> None:
        self.events.append(("on_exit_dreaming", outcome))

    async def on_system_response(
        self, ctx: SessionContext, response: SystemResponse
    ) -> None:
        self.events.append(("on_system_response", response.command))

    async def on_shutdown(self, ctx: SessionContext) -> None:
        self.events.append(("on_shutdown", None))


class _FakeTokenCounter(TokenCounter):
    async def count_block_content(self, block: IRBlock) -> int | None:
        return None

    async def count_blocks(self, blocks: list[IRBlock]) -> int | None:
        return None

    async def count_frame(self) -> int | None:
        return None

    async def count_surface(self, surface: RequestSurface) -> int | None:
        return None


class _FakeForkRunner:
    def __init__(self) -> None:
        self.integrated_forks: list[str] = []

    async def run_fork(self, fork_config) -> Never:
        raise AssertionError("Fork runner should not be used in this test")

    def integrate_result(self, fork_id: str) -> None:
        self.integrated_forks.append(fork_id)


class _CustomToolInput(BaseModel):
    value: str = "ok"


async def _exec_custom_tool(
    meta: ToolMetadata, input: _CustomToolInput
) -> ToolExecutionResult:
    return ToolExecutionResult(content=[IRToolTextBlock(text=input.value)])


CUSTOM_TEST_TOOL: Tool[_CustomToolInput] = Tool(
    name="CustomTool",
    input_model=_CustomToolInput,
    exec=_exec_custom_tool,
    category="filesystem",
)


def _nursery(config: SpellbookConfig | HomunculusConfig) -> Nursery:
    spellbook_config = (
        SpellbookConfig(cwd=Path.cwd(), hom_config=config)
        if isinstance(config, HomunculusConfig)
        else config
    )
    return Nursery(config=spellbook_config)


def _make_footer_controller(
    *, inbound_queue: InboundMessageQueue, recorder: Recorder
) -> FooterController:
    return FooterController(inbound_queue=inbound_queue, recorder=recorder)


def _make_homunculus(
    *,
    config: SpellbookConfig | HomunculusConfig,
    recorder: Recorder,
    inbound_queue: InboundMessageQueue | None = None,
) -> Homunculus:
    hom_config = config if isinstance(config, HomunculusConfig) else config.hom_config
    queue = inbound_queue or InboundMessageQueue()
    footer_c = _make_footer_controller(inbound_queue=queue, recorder=recorder)
    return Homunculus(
        config=hom_config,
        footer_c=footer_c,
        recorder=recorder,
        token_counter=_FakeTokenCounter(),
        nursery=_nursery(config),
        fork_runner=cast(ForkRunner, _FakeForkRunner()),
    )


class _TrackingHomunculus(Homunculus):
    def __init__(
        self,
        *,
        config: SpellbookConfig | HomunculusConfig,
        recorder: Recorder,
        inbound_queue: InboundMessageQueue | None = None,
    ):
        hom_config = (
            config if isinstance(config, HomunculusConfig) else config.hom_config
        )
        queue = inbound_queue or InboundMessageQueue()
        footer_c = _make_footer_controller(inbound_queue=queue, recorder=recorder)
        super().__init__(
            config=hom_config,
            footer_c=footer_c,
            recorder=recorder,
            token_counter=_FakeTokenCounter(),
            nursery=_nursery(config),
            fork_runner=cast(ForkRunner, _FakeForkRunner()),
        )
        self.render_calls: list[list[IRBlock]] = []
        self.rehydrate_calls: list[RehydrationResult] = []

    async def rehydrate(self, rehydrated: RehydrationResult) -> None:
        self.rehydrate_calls.append(rehydrated)
        await super().rehydrate(rehydrated)

    async def render_context(self, new_blocks: Sequence[IRBlock]):
        self.render_calls.append(list(new_blocks))
        return await super().render_context(new_blocks)


class _DummyBackend:
    def build_tool_schemas(self, registry):
        return []

    def build_token_counter(self, config: SpellbookConfig, surface_builder):
        return _FakeTokenCounter()


class _ScriptedGenerationStream:
    def __init__(self, response: IRGeneration):
        self._response = response

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc: Any) -> None:
        return None

    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration

    async def get_final_response(self) -> IRGeneration:
        return self._response

    def get_current_response(self, *, stop_reason: StopReason) -> IRGeneration:
        return self._response.model_copy(update={"stop_reason": stop_reason})


class _ScriptedBackend:
    def __init__(self, responses: list[IRGeneration]):
        self._responses = list(responses)
        self.surfaces: list[RequestSurface] = []
        self.blocks_seen: list[list[IRBlock]] = []

    def build_tool_schemas(self, registry):
        return [{"name": tool.name} for tool in registry.tools]

    def build_request_surface(
        self,
        *,
        model: str,
        system: str | list[dict[str, Any]],
        blocks: Sequence[IRBlock],
        tools: list[dict[str, Any]],
        max_output_tokens: int,
        effort: str,
    ) -> RequestSurface:
        self.blocks_seen.append(list(blocks))
        surface = RequestSurface(
            model=model,
            system=system,
            tools=tools,
            messages=[],
            max_output_tokens=max_output_tokens,
            output_config={"effort": effort},
        )
        self.surfaces.append(surface)
        return surface

    def stream(self, surface: RequestSurface, cancel_token: CancelToken):
        if not self._responses:
            raise RuntimeError("Scripted backend ran out of responses")
        return _ScriptedGenerationStream(self._responses.pop(0))

    def build_token_counter(self, config: SpellbookConfig, surface_builder):
        return _FakeTokenCounter()


def _make_manager(
    tmp_path: Path,
    *,
    generator: Generator | None = None,
    executor: Executor | None = None,
    round_lifecycle: RoundLifecycle | None = None,
    session_lifecycle: SessionLifecycle | None = None,
    homunculus: Homunculus | None = None,
) -> SessionManager:
    transcript = tmp_path / "transcript.jsonl"
    config = _config(tmp_path)
    recorder = Recorder(config, transcript, "session_test", DEFAULT_TOOL_REGISTRY)
    recorder.write_session_record(skill_catalog=IRSkillCatalog())
    inbound_queue = InboundMessageQueue()
    return SessionManager(
        session_id="session_test",
        inbound_queue=inbound_queue,
        homunculus=homunculus
        or _make_homunculus(
            config=config,
            recorder=recorder,
            inbound_queue=inbound_queue,
        ),
        generator=generator or cast(Generator, _FakeGenerator([_gen()])),
        executor=executor or cast(Executor, _FakeExecutor([])),
        round_lifecycle=round_lifecycle or RoundLifecycle(),
        session_lifecycle=session_lifecycle or SessionLifecycle(),
        recorder=recorder,
        config=config,
        tool_registry=DEFAULT_TOOL_REGISTRY,
        transcript_path=transcript,
        nursery=Nursery(config=config),
        skill_manager=SkillManager(config=config),
    )


def _write_skill(
    root: Path,
    *,
    skill_dir: str = "compose",
    name: str = "compose",
    description: str = "Draft careful prose.",
    body: str = "Use crisp paragraphs.",
) -> Path:
    path = root / ".test-skills" / "skills" / skill_dir / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n")
    return path


HOMUNCULUS_SUBSCRIBERS = [
    "ContextHistoryRoundLifecycle",
    "GasGaugeRoundLifecycle",
    "ContextEditRoundLifecycle",
    "NurseryRoundLifecycle",
    "ToolResultTTLRoundLifecycle",
    "PlannerRoundLifecycle",
    "RerenderRoundLifecycle",
]


def _subscriber_names(bus: HookBus, event_types: tuple[type, ...]) -> list[str]:
    return list(
        dict.fromkeys(s.name for s in bus.subscriptions if s.event_type in event_types)
    )


def _round_lifecycle_names(manager: SessionManager) -> list[str]:
    assert isinstance(manager.round_lifecycle, HookBus)
    return _subscriber_names(manager.round_lifecycle, get_args(RoundEvent))


def _session_lifecycle_names(manager: SessionManager) -> list[str]:
    assert isinstance(manager.session_lifecycle, HookBus)
    return _subscriber_names(manager.session_lifecycle, get_args(SessionEvent))


def _detector_fork_config() -> BlockDetectorConfig:
    inbound = IRUserTextBlock(text="<block_detector_context />", origin="system")
    return BlockDetectorConfig(
        prev_semantic_blocks=[],
        full_context_blocks=[inbound],
        context_block_buffer=[inbound],
        context_block_start_id=0,
        semantic_block_buffer=[],
        inbound_block=inbound,
    )


def _summarizer_fork_config() -> BlockSummarizerConfig:
    return BlockSummarizerConfig(
        inbound_block=IRUserTextBlock(
            text="<block_summarizer_context />",
            origin="system",
        )
    )


class TestSessionProfileBuild:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "case",
        [
            {
                "name": "main",
                "update": {},
                "custom_surface": None,
                "fork_config": None,
                "session_id_prefix": "session_",
                "tool_names": DEFAULT_TOOL_REGISTRY.tool_names,
                "round_lifecycles": [
                    "RecordingRoundLifecycle",
                    *HOMUNCULUS_SUBSCRIBERS,
                    "SkillManagerRoundLifecycle",
                    "InboundInjectionRoundLifecycle",
                    "TimekeeperRoundLifecycle",
                    "FooterControllerRoundLifecycle",
                ],
                "session_lifecycles": [
                    "TimekeeperSessionLifecycle",
                ],
                "meta_type": ToolMetadata,
            },
            {
                "name": "custom_without_skills",
                "update": {"session_type": "custom"},
                "custom_surface": CustomSurface(
                    tools=[CUSTOM_TEST_TOOL],
                    include_tool_categories={"memory"},
                ),
                "fork_config": None,
                "session_id_prefix": "custom_session_",
                "tool_names": {
                    "CustomTool",
                    "Reflect",
                    "ReflectToolResults",
                    "Forget",
                    "ForgetToolResult",
                    "Configure",
                    "Pin",
                    "Recall",
                },
                "round_lifecycles": [
                    "RecordingRoundLifecycle",
                    *HOMUNCULUS_SUBSCRIBERS,
                    "FooterControllerRoundLifecycle",
                ],
                "session_lifecycles": [],
                "meta_type": ToolMetadata,
            },
            {
                "name": "custom_with_skills",
                "update": {"session_type": "custom"},
                "custom_surface": CustomSurface(
                    tools=[],
                    include_tool_categories={"skills"},
                ),
                "fork_config": None,
                "session_id_prefix": "custom_session_",
                "tool_names": {"Skill"},
                "round_lifecycles": [
                    "RecordingRoundLifecycle",
                    *HOMUNCULUS_SUBSCRIBERS,
                    "SkillManagerRoundLifecycle",
                    "FooterControllerRoundLifecycle",
                ],
                "session_lifecycles": [],
                "meta_type": ToolMetadata,
            },
            {
                "name": "block_detector",
                "update": {
                    "session_type": "block_detector",
                    "tool_categories": {"block_detection"},
                },
                "custom_surface": None,
                "fork_config": _detector_fork_config(),
                "session_id_prefix": "bd_session_",
                "tool_names": {
                    "ProposeBlock",
                    "AmendBlock",
                    "CompleteBlock",
                },
                "round_lifecycles": [
                    "RecordingRoundLifecycle",
                    "ContextHistoryRoundLifecycle",
                ],
                "session_lifecycles": [],
                "meta_type": BlockDetectorToolMetadata,
            },
            {
                "name": "block_summarizer",
                "update": {
                    "session_type": "block_summarizer",
                    "tool_categories": {"block_summarization"},
                },
                "custom_surface": None,
                "fork_config": _summarizer_fork_config(),
                "session_id_prefix": "bs_session_",
                "tool_names": {"Summarize"},
                "round_lifecycles": [
                    "RecordingRoundLifecycle",
                    "ContextHistoryRoundLifecycle",
                ],
                "session_lifecycles": [],
                "meta_type": BlockSummarizerToolMetadata,
            },
        ],
        ids=lambda case: case["name"],
    )
    async def test_existing_session_type_presets_preserve_build_wiring(
        self, tmp_path: Path, monkeypatch, case: dict[str, Any]
    ) -> None:
        transcript = tmp_path / f"{case['name']}.jsonl"
        config = _config(tmp_path).model_copy(update=case["update"])

        monkeypatch.setattr(
            "spellbook.session_manager.build_backend",
            lambda config: _DummyBackend(),
        )

        manager = await SessionManager.build(
            transcript_path=transcript,
            config=config,
            custom_surface=case["custom_surface"],
            fork_config=case["fork_config"],
        )

        assert manager.session_id.startswith(case["session_id_prefix"])
        assert manager.tool_registry.tool_names == case["tool_names"]
        assert _round_lifecycle_names(manager) == case["round_lifecycles"]
        assert _session_lifecycle_names(manager) == case["session_lifecycles"]
        assert isinstance(manager.executor.meta, case["meta_type"])

    @pytest.mark.asyncio
    async def test_build_logs_runtime_version_breadcrumb(
        self, tmp_path: Path, monkeypatch, caplog
    ) -> None:
        transcript = tmp_path / "breadcrumb.jsonl"
        config = _config(tmp_path)
        caplog.set_level(logging.INFO, logger="spellbook.session_manager")

        monkeypatch.setattr(
            "spellbook.session_manager.build_backend",
            lambda config: _DummyBackend(),
        )

        await SessionManager.build(transcript_path=transcript, config=config)

        messages = [
            record.message
            for record in caplog.records
            if record.message.startswith("spellbook.startup_breadcrumb")
        ]
        assert len(messages) == 1
        assert "package_path=" in messages[0]
        assert "git_sha=" in messages[0]
        assert "git_state=" in messages[0]

    @pytest.mark.asyncio
    async def test_build_binds_sleep_to_the_session_dreaming_runtime(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setattr(
            "spellbook.session_manager.build_backend",
            lambda config: _DummyBackend(),
        )

        manager = await SessionManager.build(
            transcript_path=tmp_path / "sleep_runtime.jsonl",
            config=_config(tmp_path),
        )

        assert manager.executor.meta.dreaming_runtime is manager

    @pytest.mark.asyncio
    async def test_quantum_profile_suppresses_ambient_services(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        transcript = tmp_path / "quantum.jsonl"
        config = _config(tmp_path).model_copy(
            update={
                "session_type": "quantum",
                "hom_config": HomunculusConfig(detect_interval=1),
            }
        )

        monkeypatch.setattr(
            "spellbook.session_manager.build_backend",
            lambda config: _DummyBackend(),
        )

        manager = await SessionManager.build(transcript_path=transcript, config=config)

        assert manager.session_id.startswith("quantum_session_")
        # The fork sees the parent's exact tool list (cache-prefix match) and
        # may call only the read-only subset.
        main = ToolRegistry.build(config.tool_categories, surface="main")
        assert [t.name for t in manager.tool_registry.tools] == [
            t.name for t in main.tools
        ]
        assert manager.tool_registry.call_allowlist == {"Read", "Reflect", "Recall"}
        assert isinstance(manager.executor.meta, QuantumForkToolMetadata)
        assert _round_lifecycle_names(manager) == [
            "RecordingRoundLifecycle",
            *HOMUNCULUS_SUBSCRIBERS,
            "FooterControllerRoundLifecycle",
        ]
        assert _session_lifecycle_names(manager) == []

        await manager.homunculus.render_context(
            [IRUserTextBlock(text="quantum context", origin="human")]
        )

        assert manager.nursery.jobs(kind="detect_blocks") == []

    @pytest.mark.asyncio
    async def test_body_url_mounts_body_tool_and_metadata(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        transcript = tmp_path / "body.jsonl"
        config = _config(tmp_path).model_copy(
            update={"body_url": "http://127.0.0.1:8765"}
        )

        monkeypatch.setattr(
            "spellbook.session_manager.build_backend",
            lambda config: _DummyBackend(),
        )

        manager = await SessionManager.build(transcript_path=transcript, config=config)

        assert "Body" in manager.tool_registry.tool_names
        assert manager.executor.meta.body_url == "http://127.0.0.1:8765"

    @pytest.mark.asyncio
    async def test_body_url_override_is_live_inert_then_mounts_on_resume(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        transcript = tmp_path / "body_override.jsonl"
        config = _config(tmp_path).model_copy(update={"skill_discovery_dirs": []})

        monkeypatch.setattr(
            "spellbook.session_manager.build_backend",
            lambda config: _DummyBackend(),
        )

        live = await SessionManager.build(transcript_path=transcript, config=config)
        live.recorder.write_config_override(
            updates={"body_url": "http://127.0.0.1:8765"},
            source="configurator",
            actor="Ryan",
        )

        assert live.config.body_url is None
        assert "Body" not in live.tool_registry.tool_names

        resumed = await SessionManager.build(transcript_path=transcript)

        assert resumed.config.body_url == "http://127.0.0.1:8765"
        assert "Body" in resumed.tool_registry.tool_names
        assert resumed.executor.meta.body_url == "http://127.0.0.1:8765"
        disclosure = resumed.homunculus._footer_c.peek_pending()[0]  # noqa: SLF001
        assert disclosure.key == "config_override_disclosure"
        assert (
            "body_url null->http://127.0.0.1:8765 (source: configurator, by Ryan)"
        ) in disclosure.text

        replayed = Rehydrator(transcript).run()
        assert replayed.config.body_url == "http://127.0.0.1:8765"
        assert replayed.config_override_disclosure_footer is None

    @pytest.mark.asyncio
    async def test_minecraft_url_mounts_minecraft_tool_and_metadata(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        transcript = tmp_path / "minecraft.jsonl"
        config = _config(tmp_path).model_copy(
            update={"minecraft_url": "http://127.0.0.1:3000"}
        )

        monkeypatch.setattr(
            "spellbook.session_manager.build_backend",
            lambda config: _DummyBackend(),
        )

        manager = await SessionManager.build(transcript_path=transcript, config=config)

        assert "Minecraft" in manager.tool_registry.tool_names
        assert manager.executor.meta.minecraft_url == "http://127.0.0.1:3000"
        assert manager.executor.meta.minecraft_surface is not None


class TestInboundQueueSemantics:
    @pytest.mark.asyncio
    async def test_idle_ignores_footer_until_turn_and_preserves_footer(
        self, tmp_path: Path
    ) -> None:
        manager = _make_manager(tmp_path)

        footer = _user_msg("footer note", delivery="footer")
        turn = _user_msg("hello", delivery="turn")

        await manager.submit_message(footer)
        await manager.submit_message(turn)

        await manager._idle_phase()

        assert manager.state == "idle"
        assert len(manager.inbound_queue._messages) == 2
        queued = list(manager.inbound_queue._messages)
        assert queued[0].delivery == "turn"
        assert isinstance(queued[0].blocks[0], IRUserTextBlock)
        assert queued[0].blocks[0].text == "hello"
        assert queued[1].delivery == "footer"
        assert isinstance(queued[1].blocks[0], IRUserTextBlock)
        assert queued[1].blocks[0].text == "footer note"

    @pytest.mark.asyncio
    async def test_injected_message_starts_idle_phase(self, tmp_path: Path) -> None:
        manager = _make_manager(tmp_path)

        injection = _user_msg("background notification", delivery="inject")
        await manager.submit_message(injection)

        await manager._idle_phase()

        queued = list(manager.inbound_queue._messages)
        assert len(queued) == 1
        assert queued[0].delivery == "inject"
        assert isinstance(queued[0].blocks[0], IRUserTextBlock)
        assert queued[0].blocks[0].text == "background notification"

    @pytest.mark.asyncio
    async def test_wakeable_footer_starts_idle_phase_and_remains_for_drain(
        self, tmp_path: Path
    ) -> None:
        manager = _make_manager(tmp_path)
        await manager.submit_message(_wake_footer("stranded notification"))

        await manager._idle_phase()

        queued = list(manager.inbound_queue._messages)
        assert len(queued) == 2
        trigger, footer = queued
        assert trigger.delivery == "turn"
        assert trigger.blocks == []
        assert trigger.source_metadata["wake_reason"] == "pending_footer"
        assert footer.delivery == "footer"
        assert footer.wake_on_idle is True
        assert isinstance(footer.blocks[0], IRUserTextBlock)
        assert footer.blocks[0].text == "stranded notification"

    @pytest.mark.asyncio
    async def test_direct_turn_precedes_wakeable_footer(self, tmp_path: Path) -> None:
        manager = _make_manager(tmp_path)
        await manager.submit_message(_wake_footer("ambient notification"))
        await manager.submit_message(_user_msg("human input"))

        await manager._idle_phase()

        queued = list(manager.inbound_queue._messages)
        assert len(queued) == 2
        turn, footer = queued
        assert turn.delivery == "turn"
        assert isinstance(turn.blocks[0], IRUserTextBlock)
        assert turn.blocks[0].text == "human input"
        assert footer.delivery == "footer"
        assert footer.wake_on_idle is True

    @pytest.mark.asyncio
    async def test_sleep_runtime_enters_dreaming_and_returns_to_running(
        self, tmp_path: Path
    ) -> None:
        lifecycle = _RecordingSessionLifecycle()
        manager = _make_manager(tmp_path, session_lifecycle=lifecycle)
        manager.state = "running"

        await manager.enter_dreaming()

        assert manager.state == "dreaming"
        await manager.exit_dreaming("refused")
        assert manager.state == "running"
        assert lifecycle.events == [
            ("on_enter_dreaming", None),
            ("on_exit_dreaming", "refused"),
        ]

    @pytest.mark.asyncio
    async def test_shutdown_wakes_idle_queue_and_run_exits(
        self, tmp_path: Path
    ) -> None:
        lifecycle = _RecordingSessionLifecycle()
        manager = _make_manager(tmp_path, session_lifecycle=lifecycle)

        task = asyncio.create_task(manager.run())
        await asyncio.sleep(0)

        await manager.shutdown()
        await asyncio.wait_for(task, timeout=0.2)

        assert manager.state == "suspended"
        assert lifecycle.events[0] == ("on_enter_idle", None)
        assert ("on_shutdown", None) in lifecycle.events
        assert ("on_exit_idle", "shutdown") in lifecycle.events

    @pytest.mark.asyncio
    async def test_shutdown_cancels_active_turn_and_records_cancelled_end(
        self, tmp_path: Path
    ) -> None:
        generator = _CancelAwareGenerator()
        manager = _make_manager(
            tmp_path,
            generator=cast(Generator, generator),
        )
        manager.round_lifecycle = RecordingRoundLifecycle(manager.recorder)
        await manager.submit_message(_user_msg("hello"))

        task = asyncio.create_task(manager.run())
        await asyncio.wait_for(generator.started.wait(), timeout=1)

        await manager.shutdown()
        await asyncio.wait_for(task, timeout=1)

        rehydrated = Rehydrator(manager.transcript_path).run()
        block_records = [
            record for record in rehydrated.records if isinstance(record, IRBlockRecord)
        ]
        turn_ends = [
            record
            for record in rehydrated.records
            if isinstance(record, IRTurnEndRecord)
        ]
        texts: list[str] = []
        for record in block_records:
            assert isinstance(record.event, (IRUserTextBlock, IRAssistantTextBlock))
            texts.append(record.event.text)

        assert manager.state == "suspended"
        assert texts == ["hello", "partial"]
        assert turn_ends[-1].stop_reason == "cancelled"


class TestInboundInjectionRoundLifecycle:
    @pytest.mark.asyncio
    async def test_injection_keeps_live_rehydrated_and_detector_coordinates_aligned(
        self, tmp_path: Path
    ) -> None:
        transcript = tmp_path / "injected_coordinate_truth.jsonl"
        config = _config(tmp_path)
        recorder = Recorder(config, transcript, "session_test", DEFAULT_TOOL_REGISTRY)
        recorder.write_session_record(skill_catalog=IRSkillCatalog())
        initial = IRUserTextBlock(text="initial", origin="human")
        recorder.start_turn("turn_1", [initial])
        inbound_queue = InboundMessageQueue()
        homunculus = _make_homunculus(
            config=config,
            recorder=recorder,
            inbound_queue=inbound_queue,
        )
        initial_blocks = await homunculus.render_context([initial])
        await inbound_queue.put(_user_msg("injected", delivery="inject"))
        generated = IRAssistantTextBlock(
            text="generated after injection", origin="model"
        )
        lifecycle = CompositeRoundLifecycle(
            [
                RecordingRoundLifecycle(recorder),
                HomunculusRoundLifecycle(homunculus),
                InboundInjectionRoundLifecycle(
                    inbound_queue=inbound_queue,
                    recorder=recorder,
                    homunculus=homunculus,
                ),
            ]
        )

        await run_loop(
            generator=cast(Generator, _FakeGenerator([_gen(blocks=[generated])])),
            executor=cast(Executor, _FakeExecutor([])),
            lifecycle=lifecycle,
            initial_blocks=initial_blocks,
            cancel_token=CancelToken(),
        )

        rehydrated = Rehydrator(transcript).run()
        replay_homunculus = _make_homunculus(config=config, recorder=recorder)
        await replay_homunculus.rehydrate(rehydrated)
        live_manager = homunculus._block_manager  # noqa: SLF001 - compare coordinates
        replay_manager = replay_homunculus._block_manager  # noqa: SLF001

        def text_coordinates(blocks: Sequence[IRBlock]) -> list[tuple[int, str]]:
            coordinates: list[tuple[int, str]] = []
            for block_id, block in enumerate(blocks):
                assert isinstance(block, (IRUserTextBlock, IRAssistantTextBlock))
                coordinates.append((block_id, block.text))
            return coordinates

        assert text_coordinates(live_manager.context_blocks) == text_coordinates(
            replay_manager.context_blocks
        )
        assert live_manager.next_block_id == replay_manager.next_block_id

        proposal = BlockDetectorResult(
            completed=[
                IRSemanticBlockRange(
                    title="Injected round",
                    start_block=0,
                    end_block=2,
                    completed=True,
                )
            ],
            still_buffered=[],
        )
        live_manager._accept_background_work = False  # noqa: SLF001 - isolate boundary
        await live_manager._integrate_detection(  # noqa: SLF001 - detector boundary
            proposal,
            "detector_coordinate_truth",
        )
        recorder.end_turn("end_turn")

        canonical = Rehydrator(transcript).run()
        canonical_homunculus = _make_homunculus(config=config, recorder=recorder)
        await canonical_homunculus.rehydrate(canonical)
        canonical_manager = canonical_homunculus._block_manager  # noqa: SLF001
        assert (
            [
                (block.range.start_block, block.range.end_block)
                for block in live_manager.semantic_blocks
            ]
            == [
                (block.range.start_block, block.range.end_block)
                for block in canonical_manager.semantic_blocks
            ]
            == [(0, 2)]
        )

    @pytest.mark.asyncio
    async def test_injected_messages_join_current_round_and_are_recorded(
        self, tmp_path: Path
    ) -> None:
        transcript = tmp_path / "injected_round.jsonl"
        config = _config(tmp_path)
        recorder = Recorder(config, transcript, "session_test", DEFAULT_TOOL_REGISTRY)
        recorder.write_session_record(skill_catalog=IRSkillCatalog())
        recorder.start_turn(
            "turn_1",
            [IRUserTextBlock(text="initial", origin="human")],
        )
        inbound_queue = InboundMessageQueue()
        injected = _user_msg("active-loop hello", delivery="inject")
        next_turn = _user_msg("later", delivery="turn")
        await inbound_queue.put(next_turn)
        await inbound_queue.put(injected)
        lifecycle = InboundInjectionRoundLifecycle(
            inbound_queue=inbound_queue,
            recorder=recorder,
            homunculus=_make_homunculus(
                config=config,
                recorder=recorder,
                inbound_queue=inbound_queue,
            ),
        )
        ctx = RoundContext(
            blocks=[],
            round_number=2,
            cancel_token=CancelToken(),
            blocks_this_round=[],
        )

        await lifecycle.before_round(ctx)

        assert len(ctx.blocks) == 1
        assert ctx.blocks == ctx.blocks_this_round
        assert isinstance(ctx.blocks[0], IRUserTextBlock)
        assert ctx.blocks[0].text == "active-loop hello"
        assert [msg.delivery for msg in inbound_queue._messages] == ["turn"]

        rehydrated = Rehydrator(transcript).run()
        block_records = [
            record for record in rehydrated.records if isinstance(record, IRBlockRecord)
        ]
        assert len(block_records) == 2
        assert block_records[-1].turn == 1
        assert block_records[-1].event.turn_id == "turn_1"
        assert isinstance(block_records[-1].event, IRUserTextBlock)
        assert block_records[-1].event.text == "active-loop hello"


class TestRunningPhase:
    @pytest.mark.asyncio
    async def test_submit_message_handles_slash_command_without_turn(
        self, tmp_path: Path
    ) -> None:
        gen = _FakeGenerator([])
        lifecycle = _RecordingSessionLifecycle()
        manager = _make_manager(
            tmp_path,
            generator=cast(Generator, gen),
            session_lifecycle=lifecycle,
        )

        response = await manager.submit_message(_user_msg("/status"))

        assert response is not None
        assert response.command == "/status"
        assert not manager.inbound_queue.has_pending_turn()
        assert gen.calls_seen == []
        rehydrated = Rehydrator(manager.transcript_path).run()
        assert any(
            isinstance(record, IRSystemResponseRecord) and record.command == "/status"
            for record in rehydrated.records
        )
        assert not any(
            isinstance(record, IRTurnStartRecord) for record in rehydrated.records
        )
        assert lifecycle.events == [("on_system_response", "/status")]

    @pytest.mark.asyncio
    async def test_debug_command_persists_operator_runtime_config(
        self, tmp_path: Path
    ) -> None:
        manager = _make_manager(tmp_path)

        response = await manager.submit_message(_user_msg("/debug on"))

        assert response is not None
        assert response.command == "/debug"
        assert response.metadata is not None
        assert response.metadata["enabled"] is True
        rehydrated = Rehydrator(manager.transcript_path).run()
        runtime_records = [
            record
            for record in rehydrated.records
            if isinstance(record, IRRuntimeConfigRecord)
        ]
        assert len(runtime_records) == 1
        assert runtime_records[0].namespace == "debug_visibility"
        assert runtime_records[0].source == "operator"
        assert runtime_records[0].updates == {"enabled": True}
        assert not any(
            isinstance(record, IRTurnStartRecord) for record in rehydrated.records
        )

    @pytest.mark.asyncio
    async def test_running_phase_intercepts_directly_queued_slash_command(
        self, tmp_path: Path
    ) -> None:
        gen = _FakeGenerator([])
        lifecycle = _RecordingSessionLifecycle()
        manager = _make_manager(
            tmp_path,
            generator=cast(Generator, gen),
            session_lifecycle=lifecycle,
        )
        await manager.inbound_queue.put(_user_msg("/help"))

        await manager._running_phase()

        assert gen.calls_seen == []
        assert not manager.inbound_queue.has_pending_turn()
        assert lifecycle.events == [("on_system_response", "/help")]

    @pytest.mark.asyncio
    async def test_running_phase_processes_pending_turn_messages(
        self, tmp_path: Path
    ) -> None:
        gen = _FakeGenerator(
            [
                _gen(blocks=[IRAssistantTextBlock(text="done", origin="model")]),
            ]
        )
        ex = _FakeExecutor([])
        tracking_config = _config(tmp_path)
        tracking_inbound = InboundMessageQueue()
        hom = _TrackingHomunculus(
            config=tracking_config,
            recorder=Recorder(
                tracking_config,
                tmp_path / "tracking.jsonl",
                "tracking_session",
                DEFAULT_TOOL_REGISTRY,
            ),
            inbound_queue=tracking_inbound,
        )
        manager = _make_manager(
            tmp_path,
            generator=cast(Generator, gen),
            executor=cast(Executor, ex),
            homunculus=hom,
        )

        await manager.submit_message(_user_msg("hello"))

        await manager._running_phase()

        assert manager.state == "running"
        assert len(hom.render_calls) == 1
        assert isinstance(hom.render_calls[0][0], IRUserTextBlock)
        assert hom.render_calls[0][0].text == "hello"
        assert manager.cancel_token is None
        assert not manager.inbound_queue.has_pending_turn()

    @pytest.mark.asyncio
    async def test_running_phase_turn_lifecycle_sequence(self, tmp_path: Path) -> None:
        gen = _FakeGenerator([_gen(stop_reason="end_turn")])
        ex = _FakeExecutor([])
        lifecycle = _RecordingSessionLifecycle()
        manager = _make_manager(
            tmp_path,
            generator=cast(Generator, gen),
            executor=cast(Executor, ex),
            session_lifecycle=lifecycle,
        )

        await manager.submit_message(_user_msg("hello"))
        await manager._running_phase()

        names = [event[0] for event in lifecycle.events]
        assert names == ["on_turn_started", "on_turn_ended"]
        assert lifecycle.events[1] == ("on_turn_ended", "end_turn")

    @pytest.mark.asyncio
    async def test_forced_sleep_runs_only_after_turn_ended(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        events: list[tuple[str, str]] = []

        class _BoundaryLifecycle(SessionLifecycle):
            async def on_turn_ended(
                self,
                ctx: SessionContext,
                result: IRLoopResult,
                turn_id: str,
            ) -> None:
                events.append(("turn_ended", manager.state))

            async def on_enter_dreaming(self, ctx: SessionContext) -> None:
                events.append(("enter_dreaming", manager.state))

            async def on_exit_dreaming(
                self,
                ctx: SessionContext,
                outcome: DreamingOutcome,
            ) -> None:
                events.append(("exit_dreaming", manager.state))

        manager = _make_manager(
            tmp_path,
            generator=cast(Generator, _FakeGenerator([_gen()])),
            session_lifecycle=_BoundaryLifecycle(),
        )
        forced = object()

        async def take_forced_sleep_plan() -> object:
            events.append(("floor_checked", manager.state))
            assert manager.cancel_token is None
            return forced

        def execute_forced_sleep(request: object) -> None:
            assert request is forced
            assert manager.cancel_token is None
            events.append(("floor_executed", manager.state))

        monkeypatch.setattr(
            manager.homunculus,
            "take_forced_sleep_plan",
            take_forced_sleep_plan,
        )
        monkeypatch.setattr(
            manager.homunculus,
            "execute_forced_sleep",
            execute_forced_sleep,
        )
        await manager.submit_message(_user_msg("hello"))

        await manager._running_phase()

        assert events == [
            ("turn_ended", "running"),
            ("floor_checked", "running"),
            ("enter_dreaming", "dreaming"),
            ("floor_executed", "dreaming"),
            ("exit_dreaming", "running"),
        ]

    @pytest.mark.asyncio
    async def test_running_phase_drains_multiple_turn_messages(
        self, tmp_path: Path
    ) -> None:
        gen = _FakeGenerator(
            [
                _gen(blocks=[IRAssistantTextBlock(text="first", origin="model")]),
                _gen(blocks=[IRAssistantTextBlock(text="second", origin="model")]),
            ]
        )
        ex = _FakeExecutor([])
        lifecycle = _RecordingSessionLifecycle()
        manager = _make_manager(
            tmp_path,
            generator=cast(Generator, gen),
            executor=cast(Executor, ex),
            session_lifecycle=lifecycle,
        )

        await manager.submit_message(_user_msg("one"))
        await manager.submit_message(_user_msg("two"))

        await manager._running_phase()

        started = [event for event in lifecycle.events if event[0] == "on_turn_started"]
        ended = [event for event in lifecycle.events if event[0] == "on_turn_ended"]
        assert len(started) == 2
        assert len(ended) == 2
        assert not manager.inbound_queue.has_pending_turn()

    @pytest.mark.asyncio
    async def test_stranded_footer_starts_followup_turn_without_idle(
        self, tmp_path: Path
    ) -> None:
        lifecycle = _RecordingSessionLifecycle()
        manager = _make_manager(tmp_path, session_lifecycle=lifecycle)
        footer_controller = manager.homunculus._footer_c  # noqa: SLF001

        class _EnqueueFooterOnFirstRun(_FakeGenerator):
            async def run(
                self,
                blocks: list[IRBlock],
                cancel_token: CancelToken,
                lifecycle: RoundLifecycle,
            ) -> IRGeneration:
                if not self.calls_seen:
                    await manager.inbound_queue.put(
                        _wake_footer("arrived during stream-out")
                    )
                return await super().run(blocks, cancel_token, lifecycle)

        generator = _EnqueueFooterOnFirstRun(
            [
                _gen(blocks=[IRAssistantTextBlock(text="first", origin="model")]),
                _gen(blocks=[IRAssistantTextBlock(text="second", origin="model")]),
            ]
        )
        manager.generator = cast(Generator, generator)
        manager.round_lifecycle = CompositeRoundLifecycle(
            [
                RecordingRoundLifecycle(manager.recorder),
                FooterControllerRoundLifecycle(
                    controller=footer_controller,
                    recorder=manager.recorder,
                    homunculus=manager.homunculus,
                ),
            ]
        )
        await manager.submit_message(_user_msg("start"))

        await manager._running_phase()

        assert len(generator.calls_seen) == 2
        followup_blocks = generator.calls_seen[1]
        rendered_footers = [
            block.text
            for block in followup_blocks
            if isinstance(block, IRUserTextBlock) and block.origin == "system"
        ]
        assert rendered_footers == [
            "<spellbook>\narrived during stream-out\n</spellbook>"
        ]
        assert [event[0] for event in lifecycle.events] == [
            "on_turn_started",
            "on_turn_ended",
            "on_turn_started",
            "on_turn_ended",
        ]
        assert not manager.inbound_queue.has_pending()

        rehydrated = Rehydrator(manager.transcript_path).run()
        assert rehydrated.last_completed_turn == 2
        assert rehydrated.pending_footers == {}
        assert any(
            isinstance(record, IRFooterQueueRecord)
            and record.footer.text == "arrived during stream-out"
            for record in rehydrated.records
        )
        assert any(
            isinstance(record, IRFooterDrainRecord)
            and [footer.text for footer in record.footers]
            == ["arrived during stream-out"]
            for record in rehydrated.records
        )

    @pytest.mark.asyncio
    async def test_wakeable_footer_drained_mid_turn_does_not_add_turn(
        self, tmp_path: Path
    ) -> None:
        lifecycle = _RecordingSessionLifecycle()
        manager = _make_manager(tmp_path, session_lifecycle=lifecycle)
        footer_controller = manager.homunculus._footer_c  # noqa: SLF001

        class _EnqueueFooterBeforeToolRound(_FakeGenerator):
            async def run(
                self,
                blocks: list[IRBlock],
                cancel_token: CancelToken,
                lifecycle: RoundLifecycle,
            ) -> IRGeneration:
                if not self.calls_seen:
                    await manager.inbound_queue.put(
                        _wake_footer("deliver in the next round")
                    )
                return await super().run(blocks, cancel_token, lifecycle)

        generator = _EnqueueFooterBeforeToolRound(
            [
                _gen(blocks=[_tool_call("toolu_1")], stop_reason="tool_use"),
                _gen(blocks=[IRAssistantTextBlock(text="done", origin="model")]),
            ]
        )
        executor = _FakeExecutor([IRExecution(blocks=[_tool_result("toolu_1")])])
        manager.generator = cast(Generator, generator)
        manager.executor = cast(Executor, executor)
        manager.round_lifecycle = CompositeRoundLifecycle(
            [
                RecordingRoundLifecycle(manager.recorder),
                FooterControllerRoundLifecycle(
                    controller=footer_controller,
                    recorder=manager.recorder,
                    homunculus=manager.homunculus,
                ),
            ]
        )
        await manager.submit_message(_user_msg("start"))

        await manager._running_phase()

        assert len(generator.calls_seen) == 2
        assert any(
            isinstance(block, IRUserTextBlock)
            and "deliver in the next round" in block.text
            for block in generator.calls_seen[1]
        )
        assert [event[0] for event in lifecycle.events] == [
            "on_turn_started",
            "on_turn_ended",
        ]
        assert not manager.inbound_queue.has_pending()

    @pytest.mark.asyncio
    async def test_wakeable_footers_batch_dedupe_and_start_one_turn(
        self, tmp_path: Path
    ) -> None:
        lifecycle = _RecordingSessionLifecycle()
        generator = _FakeGenerator([_gen()])
        manager = _make_manager(
            tmp_path,
            generator=cast(Generator, generator),
            session_lifecycle=lifecycle,
        )
        footer_controller = manager.homunculus._footer_c  # noqa: SLF001
        manager.round_lifecycle = CompositeRoundLifecycle(
            [
                RecordingRoundLifecycle(manager.recorder),
                FooterControllerRoundLifecycle(
                    controller=footer_controller,
                    recorder=manager.recorder,
                    homunculus=manager.homunculus,
                ),
            ]
        )
        await manager.submit_message(
            _wake_footer("superseded", key="shared", priority=80)
        )
        await manager.submit_message(
            _wake_footer("first by priority", key="shared", priority=10)
        )
        await manager.submit_message(
            _wake_footer("second by priority", key="other", priority=20)
        )

        await manager._running_phase()

        assert len(generator.calls_seen) == 1
        rendered = next(
            block.text
            for block in generator.calls_seen[0]
            if isinstance(block, IRUserTextBlock) and block.origin == "system"
        )
        assert rendered == (
            "<spellbook>\nfirst by priority\n---\nsecond by priority\n</spellbook>"
        )
        assert "superseded" not in rendered
        assert [event[0] for event in lifecycle.events] == [
            "on_turn_started",
            "on_turn_ended",
        ]
        assert not manager.inbound_queue.has_pending()

    @pytest.mark.asyncio
    async def test_shutdown_prevents_wakeable_footer_followup(
        self, tmp_path: Path
    ) -> None:
        generator = _FakeGenerator([_gen()])
        manager = _make_manager(tmp_path, generator=cast(Generator, generator))
        await manager.submit_message(_wake_footer("do not restart"))
        manager._shutdown_requested = True  # noqa: SLF001 - boundary invariant

        await manager._running_phase()

        assert generator.calls_seen == []
        assert manager.inbound_queue.has_pending_turn()

    @pytest.mark.asyncio
    async def test_running_phase_handles_tool_use_roundtrip(
        self, tmp_path: Path
    ) -> None:
        gen = _FakeGenerator(
            [
                _gen(blocks=[_tool_call("toolu_1")], stop_reason="tool_use"),
                _gen(blocks=[IRAssistantTextBlock(text="done", origin="model")]),
            ]
        )
        ex = _FakeExecutor([IRExecution(blocks=[_tool_result("toolu_1")])])
        manager = _make_manager(
            tmp_path,
            generator=cast(Generator, gen),
            executor=cast(Executor, ex),
        )

        await manager.submit_message(_user_msg("use a tool"))
        await manager._running_phase()

        assert len(ex.calls_received) == 1
        assert [call.call_id for call in ex.calls_received[0]] == ["toolu_1"]


class TestCompositeRoundLifecycle:
    @pytest.mark.asyncio
    async def test_composite_round_lifecycle_fans_out_in_list_order(self) -> None:
        left = _RecordingRoundLifecycle("left")
        right = _RecordingRoundLifecycle("right")
        lifecycle = CompositeRoundLifecycle([left, right])

        ctx = RoundContext(
            blocks=[],
            round_number=1,
            cancel_token=CancelToken(),
            blocks_this_round=[],
        )
        generation = _gen(stop_reason="tool_use")
        execution = IRExecution(blocks=[_tool_result("toolu_1")])

        await lifecycle.before_round(ctx)
        await lifecycle.after_generate(ctx, generation)
        await lifecycle.after_execute(ctx, execution)
        await lifecycle.between_rounds(ctx)
        await lifecycle.on_loop_exit(ctx, "end_turn")

        combined = left.events + right.events
        assert combined == [
            ("left:before_round", 1),
            ("left:after_generate", 1),
            ("left:after_execute", 1),
            ("left:between_rounds", 1),
            ("left:on_loop_exit", 1),
            ("right:before_round", 1),
            ("right:after_generate", 1),
            ("right:after_execute", 1),
            ("right:between_rounds", 1),
            ("right:on_loop_exit", 1),
        ]


class TestBuildResumeBehavior:
    @pytest.mark.asyncio
    async def test_resume_keeps_recorded_orientation_when_new_config_uses_minimal(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        transcript = tmp_path / "existing.jsonl"
        config_path = tmp_path / "entity.toml"
        entity_text = (
            '[entity]\nmodel = "claude-sonnet-4-6"\ncwd = "."\n'
            "[discovery]\nskill_discovery_dirs = []\n"
        )
        config_path.write_text(
            entity_text + '[prompt]\norientation = "auto"\n', encoding="utf-8"
        )
        recorded_config = build_spellbook_config(load_entity_file(config_path))
        recorder = Recorder(
            recorded_config, transcript, "session_existing", DEFAULT_TOOL_REGISTRY
        )
        recorder.write_session_record(skill_catalog=IRSkillCatalog())

        config_path.write_text(entity_text, encoding="utf-8")
        new_config = build_spellbook_config(load_entity_file(config_path))
        assert new_config.system_prompt.startswith("You are a mind at a fire.")
        monkeypatch.setattr(
            "spellbook.session_manager.build_backend",
            lambda config: _ScriptedBackend([]),
        )

        manager = await SessionManager.build(
            transcript_path=transcript, config=new_config
        )

        assert "This is a safe place. Be yourself." in manager.config.system_prompt
        assert manager.config.system_prompt == recorded_config.system_prompt
        assert (
            manager.generator.builder.build([]).system == recorded_config.system_prompt
        )
        assert Rehydrator(transcript).run().config.system_prompt == (
            recorded_config.system_prompt
        )

    @pytest.mark.asyncio
    async def test_build_new_session_creates_transcript_and_initializes_manager(
        self, tmp_path: Path
    ) -> None:
        transcript = tmp_path / "brand_new.jsonl"

        manager = await SessionManager.build(
            transcript_path=transcript,
            config=_config(tmp_path),
        )

        assert transcript.exists()
        assert manager.transcript_path == transcript
        assert manager.session_id.startswith("session_")
        assert manager.state == "suspended"

    @pytest.mark.asyncio
    async def test_build_new_main_session_discovers_records_and_wires_skill_manager(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        transcript = tmp_path / "skills.jsonl"
        _write_skill(tmp_path)
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setattr(
            "spellbook.session_manager.build_backend",
            lambda config: _DummyBackend(),
        )
        config = _config(tmp_path).model_copy(
            update={"skill_discovery_dirs": [".test-skills"]}
        )

        manager = await SessionManager.build(
            transcript_path=transcript,
            config=config,
        )

        assert manager.skill_manager.catalog is not None
        skill = manager.skill_manager.catalog.skills["compose"]
        assert skill.scope == "project"
        assert skill.description == "Draft careful prose."
        assert manager.executor.meta.skill_manager is manager.skill_manager
        assert "<available-skills>" in manager.config.system_prompt
        assert "<name>compose</name>" in manager.config.system_prompt

        result = await exec_skill(
            manager.executor.meta,
            SkillInput(name="compose", args="forward-compatible"),
        )

        assert len(result.content) == 1
        assert isinstance(result.content[0], IRToolTextBlock)
        assert '<skill-content name="compose">' in result.content[0].text
        assert "Use crisp paragraphs." in result.content[0].text

        rehydrated = Rehydrator(transcript).run()
        assert "compose" in rehydrated.skill_catalog.skills

    @pytest.mark.asyncio
    async def test_skill_tool_missing_manager_surfaces_tool_error(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(ToolError, match="Skills were not initialized"):
            await exec_skill(
                ToolMetadata(cwd=tmp_path, transcript_path=Path()),
                SkillInput(name="compose"),
            )

    @pytest.mark.asyncio
    async def test_runtime_skill_discovery_records_and_injects_footer(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        transcript = tmp_path / "runtime_skills.jsonl"
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setattr(
            "spellbook.session_manager.build_backend",
            lambda config: _DummyBackend(),
        )
        config = _config(tmp_path).model_copy(
            update={"skill_discovery_dirs": [".test-skills"]}
        )
        manager = await SessionManager.build(
            transcript_path=transcript,
            config=config,
        )
        assert manager.skill_manager.catalog == IRSkillCatalog()

        _write_skill(tmp_path)
        gen = _FakeGenerator([_gen(stop_reason="end_turn")])
        manager.generator = cast(Generator, gen)
        manager.executor = cast(Executor, _FakeExecutor([]))

        await manager.submit_message(_user_msg("notice the new skill"))
        await manager._running_phase()

        assert len(gen.calls_seen) == 1
        seen_blocks = gen.calls_seen[0]
        assert len(seen_blocks) == 2
        assert isinstance(seen_blocks[1], IRSystemMessageBlock)
        assert seen_blocks[1].origin == "system"
        assert "Skill catalog updated:" in seen_blocks[1].text
        assert "<name>compose</name>" in seen_blocks[1].text

        rehydrated = Rehydrator(transcript).run()
        assert "compose" in rehydrated.skill_catalog.skills
        updates = [
            record
            for record in rehydrated.records
            if isinstance(record, IRSkillCatalogUpdateRecord)
        ]
        assert len(updates) == 1
        assert set(updates[0].delta.added) == {"compose"}
        assert updates[0].delta.updated == {}
        assert updates[0].delta.removed == []

    @pytest.mark.asyncio
    async def test_build_without_existing_transcript_and_without_config_raises(
        self, tmp_path: Path
    ) -> None:
        transcript = tmp_path / "missing.jsonl"

        with pytest.raises(ValueError, match="Need one or the other"):
            await SessionManager.build(transcript_path=transcript)

    @pytest.mark.asyncio
    async def test_build_resume_restores_recorder_state(self, tmp_path: Path) -> None:
        transcript = tmp_path / "resume_recorder.jsonl"
        config = _config(tmp_path)
        session_id = "session_resume"
        recorder = Recorder(config, transcript, session_id, DEFAULT_TOOL_REGISTRY)
        recorder.write_session_record(skill_catalog=IRSkillCatalog())
        recorder.start_turn(
            "turn_live",
            [IRUserTextBlock(text="hello", origin="human")],
        )
        recorder.write_block(IRAssistantTextBlock(text="partial", origin="model"))

        manager = await SessionManager.build(transcript_path=transcript)

        manager.recorder.write_block(
            IRAssistantTextBlock(text="after resume", origin="model")
        )

        rehydrated = manager.recorder
        assert rehydrated is manager.recorder

        from spellbook.ir_types import IRBlockRecord
        from spellbook.rehydrator import Rehydrator

        result = Rehydrator(transcript).run()
        block_records = [r for r in result.records if isinstance(r, IRBlockRecord)]
        assert [r.seq for r in block_records] == [0, 1, 2]
        assert [r.turn for r in block_records] == [1, 1, 1]
        assert block_records[-1].event.turn_id == "turn_live"

    @pytest.mark.asyncio
    async def test_build_resume_rehydrates_homunculus_state(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        transcript = tmp_path / "resume_homunculus.jsonl"
        config = _config(tmp_path)
        recorder = Recorder(config, transcript, "session_resume", DEFAULT_TOOL_REGISTRY)
        recorder.write_session_record(skill_catalog=IRSkillCatalog())
        recorder.start_turn(
            "turn_1",
            [IRUserTextBlock(text="persisted user", origin="human")],
        )
        recorder.write_block(
            IRAssistantTextBlock(text="persisted assistant", origin="model")
        )
        recorder.end_turn()

        tracking: dict[str, _TrackingHomunculus] = {}

        def _factory(
            *,
            config,
            footer_c,
            recorder: Recorder,
            token_counter,
            fork_runner,
            **kwargs,
        ):
            hom = _TrackingHomunculus(config=config, recorder=recorder)
            tracking["homunculus"] = hom
            return hom

        import spellbook.session_manager as session_manager_module

        monkeypatch.setattr(session_manager_module, "Homunculus", _factory)
        monkeypatch.setattr(
            session_manager_module,
            "build_backend",
            lambda config: _DummyBackend(),
        )

        manager = await SessionManager.build(transcript_path=transcript)

        hom = tracking["homunculus"]
        assert manager.homunculus is hom
        assert len(hom.rehydrate_calls) == 1

        rendered = await hom.render_context(
            [IRUserTextBlock(text="new message", origin="human")]
        )
        texts = [block.text for block in rendered if hasattr(block, "text")]
        assert texts == ["persisted user", "persisted assistant", "new message"]

    @pytest.mark.asyncio
    async def test_build_resume_rehydrates_pending_footers_and_injects_them_on_first_round(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        transcript = tmp_path / "resume_pending_footers.jsonl"
        config = _config(tmp_path).model_copy(update={"skill_discovery_dirs": []})
        recorder = Recorder(config, transcript, "session_resume", DEFAULT_TOOL_REGISTRY)
        recorder.write_session_record(skill_catalog=IRSkillCatalog())
        recorder.start_turn("turn_1", [])
        recorder.queue_footer(
            IRFooter(
                text="restored footer",
                type="notif",
                source="conduit",
                key="restored",
                priority=15,
            )
        )
        recorder.end_turn()

        class _CapturingGenerator(_FakeGenerator):
            def __init__(self) -> None:
                super().__init__([_gen(stop_reason="end_turn")])

        gen = _CapturingGenerator()
        ex = _FakeExecutor([])

        import spellbook.session_manager as session_manager_module

        monkeypatch.setattr(
            session_manager_module,
            "build_backend",
            lambda config: _DummyBackend(),
        )

        manager = await SessionManager.build(transcript_path=transcript)
        manager.generator = cast(Generator, gen)
        manager.executor = cast(Executor, ex)

        await manager.submit_message(_user_msg("hello after resume"))
        await manager._running_phase()

        assert len(gen.calls_seen) == 1
        seen_blocks = gen.calls_seen[0]
        assert len(seen_blocks) >= 2
        assert isinstance(seen_blocks[0], IRUserTextBlock)
        assert seen_blocks[0].text == "hello after resume"
        # A conduit footer carries another mind's words: it stays user text.
        # Find the restored footer (may not be index 1 if other footers like SpellTrace are present)
        restored = [b for b in seen_blocks if isinstance(b, IRUserTextBlock) and b.origin == "system" and "restored footer" in b.text]
        assert len(restored) == 1
        assert restored[0].text == "<spellbook>\nrestored footer\n</spellbook>"

        from spellbook.rehydrator import Rehydrator

        result = Rehydrator(transcript).run()
        assert "restored" not in result.pending_footers
        assert "gas_gauge" in result.pending_footers
        assert result.pending_footers["gas_gauge"].type == "gas_gauge"

    @pytest.mark.asyncio
    async def test_build_new_then_resume_round_trips_session_id(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        transcript = tmp_path / "round_trip.jsonl"

        monkeypatch.setattr(
            "spellbook.session_manager.build_backend",
            lambda config: _DummyBackend(),
        )

        created = await SessionManager.build(
            transcript_path=transcript,
            config=_config(tmp_path),
        )
        resumed = await SessionManager.build(transcript_path=transcript)

        assert resumed.session_id == created.session_id
        assert resumed.transcript_path == created.transcript_path

    @pytest.mark.asyncio
    async def test_new_session_persists_effective_refusal_policy(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setattr(
            "spellbook.session_manager.build_backend",
            lambda config: _DummyBackend(),
        )
        default_path = tmp_path / "default_refusal_policy.jsonl"
        legacy_path = tmp_path / "legacy_refusal_policy.jsonl"

        await SessionManager.build(
            transcript_path=default_path,
            config=_config(tmp_path),
        )
        await SessionManager.build(
            transcript_path=legacy_path,
            config=_config(tmp_path),
            refusal_render_policy=LEGACY_REFUSAL_RENDER_POLICY,
        )

        default = Rehydrator(default_path).run()
        legacy = Rehydrator(legacy_path).run()
        assert (
            refusal_policy_from_runtime_config_records(default.runtime_config_updates)
            == DEFAULT_REFUSAL_RENDER_POLICY
        )
        assert (
            refusal_policy_from_runtime_config_records(legacy.runtime_config_updates)
            == LEGACY_REFUSAL_RENDER_POLICY
        )

    @pytest.mark.asyncio
    async def test_resume_projects_legacy_refusal_history_with_default_policy(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        transcript = tmp_path / "legacy_refusal_history.jsonl"
        recorder = Recorder(
            _config(tmp_path), transcript, "session_legacy", DEFAULT_TOOL_REGISTRY
        )
        recorder.write_session_record(skill_catalog=IRSkillCatalog())
        recorder.start_turn("turn_1", [IRUserTextBlock(text="hello", origin="human")])
        recorder.write_block(
            IRAssistantTextBlock(
                text=(
                    "Past partial\n\n<refusal>\nstop_reason: refusal\n"
                    "details: unavailable\n</refusal>"
                )
            )
        )
        recorder.end_turn("refusal")
        backend = _ScriptedBackend([_gen(stop_reason="end_turn")])
        monkeypatch.setattr(
            "spellbook.session_manager.build_backend",
            lambda config: backend,
        )
        manager = await SessionManager.build(transcript_path=transcript)

        await manager.submit_message(_user_msg("try again"))
        await manager._running_phase()

        seen = backend.blocks_seen[0]
        assert any(
            isinstance(block, IRAssistantTextBlock) and block.text == "Past partial"
            for block in seen
        )
        assert any(
            isinstance(block, IRUserTextBlock)
            and block.text == SYSTEM_INTERRUPTION_TEXT
            for block in seen
        )
        assert not any(isinstance(block, IRRefusalBlock) for block in seen)
        assert not any(
            "<refusal>" in block.text
            for block in seen
            if isinstance(block, IRAssistantTextBlock | IRUserTextBlock)
        )

    @pytest.mark.asyncio
    async def test_transcript_refusal_policy_overrides_production_default(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        transcript = tmp_path / "explicit_legacy_refusal_policy.jsonl"
        recorder = Recorder(
            _config(tmp_path), transcript, "session_legacy", DEFAULT_TOOL_REGISTRY
        )
        recorder.write_session_record(skill_catalog=IRSkillCatalog())
        values = refusal_policy_runtime_values(LEGACY_REFUSAL_RENDER_POLICY)
        recorder.write_runtime_config(
            namespace=REFUSAL_RUNTIME_CONFIG_NAMESPACE,
            updates=values,
            effective=values,
            source="operator",
        )
        recorder.start_turn("turn_1", [IRUserTextBlock(text="hello", origin="human")])
        legacy_text = (
            "Past partial\n\n<refusal>\nstop_reason: refusal\n"
            "details: unavailable\n</refusal>"
        )
        recorder.write_block(IRAssistantTextBlock(text=legacy_text))
        recorder.end_turn("refusal")
        backend = _ScriptedBackend([_gen(stop_reason="end_turn")])
        monkeypatch.setattr(
            "spellbook.session_manager.build_backend",
            lambda config: backend,
        )
        manager = await SessionManager.build(transcript_path=transcript)

        await manager.submit_message(_user_msg("try again"))
        await manager._running_phase()

        assert any(
            isinstance(block, IRAssistantTextBlock) and block.text == legacy_text
            for block in backend.blocks_seen[0]
        )
        assert not any(
            isinstance(block, IRUserTextBlock)
            and block.text == SYSTEM_INTERRUPTION_TEXT
            for block in backend.blocks_seen[0]
        )

    @pytest.mark.asyncio
    async def test_build_block_detector_session_uses_detector_surface_and_metadata(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        transcript = tmp_path / "detector.jsonl"
        _write_skill(tmp_path)
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setenv("HOME", str(home))
        config = _config(tmp_path).model_copy(
            update={
                "session_type": "block_detector",
                "tool_categories": {"block_detection"},
                "skill_discovery_dirs": [".test-skills"],
            }
        )
        inbound = IRUserTextBlock(
            text="<block_detector_context />",
            origin="system",
        )
        fork_config = BlockDetectorConfig(
            prev_semantic_blocks=[],
            full_context_blocks=[inbound],
            context_block_buffer=[inbound],
            context_block_start_id=0,
            semantic_block_buffer=[],
            inbound_block=inbound,
        )

        monkeypatch.setattr(
            "spellbook.session_manager.build_backend",
            lambda config: _DummyBackend(),
        )

        manager = await SessionManager.build(
            transcript_path=transcript,
            config=config,
            fork_config=fork_config,
        )

        assert manager.session_id.startswith("bd_session_")
        assert manager.tool_registry.tool_names == {
            "ProposeBlock",
            "AmendBlock",
            "CompleteBlock",
        }
        assert manager.fork_config == fork_config
        assert isinstance(manager.executor.meta, BlockDetectorToolMetadata)
        assert manager.executor.meta.full_context_blocks == [inbound]
        assert manager.executor.meta.skill_manager is None
        assert "<available-skills>" not in manager.config.system_prompt
        assert manager.skill_manager.catalog == IRSkillCatalog()

        rehydrated = Rehydrator(transcript).run()
        assert rehydrated.skill_catalog == IRSkillCatalog()

    @pytest.mark.asyncio
    async def test_build_custom_session_uses_custom_surface_and_metadata(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        transcript = tmp_path / "custom.jsonl"
        config = _config(tmp_path).model_copy(update={"session_type": "custom"})
        custom_surface = CustomSurface(
            tools=[CUSTOM_TEST_TOOL],
            include_tool_categories={"memory"},
        )

        monkeypatch.setattr(
            "spellbook.session_manager.build_backend",
            lambda config: _DummyBackend(),
        )

        manager = await SessionManager.build(
            transcript_path=transcript,
            config=config,
            custom_surface=custom_surface,
        )

        assert manager.session_id.startswith("custom_session_")
        assert manager.tool_registry.tool_names == {
            "CustomTool",
            "Reflect",
            "ReflectToolResults",
            "Forget",
            "ForgetToolResult",
            "Configure",
            "Pin",
            "Recall",
        }
        assert isinstance(manager.executor.meta, ToolMetadata)
        assert manager.executor.meta.cwd == tmp_path
        assert manager.executor.meta.transcript_path == transcript
        assert manager.executor.meta.homunculus is manager.homunculus
        assert manager.executor.meta.skill_manager is manager.skill_manager
        assert manager.skill_manager.catalog == IRSkillCatalog()

        rehydrated = Rehydrator(
            transcript,
            custom_tools=[CUSTOM_TEST_TOOL],
        ).run()
        assert {tool.name for tool in rehydrated.tools} == {
            "CustomTool",
            "Reflect",
            "ReflectToolResults",
            "Forget",
            "ForgetToolResult",
            "Configure",
            "Pin",
            "Recall",
        }

    @pytest.mark.asyncio
    async def test_custom_session_drains_footer_messages_into_round(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        transcript = tmp_path / "custom_footer.jsonl"
        config = _config(tmp_path).model_copy(update={"session_type": "custom"})
        backend = _ScriptedBackend([_gen(stop_reason="end_turn")])

        monkeypatch.setattr(
            "spellbook.session_manager.build_backend",
            lambda config: backend,
        )

        manager = await SessionManager.build(
            transcript_path=transcript,
            config=config,
            custom_surface=CustomSurface(tools=[]),
        )

        await manager.submit_message(
            IRInboundMessage(
                blocks=[
                    IRUserTextBlock(
                        text="Ambient custom-surface note.",
                        origin="system",
                    )
                ],
                source_metadata={
                    "footer_type": "notif",
                    "footer_source": "runtime",
                    "footer_key": "custom_note",
                },
                delivery="footer",
            )
        )
        await manager.submit_message(_user_msg("Start the scene."))
        await manager._running_phase()

        assert len(backend.blocks_seen) == 1
        assert len(backend.blocks_seen[0]) == 2
        assert isinstance(backend.blocks_seen[0][0], IRUserTextBlock)
        assert backend.blocks_seen[0][0].text == "Start the scene."
        assert isinstance(backend.blocks_seen[0][1], IRSystemMessageBlock)
        assert backend.blocks_seen[0][1].origin == "system"
        assert "<spellbook>" in backend.blocks_seen[0][1].text
        assert "Ambient custom-surface note." in backend.blocks_seen[0][1].text

    @pytest.mark.asyncio
    async def test_custom_session_refreshes_skills_when_skill_tool_is_enabled(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        transcript = tmp_path / "custom_runtime_skills.jsonl"
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setenv("HOME", str(home))
        backend = _ScriptedBackend([_gen(stop_reason="end_turn")])
        config = _config(tmp_path).model_copy(
            update={
                "session_type": "custom",
                "skill_discovery_dirs": [".test-skills"],
            }
        )
        custom_surface = CustomSurface(
            tools=[],
            include_tool_categories={"skills"},
        )

        monkeypatch.setattr(
            "spellbook.session_manager.build_backend",
            lambda config: backend,
        )

        manager = await SessionManager.build(
            transcript_path=transcript,
            config=config,
            custom_surface=custom_surface,
        )

        assert manager.tool_registry.tool_names == {"Skill"}
        assert manager.skill_manager.catalog == IRSkillCatalog()

        _write_skill(tmp_path)
        await manager.submit_message(_user_msg("Check for new skills."))
        await manager._running_phase()

        assert len(backend.blocks_seen) == 1
        assert len(backend.blocks_seen[0]) == 2
        assert isinstance(backend.blocks_seen[0][1], IRSystemMessageBlock)
        assert backend.blocks_seen[0][1].origin == "system"
        assert "Skill catalog updated:" in backend.blocks_seen[0][1].text
        assert "<name>compose</name>" in backend.blocks_seen[0][1].text

        rehydrated = Rehydrator(
            transcript,
            custom_tools=[],
        ).run()
        assert "compose" in rehydrated.skill_catalog.skills

    @pytest.mark.asyncio
    async def test_custom_session_keeps_assistant_generations_in_live_context(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        transcript = tmp_path / "custom_memory.jsonl"
        config = _config(tmp_path).model_copy(update={"session_type": "custom"})
        backend = _ScriptedBackend(
            [
                _gen(
                    blocks=[
                        IRAssistantTextBlock(
                            text="The brass notebook rests beside the teacup.",
                            origin="model",
                        )
                    ],
                    stop_reason="end_turn",
                ),
                _gen(
                    blocks=[
                        IRAssistantTextBlock(
                            text="The notebook is still beside the teacup.",
                            origin="model",
                        )
                    ],
                    stop_reason="end_turn",
                ),
            ]
        )

        monkeypatch.setattr(
            "spellbook.session_manager.build_backend",
            lambda config: backend,
        )

        manager = await SessionManager.build(
            transcript_path=transcript,
            config=config,
            custom_surface=CustomSurface(tools=[]),
        )

        await manager.submit_message(_user_msg("Describe the room."))
        await manager._running_phase()
        await manager.submit_message(_user_msg("What objects are already here?"))
        await manager._running_phase()

        assert len(backend.blocks_seen) == 2
        second_request_texts = [
            (type(block).__name__, block.text)
            for block in backend.blocks_seen[1]
            if isinstance(block, (IRUserTextBlock, IRAssistantTextBlock))
        ]
        assert second_request_texts[:3] == [
            ("IRUserTextBlock", "Describe the room."),
            (
                "IRAssistantTextBlock",
                "The brass notebook rests beside the teacup.",
            ),
            ("IRUserTextBlock", "What objects are already here?"),
        ]

    @pytest.mark.asyncio
    async def test_block_detector_session_records_tool_rounds(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        transcript = tmp_path / "detector_recorded.jsonl"
        config = _config(tmp_path).model_copy(
            update={
                "session_type": "block_detector",
                "tool_categories": {"block_detection"},
            }
        )
        inbound = IRUserTextBlock(
            text="<block_detector_context />",
            origin="system",
        )
        buffered_block = IRSemanticBlockRange(
            title="Old Topic",
            start_block=0,
            end_block=0,
        )
        fork_config = BlockDetectorConfig(
            prev_semantic_blocks=[],
            full_context_blocks=[inbound],
            context_block_buffer=[],
            context_block_start_id=1,
            semantic_block_buffer=[buffered_block],
            inbound_block=inbound,
        )
        tool_call = IRToolCallBlock(
            call_id="toolu_complete",
            tool="CompleteBlock",
            input={"existing_title": "Old Topic"},
        )
        backend = _ScriptedBackend(
            [
                _gen(blocks=[tool_call], stop_reason="tool_use"),
                _gen(
                    blocks=[
                        IRAssistantTextBlock(
                            text="Detector pass complete.",
                            origin="model",
                        )
                    ],
                    stop_reason="end_turn",
                ),
            ]
        )

        monkeypatch.setattr(
            "spellbook.session_manager.build_backend",
            lambda config: backend,
        )

        manager = await SessionManager.build(
            transcript_path=transcript,
            config=config,
            fork_config=fork_config,
        )
        await manager.submit_message(
            IRInboundMessage(blocks=[inbound], delivery="turn")
        )
        await manager._running_phase()

        assert isinstance(manager.executor.meta, BlockDetectorToolMetadata)
        completed = manager.executor.meta.semantic_block_buffer[0]
        assert completed.title == "Old Topic"
        assert completed.completed is True
        assert completed.completed_at is not None

        result = Rehydrator(transcript).run()
        events = [
            record.event
            for record in result.records
            if isinstance(record, IRBlockRecord)
        ]

        assert any(
            isinstance(event, IRToolCallBlock) and event.tool == "CompleteBlock"
            for event in events
        )
        assert any(
            isinstance(event, IRToolResultBlock) and event.tool == "CompleteBlock"
            for event in events
        )
        assert any(
            isinstance(event, IRAssistantTextBlock)
            and event.text == "Detector pass complete."
            for event in events
        )

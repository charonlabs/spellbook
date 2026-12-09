"""Shared primitives for the tool system.

A ``Tool`` is a frozen Pydantic model bundling the tool's name, input
schema (a Pydantic BaseModel subclass), exec function, and category.
Tools are generic over their input type — ``Tool[BashInput]`` binds
the exec signature to ``Callable[[ToolMetadata, BashInput], ...]``,
so the type system catches shape mismatches at construction.

``ToolExecutionResult`` is what a tool returns on success: IR content
blocks (text or image) and an arbitrary display dict for tool-card
rendering. Errors flow through ``ToolError`` instead; the Executor
catches and builds an error result block.

``ToolMetadata`` is the mutable dispatch context passed to every tool
(cwd, cancel_token). Kept as a dataclass because mutation and rich
types (CancelToken) make Pydantic awkward.

``TOOL_DESCS_DIR`` points at the markdown description directory.
Providers read per-tool descriptions from here when generating API
schemas; tools without a markdown file fall back to their input
model's docstring.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Awaitable,
    Callable,
    Generic,
    Literal,
    TypeVar,
)

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from spellbook.config import DEFAULT_PROVIDER_AUTH_URL, SpellbookConfig
from spellbook.fork import (
    BlockDetectorConfig,
    BlockSummarizerConfig,
    ForkConfig,
    QuantumForkConfig,
)
from spellbook.skills.manager import SkillManager

from ..cancel_token import CancelToken
from ..ir_types import (
    IRBlock,
    IRSemanticBlockRange,
    IRSemanticBlockSummary,
    IRToolRecord,
    IRToolResultContentBlock,
    StopReason,
)

if TYPE_CHECKING:
    from ..homunculus.homunculus import Homunculus
    from .provider_bash import ProviderBash
    from .python import PythonRuntime
    from ..session_lifecycle import DreamingRuntime


ToolCategory = Literal[
    "filesystem",
    "memory",
    "skills",
    "web",
    "thinking",
    "block_detection",
    "block_summarization",
    "chorus_tools",
    "body",
    "minecraft",
    "show",
]

TOOL_DESCS_DIR = Path(__file__).parent / "descs"
DEFAULT_MAX_READ_CHARS = 256_000


class ToolExecutionResult(BaseModel, frozen=True):
    """A result of a tool execution"""

    content: list[IRToolResultContentBlock]
    display: dict = Field(
        default_factory=dict
    )  # TODO: replace with real display types once those exist
    terminal_stop_reason: StopReason | None = None


@dataclass  # not pydantic because mutable, internal state
class ToolMetadata:
    cwd: Path
    transcript_path: Path
    max_read_chars: int = DEFAULT_MAX_READ_CHARS
    skill_manager: SkillManager | None = None
    homunculus: Homunculus | None = None
    cancel_token: CancelToken | None = None
    chorus_url: str | None = None
    chorus_entity_name: str | None = None
    body_url: str | None = None
    minecraft_url: str | None = None
    minecraft_surface: object | None = None
    show_public_host: str | None = None
    dreaming_runtime: DreamingRuntime | None = None
    # Set when config.provider_url routes Bash through the Provider sandbox.
    provider_bash: ProviderBash | None = None
    # Latest human-authored message; Provider safety-review context. Never
    # model output (maintained by HumanContextRoundLifecycle).
    last_human_message: str | None = None
    # Set when config.python_enabled: the session's background Python REPL.
    python_runtime: PythonRuntime | None = None


# I'm using inheritance here b/c idk how to do the union thingy with dataclasses
# This also feels weird to keep here - in general, we probably should think some
# more about how to do this in the forking/sub-session pattern
@dataclass
class BlockDetectorToolMetadata(ToolMetadata):
    prev_semantic_blocks: list[IRSemanticBlockRange] = field(default_factory=list)
    full_context_blocks: list[IRBlock] = field(default_factory=list)
    full_context_start_id: int = 0
    context_block_buffer: list[IRBlock] = field(default_factory=list)
    context_block_start_id: int = 0
    semantic_block_buffer: list[IRSemanticBlockRange] = field(default_factory=list)
    new_semantic_blocks: list[IRSemanticBlockRange] = field(default_factory=list)
    touched_block_titles: set[str] = field(default_factory=set)


@dataclass
class BlockSummarizerToolMetadata(ToolMetadata):
    new_summary: IRSemanticBlockSummary = field(default_factory=list)


@dataclass
class QuantumForkToolMetadata(ToolMetadata):
    submitted: JsonValue | None = None
    submit_called: bool = False


T = TypeVar("T", bound=BaseModel)


class Tool(BaseModel, Generic[T], frozen=True):
    """An item in the tool registry."""

    model_config = ConfigDict(extra="forbid")
    name: str
    input_model: type[T]
    exec: Callable[[ToolMetadata, T], Awaitable[ToolExecutionResult]]
    category: ToolCategory


class ToolError(Exception):
    """Error during tool parsing or execution. Message is safe to return to the model."""

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


def build_tool_metadata(
    config: SpellbookConfig,
    transcript_path: Path,
    homunculus: Homunculus | None,
    skill_manager: SkillManager | None,
    fork_config: ForkConfig | None,
) -> ToolMetadata:
    match config.profile.tool_metadata:
        case "standard":
            return ToolMetadata(
                cwd=config.cwd,
                transcript_path=transcript_path,
                homunculus=homunculus,
                skill_manager=skill_manager,
                chorus_url=config.chorus_url,
                chorus_entity_name=config.chorus_entity_name,
                body_url=config.body_url,
                minecraft_url=config.minecraft_url,
                minecraft_surface=_build_minecraft_surface(config.minecraft_url),
                show_public_host=config.show_public_host,
                provider_bash=build_provider_bash(config),
                python_runtime=build_python_runtime(config),
            )
        case "block_detector":
            assert isinstance(fork_config, BlockDetectorConfig)
            return BlockDetectorToolMetadata(
                cwd=config.cwd,
                transcript_path=transcript_path,
                homunculus=homunculus,
                prev_semantic_blocks=fork_config.prev_semantic_blocks,
                full_context_blocks=fork_config.full_context_blocks,
                full_context_start_id=(
                    fork_config.full_context_start_id
                    if fork_config.full_context_start_id is not None
                    else fork_config.context_block_start_id
                ),
                context_block_buffer=fork_config.context_block_buffer,
                context_block_start_id=fork_config.context_block_start_id,
                semantic_block_buffer=fork_config.semantic_block_buffer,
                new_semantic_blocks=[],
                touched_block_titles=set(),
            )
        case "block_summarizer":
            assert isinstance(fork_config, BlockSummarizerConfig)
            return BlockSummarizerToolMetadata(
                cwd=config.cwd,
                transcript_path=transcript_path,
                homunculus=homunculus,
            )
        case "quantum":
            assert fork_config is None or isinstance(fork_config, QuantumForkConfig)
            return QuantumForkToolMetadata(
                cwd=config.cwd,
                transcript_path=transcript_path,
                max_read_chars=(
                    fork_config.read_budget_chars
                    if fork_config is not None
                    and fork_config.read_budget_chars is not None
                    else DEFAULT_MAX_READ_CHARS
                ),
                homunculus=homunculus,
                skill_manager=skill_manager,
                chorus_url=config.chorus_url,
                chorus_entity_name=config.chorus_entity_name,
                body_url=config.body_url,
                minecraft_url=config.minecraft_url,
                minecraft_surface=_build_minecraft_surface(config.minecraft_url),
                show_public_host=config.show_public_host,
                provider_bash=build_provider_bash(config),
            )


def tool_to_record(tool: Tool) -> IRToolRecord:
    desc_path = TOOL_DESCS_DIR / f"{tool.name}.md"
    if desc_path.exists():
        description = desc_path.read_text().strip()
    else:
        description = None
    input_schema = tool.input_model.model_json_schema()
    if description is not None:
        input_schema["description"] = description
    return IRToolRecord(
        name=tool.name,
        input_schema=input_schema,
        category=tool.category,
    )


def build_provider_bash(config: SpellbookConfig) -> ProviderBash | None:
    """The session's Provider adapter, or None for local (host) Bash."""
    if config.provider_url is None:
        return None
    from .provider_bash import ProviderBash

    if config.provider_token_file is not None:
        # Token mode: the token's subject is the identity. Only an explicit
        # provider_entity is checked against it (the Chorus name may differ).
        entity = config.provider_entity
    else:
        entity = config.provider_entity or config.chorus_entity_name
    if entity is None and config.provider_token_file is None:
        raise ValueError(
            "provider_url requires provider_entity or chorus_entity_name to name "
            "the Provider identity (or provider_token_file for token mode)."
        )
    return ProviderBash(
        provider_url=config.provider_url,
        auth_url=config.provider_auth_url or DEFAULT_PROVIDER_AUTH_URL,
        entity=entity,
        role=config.provider_role,
        sandbox_id=config.provider_sandbox_id,
        admin_token_file=config.provider_admin_token_file,
        token_file=config.provider_token_file,
        host_header=config.provider_host_header,
        allow_insecure_http=config.provider_allow_insecure_http,
        tls_verify=config.provider_tls_verify,
        ca_file=config.provider_ca_file,
    )


def build_python_runtime(config: SpellbookConfig) -> PythonRuntime | None:
    """The session's background Python REPL, or None when the tool is off."""
    if not config.python_enabled:
        return None
    from .python import PythonRuntime

    return PythonRuntime()


def _build_minecraft_surface(minecraft_url: str | None) -> object | None:
    if minecraft_url is None:
        return None
    from spellbook.minecraft_surface import MinecraftSurface

    return MinecraftSurface(minecraft_url=minecraft_url)

"""
Canonical IR types for the Spellbook Core rewrite. All systems will speak this language.

`turn_id` and `event_id` are TBD on exactly when/where they will be set.

`IRUserTextBlock` has `system` as origin on footer injections.

`IRStreamEvent` uses `kind` instead of `type` for legacy compat reasons, but can be changed if it proves to be annoying.
(same deal with `Record` and `ir`)

**OPEN**: How do we want to stream tool calls/results? Right now UIs get them just at the end of each API round, but do we want to stream
them at all? Options include streaming complete calls as the come in as one ToolCallEvent, or fine-grained stream the deltas. I'm leaning
against fine-grained streaming because that's a parsing and display nightmare. All current UI code currently doesn't handle streaming of
these and sees them via their own path. Further investigation warranted before we commit either way here.
"""

from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Sequence
from typing import Annotated, Any, Literal, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import SessionType, SpellbookConfig


class IRUserTextBlock(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    type: Literal["user_text"] = "user_text"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    turn_id: str | None = None
    event_id: str | None = None
    origin: Literal["human", "conduit", "system", "memory"]

    text: str


class IRSystemMessageBlock(BaseModel, frozen=True):
    """The harness speaking in its own voice, mid-conversation.

    Rendered as a ``role: "system"`` message where the provider and model
    support it (and only where the API allows one: right after a user turn,
    before an assistant turn). A system message is not a turn boundary, so
    footers sent this way don't fragment the model's tool loop into turns.
    Everywhere else it renders as user-turn text, exactly like a classic
    footer. Never carries other minds' words — those stay user text."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["system_message"] = "system_message"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    turn_id: str | None = None
    event_id: str | None = None
    origin: Literal["system"] = "system"

    text: str


def system_messages_as_user_text(blocks: Sequence["IRBlock"]) -> list["IRBlock"]:
    """Render harness system messages as classic footer text, for providers
    and surfaces without mid-conversation system messages."""
    return [
        IRUserTextBlock(
            text=block.text,
            origin="system",
            time=block.time,
            turn_id=block.turn_id,
            event_id=block.event_id,
        )
        if isinstance(block, IRSystemMessageBlock)
        else block
        for block in blocks
    ]


class IRAssistantTextBlock(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    type: Literal["assistant_text"] = "assistant_text"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    turn_id: str | None = None
    event_id: str | None = None
    origin: Literal["model"] = "model"

    text: str


RefusalSegmentKind = Literal[
    "text",
    "thinking_summary",
    "partial_tool_call_json",
]


class IRRefusalSegment(BaseModel, frozen=True):
    """One ordered piece of output observed before a provider refusal."""

    model_config = ConfigDict(extra="forbid")
    kind: RefusalSegmentKind
    text: str


class IRRefusalDetails(BaseModel, frozen=True):
    """Provider refusal metadata retained as transcript truth."""

    model_config = ConfigDict(extra="forbid")
    provider: str
    detail_type: str | None = None
    category: str | None = None
    explanation: str | None = None


class IRRefusalBlock(BaseModel, frozen=True):
    """Canonical refusal output, independent of its later rendering policy."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["refusal"] = "refusal"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    turn_id: str | None = None
    event_id: str | None = None
    origin: Literal["model"] = "model"

    segments: list[IRRefusalSegment] = Field(default_factory=list)
    details: IRRefusalDetails | None = None

    @property
    def partial_text(self) -> str:
        """Model-visible text generated before the refusal fired."""
        return "\n\n".join(
            segment.text for segment in self.segments if segment.kind == "text"
        )


class IRImageBase64Source(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    type: Literal["base64"] = "base64"
    media_type: str
    data: str


# This converts to Base64 on rehydrate
class IRImageBlobSource(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    type: Literal["blob"] = "blob"


class IRImageURLSource(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    type: Literal["url"] = "url"
    url: str


IRImageSource = Annotated[
    IRImageBase64Source | IRImageBlobSource | IRImageURLSource,
    Field(discriminator="type"),
]

IMAGE_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


class IRImageBlock(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    type: Literal["image"] = "image"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    turn_id: str | None = None
    event_id: str | None = None
    origin: Literal["human", "conduit", "system", "tool"]

    source: IRImageSource
    blob_path: str | None = None  # for the persistant blobs alongside the transcript

    @model_validator(mode="after")
    def _validate_blob_path(self) -> Self:
        if isinstance(self.source, IRImageBlobSource):
            if self.blob_path is None:
                raise ValueError(
                    "Image blocks with a blob source must have a `blob_path` set."
                )
        return self


IRInboundBlock = Annotated[IRUserTextBlock | IRImageBlock, Field(discriminator="type")]


class IRThinkingBlock(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    type: Literal["thinking"] = "thinking"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    turn_id: str | None = None
    event_id: str | None = None
    origin: Literal["model"] = "model"

    text: str = ""
    signature: str = ""
    # Context tokens this block occupies when sent back to its provider, as
    # reported at generation time (Anthropic: usage thinking_tokens; measured to
    # match count_tokens within the per-block framing). Token counting adds this
    # instead of sending the block: a signed block can only be counted inside
    # the exact prefix that produced it, which slice counts never reproduce.
    tokens: int | None = None


class IRProviderBlock(BaseModel, frozen=True):
    """Provider-native assistant content Spellbook doesn't model, kept verbatim.

    Anthropic's ``redacted_thinking`` is the load-bearing case: it is part of
    the signed thinking chain, so dropping one opens a gap that invalidates
    every later thinking block. Unknown future block types land here too
    instead of vanishing. ``raw`` is the block exactly as the provider returned
    it (no added defaults) and is sent back unchanged; other providers skip it.
    """

    model_config = ConfigDict(extra="forbid")
    type: Literal["provider"] = "provider"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    turn_id: str | None = None
    event_id: str | None = None
    origin: Literal["model"] = "model"

    provider: str
    kind: str
    raw: dict[str, Any]


class IRToolCallBlock(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    type: Literal["tool_call"] = "tool_call"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    turn_id: str | None = None
    event_id: str | None = None
    origin: Literal["model"] = "model"

    call_id: str
    tool: str
    input: dict


class IRToolTextBlock(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    type: Literal["tool_text"] = "tool_text"
    origin: Literal["tool"] = "tool"

    text: str


IRToolResultContentBlock = Annotated[
    IRToolTextBlock | IRImageBlock, Field(discriminator="type")
]


class IRToolResultBlock(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    type: Literal["tool_result"] = "tool_result"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    turn_id: str | None = None
    event_id: str | None = None
    origin: Literal["tool"] = "tool"

    call_id: str
    tool: str
    content: list[IRToolResultContentBlock] = Field(default_factory=list)
    display: dict = Field(default_factory=dict)
    is_error: bool = False


IRBlock = Annotated[
    IRUserTextBlock
    | IRSystemMessageBlock
    | IRAssistantTextBlock
    | IRRefusalBlock
    | IRImageBlock
    | IRThinkingBlock
    | IRProviderBlock
    | IRToolCallBlock
    | IRToolResultBlock,
    Field(discriminator="type"),
]


class IRStreamThinkingStartEvent(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["thinking_start"] = "thinking_start"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class IRStreamThinkingDeltaEvent(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["thinking_delta"] = "thinking_delta"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    text: str


class IRStreamThinkingEndEvent(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["thinking_end"] = "thinking_end"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class IRStreamTextStartEvent(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["text_start"] = "text_start"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class IRStreamTextDeltaEvent(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["text_delta"] = "text_delta"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    text: str


class IRStreamTextEndEvent(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["text_end"] = "text_end"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


IRStreamEvent = Annotated[
    IRStreamThinkingStartEvent
    | IRStreamThinkingDeltaEvent
    | IRStreamThinkingEndEvent
    | IRStreamTextStartEvent
    | IRStreamTextDeltaEvent
    | IRStreamTextEndEvent,
    Field(discriminator="kind"),
]


class IRUsage(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_create_tokens: int = 0

    @property
    def total_input_tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_create_tokens

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.cache_read_tokens
            + self.cache_create_tokens
            + self.output_tokens
        )


StopReason = Literal[
    "end_turn",
    "tool_use",
    "max_tokens",
    "cancelled",
    "error",
    "pause_turn",
    "refusal",
    "stop_sequence",
    "unspecified",
]

ToolResultTTLTrigger = Literal["end_turn", "seq"]
# "server_clear": materialized at a prefix epoch because the provider's
# server-side clearing had already removed it from the model's view.
ToolResultTTLSource = Literal["auto", "manual", "repair", "server_clear"]
RuntimeConfigNamespace = Literal[
    "tool_result_ttl",
    "debug_visibility",
    "hearth",
    "refusal_rendering",
    "provider_recovery",
]
# "runtime": the harness itself acted (e.g. a provider recovery), neither the
# entity nor an operator.
RuntimeConfigSource = Literal["model", "operator", "runtime"]
RuntimeConfigValue = int | bool | str


class IRInputTransformation(BaseModel, frozen=True):
    """A change the provider made to the request before the model read it.

    Anthropic reports these for thinking blocks it dropped or let through
    despite a failed prefix check (``input_transformations`` under the
    ``thinking-binding-controls`` beta). ``type`` and ``reason`` stay open
    strings: the provider adds values over time, and an unknown one is still
    worth recording verbatim."""

    model_config = ConfigDict(extra="forbid")
    type: str
    path: str | None = None
    reason: str | None = None

    @property
    def is_prefix_mismatch(self) -> bool:
        """True when an earlier part of the conversation changed under a
        signed thinking block — the edit class the epoch design eliminates."""
        return self.reason == "prefix_binding_mismatch"


class IRContextEdit(BaseModel, frozen=True):
    """A server-side context edit applied to this request (Anthropic
    ``context_management.applied_edits``)."""

    model_config = ConfigDict(extra="forbid")
    type: str
    cleared_tool_uses: int | None = None
    cleared_thinking_turns: int | None = None
    cleared_input_tokens: int | None = None


class IRGeneration(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    turn_id: str | None = None
    model: str
    blocks: list[IRBlock]
    stop_reason: StopReason
    usage: IRUsage | None
    input_transformations: list[IRInputTransformation] = Field(default_factory=list)
    context_edits: list[IRContextEdit] = Field(default_factory=list)

    @property
    def tool_calls(self) -> list[IRToolCallBlock]:
        """Tool call blocks from this generation."""
        return [block for block in self.blocks if isinstance(block, IRToolCallBlock)]


class IRExecution(BaseModel, frozen=True):
    blocks: list[IRToolResultBlock]
    cancelled_early: bool = False
    terminal_stop_reason: StopReason | None = None


class IRLoopResult(BaseModel, frozen=True):
    blocks: list[IRBlock]
    generations: list[IRGeneration]
    executions: list[IRExecution]
    stop_reason: StopReason
    rounds: int  # how many rounds ran

    @property
    def total_usage(self) -> IRUsage | None:
        """Sum of provider usage across this turn's generations."""
        usages = [g.usage for g in self.generations if g.usage is not None]
        if not usages:
            return None
        return IRUsage(
            input_tokens=sum(u.input_tokens for u in usages),
            output_tokens=sum(u.output_tokens for u in usages),
            cache_read_tokens=sum(u.cache_read_tokens for u in usages),
            cache_create_tokens=sum(u.cache_create_tokens for u in usages),
        )


class IRToolRecord(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    name: str
    input_schema: dict[str, Any]  # tool.input_model.model_json_schema()
    category: str


# "turn" starts or queues a new turn. "inject" joins the active turn at the
# next round boundary, and starts a turn if the session is idle. "footer" is
# ambient context rendered by the footer controller. A footer may opt into
# waking an otherwise-idle session through IRInboundMessage.wake_on_idle.
InboundDelivery = Literal["turn", "inject", "footer"]


class IRInboundMessage(BaseModel, frozen=True):
    blocks: list[IRInboundBlock]
    source_metadata: dict = Field(default_factory=dict)
    delivery: InboundDelivery
    wake_on_idle: bool = False

    @model_validator(mode="after")
    def _validate_wake_on_idle(self) -> Self:
        if self.wake_on_idle and self.delivery != "footer":
            raise ValueError("`wake_on_idle` is only valid for footer delivery.")
        return self


# TODO: these are guesses at names / future stuff. Subject to change.
# Also not sure if we need both Type and Source? Maybe could collapse to just one?
# But both are useful...
# Add more here as needed
FooterType = Literal[
    "gas_gauge",
    "time",
    "reminder",
    "notif",
    "bg_task",
    "compaction",
    "skill_catalog_update",
    "conduit",
    "surface",
    "minecraft",
    "disclosure",
]
FooterSource = Literal[
    "telemetry",
    "planner",
    "conduit",
    "idle",
    "detector",
    "skill_manager",
    "runtime",
    "minecraft",
]


class IRFooter(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    text: str
    id: str = Field(default_factory=lambda: f"footer_{uuid4().hex}")
    type: FooterType
    source: FooterSource
    key: str  # for dedup
    priority: int = 50  # lower = higher rendering prio


PrefixCountMethod = Literal[
    "frame",
    "observed_input",
    "count_blocks",
    "repaired_count_blocks",
    "observed_generation_total",
]
RangeCountMethod = Literal[
    "empty",
    "api",
    "repaired_count_blocks",
    "chunked_count_blocks",
    "prefix_delta",
    "prefix_delta_repaired_boundary",
    "prefix_delta_approximate",
]


class IRTokenPrefixCount(BaseModel, frozen=True):
    """Token count for a half-open canonical block boundary.

    Boundary 0 means before block 0. Boundary N means after blocks[:N].
    """

    model_config = ConfigDict(extra="forbid")
    tokens: int
    method: PrefixCountMethod
    exact: bool


class IRTokenRangeCount(BaseModel, frozen=True):
    """Token count for a half-open canonical block range."""

    model_config = ConfigDict(extra="forbid")
    tokens: int
    method: RangeCountMethod
    exact: bool


class IRSemanticBlockRange(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(default_factory=lambda: f"block_range_{uuid4().hex}")
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    title: str
    start_block: int
    end_block: int
    completed: bool = False
    completed_at: datetime | None = None

    @model_validator(mode="after")
    def _validate_order(self) -> Self:
        if self.start_block > self.end_block:
            raise ValueError(
                "Semantic block range start_block must be less than or equal to end_block."
            )
        return self


SemanticBlockMode = Literal["full", "summary", "pair_narrative"]


class IRSemanticBlockFacet(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(default_factory=lambda: f"facet_{uuid4().hex}")
    title: str
    description: str
    start_block: int
    end_block: int
    resources: list[str]


class IRSemanticBlockSummary(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(default_factory=lambda: f"summary_{uuid4().hex}")
    type: Literal["summary"] = "summary"
    mode: SemanticBlockMode = "summary"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    headline: str
    text: str
    facets: list[IRSemanticBlockFacet]
    open_thread: str | None
    toks: IRTokenRangeCount | None


def _zero_token_count() -> IRTokenRangeCount:
    return IRTokenRangeCount(tokens=0, method="empty", exact=True)


# The memory tree's rings. A level-1 narrative (a dream chapter) covers two
# adjacent semantic blocks; a level-2 narrative merges two adjacent level-1
# chapters and covers four. Every level's group starts at a block index that is
# a multiple of its size, so groups nest exactly and never straddle.
PAIR_NARRATIVE_LEVELS: tuple[int, ...] = (1, 2)


def pair_narrative_group_size(level: int) -> int:
    """Number of consecutive semantic blocks one narrative of ``level`` covers."""

    if level not in PAIR_NARRATIVE_LEVELS:
        raise ValueError(
            f"Unsupported pair narrative level {level}; supported levels are "
            f"{', '.join(str(lvl) for lvl in PAIR_NARRATIVE_LEVELS)}."
        )
    return 2**level


def _is_level_one(level: int) -> bool:
    return level == 1


class IRSemanticBlockPairNarrative(BaseModel, frozen=True):
    """The rendered narrative for a group of consecutive semantic blocks.

    ``pair`` is ``(first_block_idx, last_block_idx)`` of the group: at level 1
    that is the adjacent pair itself; at level 2 it spans all four blocks.
    ``level`` is omitted from serialization when it is 1, so level-1 records
    stay byte-identical to the records written before levels existed.
    """

    model_config = ConfigDict(extra="forbid")
    id: str = Field(default_factory=lambda: f"pair_narrative_{uuid4().hex}")
    type: Literal["pair_narrative"] = "pair_narrative"
    mode: SemanticBlockMode = "pair_narrative"
    role: Literal["parent"] = "parent"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    narrative_id: str
    pair: tuple[int, int]
    chapter_number: int
    level: int = Field(default=1, exclude_if=_is_level_one)
    title: str
    blocks: list[IRBlock]
    toks: IRTokenRangeCount | None
    source_chapter_path: str | None = None
    compiled_json_path: str | None = None

    @model_validator(mode="after")
    def _validate(self) -> Self:
        _validate_pair_narrative_pair(self.pair, self.chapter_number, self.level)
        if self.level != 1:
            first, last = self.pair
            size = pair_narrative_group_size(self.level)
            if last != first + size - 1:
                raise ValueError(
                    f"Level-{self.level} pair narrative parent pair {self.pair} must "
                    f"span its whole {size}-block group."
                )
        if not self.blocks:
            raise ValueError("Pair narrative parent artifact must contain blocks.")
        return self

    @property
    def block_indices(self) -> tuple[int, ...]:
        """Every semantic block index this narrative renders over."""

        first, last = self.pair
        return tuple(range(first, last + 1))


class IRSemanticBlockPairNarrativeChild(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(default_factory=lambda: f"pair_narrative_child_{uuid4().hex}")
    type: Literal["pair_narrative_child"] = "pair_narrative_child"
    mode: SemanticBlockMode = "pair_narrative"
    role: Literal["child"] = "child"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    narrative_id: str
    parent_block_idx: int
    parent_block_id: str
    # ``(parent_block_idx, this_block_idx)``: which group member this child is.
    pair: tuple[int, int]
    chapter_number: int
    level: int = Field(default=1, exclude_if=_is_level_one)
    toks: IRTokenRangeCount = Field(default_factory=_zero_token_count)

    @model_validator(mode="after")
    def _validate(self) -> Self:
        _validate_pair_narrative_pair(self.pair, self.chapter_number, self.level)
        if self.parent_block_idx != self.pair[0]:
            raise ValueError("Pair narrative child must reference the pair parent.")
        if self.toks.tokens != 0:
            raise ValueError("Pair narrative child artifact must have zero tokens.")
        return self


def _validate_pair_narrative_pair(
    pair: tuple[int, int], chapter_number: int, level: int = 1
) -> None:
    if level == 1:
        first, second = pair
        if second != first + 1:
            raise ValueError("Pair narrative artifacts must reference adjacent blocks.")
        if first % 2 != 0:
            raise ValueError(
                "Pair narrative parent block must be the even block index."
            )
        expected_chapter = first // 2 + 1
        if chapter_number != expected_chapter:
            raise ValueError(
                f"Pair narrative chapter {chapter_number} does not match block pair {pair}."
            )
        return

    size = pair_narrative_group_size(level)
    first, second = pair
    if first < 0 or first % size != 0:
        raise ValueError(
            f"Level-{level} pair narrative group must start at a block index "
            f"divisible by {size}; got {first}."
        )
    if not first < second < first + size:
        raise ValueError(
            f"Level-{level} pair narrative pair {pair} must reference a later block "
            f"inside its {size}-block group {first}-{first + size - 1}."
        )
    expected_chapter = first // size + 1
    if chapter_number != expected_chapter:
        raise ValueError(
            f"Level-{level} pair narrative chapter {chapter_number} does not match "
            f"block group starting at {first}."
        )


IRSemanticBlockArtifact = Annotated[
    IRSemanticBlockSummary
    | IRSemanticBlockPairNarrative
    | IRSemanticBlockPairNarrativeChild,
    Field(discriminator="type"),
]


def _default_semantic_block_modes() -> list[SemanticBlockMode]:
    return ["full"]


SemanticBlockPinKind = Literal["block", "facet"]


class IRSemanticBlockPin(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    kind: SemanticBlockPinKind
    reason: str
    facet_id: str | None = None

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if self.kind == "facet" and self.facet_id is None:
            raise ValueError(
                'IRSemanticBlockPin with kind="facet" needs a `facet_id` that is not None.'
            )
        return self


class IRSemanticBlock(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(default_factory=lambda: f"block_{uuid4().hex}")
    idx: int
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    title: str
    range: IRSemanticBlockRange
    mode: SemanticBlockMode = "full"
    toks: IRTokenRangeCount | None
    full_toks: IRTokenRangeCount | None
    available_modes: list[SemanticBlockMode] = Field(
        default_factory=_default_semantic_block_modes
    )
    artifacts: list[IRSemanticBlockArtifact] = Field(default_factory=list)
    pin: IRSemanticBlockPin | None = None
    facet_pins: list[IRSemanticBlockPin] = Field(default_factory=list)


class IRCompactBlockIntent(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["compact_block"] = "compact_block"
    block_idx: int


# TODO: add more intents, TTL probably wants to live here once it lands, as an intent

IRContextPlanIntent = Annotated[IRCompactBlockIntent, Field(discriminator="kind")]


class IRContextPlan(BaseModel, frozen=True):
    """A context plan.
    Contains a list of intents, to be applied by the homunculus/block_manager"""

    intents: list[IRContextPlanIntent]


PlannerResultKind = Literal["proposal", "action"]


class IRPlannerResult(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    kind: PlannerResultKind
    plan: IRContextPlan


SkillScope = Literal["project", "user"]


class IRSkill(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    name: str
    description: str
    location: Path  # absolute path to SKILL.md
    directory: Path  # parent of SKILL.md (the skill's base directory)
    scope: SkillScope


class IRSkillCatalog(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    skills: dict[str, IRSkill] = Field(default_factory=dict)  # name -> skill


class IRSkillCatalogDelta(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    added: dict[str, IRSkill]
    updated: dict[str, IRSkill]
    removed: list[str]


# ALL RECORDS should start with `session_id`, `ir`, `time`, in that order
# all records that occur within a turn context should end with `turn` and `turn_id`


# TODO: replace with frame/profile once that exists
class IRSessionRecord(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    ir: Literal["session"] = "session"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    config: SpellbookConfig
    tools: list[IRToolRecord]
    skill_catalog: IRSkillCatalog


class IRTurnStartRecord(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    ir: Literal["turn_start"] = "turn_start"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    turn: int
    turn_id: str


# TODO: put UI display stuff on this
class IRTurnEndRecord(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    ir: Literal["turn_end"] = "turn_end"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    stop_reason: StopReason | None = None
    turn: int
    turn_id: str
    usage: IRUsage | None = None
    """Provider usage summed across this turn's generations. None on
    records written before this field existed (and on turns with no
    generations). The receipts the harness reads now get kept."""


class IRBlockRecord(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    ir: Literal["event"] = "event"
    turn: int
    seq: int
    event: IRBlock


class IRToolResultTTLRecord(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    ir: Literal["tool_result_ttl"] = "tool_result_ttl"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    call_id: str
    replace_content: str
    ttl: int
    trigger: ToolResultTTLTrigger = "end_turn"
    delivered_turn: int
    source: ToolResultTTLSource = "auto"
    output_ref: str | None = None
    turn: int
    turn_id: str


class IRRuntimeConfigRecord(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    ir: Literal["runtime_config"] = "runtime_config"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    namespace: RuntimeConfigNamespace
    updates: dict[str, RuntimeConfigValue]
    effective: dict[str, RuntimeConfigValue]
    source: RuntimeConfigSource = "model"
    turn: int
    turn_id: str


# Why a tool surface was recorded: the first frame of a new session, a baseline
# for a transcript that predates these records, an adopted code change on
# resume (legacy prefix policy), or a refresh at a prefix epoch.
ToolSurfaceReason = Literal["session_start", "baseline", "resume_refresh", "epoch"]


class IRToolSurfaceRecord(BaseModel, frozen=True):
    """The exact provider-shaped tool schemas the session is framed with.

    Tool schemas are part of the prefix signed thinking is bound to, and they
    are rendered from code + description files, so a deploy changes them.
    Recording them lets resume replay the frame byte-for-byte instead of
    re-rendering it; the latest record is the active frame."""

    model_config = ConfigDict(extra="forbid")
    session_id: str
    ir: Literal["tool_surface"] = "tool_surface"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    provider: str
    schemas: list[dict[str, Any]]
    reason: ToolSurfaceReason
    turn: int
    turn_id: str


# Why a prefix epoch happened. "session_start"/"policy_adopted" take the first
# snapshot without changing what renders; "sleep"/"forced_sleep" land the
# Sleep frontier plus every edit queued since the last epoch.
PrefixEpochReason = Literal["session_start", "policy_adopted", "sleep", "forced_sleep"]


class IRBlockRenderState(BaseModel, frozen=True):
    """How one semantic block renders to the provider during an epoch."""

    model_config = ConfigDict(extra="forbid")
    block_id: str
    mode: SemanticBlockMode
    facet_pins: list[IRSemanticBlockPin] = Field(default_factory=list)


class IRPrefixEpochRecord(BaseModel, frozen=True):
    """A prefix epoch: the only moment the provider-facing context may change
    anywhere but its end (``prefix_policy="epoch"``).

    Between epochs the context is append-only: TTL expiry, Forget and facet
    pins update canonical state at once but render at the next epoch. A
    ``requested`` record (written when a Sleep lands) survives a crash so the
    epoch is still taken on resume; a ``taken`` record carries the snapshot
    rendering follows until the next one.

    ``thinking_horizon`` is a context-block index: thinking recorded before it
    is never sent again (removing thinking from the start of the chain is the
    one removal signed thinking allows)."""

    model_config = ConfigDict(extra="forbid")
    session_id: str
    ir: Literal["prefix_epoch"] = "prefix_epoch"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    epoch_id: str = Field(default_factory=lambda: f"epoch_{uuid4().hex}")
    phase: Literal["requested", "taken"]
    reason: PrefixEpochReason
    thinking_horizon: int = 0
    collapsed_call_ids: list[str] = Field(default_factory=list)
    block_render: list[IRBlockRenderState] = Field(default_factory=list)
    turn: int
    turn_id: str


class IRConfigOverrideRecord(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    ir: Literal["config_override"] = "config_override"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    source: str = Field(min_length=1)
    actor: str = Field(min_length=1)
    updates: dict[str, Any]
    note: str | None = None


class IRFooterQueueRecord(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    ir: Literal["footer_queue"] = "footer_queue"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    footer: IRFooter
    turn: int
    turn_id: str


class IRFooterDrainRecord(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    ir: Literal["footer_drain"] = "footer_drain"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    footers: list[IRFooter]
    turn: int
    turn_id: str


class IRBlockDetectionRecord(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    ir: Literal["block_detection"] = "block_detection"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed: list[IRSemanticBlockRange]
    still_buffered: list[IRSemanticBlockRange]
    turn: int
    turn_id: str


class IRSemanticBlockRecord(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    ir: Literal["semantic_block"] = "semantic_block"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    id: str
    idx: int
    range_id: str
    toks: IRTokenRangeCount | None
    full_toks: IRTokenRangeCount | None
    turn: int
    turn_id: str


class IRSemanticBlockArtifactRecord(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    ir: Literal["semantic_block_artifact"] = "semantic_block_artifact"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    block_id: str
    artifact: IRSemanticBlockArtifact
    turn: int
    turn_id: str


class IRSemanticBlockMetricsRecord(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    ir: Literal["semantic_block_metrics"] = "semantic_block_metrics"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    block_id: str
    toks: IRTokenRangeCount
    turn: int
    turn_id: str


class IRSemanticBlockPinRecord(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    ir: Literal["semantic_block_pin"] = "semantic_block_pin"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    block_id: str
    pin: IRSemanticBlockPin
    turn: int
    turn_id: str


SemanticBlockApplyModeSource = Literal["model", "planner", "operator"]


class IRSemanticBlockApplyModeRecord(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    ir: Literal["semantic_block_apply_mode"] = "semantic_block_apply_mode"
    block_id: str
    mode: SemanticBlockMode
    source: SemanticBlockApplyModeSource = "model"
    turn: int
    turn_id: str


class IRContextPlanProposalRecord(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    ir: Literal["context_plan_proposal"] = "context_plan_proposal"
    plan: IRContextPlan
    turn: int
    turn_id: str


class IRForkSummonRecord(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    ir: Literal["fork_summon"] = "fork_summon"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    fork_id: str
    fork_type: SessionType
    child_transcript_path: str
    turn: int
    turn_id: str


class IRForkShutdownRecord(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    ir: Literal["fork_shutdown"] = "fork_shutdown"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    fork_id: str
    error_note: str | None = None
    turn: int
    turn_id: str


class IRSkillCatalogUpdateRecord(BaseModel, frozen=True):
    session_id: str
    ir: Literal["skill_catalog_update"] = "skill_catalog_update"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    delta: IRSkillCatalogDelta
    turn: int
    turn_id: str


class IRSystemResponseRecord(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    ir: Literal["system_response"] = "system_response"
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    command: str
    content: str
    plaintext: str
    metadata: dict[str, Any] | None = None


IRRecord = Annotated[
    IRSessionRecord
    | IRTurnStartRecord
    | IRTurnEndRecord
    | IRBlockRecord
    | IRToolResultTTLRecord
    | IRRuntimeConfigRecord
    | IRToolSurfaceRecord
    | IRPrefixEpochRecord
    | IRConfigOverrideRecord
    | IRFooterQueueRecord
    | IRFooterDrainRecord
    | IRBlockDetectionRecord
    | IRSemanticBlockRecord
    | IRSemanticBlockArtifactRecord
    | IRSemanticBlockMetricsRecord
    | IRSemanticBlockPinRecord
    | IRSemanticBlockApplyModeRecord
    | IRContextPlanProposalRecord
    | IRForkSummonRecord
    | IRForkShutdownRecord
    | IRSkillCatalogUpdateRecord
    | IRSystemResponseRecord,
    Field(discriminator="ir"),
]

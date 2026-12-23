from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Sequence
from uuid import uuid4

from spellbook.backends.model_backend import TokenCounter
from spellbook.config import HomunculusConfig, PrefixPolicy
from spellbook.dreaming.frontier import (
    FrontierAdvancePlan,
    FrontierPolicy,
    FrontierTransition,
    ManifestDebt,
    MorningManifest,
    build_morning_manifest,
    plan_frontier_advance,
)
from spellbook.footer import FooterController
from spellbook.fork import ForkConfig, ForkRunner
from spellbook.hearth import HEARTH_RUNTIME_CONFIG_NAMESPACE, HearthSettings
from spellbook.homunculus.block_manager import (
    BlockManager,
    ForgetBlockResult,
    FrontierExecutionError,
)
from spellbook.homunculus.common import (
    AwarenessBudgetSnapshot,
    AwarenessHomunculusSnapshot,
    AwarenessTailSnapshot,
    render_intent,
    render_plan,
)
from spellbook.homunculus.gas_gauge import GasGauge
from spellbook.homunculus.planner import ForcedSleepHistory, Planner
from spellbook.homunculus.prefix_epoch import (
    SERVER_CLEARING_FOOTER_KEY,
    PREFIX_EPOCH_FOOTER_KEY,
    EpochSnapshot,
    build_epoch_record,
    epoch_disclosure,
    is_thinking,
    strip_thinking,
)
from spellbook.homunculus.token_meter import TokenMeter
from spellbook.homunculus.tool_result_ttl import (
    TTL_TRIGGER_END_TURN,
    TTL_TRIGGER_SEQ,
    ToolResultTTLSettings,
    ToolResultTTLStatus,
    ToolResultTTLRegistry,
)
from spellbook.nursery import Nursery
from spellbook.recorder import Recorder
from spellbook.round_lifecycle import (
    CompositeRoundLifecycle,
    RoundContext,
    RoundLifecycle,
)

from ..ir_types import (
    IRBlock,
    IRPrefixEpochRecord,
    PrefixEpochReason,
    IRCompactBlockIntent,
    IRExecution,
    IRGeneration,
    IRSemanticBlock,
    IRSemanticBlockPairNarrative,
    IRSemanticBlockPairNarrativeChild,
    IRSemanticBlockSummary,
    IRTokenRangeCount,
    IRToolResultBlock,
    IRUsage,
    RuntimeConfigNamespace,
    SemanticBlockApplyModeSource,
    StopReason,
)
from ..rehydrator import RehydrationResult

if TYPE_CHECKING:
    from spellbook.server_clearing import ServerToolClearing
    from spellbook.debug_visibility import DebugEmitter


@dataclass(frozen=True, slots=True)
class ForcedSleepPlan:
    """An advanceable floor plan plus the warning history that authorized it."""

    frontier: FrontierAdvancePlan
    history: ForcedSleepHistory


class Homunculus:
    def __init__(
        self,
        *,
        config: HomunculusConfig,
        footer_c: FooterController,
        recorder: Recorder,
        token_counter: TokenCounter,
        nursery: Nursery,
        fork_runner: ForkRunner,
        fork_config: ForkConfig | None = None,
        debug_emitter: "DebugEmitter | None" = None,
        hearth_settings: HearthSettings | None = None,
        enable_block_detection: bool = True,
        sleep_enabled: bool = False,
        analysis_projector: Callable[[Sequence[IRBlock]], list[IRBlock]] | None = None,
        prefix_policy: PrefixPolicy = "legacy",
        server_tool_clearing: "ServerToolClearing | None" = None,
    ):
        self._config = config
        self._prefix_policy: PrefixPolicy = prefix_policy
        self._server_tool_clearing = server_tool_clearing
        self._server_cleared_tool_uses = 0
        self._epoch: EpochSnapshot | None = None
        self._epoch_pending: PrefixEpochReason | None = None
        self._epoch_listeners: list[Callable[[IRPrefixEpochRecord], None]] = []
        self._footer_c = footer_c
        self._gas_gauge = GasGauge(config=config, footer_c=footer_c)
        self._recorder = recorder  # this is here cuz we'll need it later
        self._token_meter = TokenMeter(config=config, tok_counter=token_counter)
        self._debug = debug_emitter
        self._ttl_registry = ToolResultTTLRegistry(
            config=config, recorder=recorder, debug_emitter=debug_emitter
        )
        self._hearth_settings = hearth_settings or HearthSettings()
        self._nursery = nursery
        self._planner = Planner(config=config)
        self._sleep_enabled = sleep_enabled
        self._fork_runner = fork_runner

        def project_context(blocks: Sequence[IRBlock]) -> list[IRBlock]:
            collapsed = self._ttl_registry.collapse_blocks(blocks)
            return (
                analysis_projector(collapsed)
                if analysis_projector is not None
                else collapsed
            )

        self._block_manager = BlockManager(
            config=config,
            fork_runner=fork_runner,
            footer_c=footer_c,
            nursery=nursery,
            recorder=recorder,
            token_meter=self._token_meter,
            context_projector=project_context,
            enable_block_detection=enable_block_detection,
            debug_emitter=debug_emitter,
        )
        self._fork_config = fork_config
        self._should_rerender: bool = False

    @property
    def hearth_settings(self) -> HearthSettings:
        return self._hearth_settings

    async def rehydrate(self, rehydrated: RehydrationResult) -> None:
        self._block_manager.context_blocks = rehydrated.blocks
        self._block_manager.next_block_id = len(self._block_manager.context_blocks)
        self._block_manager.rehydrate(rehydrated)
        self._planner.rehydrate(rehydrated)
        self._ttl_registry.rehydrate(
            rehydrated.tool_result_ttls,
            last_completed_turn=rehydrated.last_completed_turn,
            config_records=rehydrated.runtime_config_updates,
        )
        for record in rehydrated.runtime_config_updates:
            if record.namespace == HEARTH_RUNTIME_CONFIG_NAMESPACE:
                self._hearth_settings = self._hearth_settings.apply_config(
                    record.effective
                )
        if rehydrated.prefix_epoch is not None:
            self._epoch = EpochSnapshot.from_record(rehydrated.prefix_epoch)
        if rehydrated.prefix_epoch_requested is not None:
            self._epoch_pending = rehydrated.prefix_epoch_requested.reason

    # --- prefix epochs ------------------------------------------------------

    @property
    def prefix_policy(self) -> PrefixPolicy:
        return self._prefix_policy

    @property
    def epoch(self) -> EpochSnapshot | None:
        """The active rendering snapshot (epoch policy only)."""
        return self._epoch if self._prefix_policy == "epoch" else None

    def add_epoch_listener(
        self, listener: Callable[[IRPrefixEpochRecord], None]
    ) -> None:
        """Called after each epoch is taken (session-level frame refresh)."""
        self._epoch_listeners.append(listener)

    def start_epochs(self) -> IRPrefixEpochRecord | None:
        """Take the first snapshot, or an epoch a Sleep requested before a
        crash. Call once the session is composed (listeners registered)."""
        if self._prefix_policy != "epoch":
            return None
        record: IRPrefixEpochRecord | None = None
        if self._epoch_pending is not None:
            record = self._take_epoch(self._epoch_pending)
        elif self._epoch is None:
            reason: PrefixEpochReason = (
                "policy_adopted"
                if self._block_manager.context_blocks
                else "session_start"
            )
            record = self._take_epoch(reason)
        if self._server_tool_clearing is not None and self._epoch is not None:
            # What the server already clears was disclosed before the restart.
            self._server_cleared_tool_uses = len(
                self._server_tool_clearing.cleared_call_ids(
                    self._render_epoch_context(self._epoch)
                )
            )
        return record

    def take_pending_epoch(self) -> IRPrefixEpochRecord | None:
        """Land a requested epoch at a turn boundary."""
        if self._prefix_policy != "epoch" or self._epoch_pending is None:
            return None
        return self._take_epoch(self._epoch_pending)

    def _request_epoch(self, reason: PrefixEpochReason) -> None:
        if self._prefix_policy != "epoch":
            return
        if self._epoch_pending is None:
            self._recorder.write_prefix_epoch(
                build_epoch_record(
                    phase="requested",
                    reason=reason,
                    thinking_horizon=0,
                    collapsed_call_ids=(),
                    semantic_blocks=(),
                )
            )
        # forced_sleep outranks sleep only in name; either lands the same way.
        self._epoch_pending = reason

    def _take_epoch(self, reason: PrefixEpochReason) -> IRPrefixEpochRecord:
        previous = self._epoch
        context_blocks = self._block_manager.context_blocks
        semantic_blocks = self._block_manager.semantic_blocks
        collapsed = self._ttl_registry.expired_call_ids()
        lands_edits = reason in ("sleep", "forced_sleep")
        if lands_edits:
            self._materialize_server_cleared(previous)
            collapsed = self._ttl_registry.expired_call_ids()
        previous_horizon = previous.thinking_horizon if previous is not None else 0
        # Baselines change nothing that renders, so they keep every thinking
        # block; an epoch that lands edits resets thinking to "from now on".
        horizon = len(context_blocks) if lands_edits else previous_horizon
        record = self._recorder.write_prefix_epoch(
            build_epoch_record(
                phase="taken",
                reason=reason,
                thinking_horizon=horizon,
                collapsed_call_ids=collapsed,
                semantic_blocks=semantic_blocks,
            )
        )
        self._epoch = EpochSnapshot.from_record(record)
        self._epoch_pending = None

        if previous is None:
            collapsed_now = 0
            rerendered = 0
        else:
            collapsed_now = len(collapsed - previous.collapsed_call_ids)
            rerendered = sum(
                1 for block in semantic_blocks if previous.renders_differently(block)
            )
        thinking_dropped = any(
            is_thinking(block) for block in context_blocks[previous_horizon:horizon]
        )
        disclosure = epoch_disclosure(
            reason=reason,
            collapsed_now=collapsed_now,
            blocks_rerendered=rerendered,
            thinking_dropped=thinking_dropped,
        )
        if disclosure is not None:
            self._footer_c.queue_footer(
                text=disclosure,
                footer_type="notif",
                source="runtime",
                key=PREFIX_EPOCH_FOOTER_KEY,
            )
        self._debug_event(
            subsystem="prefix_epoch",
            event="epoch_taken",
            title=f"Prefix epoch taken ({reason})",
            metadata={
                "epoch_id": record.epoch_id,
                "reason": reason,
                "thinking_horizon": horizon,
                "collapsed": len(collapsed),
                "collapsed_now": collapsed_now,
                "blocks_rerendered": rerendered,
            },
        )
        self._invalidate(reason="prefix_epoch")
        for listener in self._epoch_listeners:
            listener(record)
        return record

    def _materialize_server_cleared(self, previous: EpochSnapshot | None) -> None:
        """Collapse client-side whatever server-side clearing was hiding.

        Server clearing is stateless: once a Sleep compacts old tool uses the
        count can fall below the trigger and cleared results would reappear.
        Recording them as collapsed (TTL source ``server_clear``) keeps them
        gone. Computed over what was last sent, so it matches the server."""
        clearing = self._server_tool_clearing
        if clearing is None:
            return
        sent = (
            self._render_epoch_context(previous)
            if previous is not None
            else self._render_canonical_context()
        )
        cleared = set(clearing.cleared_call_ids(sent))
        if not cleared:
            return
        expired = self._ttl_registry.expired_call_ids()
        for block in self._block_manager.context_blocks:
            if (
                isinstance(block, IRToolResultBlock)
                and block.call_id in cleared
                and block.call_id not in expired
            ):
                try:
                    self._ttl_registry.forget(block, source="server_clear")
                except ValueError:
                    # Nothing collapsible (e.g. empty output) — nothing to show.
                    continue

    def observe_context_edits(self, generation: IRGeneration) -> None:
        """Tell the entity when server-side clearing removes more of its old
        tool results — server edits are still edits, never silent ones."""
        cleared = max(
            (
                edit.cleared_tool_uses or 0
                for edit in generation.context_edits
                if edit.cleared_tool_uses is not None
            ),
            default=0,
        )
        previously = self._server_cleared_tool_uses
        self._server_cleared_tool_uses = cleared
        if cleared <= previously:
            return
        keep = (
            self._server_tool_clearing.keep
            if self._server_tool_clearing is not None
            else None
        )
        kept = f", keeping your {keep} most recent" if keep is not None else ""
        self._footer_c.queue_footer(
            text=(
                f"The API now clears {cleared} of your older tool results from "
                f"view{kept}. Their full outputs remain in your transcript; your "
                "next Sleep records them as collapsed."
            ),
            footer_type="notif",
            source="runtime",
            key=SERVER_CLEARING_FOOTER_KEY,
        )

    def _render_canonical_context(self) -> list[IRBlock]:
        context: list[IRBlock] = []
        for b in self._block_manager.semantic_blocks:
            context.extend(self._block_manager.render_block(semantic_block=b))
        context.extend(self._block_manager.render_tail())
        return self._ttl_registry.collapse_blocks(context)

    def _render_epoch_context(self, epoch: EpochSnapshot) -> list[IRBlock]:
        manager = self._block_manager
        context: list[IRBlock] = []
        for block in manager.semantic_blocks:
            context.extend(manager.render_block(semantic_block=epoch.view(block)))
        context.extend(manager.render_tail())
        context = strip_thinking(
            context, epoch.pre_horizon_thinking(manager.context_blocks)
        )
        return self._ttl_registry.collapse_blocks(
            context, only=epoch.collapsed_call_ids
        )

    def build_awareness(self) -> AwarenessHomunculusSnapshot:
        input_tokens = self._gas_gauge.input_tokens
        budget = AwarenessBudgetSnapshot(
            max_tokens=self._config.max_tokens,
            reserve_output_tokens=self._config.max_tokens - self._config.hard_threshold,
            current_input_tokens=input_tokens,
            current_slack_tokens=(self._config.max_tokens - input_tokens)
            if input_tokens is not None
            else None,
            regime=self._gas_gauge.regime,
            warning_threshold=self._config.soft_threshold,
            forced_threshold=self._config.medium_threshold,
            critical_threshold=self._config.hard_threshold,
        )
        tail_end = len(self._block_manager.context_blocks) - 1
        if len(self._block_manager.semantic_blocks) == 0:
            tail_start = 0
        else:
            tail_start = self._block_manager.semantic_blocks[-1].range.end_block + 1
        tail = AwarenessTailSnapshot(
            tail_start=tail_start,
            tail_end=tail_end,
            toks=None,
        )
        return AwarenessHomunculusSnapshot(
            budget=budget,
            semantic_blocks=self._block_manager.semantic_blocks,
            proposed_blocks=self._block_manager.proposed_semantic_blocks,
            tail=tail,
            plan_proposal=self._planner.proposal,
        )

    async def render_context(self, new_blocks: Sequence[IRBlock]) -> list[IRBlock]:
        if len(new_blocks) > 0:
            await self.integrate_context_blocks(new_blocks)
        epoch = self.epoch
        if epoch is not None:
            return self._render_epoch_context(epoch)
        return self._render_canonical_context()

    async def render_reflect(
        self, block_idx: int | None = None
    ) -> tuple[str, dict[str, Any]]:
        """Render the `Reflect` tool output text.
        Returns a tuple of (rendered, display_metadata)"""
        if block_idx is not None:
            return self._block_manager.render_summary_preview(block_idx), {
                "kind": "reflect",
                "target_block": block_idx,
            }

        frame_token_count = await self._token_meter.frame_tokens()
        result = "# Your Context\n\n"
        curr_input_toks = self._gas_gauge.input_tokens
        if curr_input_toks is None:
            result += "Currently calculating rendered count... you should see the updated count in your gas gauge shortly.\n"
            token_summary = "unknown count"
        else:
            result += f"Currently rendered: {curr_input_toks // 1000}K / 1M - {self._gas_gauge.regime}.\n"
            token_summary = f"{curr_input_toks // 1000}K {self._gas_gauge.regime}"

        result += f"Frame: {self._format_token_count(frame_token_count)}.\n"
        result += "\n"
        proposal = self._planner.proposal
        if proposal is not None:
            result += "## Planner\n\n"
            result += "Pending proposal:\n"
            result += render_plan(
                proposal,
                self._block_manager.semantic_blocks,
            )
            result += "\n\n"

        block_displays: list[str] = []
        next_block_start = 0
        for b in self._block_manager.semantic_blocks:
            block_displays.append(
                (
                    f'[Block {b.idx}]: "{b.title}" ({b.range.start_block} - '
                    f"{b.range.end_block}) - toks: "
                    f"~{self._format_token_count(b.toks.tokens if b.toks else None)}"
                )
            )
            if b.pin is not None:
                block_displays.append(f"- pinned: {b.pin.reason}")
            summary = next(
                (a for a in b.artifacts if isinstance(a, IRSemanticBlockSummary)),
                None,
            )
            if summary is not None and summary.facets:
                facet_pins = {
                    pin.facet_id: pin
                    for pin in b.facet_pins
                    if pin.facet_id is not None
                }
                for facet in summary.facets:
                    line = (
                        f"- facet {facet.id}: {facet.title} "
                        f"({facet.start_block}-{facet.end_block})"
                    )
                    pin = facet_pins.get(facet.id)
                    if pin is not None:
                        line += f" [pinned: {pin.reason}]"
                    block_displays.append(line)
            next_block_start = b.range.end_block + 1
        if block_displays:
            result += "## Blocks\n\n"
            result += (
                'Format: [Block <idx>]: "<title>" '
                "(<context block range>) - toks: ~<num tokens>\n"
            )
            result += "\n".join(block_displays)
            result += "\n"
        else:
            result += "No blocks detected yet.\n"
        result += "\n"
        tail_count = await self._token_meter.count_range(
            self._block_manager.context_blocks,
            next_block_start,
            len(self._block_manager.context_blocks),
        )
        result += "## Context Tail (not blocked yet)\n\n"
        result += (
            f"{len(self._block_manager.context_blocks[next_block_start:])} content blocks: "
            f"{self._format_token_count(tail_count.tokens if tail_count else None)}."
        )

        return result, {
            "kind": "reflect",
            "block_count": len(self._block_manager.semantic_blocks),
            "token_summary": token_summary,
        }

    def render_tool_results(
        self, *, verbose: bool = False
    ) -> tuple[str, dict[str, Any]]:
        epoch = self.epoch
        rendered_collapsed = epoch.collapsed_call_ids if epoch is not None else None
        statuses = [
            self._ttl_registry.status_for_block(
                block,
                current_turn=self._recorder.current_turn_idx,
                rendered_collapsed=rendered_collapsed,
            )
            for block in self._block_manager.context_blocks
            if isinstance(block, IRToolResultBlock)
        ]
        shown = statuses if verbose else [s for s in statuses if s.show_by_default]

        pending = sum(1 for s in statuses if s.kind == "pending")
        collapsed = sum(1 for s in statuses if s.kind == "collapsed")
        untracked = len(statuses) - pending - collapsed
        large_untracked = sum(1 for s in statuses if s.kind == "large_untracked")

        lines = ["## Tool Results", ""]
        if not statuses:
            lines.append("No tool results are currently in context.")
            return "\n".join(lines), {
                "kind": "reflect_tool_results",
                "shown": 0,
                "total": 0,
                "verbose": verbose,
            }

        lines.append(
            (
                f"Showing {len(shown)} of {len(statuses)} tool result(s) "
                f"({'verbose' if verbose else 'default'} view)."
            )
        )
        large_label = "above threshold"
        if any(s.images for s in statuses):
            large_label = "token-relevant"
        lines.append(
            (
                f"Tracked: {pending} pending, {collapsed} collapsed. "
                f"Untracked: {untracked} ({large_untracked} {large_label})."
            )
        )
        if not verbose:
            lines.append(
                "Default view shows pending TTLs and large untracked results. "
                "Pass verbose=true to inspect everything."
            )
        lines.append("")

        if not shown:
            lines.append("No token-relevant active tool results are waiting on TTL.")
        else:
            lines.append(f"Total shown: {self._format_tool_result_size(shown)}.")
            lines.append("")
            for status in shown:
                lines.extend(self._render_tool_result_status(status))
                lines.append("")

        return "\n".join(lines).rstrip(), {
            "kind": "reflect_tool_results",
            "shown": len(shown),
            "total": len(statuses),
            "verbose": verbose,
            "pending": pending,
            "collapsed": collapsed,
            "untracked": untracked,
            "large_untracked": large_untracked,
        }

    async def forget(
        self,
        block_idx: int,
        confirm: bool = False,
        source: SemanticBlockApplyModeSource = "model",
    ) -> ForgetBlockResult:
        result = await self._block_manager.forget_block(block_idx, confirm, source)
        if result.compacted:
            self._invalidate(reason=f"forget:{source}")
            if self.epoch is not None:
                result = replace(
                    result,
                    message=result.message
                    + " Your context is append-only between Sleeps, so it "
                    "re-renders at your next Sleep.",
                )
        return result

    async def plan_sleep_frontier(
        self, *, min_kept: int | None = None
    ) -> FrontierAdvancePlan:
        """Derive the default, mutation-free frontier plan for self-triggered Sleep."""

        rendered_current_tokens = await self._rendered_frontier_tokens()
        rendered_narrative_tokens = await self._rendered_narrative_tokens()
        return plan_frontier_advance(
            self._block_manager.semantic_blocks,
            FrontierPolicy(
                calm_target_tokens=self._config.soft_threshold,
                min_kept=min_kept,
            ),
            current_render_tokens=self._gas_gauge.input_tokens,
            rendered_current_tokens=rendered_current_tokens,
            rendered_narrative_tokens=rendered_narrative_tokens,
        )

    async def _rendered_frontier_tokens(
        self,
    ) -> dict[str, IRTokenRangeCount | None]:
        """Measure current blocks only where rendering differs from stored metrics.

        Persisted semantic-block metrics describe the canonical source slice.
        Expired TTLs and pinned-facet summaries can render a different slice, so
        those contributions are counted through the same projection used by
        ``render_context``. An unavailable count stays unknown; the frontier will
        then price that block at zero relief instead of reviving its raw size.
        """

        counts: dict[str, IRTokenRangeCount | None] = {}
        for block in self._block_manager.semantic_blocks:
            source = self._block_manager.render_block(semantic_block=block)
            rendered = self._ttl_registry.collapse_blocks(source)
            rendered_differs = rendered != source or (
                block.mode == "summary" and bool(block.facet_pins)
            )
            if not rendered_differs and block.toks is not None:
                counts[block.id] = block.toks if block.toks.exact else None
                continue
            measured = await self._token_meter.count_slice(
                rendered,
                0,
                len(rendered),
            )
            counts[block.id] = (
                measured if measured is not None and measured.exact else None
            )
        return counts

    async def _rendered_narrative_tokens(
        self,
    ) -> dict[str, IRTokenRangeCount | None]:
        """Price complete narrative destinations through provider-facing render.

        Narrative artifacts normally carry an exact compile-time count. Reuse it
        when the live TTL projection leaves the artifact untouched; otherwise
        count the collapsed blocks directly. Approximate counts remain unknown so
        summary-pair deepening can never claim relief it has not proved.
        """

        counts: dict[str, IRTokenRangeCount | None] = {}
        semantic_blocks = self._block_manager.semantic_blocks
        for block in semantic_blocks:
            # The latest narrative artifact is the one that renders. A parent
            # superseded by a level-2 merge (now beneath a child artifact)
            # must not be priced as a destination.
            parent = next(
                (
                    artifact
                    for artifact in reversed(block.artifacts)
                    if isinstance(
                        artifact,
                        IRSemanticBlockPairNarrative
                        | IRSemanticBlockPairNarrativeChild,
                    )
                ),
                None,
            )
            if not isinstance(parent, IRSemanticBlockPairNarrative):
                continue
            child_indices = parent.block_indices[1:]
            if any(
                child_idx < 0 or child_idx >= len(semantic_blocks)
                for child_idx in child_indices
            ):
                continue
            children: list[
                tuple[IRSemanticBlock, IRSemanticBlockPairNarrativeChild]
            ] = []
            for child_idx in child_indices:
                child_block = semantic_blocks[child_idx]
                child = next(
                    (
                        artifact
                        for artifact in reversed(child_block.artifacts)
                        if isinstance(artifact, IRSemanticBlockPairNarrativeChild)
                        and artifact.narrative_id == parent.narrative_id
                    ),
                    None,
                )
                if child is None:
                    break
                children.append((child_block, child))
            if len(children) != len(child_indices):
                continue

            rendered = self._ttl_registry.collapse_blocks(parent.blocks)
            if rendered == parent.blocks and parent.toks is not None:
                parent_count = parent.toks if parent.toks.exact else None
            else:
                measured = await self._token_meter.count_slice(
                    rendered,
                    0,
                    len(rendered),
                )
                parent_count = (
                    measured if measured is not None and measured.exact else None
                )
            counts[block.id] = parent_count
            for child_block, child in children:
                counts[child_block.id] = child.toks if child.toks.exact else None
        return counts

    def apply_sleep_frontier(
        self,
        plan: FrontierAdvancePlan,
        *,
        source: SemanticBlockApplyModeSource = "model",
    ) -> tuple[FrontierTransition, ...]:
        """Land a Sleep plan and invalidate every affected awareness projection."""

        try:
            applied = self._block_manager.apply_frontier_plan(plan, source=source)
        except FrontierExecutionError as exc:
            if exc.applied_deltas:
                self._invalidate(reason="sleep:partial_failure")
            raise
        if applied:
            self._invalidate(reason="sleep")
            # Canonical state moved; the provider context catches up at the
            # turn boundary, never mid tool-round.
            self._request_epoch("forced_sleep" if source == "planner" else "sleep")
        return applied

    async def take_forced_sleep_plan(self) -> ForcedSleepPlan | None:
        """Return one advanceable floor plan, or stand down without looping."""

        input_tokens = self._gas_gauge.input_tokens
        if not self._sleep_enabled or input_tokens is None:
            return None
        history = self._planner.take_forced_sleep_history(input_tokens)
        if history is None:
            return None
        plan = await self.plan_sleep_frontier()
        if plan.refused or plan.empty:
            self._debug_event(
                subsystem="planner",
                event="forced_sleep_stood_down",
                title="Forced Sleep stood down",
                metadata={
                    "input_tokens": input_tokens,
                    "refused": plan.refused,
                    "reason_codes": [reason.code for reason in plan.reasons],
                },
            )
            return None
        return ForcedSleepPlan(frontier=plan, history=history)

    def execute_forced_sleep(self, forced: ForcedSleepPlan) -> MorningManifest:
        """Apply only the existing frontier and queue its replayable morning account."""

        try:
            applied = self.apply_sleep_frontier(
                forced.frontier,
                source="planner",
            )
        except FrontierExecutionError as exc:
            manifest = build_morning_manifest(
                forced.frontier,
                applied_deltas=exc.applied_deltas,
                sleep_kind="forced_sleep",
                prewarning_tokens=forced.history.prewarning_tokens,
                floor_tokens=forced.history.floor_tokens,
                additional_debts=(
                    ManifestDebt(
                        code="transition_not_applied",
                        message=f"Forced Sleep failed unexpectedly: {exc}",
                    ),
                ),
            )
            self._queue_forced_sleep_manifest(manifest)
            raise
        manifest = build_morning_manifest(
            forced.frontier,
            applied_deltas=applied,
            sleep_kind="forced_sleep",
            prewarning_tokens=forced.history.prewarning_tokens,
            floor_tokens=forced.history.floor_tokens,
        )
        self._queue_forced_sleep_manifest(manifest)
        self._debug_event(
            subsystem="planner",
            event="forced_sleep_applied",
            title="Forced Sleep applied between turns",
            content=manifest.render(),
            metadata={
                "input_tokens": forced.history.floor_tokens,
                "prewarning_tokens": forced.history.prewarning_tokens,
                "transition_count": len(applied),
                "known_tokens_freed": manifest.known_tokens_freed,
            },
        )
        return manifest

    def _queue_forced_sleep_manifest(self, manifest: MorningManifest) -> None:
        self._footer_c.queue_footer(
            text=manifest.render(),
            footer_type="compaction",
            source="planner",
            key=f"forced_sleep_{uuid4().hex}",
        )

    async def pin(
        self, block_idx: int, reason: str, facet_id: str | None = None
    ) -> None:
        # returns True when the pin invalidates the prefix
        should_invalidate = (
            self._block_manager.pin_facet(block_idx, facet_id, reason)
            if facet_id is not None
            else self._block_manager.pin_block(block_idx, reason)
        )
        if should_invalidate:
            self._invalidate(reason="pin")
        else:
            self._invalidate_planner(reason="pin")

    async def recall(self, block_idx: int) -> str:
        return self._block_manager.recall_block(block_idx)

    async def recall_chapter(self, chapter: int) -> str:
        return self._block_manager.recall_chapter(chapter)

    async def forget_tool_result(self, call_id: str) -> str:
        block = self._resolve_tool_result(call_id)
        state = self._ttl_registry.forget(block)
        self._invalidate(reason="forget_tool_result")
        epoch = self.epoch
        if epoch is not None and block.call_id not in epoch.collapsed_call_ids:
            return (
                f"Tool result {block.call_id} forgotten. It stays in your context "
                "until your next Sleep (your context is append-only between "
                f"Sleeps), then renders as: {state.replace_content}"
            )
        return (
            f"Tool result {block.call_id} successfully forgotten. "
            f"It will render as: {state.replace_content}"
        )

    def configure(
        self,
        *,
        key: str | None = None,
        value: str | int | bool | None = None,
    ) -> tuple[str, dict[str, Any]]:
        if key is None and value is not None:
            raise ValueError("Configure writes require both `key` and `value`.")
        if key is None:
            return self._render_config_read()
        if value is None:
            raise ValueError("Configure writes require both `key` and `value`.")

        namespace, normalized_key = self._normalize_config_key(key)
        if namespace == "tool_result_ttl":
            return self._configure_ttl(
                key=key,
                normalized_key=normalized_key,
                value=value,
            )
        if namespace == HEARTH_RUNTIME_CONFIG_NAMESPACE:
            return self._configure_hearth(
                key=key,
                normalized_key=normalized_key,
                value=value,
            )
        raise ValueError(f"Unknown runtime config key `{key}`.")

    def _configure_ttl(
        self,
        *,
        key: str,
        normalized_key: str,
        value: str | int | bool,
    ) -> tuple[str, dict[str, Any]]:
        ttl_enabled: bool | None = None
        ttl_turns: int | None = None
        ttl_char_threshold: int | None = None
        match normalized_key:
            case "enabled":
                ttl_enabled = self._parse_bool_config_value(value, key)
            case "ttl_turns":
                ttl_turns = self._parse_int_config_value(value, key)
            case "char_threshold":
                ttl_char_threshold = self._parse_int_config_value(value, key)
            case _:
                raise ValueError(f"Unknown runtime config key `{key}`.")
        old, new, updates = self._ttl_registry.configure(
            enabled=ttl_enabled,
            ttl_turns=ttl_turns,
            char_threshold=ttl_char_threshold,
        )
        if updates:
            self._recorder.write_runtime_config(
                namespace="tool_result_ttl",
                updates=updates,
                effective=new.as_record_dict(),
            )

        lines = ["## Runtime Configuration", "", "### Tool Result TTL", ""]
        lines.append("Updated:")
        for updated_key in updates:
            old_value = self._ttl_setting_value(old, updated_key)
            new_value = self._ttl_setting_value(new, updated_key)
            lines.append(
                f"- {self._display_ttl_key(updated_key)}: {old_value} -> {new_value}"
            )
        lines.append("")
        lines.append("Current:")
        lines.extend(self._render_ttl_settings())
        return "\n".join(lines), {
            "kind": "configure",
            "action": "update",
            "namespace": "tool_result_ttl",
            "updates": updates,
            "effective": new.as_record_dict(),
        }

    def _configure_hearth(
        self,
        *,
        key: str,
        normalized_key: str,
        value: str | int | bool,
    ) -> tuple[str, dict[str, Any]]:
        hearth_enabled: bool | None = None
        hearth_interval_minutes: int | None = None
        hearth_quiet_hours: str | None = None
        match normalized_key:
            case "enabled":
                hearth_enabled = self._parse_bool_config_value(value, key)
            case "interval_minutes":
                hearth_interval_minutes = self._parse_int_config_value(
                    value, key, minimum=5
                )
            case "quiet_hours":
                hearth_quiet_hours = self._parse_str_config_value(value, key)
            case _:
                raise ValueError(f"Unknown runtime config key `{key}`.")

        old = self._hearth_settings
        new, updates = old.configure(
            enabled=hearth_enabled,
            interval_minutes=hearth_interval_minutes,
            quiet_hours=hearth_quiet_hours,
        )
        self._hearth_settings = new
        if updates:
            self._recorder.write_runtime_config(
                namespace=HEARTH_RUNTIME_CONFIG_NAMESPACE,
                updates=updates,
                effective=new.as_record_dict(),
            )

        lines = ["## Runtime Configuration", "", "### Hearth", ""]
        lines.append("Updated:")
        for updated_key in updates:
            old_value = self._hearth_setting_value(old, updated_key)
            new_value = self._hearth_setting_value(new, updated_key)
            lines.append(
                f"- {self._display_hearth_key(updated_key)}: {old_value} -> {new_value}"
            )
        lines.append("")
        lines.append("Current:")
        lines.extend(self._render_hearth_settings())
        return "\n".join(lines), {
            "kind": "configure",
            "action": "update",
            "namespace": HEARTH_RUNTIME_CONFIG_NAMESPACE,
            "updates": updates,
            "effective": new.as_record_dict(),
        }

    async def integrate_context_blocks(
        self,
        blocks: Sequence[IRBlock],
        *,
        usage: IRUsage | None = None,
    ) -> None:
        """Append canonical context through BlockManager's global coordinates."""
        await self._block_manager.append_context_blocks(blocks, usage=usage)

    async def integrate_generation(self, generation: IRGeneration) -> None:
        """Absorb a generation's output without a lifecycle.

        Same steps in the same order as ``HomunculusRoundLifecycle``'s
        ``after_generate``."""
        await self.integrate_context_blocks(generation.blocks, usage=generation.usage)
        self.observe_usage(generation)
        self.observe_context_edits(generation)

    async def integrate_execution(self, execution: IRExecution) -> None:
        """Absorb an execution's output without a lifecycle.

        Same steps in the same order as ``HomunculusRoundLifecycle``'s
        ``after_execute``."""
        await self.integrate_context_blocks(execution.blocks)
        self.observe_tool_results(execution)

    def observe_usage(self, generation: IRGeneration) -> None:
        """Feed the gas gauge."""
        if generation.usage is not None:
            self._gas_gauge.observe(generation.usage.total_input_tokens)

    def observe_tool_results(self, execution: IRExecution) -> None:
        """Register eligible tool results for TTL collapse."""
        self._ttl_registry.observe_execution(execution)

    async def maybe_rerender(self) -> list[IRBlock] | None:
        if not self._should_rerender:
            return None
        self._should_rerender = False
        return await self.render_context([])

    async def check_nursery(self) -> None:
        await self._block_manager.check_nursery()

    async def shutdown(self) -> None:
        await self._block_manager.shutdown_nursery()

    async def check_planner(self) -> None:
        input_tokens = self._gas_gauge.input_tokens
        if input_tokens is None:
            self._debug_event(
                subsystem="planner",
                event="deferred",
                title="Planner check deferred",
                metadata={"reason": "input_tokens_unknown"},
            )
            return  # invalid, wait for next round
        update_msgs = await self._observe_sleep_pressure(input_tokens)
        result = None
        if not (self._sleep_enabled and self._planner.at_sleep_floor(input_tokens)):
            result = self._planner.plan(
                self._block_manager.semantic_blocks, input_tokens
            )
        if result is not None:
            match result.kind:
                case "proposal":
                    self._recorder.propose_plan(result.plan)
                    self._debug_event(
                        subsystem="planner",
                        event="proposal_generated",
                        title="Planner proposal generated",
                        content="\n".join(
                            [
                                "# Planner Proposal Generated",
                                "",
                                render_plan(
                                    result.plan,
                                    self._block_manager.semantic_blocks,
                                ),
                            ]
                        ),
                        metadata={
                            "input_tokens": input_tokens,
                            "intent_count": len(result.plan.intents),
                        },
                    )
                    for intent in result.plan.intents:
                        match intent:
                            case IRCompactBlockIntent():
                                until_medium = (
                                    self._config.medium_threshold - input_tokens
                                )
                                update_msgs.append(
                                    (
                                        f"new proposal - {render_intent(intent, self._block_manager.semantic_blocks)} "
                                        f"after another {until_medium} toks."
                                    )
                                )
                            case _:
                                raise NotImplementedError(
                                    f"`check_planner` does not yet support a proposed intent of type {type(intent)}"
                                )
                case "action":
                    for intent in result.plan.intents:
                        match intent:
                            case IRCompactBlockIntent():
                                await self.forget(intent.block_idx, source="planner")
                                update_msgs.append(
                                    (
                                        render_intent(
                                            intent,
                                            self._block_manager.semantic_blocks,
                                            verb="compacted",
                                        )
                                        + "."
                                    )
                                )
                            case _:
                                raise NotImplementedError(
                                    f"`check_planner` does not yet support an intent of type {type(intent)}"
                                )
                    self._debug_event(
                        subsystem="planner",
                        event="proposal_applied",
                        title="Planner proposal applied",
                        content="\n".join(
                            ["# Planner Proposal Applied", "", *update_msgs]
                        ),
                        metadata={
                            "input_tokens": input_tokens,
                            "intent_count": len(result.plan.intents),
                        },
                    )
        self._queue_planner_updates(update_msgs)

    async def check_sleep_pressure(self) -> None:
        """Emit Sleep-only planner lines at a terminal round boundary."""

        input_tokens = self._gas_gauge.input_tokens
        if input_tokens is None:
            return
        self._queue_planner_updates(await self._observe_sleep_pressure(input_tokens))

    async def _observe_sleep_pressure(self, input_tokens: int) -> list[str]:
        if not self._sleep_enabled:
            return []
        from spellbook.tools.sleep import dry_run_sleep

        return list(
            await self._planner.observe_sleep_pressure(
                input_tokens,
                lambda: dry_run_sleep(self),
            )
        )

    def _queue_planner_updates(self, update_msgs: Sequence[str]) -> None:
        if not update_msgs:
            return
        footer_text = "Planner:\n" + "\n".join(update_msgs)
        self._footer_c.queue_footer(
            text=footer_text,
            footer_type="compaction",
            source="planner",
            key=f"compaction_{uuid4().hex}",
        )

    def tick_round_ttls(self) -> None:
        if self._ttl_registry.tick(TTL_TRIGGER_SEQ):
            self._invalidate(reason="ttl_seq")

    def tick_end_turn_ttls(self) -> None:
        if self._ttl_registry.tick(TTL_TRIGGER_END_TURN):
            self._invalidate_counts(reason="ttl_end_turn")

    def _format_token_count(self, count: int | None) -> str:
        if count is None:
            return "unknown tokens"
        return f"{count} tokens"

    def _render_tool_result_status(self, status: ToolResultTTLStatus) -> list[str]:
        heading = f"{status.call_id} {status.tool}"
        if status.label:
            heading += f" ({status.label})"
        lines = [heading]
        if status.images:
            lines.append(f"  size: {self._format_tool_result_size([status])}")
        elif status.chars is None or status.lines is None:
            lines.append("  size: non-text output")
        else:
            lines.append(f"  size: {status.chars:,} chars / {status.lines:,} lines")
        if status.delivered_turn is None or status.age_turns is None:
            lines.append("  age: unknown")
        else:
            plural = "" if status.age_turns == 1 else "s"
            lines.append(
                (
                    f"  age: delivered turn {status.delivered_turn}, "
                    f"{status.age_turns} turn{plural} ago"
                )
            )
        lines.append(f"  status: {status.status}")
        if status.output_ref is not None:
            lines.append(f"  saved: {status.output_ref}")
        return lines

    def _approx_tokens(self, chars: int) -> int:
        return chars // 4

    def _format_tool_result_size(self, statuses: Sequence[ToolResultTTLStatus]) -> str:
        total_chars = sum(s.chars or 0 for s in statuses)
        total_lines = sum(s.lines or 0 for s in statuses)
        total_images = sum(s.images for s in statuses)
        known_image_bytes = [
            s.image_bytes for s in statuses if s.images and s.image_bytes is not None
        ]
        parts: list[str] = []
        if total_chars or total_lines or not total_images:
            parts.append(
                (
                    f"{total_chars:,} chars / {total_lines:,} lines "
                    f"(~{self._approx_tokens(total_chars):,} tokens)"
                )
            )
        if total_images:
            image_part = f"{total_images:,} image{'s' if total_images != 1 else ''}"
            if len(known_image_bytes) == total_images:
                image_part += f" / {self._format_bytes(sum(known_image_bytes))}"
            parts.append(image_part)
        return " + ".join(parts)

    def _format_bytes(self, size: int) -> str:
        if size < 1024:
            return f"{size}B"
        if size < 1024 * 1024:
            return f"{size / 1024:.1f}KB"
        return f"{size / (1024 * 1024):.1f}MB"

    def _render_config_read(self) -> tuple[str, dict[str, Any]]:
        lines = ["## Runtime Configuration", "", "### Tool Result TTL", ""]
        lines.extend(self._render_ttl_settings())
        lines.extend(["", "### Hearth", ""])
        lines.extend(self._render_hearth_settings())
        lines.append("")
        lines.append(
            "Set `key` and `value` to update one setting. Available keys: "
            "`ttl_enabled`, `ttl_turns`, `ttl_char_threshold`, "
            "`hearth_enabled`, `hearth_interval_minutes`, `hearth_quiet_hours`."
        )
        return "\n".join(lines), {
            "kind": "configure",
            "action": "read",
            "namespace": "runtime",
            "updates": {},
            "effective": {
                "tool_result_ttl": self._ttl_registry.settings.as_record_dict(),
                HEARTH_RUNTIME_CONFIG_NAMESPACE: self._hearth_settings.as_record_dict(),
            },
        }

    def _render_ttl_settings(self) -> list[str]:
        settings = self._ttl_registry.settings
        return [
            f"- ttl_enabled: {settings.enabled}",
            f"- ttl_turns: {settings.ttl_turns}",
            f"- ttl_char_threshold: {settings.char_threshold}",
        ]

    def _render_hearth_settings(self) -> list[str]:
        settings = self._hearth_settings
        return [
            f"- hearth_enabled: {settings.enabled}",
            f"- hearth_interval_minutes: {settings.interval_minutes}",
            f"- hearth_quiet_hours: {self._format_config_string(settings.quiet_hours)}",
        ]

    def _ttl_setting_value(
        self, settings: ToolResultTTLSettings, key: str
    ) -> bool | int:
        match key:
            case "enabled":
                return settings.enabled
            case "ttl_turns":
                return settings.ttl_turns
            case "char_threshold":
                return settings.char_threshold
            case _:
                raise ValueError(f"Unknown tool_result_ttl config key `{key}`.")

    def _display_ttl_key(self, key: str) -> str:
        match key:
            case "enabled":
                return "ttl_enabled"
            case "ttl_turns":
                return "ttl_turns"
            case "char_threshold":
                return "ttl_char_threshold"
            case _:
                return key

    def _hearth_setting_value(
        self, settings: HearthSettings, key: str
    ) -> bool | int | str:
        match key:
            case "enabled":
                return settings.enabled
            case "interval_minutes":
                return settings.interval_minutes
            case "quiet_hours":
                return self._format_config_string(settings.quiet_hours)
            case _:
                raise ValueError(f"Unknown hearth config key `{key}`.")

    def _display_hearth_key(self, key: str) -> str:
        match key:
            case "enabled":
                return "hearth_enabled"
            case "interval_minutes":
                return "hearth_interval_minutes"
            case "quiet_hours":
                return "hearth_quiet_hours"
            case _:
                return key

    def _format_config_string(self, value: str) -> str:
        if value == "":
            return '""'
        return value

    def _normalize_config_key(self, key: str) -> tuple[RuntimeConfigNamespace, str]:
        normalized = key.strip()
        aliases: dict[str, tuple[RuntimeConfigNamespace, str]] = {
            "enabled": ("tool_result_ttl", "enabled"),
            "ttl_enabled": ("tool_result_ttl", "enabled"),
            "tool_result_ttl.enabled": ("tool_result_ttl", "enabled"),
            "ttl_turns": ("tool_result_ttl", "ttl_turns"),
            "tool_result_ttl.ttl_turns": ("tool_result_ttl", "ttl_turns"),
            "ttl_char_threshold": ("tool_result_ttl", "char_threshold"),
            "char_threshold": ("tool_result_ttl", "char_threshold"),
            "tool_result_ttl.char_threshold": ("tool_result_ttl", "char_threshold"),
            "hearth_enabled": (HEARTH_RUNTIME_CONFIG_NAMESPACE, "enabled"),
            "hearth.enabled": (HEARTH_RUNTIME_CONFIG_NAMESPACE, "enabled"),
            "hearth_interval_minutes": (
                HEARTH_RUNTIME_CONFIG_NAMESPACE,
                "interval_minutes",
            ),
            "hearth.interval_minutes": (
                HEARTH_RUNTIME_CONFIG_NAMESPACE,
                "interval_minutes",
            ),
            "hearth_quiet_hours": (HEARTH_RUNTIME_CONFIG_NAMESPACE, "quiet_hours"),
            "hearth.quiet_hours": (HEARTH_RUNTIME_CONFIG_NAMESPACE, "quiet_hours"),
        }
        try:
            return aliases[normalized]
        except KeyError as e:
            raise ValueError(f"Unknown runtime config key `{key}`.") from e

    def _parse_bool_config_value(self, value: str | int | bool, key: str) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            match value.strip().lower():
                case "true" | "yes" | "on" | "1":
                    return True
                case "false" | "no" | "off" | "0":
                    return False
        raise ValueError(f"`{key}` expects a boolean value.")

    def _parse_int_config_value(
        self, value: str | int | bool, key: str, *, minimum: int = 0
    ) -> int:
        if isinstance(value, bool):
            raise ValueError(f"`{key}` expects an integer value >= {minimum}.")
        if isinstance(value, int):
            parsed = value
        elif isinstance(value, str):
            try:
                parsed = int(value.strip())
            except ValueError as e:
                raise ValueError(
                    f"`{key}` expects an integer value >= {minimum}."
                ) from e
        else:
            raise ValueError(f"`{key}` expects an integer value >= {minimum}.")
        if parsed < minimum:
            raise ValueError(f"`{key}` expects an integer value >= {minimum}.")
        return parsed

    def _parse_str_config_value(self, value: str | int | bool, key: str) -> str:
        if not isinstance(value, str):
            raise ValueError(f"`{key}` expects a string value.")
        return value

    def _resolve_tool_result(self, call_id: str) -> IRToolResultBlock:
        results = [
            block
            for block in self._block_manager.context_blocks
            if isinstance(block, IRToolResultBlock)
        ]
        exact = [block for block in results if block.call_id == call_id]
        if exact:
            return exact[0]
        matches = [block for block in results if block.call_id.startswith(call_id)]
        if not matches:
            raise ValueError(f"No tool result found for call_id `{call_id}`.")
        if len(matches) > 1:
            options = ", ".join(block.call_id for block in matches[:8])
            if len(matches) > 8:
                options += ", ..."
            raise ValueError(
                f"Tool result call_id `{call_id}` is ambiguous. Matches: {options}"
            )
        return matches[0]

    def _invalidate(self, *, reason: str = "context_changed") -> None:
        self._should_rerender = True
        self._invalidate_counts(reason=reason)

    def _invalidate_counts(self, *, reason: str = "context_changed") -> None:
        self._token_meter.invalidate()
        self._gas_gauge.invalidate()
        self._invalidate_planner(reason=reason)

    def _invalidate_planner(self, *, reason: str) -> None:
        had_proposal = self._planner.proposal is not None
        self._planner.invalidate()
        if had_proposal:
            self._debug_event(
                subsystem="planner",
                event="proposal_invalidated",
                title="Planner proposal invalidated",
                metadata={"reason": reason},
            )

    def _debug_event(
        self,
        *,
        subsystem: str,
        event: str,
        title: str,
        metadata: dict[str, object],
        content: str | None = None,
    ) -> None:
        if self._debug is None:
            return
        self._debug.debug(
            subsystem=subsystem,
            event=event,
            title=title,
            content=content,
            plaintext=title,
            metadata=metadata,
        )


class ContextHistoryRoundLifecycle(RoundLifecycle):
    """Conversation history only: carry each round's output into the next turn.

    The loop keeps generations and executions in ``RoundContext.blocks`` for the
    rest of the current turn, but the *next* turn is rendered from the
    Homunculus (``render_context``). Something must hand every generation and
    execution to it, or the entity forgets its own output between turns.

    Appending blocks is also what triggers block detection, in sessions that
    have it enabled. ``HomunculusRoundLifecycle`` includes this lifecycle as its
    first member. Profiles with ``homunculus_lifecycle=False`` use it alone:
    blocks (and generation usage, for the token meter) are integrated, and
    nothing else. There is no gas gauge, no TTL registration, no planner, no
    footers, and no compaction.
    """

    def __init__(self, homunculus: Homunculus):
        self._homunculus = homunculus

    async def after_generate(
        self,
        ctx: RoundContext,
        generation: IRGeneration,
    ) -> None:
        await self._homunculus.integrate_context_blocks(
            generation.blocks, usage=generation.usage
        )

    async def after_execute(
        self,
        ctx: RoundContext,
        execution: IRExecution,
    ) -> None:
        await self._homunculus.integrate_context_blocks(execution.blocks)


class GasGaugeRoundLifecycle(RoundLifecycle):
    def __init__(self, homunculus: Homunculus):
        self._homunculus = homunculus

    async def after_generate(self, ctx: RoundContext, generation: IRGeneration) -> None:
        self._homunculus.observe_usage(generation)


class ContextEditRoundLifecycle(RoundLifecycle):
    """Notice what the provider cleared from its own view of the context."""

    def __init__(self, homunculus: Homunculus):
        self._homunculus = homunculus

    async def after_generate(self, ctx: RoundContext, generation: IRGeneration) -> None:
        self._homunculus.observe_context_edits(generation)


class NurseryRoundLifecycle(RoundLifecycle):
    """Harvest finished background work: detections, summaries, metrics."""

    def __init__(self, homunculus: Homunculus):
        self._homunculus = homunculus

    async def between_rounds(self, ctx: RoundContext) -> None:
        await self._homunculus.check_nursery()

    async def on_loop_exit(self, ctx: RoundContext, stop_reason: StopReason) -> None:
        await self._homunculus.check_nursery()


class ToolResultTTLRoundLifecycle(RoundLifecycle):
    def __init__(self, homunculus: Homunculus):
        self._homunculus = homunculus

    async def after_execute(self, ctx: RoundContext, execution: IRExecution) -> None:
        self._homunculus.observe_tool_results(execution)

    async def between_rounds(self, ctx: RoundContext) -> None:
        self._homunculus.tick_round_ttls()

    async def on_loop_exit(self, ctx: RoundContext, stop_reason: StopReason) -> None:
        if stop_reason == "end_turn":
            self._homunculus.tick_end_turn_ttls()


class PlannerRoundLifecycle(RoundLifecycle):
    """Plan and apply compaction mid-turn; only watch sleep pressure at the end."""

    def __init__(self, homunculus: Homunculus):
        self._homunculus = homunculus

    async def between_rounds(self, ctx: RoundContext) -> None:
        await self._homunculus.check_planner()

    async def on_loop_exit(self, ctx: RoundContext, stop_reason: StopReason) -> None:
        await self._homunculus.check_sleep_pressure()


class RerenderRoundLifecycle(RoundLifecycle):
    """Replace the loop's blocks if anything this round changed the context."""

    def __init__(self, homunculus: Homunculus):
        self._homunculus = homunculus

    async def between_rounds(self, ctx: RoundContext) -> None:
        maybe_new_blocks = await self._homunculus.maybe_rerender()
        if maybe_new_blocks is not None:
            ctx.blocks = maybe_new_blocks


class HomunculusRoundLifecycle(CompositeRoundLifecycle):
    """Full awareness, one subscriber per subsystem.

    The order is load-bearing:

    - history first, so everything after it sees a context that already holds
      this round's blocks
    - the nursery before the planner, so it plans over the newest blocks and
      summaries
    - TTLs before the planner. A collapse invalidates the token count, and the
      planner then waits for a fresh one instead of compacting on a stale one
    - rerender last, because the steps before it are what make it necessary
    """

    def __init__(self, homunculus: Homunculus):
        super().__init__(
            [
                ContextHistoryRoundLifecycle(homunculus),
                GasGaugeRoundLifecycle(homunculus),
                ContextEditRoundLifecycle(homunculus),
                NurseryRoundLifecycle(homunculus),
                ToolResultTTLRoundLifecycle(homunculus),
                PlannerRoundLifecycle(homunculus),
                RerenderRoundLifecycle(homunculus),
            ]
        )

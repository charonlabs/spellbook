"""The tool registry.

``ToolRegistry`` is a frozen list of ``Tool`` instances. It supports
lookup by name and category-based filtering. The registry itself is
provider-agnostic — the backend consumes it and generates
provider-specific schemas via ``backend.build_tool_schemas(registry)``.

``DEFAULT_TOOL_REGISTRY`` is the normal Spellbook entity registry.
Internal fork tools live on their own tool surfaces: they are known to
the binary for execution and transcript validation, but they are not
available to the main entity unless its surface explicitly exposes them.
The registry is immutable — there's no ``registry.add``; to change the
tool surface, construct a new registry.

A registry separates what the model *sees* from what it may *call*. Quantum
forks see the parent's exact tool list (so the request prefix, which starts
with ``tools``, is byte-identical and the parent's prompt cache is reusable),
but ``call_allowlist`` restricts execution to read-only tools; the executor
refuses anything else at call time.
"""

from collections.abc import Set as AbstractSet
from typing import Any

from pydantic import BaseModel

from spellbook.config import PrefixPolicy
from spellbook.custom import CustomSurface
from spellbook.profiles import ToolSurface
from spellbook.tools.body import BODY_TOOL
from spellbook.tools.chorus import REACH_TOOL
from spellbook.tools.minecraft import MINECRAFT_TOOL
from spellbook.tools.show import SHOW_TOOL
from spellbook.tools.skills import SKILL_TOOL
from spellbook.tools.web import WEB_ANSWER_TOOL, WEB_READ_TOOL, WEB_SEARCH_TOOL

from ..ir_types import IRToolRecord
from .common import Tool, tool_to_record
from .filesystem import BASH_TOOL, EDIT_TOOL, READ_TOOL, WRITE_TOOL
from .homunculus.block_detector import (
    AMEND_BLOCK_TOOL,
    COMPLETE_BLOCK_TOOL,
    PROPOSE_BLOCK_TOOL,
)
from .homunculus.block_summarizer import SUMMARIZE_TOOL
from .quantum import SUBMIT_RESULT_TOOL
from .self_work import (
    CONFIGURE_TOOL,
    FORGET_TOOL,
    FORGET_TOOL_RESULT_TOOL,
    PIN_TOOL,
    RECALL_TOOL,
    REFLECT_TOOL,
    REFLECT_TOOL_RESULTS_TOOL,
)
from .python import PYTHON_TOOL
from .sleep import SLEEP_TOOL

CATEGORY_HIERARCHY: dict[str, frozenset[str]] = {
    "coding": frozenset({"filesystem", "thinking"}),
    "main": frozenset(
        {
            "filesystem",
            "thinking",
            "memory",
            "web",
            "skills",
            "body",
            "minecraft",
            "show",
        }
    ),
    "chorus": frozenset(
        {
            "filesystem",
            "thinking",
            "memory",
            "web",
            "skills",
            "body",
            "minecraft",
            "show",
            "chorus_tools",
        }
    ),
}


class ToolRegistry(BaseModel, frozen=True):
    """Global, immutable tool registry."""

    tools: list[Tool[Any]]
    # None: every listed tool is callable. Otherwise only these names are;
    # the rest stay on the request surface but are refused at call time.
    call_allowlist: frozenset[str] | None = None
    # Tools this binary knows but deliberately left off this surface (the
    # legacy-only context tools under the epoch policy). An epoch session
    # framed before they were withheld still *lists* them until its next
    # Sleep refreshes the frame, so a call gets an explanation, not a bare
    # unknown-tool error.
    withheld: frozenset[str] = frozenset()

    def is_callable(self, name: str) -> bool:
        return self.call_allowlist is None or name in self.call_allowlist

    def withheld_reason(self, name: str) -> str | None:
        if name not in self.withheld:
            return None
        return (
            f"{name} is no longer one of your tools: Sleep settles your memory "
            "blocks and old tool results are cleared automatically (their full "
            "output stays in tool-outputs/). It is still listed only because "
            "your tool definitions hold steady until your next Sleep, which "
            "refreshes them. Reflect, Recall and Pin are here for you."
        )

    @property
    def tool_names(self) -> set[str]:
        return set([tool.name for tool in self.tools])

    @property
    def records(self) -> list[IRToolRecord]:
        return [tool_to_record(tool) for tool in self.tools]

    def get(self, name: str) -> Tool[Any] | None:
        """Get a `Tool` object given the tool's name."""
        for tool in self.tools:
            if tool.name == name:
                return tool
        return None

    @classmethod
    def build(
        cls,
        categories: AbstractSet[str] | None = None,
        *,
        surface: ToolSurface = "main",
        custom: CustomSurface | None = None,
        body_url: str | None = None,
        minecraft_url: str | None = None,
        sleep_enabled: bool = False,
        python_enabled: bool = False,
        prefix_policy: PrefixPolicy = "legacy",
    ) -> "ToolRegistry":
        if surface == "custom" and custom is None:
            raise ValueError("Custom tool surfaces require a CustomSurface.")
        withheld = LEGACY_ONLY_TOOL_NAMES if prefix_policy == "epoch" else frozenset()
        if custom is not None:
            if surface != "custom":
                raise ValueError(f"Found surface={surface} instead of `custom`.")
            main_tools = _main_tools(
                body_enabled=body_url is not None,
                minecraft_enabled=minecraft_url is not None,
                sleep_enabled=sleep_enabled,
                python_enabled=python_enabled,
                prefix_policy=prefix_policy,
            )
            custom_tools = [
                tool
                for tool in main_tools
                if tool.category
                in resolve_tool_categories(custom.include_tool_categories)
            ]
            custom_tools.extend(custom.tools)
            return cls(tools=custom_tools, withheld=withheld)
        if surface == "quantum":
            # Mirror the parent's main surface exactly — same tools, same
            # order, same category filter — and restrict calls instead.
            mirror = cls.build(
                categories,
                surface="main",
                body_url=body_url,
                minecraft_url=minecraft_url,
                sleep_enabled=sleep_enabled,
                python_enabled=python_enabled,
                prefix_policy=prefix_policy,
            )
            return cls(
                tools=mirror.tools,
                call_allowlist=QUANTUM_CALLABLE_TOOL_NAMES & mirror.tool_names,
                withheld=mirror.withheld,
            )
        surface_tools = _tools_for_surface(
            surface,
            body_enabled=body_url is not None,
            minecraft_enabled=minecraft_url is not None,
            sleep_enabled=sleep_enabled,
            python_enabled=python_enabled,
            prefix_policy=prefix_policy,
        )
        if surface != "main":
            withheld = frozenset()
        if categories is None and surface != "main":
            return cls(tools=surface_tools)
        resolved_categories = resolve_tool_categories(categories)
        filtered_tools = [
            tool for tool in surface_tools if tool.category in resolved_categories
        ]
        return cls(tools=filtered_tools, withheld=withheld)


def resolve_tool_categories(categories: AbstractSet[str] | None) -> set[str]:
    requested = {"main"} if categories is None else set(categories)
    resolved: set[str] = set()
    for category in requested:
        expanded = CATEGORY_HIERARCHY.get(category)
        if expanded is None:
            resolved.add(category)
        else:
            resolved.update(expanded)
    return resolved


# Main entity tools. This is the surface a normal Spellbook session sees.
MAIN_TOOLS: list[Tool[Any]] = [
    READ_TOOL,
    WRITE_TOOL,
    EDIT_TOOL,
    BASH_TOOL,
    WEB_SEARCH_TOOL,
    WEB_READ_TOOL,
    WEB_ANSWER_TOOL,
    SKILL_TOOL,
    REFLECT_TOOL,
    REFLECT_TOOL_RESULTS_TOOL,
    FORGET_TOOL,
    FORGET_TOOL_RESULT_TOOL,
    CONFIGURE_TOOL,
    PIN_TOOL,
    RECALL_TOOL,
    REACH_TOOL,
    SHOW_TOOL,
]

BODY_ENABLED_MAIN_TOOLS: list[Tool[Any]] = [*MAIN_TOOLS, BODY_TOOL]

# Fork-scoped tools. These are protocol tools for child sessions, not part of
# the normal model-facing Spellbook surface.
BLOCK_DETECTOR_TOOLS: list[Tool[Any]] = [
    PROPOSE_BLOCK_TOOL,
    AMEND_BLOCK_TOOL,
    COMPLETE_BLOCK_TOOL,
]

BLOCK_SUMMARIZER_TOOLS: list[Tool[Any]] = [SUMMARIZE_TOOL]

# What a quantum fork may *call*. Its visible surface is the parent's full
# tool list (see ``ToolRegistry.build``): adding or removing any tool would
# change the cached request prefix for every fork. Results come back as the
# fork's final text, so no fork-only tool (e.g. SubmitResult) is exposed.
# Only tools every prefix policy mounts, so the dream contract (and its
# prompt line) is one fixed set: ReflectToolResults is legacy-only.
QUANTUM_CALLABLE_TOOLS: list[Tool[Any]] = [
    READ_TOOL,
    REFLECT_TOOL,
    RECALL_TOOL,
]
QUANTUM_CALLABLE_TOOL_NAMES = frozenset(tool.name for tool in QUANTUM_CALLABLE_TOOLS)

# Manual context-management tools that only legacy-prefix entities see. Under
# ``prefix_policy="epoch"`` Sleep settles blocks and the server clears old tool
# results, so these would only offer a second, competing way to do the same
# work. They stay KNOWN (and executable for legacy transcripts) via ALL_TOOLS.
LEGACY_ONLY_TOOL_NAMES: frozenset[str] = frozenset(
    tool.name
    for tool in (FORGET_TOOL, REFLECT_TOOL_RESULTS_TOOL, FORGET_TOOL_RESULT_TOOL)
)

TOOLS_BY_SURFACE: dict[ToolSurface, list[Tool[Any]]] = {
    "main": MAIN_TOOLS,
    "block_detector": BLOCK_DETECTOR_TOOLS,
    "block_summarizer": BLOCK_SUMMARIZER_TOOLS,
}


def _main_tools(
    *,
    body_enabled: bool,
    minecraft_enabled: bool,
    sleep_enabled: bool = False,
    python_enabled: bool = False,
    prefix_policy: PrefixPolicy = "legacy",
) -> list[Tool[Any]]:
    tools = list(MAIN_TOOLS)
    if prefix_policy == "epoch":
        tools = [tool for tool in tools if tool.name not in LEGACY_ONLY_TOOL_NAMES]
    if body_enabled:
        tools.append(BODY_TOOL)
    if minecraft_enabled:
        tools.append(MINECRAFT_TOOL)
    if sleep_enabled:
        tools.append(SLEEP_TOOL)
    if python_enabled:
        # Last, so enabling it on a resumed entity extends the cached prefix.
        tools.append(PYTHON_TOOL)
    return tools


def _tools_for_surface(
    surface: ToolSurface,
    *,
    body_enabled: bool,
    minecraft_enabled: bool,
    sleep_enabled: bool = False,
    python_enabled: bool = False,
    prefix_policy: PrefixPolicy = "legacy",
) -> list[Tool[Any]]:
    if surface == "main":
        return _main_tools(
            body_enabled=body_enabled,
            minecraft_enabled=minecraft_enabled,
            sleep_enabled=sleep_enabled,
            python_enabled=python_enabled,
            prefix_policy=prefix_policy,
        )
    return TOOLS_BY_SURFACE[surface]


# Every tool this binary knows how to validate and execute.
ALL_TOOLS: list[Tool[Any]] = (
    BODY_ENABLED_MAIN_TOOLS
    + [SLEEP_TOOL]  # gated out of default MAIN_TOOLS, but always a KNOWN tool
    + [PYTHON_TOOL]  # likewise gated (python_enabled), always KNOWN
    + [MINECRAFT_TOOL]
    + BLOCK_DETECTOR_TOOLS
    + BLOCK_SUMMARIZER_TOOLS
    + [SUBMIT_RESULT_TOOL]
)

DEFAULT_TOOL_REGISTRY = ToolRegistry.build(categories=None, surface="main")
KNOWN_TOOL_REGISTRY = ToolRegistry(tools=ALL_TOOLS)

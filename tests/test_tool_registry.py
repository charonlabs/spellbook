"""Tests for the tool registry — lookup and schema generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import BaseModel, Field

from spellbook.backends.anthropic import AnthropicBackend
from spellbook.cancel_token import CancelToken
from spellbook.config import SpellbookConfig
from spellbook.custom import CustomSurface
from spellbook.executor import Executor
from spellbook.ir_types import IRToolCallBlock, IRToolTextBlock
from spellbook.tools.common import (
    Tool,
    ToolExecutionResult,
    ToolMetadata,
)
from spellbook.tools.registry import (
    DEFAULT_TOOL_REGISTRY,
    KNOWN_TOOL_REGISTRY,
    ToolRegistry,
)

# --- Fake tools for testing ---


class _FakeFSInput(BaseModel):
    path: str = Field(description="A path")


class _FakeMemInput(BaseModel):
    block_id: str


class _FakeWebInput(BaseModel):
    query: str


async def _fake_exec(meta: ToolMetadata, input: BaseModel) -> ToolExecutionResult:
    return ToolExecutionResult(content=[IRToolTextBlock(text="fake")])


FAKE_FS_TOOL: Tool[_FakeFSInput] = Tool(
    name="FakeRead",
    input_model=_FakeFSInput,
    exec=_fake_exec,
    category="filesystem",
)

FAKE_MEM_TOOL: Tool[_FakeMemInput] = Tool(
    name="FakeReflect",
    input_model=_FakeMemInput,
    exec=_fake_exec,
    category="memory",
)

FAKE_WEB_TOOL: Tool[_FakeWebInput] = Tool(
    name="FakeSearch",
    input_model=_FakeWebInput,
    exec=_fake_exec,
    category="web",
)


# --- Tests ---


class TestToolRegistryLookup:
    def test_empty_registry(self) -> None:
        registry = ToolRegistry(tools=[])
        assert registry.tool_names == set()
        assert registry.get("Bash") is None

    def test_single_tool_lookup(self) -> None:
        registry = ToolRegistry(tools=[FAKE_FS_TOOL])
        assert registry.tool_names == {"FakeRead"}
        tool = registry.get("FakeRead")
        assert tool is not None
        assert tool.name == "FakeRead"

    def test_unknown_tool_returns_none(self) -> None:
        registry = ToolRegistry(tools=[FAKE_FS_TOOL])
        assert registry.get("NonExistent") is None

    def test_multiple_tools(self) -> None:
        registry = ToolRegistry(tools=[FAKE_FS_TOOL, FAKE_MEM_TOOL, FAKE_WEB_TOOL])
        assert registry.tool_names == {"FakeRead", "FakeReflect", "FakeSearch"}
        assert registry.get("FakeMemTool") is None
        reflect = registry.get("FakeReflect")
        assert reflect is not None
        assert reflect.name == "FakeReflect"
        assert reflect.category == "memory"

    def test_registry_is_frozen(self) -> None:
        """Registry cannot be mutated after construction."""
        from pydantic import ValidationError

        registry = ToolRegistry(tools=[FAKE_FS_TOOL])
        with pytest.raises(ValidationError):
            registry.tools = [FAKE_MEM_TOOL]  # ty:ignore[invalid-assignment]


class TestSchemaGeneration:
    """Backend owns schema generation; registry provides the tools."""

    def test_anthropic_backend_generates_schema_for_all_tools(self) -> None:
        registry = ToolRegistry(tools=[FAKE_FS_TOOL, FAKE_MEM_TOOL, FAKE_WEB_TOOL])
        backend = AnthropicBackend()
        schemas = backend.build_tool_schemas(registry)
        names = {s["name"] for s in schemas}
        assert names == {"FakeRead", "FakeReflect", "FakeSearch"}

    def test_filtered_registry_narrows_schemas(self) -> None:
        registry = ToolRegistry(tools=[FAKE_FS_TOOL, FAKE_WEB_TOOL])
        backend = AnthropicBackend()
        schemas = backend.build_tool_schemas(registry)
        names = {s["name"] for s in schemas}
        assert names == {"FakeRead", "FakeSearch"}
        assert "FakeReflect" not in names

    def test_registry_build_empty_category_set_returns_nothing(self) -> None:
        registry = ToolRegistry.build(categories=set())
        assert registry.tools == []

        backend = AnthropicBackend()
        schemas = backend.build_tool_schemas(registry)
        assert schemas == []

    def test_registry_build_none_categories_means_main_bundle(self) -> None:
        registry = ToolRegistry.build(categories=None)
        assert registry.tool_names == DEFAULT_TOOL_REGISTRY.tool_names

        backend = AnthropicBackend()
        schemas = backend.build_tool_schemas(registry)
        names = {s["name"] for s in schemas}
        assert names == DEFAULT_TOOL_REGISTRY.tool_names

    def test_schema_has_name_description_and_input_schema(self) -> None:
        """Each generated schema has the three required Anthropic fields."""
        registry = ToolRegistry(tools=[FAKE_FS_TOOL])
        backend = AnthropicBackend()
        schemas = backend.build_tool_schemas(registry)
        assert len(schemas) == 1
        schema = schemas[0]
        assert schema["name"] == "FakeRead"
        assert "description" in schema
        assert "input_schema" in schema
        assert schema["input_schema"]["type"] == "object"

    def test_schema_description_falls_back_to_docstring(self) -> None:
        """Without a markdown file, the input model's docstring provides description."""
        # _FakeFSInput doesn't have a markdown file in tools/descs/
        registry = ToolRegistry(tools=[FAKE_FS_TOOL])
        backend = AnthropicBackend()
        schemas = backend.build_tool_schemas(registry)
        # _FakeFSInput has no docstring, so description is an empty string
        # (the model docstring fallback yields "" if no docstring)
        assert schemas[0]["description"] == ""


class TestDefaultRegistry:
    """The DEFAULT_TOOL_REGISTRY contains the shipped tools."""

    def test_contains_bash(self) -> None:
        assert "Bash" in DEFAULT_TOOL_REGISTRY.tool_names

    def test_bash_is_filesystem_category(self) -> None:
        bash = DEFAULT_TOOL_REGISTRY.get("Bash")
        assert bash is not None
        assert bash.category == "filesystem"

    def test_default_registry_excludes_fork_tools(self) -> None:
        assert DEFAULT_TOOL_REGISTRY.tool_names == {
            "Read",
            "Write",
            "Edit",
            "Bash",
            "WebSearch",
            "WebRead",
            "WebAnswer",
            "Skill",
            "Reflect",
            "ReflectToolResults",
            "Forget",
            "ForgetToolResult",
            "Configure",
            "Pin",
            "Recall",
            "Show",
        }
        assert "Body" not in DEFAULT_TOOL_REGISTRY.tool_names
        assert "Reach" not in DEFAULT_TOOL_REGISTRY.tool_names
        assert "ProposeBlock" not in DEFAULT_TOOL_REGISTRY.tool_names
        assert "AmendBlock" not in DEFAULT_TOOL_REGISTRY.tool_names
        assert "CompleteBlock" not in DEFAULT_TOOL_REGISTRY.tool_names


class TestToolSurfaces:
    """Tool surfaces separate normal entity tools from fork protocol tools."""

    def test_known_registry_contains_main_and_fork_tools(self) -> None:
        assert KNOWN_TOOL_REGISTRY.tool_names == {
            "Read",
            "Write",
            "Edit",
            "Bash",
            "WebSearch",
            "WebRead",
            "WebAnswer",
            "Skill",
            "Reflect",
            "ReflectToolResults",
            "Forget",
            "ForgetToolResult",
            "Configure",
            "Pin",
            "Recall",
            "Show",
            "Body",
            "Minecraft",
            "Reach",
            "ProposeBlock",
            "AmendBlock",
            "CompleteBlock",
            "Summarize",
            "Sleep",
            "Python",
            "SubmitResult",
        }

    def test_main_surface_default_is_normal_entity_registry(self) -> None:
        registry = ToolRegistry.build(categories=None, surface="main")

        assert registry.tool_names == DEFAULT_TOOL_REGISTRY.tool_names
        assert registry.tool_names == {
            "Read",
            "Write",
            "Edit",
            "Bash",
            "WebSearch",
            "WebRead",
            "WebAnswer",
            "Skill",
            "Reflect",
            "ReflectToolResults",
            "Forget",
            "ForgetToolResult",
            "Configure",
            "Pin",
            "Recall",
            "Show",
        }
        assert "Reach" not in registry.tool_names

    def test_main_surface_includes_external_surfaces_only_when_configured(self) -> None:
        without_external = ToolRegistry.build(categories=None, surface="main")
        with_body = ToolRegistry.build(
            categories=None,
            surface="main",
            body_url="http://127.0.0.1:8765",
        )
        with_minecraft = ToolRegistry.build(
            categories=None,
            surface="main",
            minecraft_url="http://127.0.0.1:3000",
        )

        assert "Body" not in without_external.tool_names
        assert "Minecraft" not in without_external.tool_names
        assert with_body.tool_names == DEFAULT_TOOL_REGISTRY.tool_names | {"Body"}
        assert with_minecraft.tool_names == DEFAULT_TOOL_REGISTRY.tool_names | {
            "Minecraft"
        }

    def test_body_category_is_empty_without_body_url(self) -> None:
        registry = ToolRegistry.build(categories={"body"}, surface="main")

        assert registry.tool_names == set()

    def test_body_category_mounts_body_when_body_url_is_configured(self) -> None:
        registry = ToolRegistry.build(
            categories={"body"},
            surface="main",
            body_url="http://127.0.0.1:8765",
        )

        assert registry.tool_names == {"Body"}

    def test_minecraft_category_is_empty_without_minecraft_url(self) -> None:
        registry = ToolRegistry.build(categories={"minecraft"}, surface="main")

        assert registry.tool_names == set()

    def test_minecraft_category_mounts_minecraft_when_url_is_configured(self) -> None:
        registry = ToolRegistry.build(
            categories={"minecraft"},
            surface="main",
            minecraft_url="http://127.0.0.1:3000",
        )

        assert registry.tool_names == {"Minecraft"}

    def test_main_category_expands_to_normal_entity_registry(self) -> None:
        registry = ToolRegistry.build(categories={"main"}, surface="main")

        assert registry.tool_names == DEFAULT_TOOL_REGISTRY.tool_names

    def test_coding_category_expands_to_filesystem_tools(self) -> None:
        registry = ToolRegistry.build(categories={"coding"}, surface="main")

        assert registry.tool_names == {
            "Read",
            "Write",
            "Edit",
            "Bash",
        }
        assert "WebSearch" not in registry.tool_names
        assert "Reach" not in registry.tool_names

    def test_chorus_category_includes_standard_tools_and_reach(self) -> None:
        registry = ToolRegistry.build(categories={"chorus"}, surface="main")

        assert registry.tool_names == DEFAULT_TOOL_REGISTRY.tool_names | {"Reach"}

    def test_main_surface_does_not_expose_block_detection_category(self) -> None:
        registry = ToolRegistry.build(categories={"block_detection"}, surface="main")

        assert registry.tool_names == set()

    def test_main_surface_exposes_memory_tools(self) -> None:
        registry = ToolRegistry.build(categories={"memory"}, surface="main")

        assert registry.tool_names == {
            "Reflect",
            "ReflectToolResults",
            "Forget",
            "ForgetToolResult",
            "Configure",
            "Pin",
            "Recall",
        }

    def test_block_detector_surface_default_exposes_detector_tools(self) -> None:
        registry = ToolRegistry.build(categories=None, surface="block_detector")

        assert registry.tool_names == {
            "ProposeBlock",
            "AmendBlock",
            "CompleteBlock",
        }

    def test_block_detector_surface_filters_within_surface(self) -> None:
        registry = ToolRegistry.build(
            categories={"block_detection"},
            surface="block_detector",
        )

        assert registry.tool_names == {
            "ProposeBlock",
            "AmendBlock",
            "CompleteBlock",
        }

    def test_block_detector_surface_does_not_expose_main_tools(self) -> None:
        registry = ToolRegistry.build(
            categories={"filesystem"},
            surface="block_detector",
        )

        assert registry.tool_names == set()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"sleep_enabled": True},
            {
                "body_url": "http://127.0.0.1:8765",
                "minecraft_url": "http://127.0.0.1:3000",
                "sleep_enabled": True,
            },
            {"categories": {"coding", "memory"}},
        ],
    )
    def test_quantum_surface_mirrors_parent_tools_byte_for_byte(
        self, kwargs: dict[str, Any]
    ) -> None:
        categories = kwargs.pop("categories", None)
        parent = ToolRegistry.build(categories, surface="main", **kwargs)
        fork = ToolRegistry.build(categories, surface="quantum", **kwargs)

        # Same tools, same order, same schemas: the cached prefix starts here.
        assert fork.records == parent.records
        assert "SubmitResult" not in fork.tool_names
        assert parent.call_allowlist is None

    def test_quantum_surface_calls_only_read_only_tools(self) -> None:
        fork = ToolRegistry.build(
            None,
            surface="quantum",
            body_url="http://127.0.0.1:8765",
            minecraft_url="http://127.0.0.1:3000",
            sleep_enabled=True,
        )

        assert fork.call_allowlist == {"Read", "Reflect", "Recall"}
        for visible_only in (
            "ReflectToolResults",
            "Write",
            "Edit",
            "Bash",
            "Body",
            "Minecraft",
            "Sleep",
            "Forget",
        ):
            assert visible_only in fork.tool_names
            assert not fork.is_callable(visible_only)
        assert fork.is_callable("Read")

    def test_custom_surface_includes_selected_main_categories_and_custom_tools(
        self,
    ) -> None:
        registry = ToolRegistry.build(
            surface="custom",
            custom=CustomSurface(
                tools=[FAKE_FS_TOOL],
                include_tool_categories={"memory"},
            ),
        )

        assert registry.tool_names == {
            "FakeRead",
            "Reflect",
            "ReflectToolResults",
            "Forget",
            "ForgetToolResult",
            "Configure",
            "Pin",
            "Recall",
        }

    def test_custom_surface_requires_custom_surface_definition(self) -> None:
        with pytest.raises(ValueError, match="Custom tool surfaces require"):
            ToolRegistry.build(surface="custom")


class TestSleepGating:
    def test_sleep_absent_from_main_by_default(self) -> None:
        registry = ToolRegistry.build(categories=None, surface="main")
        assert "Sleep" not in registry.tool_names

    def test_sleep_present_when_enabled(self) -> None:
        registry = ToolRegistry.build(
            categories=None, surface="main", sleep_enabled=True
        )
        assert "Sleep" in registry.tool_names

    def test_sleep_enabled_composes_with_body(self) -> None:
        registry = ToolRegistry.build(
            categories=None,
            surface="main",
            body_url="http://127.0.0.1:8765",
            sleep_enabled=True,
        )
        assert {"Sleep", "Body"} <= registry.tool_names


_LEGACY_ONLY = {"Forget", "ReflectToolResults", "ForgetToolResult"}


class TestPrefixPolicyGating:
    """Epoch entities let Sleep and server-side clearing manage context, so the
    manual block/tool-result tools leave their surface (but stay KNOWN)."""

    def test_legacy_main_surface_keeps_manual_context_tools(self) -> None:
        registry = ToolRegistry.build(categories=None, surface="main")
        assert _LEGACY_ONLY <= registry.tool_names

    def test_epoch_main_surface_drops_manual_context_tools(self) -> None:
        registry = ToolRegistry.build(
            categories=None,
            surface="main",
            body_url="http://x",
            minecraft_url="http://x",
            sleep_enabled=True,
            prefix_policy="epoch",
        )
        assert not (_LEGACY_ONLY & registry.tool_names)
        assert {
            "Reflect",
            "Recall",
            "Pin",
            "Sleep",
            "Configure",
            "Show",
            "Body",
            "Minecraft",
            "Read",
            "Write",
            "Edit",
            "Bash",
        } <= registry.tool_names

    def test_epoch_quantum_mirrors_epoch_main(self) -> None:
        main = ToolRegistry.build(
            categories=None, surface="main", sleep_enabled=True, prefix_policy="epoch"
        )
        quantum = ToolRegistry.build(
            categories=None,
            surface="quantum",
            sleep_enabled=True,
            prefix_policy="epoch",
        )
        assert [t.name for t in quantum.tools] == [t.name for t in main.tools]
        assert quantum.call_allowlist is not None
        assert not (_LEGACY_ONLY & quantum.call_allowlist)

    def test_epoch_custom_surface_drops_manual_context_tools(self) -> None:
        registry = ToolRegistry.build(
            surface="custom",
            custom=CustomSurface(tools=[], include_tool_categories={"memory"}),
            prefix_policy="epoch",
        )
        assert "Reflect" in registry.tool_names
        assert not (_LEGACY_ONLY & registry.tool_names)

    def test_gated_tools_stay_known(self) -> None:
        for name in _LEGACY_ONLY:
            assert KNOWN_TOOL_REGISTRY.get(name) is not None

    def test_epoch_registry_explains_withheld_tools(self) -> None:
        epoch = ToolRegistry.build(None, surface="main", prefix_policy="epoch")
        legacy = ToolRegistry.build(None, surface="main")
        for name in _LEGACY_ONLY:
            reason = epoch.withheld_reason(name)
            assert reason is not None and reason.startswith(name)
            assert "next Sleep" in reason
            assert legacy.withheld_reason(name) is None
        assert epoch.withheld_reason("Nonsense") is None
        quantum = ToolRegistry.build(None, surface="quantum", prefix_policy="epoch")
        assert quantum.withheld == epoch.withheld

    @pytest.mark.asyncio
    async def test_executor_answers_a_withheld_call_with_its_reason(
        self, tmp_path: Path
    ) -> None:
        """An epoch session framed before the gate still lists Forget until
        its next Sleep; calling it must explain, not just say 'unknown'."""
        executor = Executor(
            SpellbookConfig(cwd=tmp_path, prefix_policy="epoch"),
            tmp_path / "t.jsonl",
            ToolRegistry.build(None, surface="main", prefix_policy="epoch"),
        )
        result = await executor.run(
            [
                IRToolCallBlock(
                    origin="model", call_id="f", tool="Forget", input={"block_idx": 0}
                ),
                IRToolCallBlock(origin="model", call_id="x", tool="Nonsense", input={}),
            ],
            CancelToken(),
        )
        withheld, unknown = result.blocks
        assert withheld.is_error and unknown.is_error
        withheld_text = cast(IRToolTextBlock, withheld.content[0]).text
        unknown_text = cast(IRToolTextBlock, unknown.content[0]).text
        assert "no longer one of your tools" in withheld_text
        assert unknown_text == "'Nonsense' is not a valid tool name."


class TestKnownUniverseCompleteness:
    """Night-002 regression: every tool any buildable registry can mount must
    exist in KNOWN_TOOL_REGISTRY, or rehydrating a frame recorded with it
    fails with 'present in frame but not registry.' Gating belongs at
    surface-build time, never in the known universe."""

    def test_every_buildable_tool_is_known(self) -> None:
        from spellbook.tools.registry import KNOWN_TOOL_REGISTRY

        surfaces: list[dict] = [
            {"surface": "main"},
            {"surface": "main", "sleep_enabled": True},
            {"surface": "main", "body_url": "http://x"},
            {"surface": "main", "minecraft_url": "http://x"},
            {
                "surface": "main",
                "sleep_enabled": True,
                "body_url": "http://x",
                "minecraft_url": "http://x",
            },
            {"surface": "quantum", "sleep_enabled": True},
            {"surface": "block_detector"},
            {"surface": "block_summarizer"},
        ]
        for kwargs in surfaces:
            registry = ToolRegistry.build(categories=None, **kwargs)
            for tool in registry.tools:
                assert KNOWN_TOOL_REGISTRY.get(tool.name) is not None, (
                    f"{tool.name} (from {kwargs}) is buildable but unknown - "
                    "rehydration of its frame would fail"
                )

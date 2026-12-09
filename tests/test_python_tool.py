"""The Python tool: a background async REPL whose print() returns as conduits."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any, cast

import pytest
import pytest_asyncio

from spellbook import cli
from spellbook.app.runtime import CoreAppRuntime
from spellbook.config import SpellbookConfig
from spellbook.ir_types import IRAssistantTextBlock, IRToolCallBlock, IRToolTextBlock
from spellbook.serve import ServeOverrides, build_spellbook_config, load_entity_file
from spellbook.session_manager import SessionBuilder, SessionManager
from spellbook.tools.common import (
    TOOL_DESCS_DIR,
    ToolError,
    ToolMetadata,
    build_python_runtime,
    tool_to_record,
)
from spellbook.tools.python import (
    PYTHON_CONDUIT_SOURCE,
    PYTHON_TOOL,
    PythonInput,
    PythonRuntime,
    exec_python,
)
from spellbook.tools.registry import KNOWN_TOOL_REGISTRY, ToolRegistry

from test_session_manager import _gen, _ScriptedBackend, _user_msg  # noqa: E402

pytestmark = pytest.mark.asyncio


class _Inbox:
    """A stand-in for the conduit path: records what the runtime delivers."""

    def __init__(self) -> None:
        self.messages: list[tuple[str, dict[str, Any]]] = []

    async def __call__(self, content: str, metadata: dict[str, Any]) -> None:
        self.messages.append((content, metadata))

    @property
    def texts(self) -> list[str]:
        return [content for content, _ in self.messages]


@pytest_asyncio.fixture
async def repl(tmp_path: Path):
    runtime = PythonRuntime(output_root=tmp_path / "py-out", flush_delay=0.01)
    inbox = _Inbox()
    runtime.bind_delivery(inbox)
    yield runtime, inbox
    await runtime.close()


def _meta(tmp_path: Path, runtime: PythonRuntime | None) -> ToolMetadata:
    return ToolMetadata(
        cwd=tmp_path,
        transcript_path=tmp_path / "transcript.jsonl",
        python_runtime=runtime,
    )


async def _call(meta: ToolMetadata, **kwargs: Any) -> str:
    result = await exec_python(meta, PythonInput(**kwargs))
    block = result.content[0]
    assert isinstance(block, IRToolTextBlock)
    return block.text


async def _wait_for(predicate, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition never became true")
        await asyncio.sleep(0.005)


# --- run + delivery ---------------------------------------------------------


async def test_run_returns_immediately_and_print_arrives_as_conduit(
    tmp_path: Path, repl
) -> None:
    runtime, inbox = repl
    meta = _meta(tmp_path, runtime)

    ack = await _call(
        meta, code="import asyncio\nawait asyncio.sleep(0.05)\nprint('hi')"
    )

    assert ack == "Program started (#1)."
    assert inbox.texts == []  # the tool did not wait for the program
    await runtime.join()
    assert inbox.texts[0] == "[Python] hi"
    assert inbox.texts[1].startswith("[Python] ✓ completed (#1, ")


async def test_named_program_prefixes_every_conduit(tmp_path: Path, repl) -> None:
    runtime, inbox = repl

    ack = await _call(_meta(tmp_path, runtime), code="print('scouting')", name="scout")
    await runtime.join()

    assert ack == "Program 'scout' started."
    assert inbox.texts[0] == "[Python::scout] scouting"
    assert inbox.texts[1].startswith("[Python::scout] ✓ completed (")


async def test_stderr_is_captured_too(repl) -> None:
    runtime, inbox = repl

    runtime.run("import sys\nprint('warning!', file=sys.stderr)", name="err")
    await runtime.join()

    assert inbox.texts[0] == "[Python::err] warning!"


async def test_output_between_awaits_coalesces_and_identical_prints_stay_distinct(
    repl,
) -> None:
    runtime, inbox = repl

    runtime.run(
        "import asyncio\n"
        "for i in range(3):\n    print('tick')\n"
        "await asyncio.sleep(0.05)\n"
        "print('tick')\n",
        name="clock",
    )
    await runtime.join()

    assert inbox.texts[:2] == [
        "[Python::clock] tick\ntick\ntick",
        "[Python::clock] tick",
    ]
    keys = [metadata["key"] for _, metadata in inbox.messages]
    assert len(set(keys)) == len(keys)  # footers with equal keys would replace


async def test_print_from_a_worker_thread_is_routed_home(repl) -> None:
    runtime, inbox = repl

    runtime.run(
        "import asyncio\n"
        "def work():\n    print('from a thread')\n    return 7\n"
        "n = await asyncio.to_thread(work)\n"
        "print('got', n)\n",
        name="thread",
    )
    await runtime.join()

    # The thread returns within one flush window, so both lines travel together.
    assert inbox.texts[0] == "[Python::thread] from a thread\ngot 7"


async def test_writes_outside_programs_pass_through(
    repl, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime, inbox = repl
    runtime.run("import asyncio\nawait asyncio.sleep(0.05)\nprint('inside')")

    await asyncio.sleep(0.01)
    print("the server's own output")  # while a program is mid-flight
    await runtime.join()

    assert "the server's own output" in capsys.readouterr().out
    assert all("server's own" not in text for text in inbox.texts)
    assert inbox.texts[0] == "[Python] inside"


async def test_top_level_await(repl) -> None:
    runtime, inbox = repl

    runtime.run(
        "import asyncio\n"
        "async def double(x):\n    await asyncio.sleep(0)\n    return 2 * x\n"
        "values = await asyncio.gather(double(1), double(2))\n"
        "print(values)\n"
    )
    await runtime.join()

    assert inbox.texts[0] == "[Python] [2, 4]"
    assert runtime.namespace["values"] == [2, 4]


# --- namespace ----------------------------------------------------------------


async def test_namespace_persists_across_submissions(repl) -> None:
    runtime, inbox = repl

    runtime.run("import math\nradius = 2\ndef area(r):\n    return math.pi * r * r")
    await runtime.join()
    runtime.run("print(round(area(radius), 2))")
    await runtime.join()

    assert "[Python] 12.57" in inbox.texts


async def test_syntax_error_is_refused_before_anything_runs(
    tmp_path: Path, repl
) -> None:
    runtime, inbox = repl
    runtime.run("kept = 1")
    await runtime.join()

    with pytest.raises(ToolError, match="does not compile") as excinfo:
        await _call(_meta(tmp_path, runtime), code="kept = 2\ndef broken(:\n")

    assert "SyntaxError" in excinfo.value.message
    assert runtime.namespace["kept"] == 1
    assert [p.id for p in runtime.programs] == [1]
    runtime.run("pass")  # the failed submission did not burn an id
    assert [p.id for p in runtime.programs] == [1, 2]


async def test_runtime_error_reports_traceback_and_rolls_back(repl) -> None:
    runtime, inbox = repl
    runtime.run("x = 1")
    await runtime.join()

    runtime.run("x = 99\nnew_name = 'temp'\nresult = x / 0\n", name="boom")
    await runtime.join()

    error = inbox.texts[-1]
    assert error.startswith(
        "[Python::boom] ✗ error: ZeroDivisionError: division by zero"
    )
    assert 'File "python#2:boom", line 3' in error
    assert "result = x / 0" in error  # source lines are in the traceback
    assert "spellbook/tools/python.py" not in error  # no harness frames
    assert "(namespace rolled back: new_name, x)" in error
    assert runtime.namespace["x"] == 1
    assert "new_name" not in runtime.namespace


async def test_namespace_still_works_after_an_error(repl) -> None:
    runtime, inbox = repl
    runtime.run("total = 10")
    await runtime.join()
    runtime.run("total = 0\nundefined_thing")
    await runtime.join()

    runtime.run("print(total + 1)")
    await runtime.join()

    assert "NameError: name 'undefined_thing' is not defined" in inbox.texts[-3]
    assert inbox.texts[-2] == "[Python] 11"


async def test_rollback_spares_a_concurrent_programs_bindings(repl) -> None:
    runtime, inbox = repl
    runtime.run(
        "import asyncio\nshared = 'from failing'\nawait asyncio.sleep(0.05)\n1/0",
        name="failing",
    )
    await asyncio.sleep(0.01)
    runtime.run("shared = 'from steady'\nmine = True", name="steady")
    await runtime.join()

    assert runtime.namespace["shared"] == "from steady"
    assert runtime.namespace["mine"] is True


async def test_input_is_refused_rather_than_blocking_the_loop(repl) -> None:
    runtime, inbox = repl

    runtime.run("answer = input('name? ')", name="ask")
    await runtime.join()

    assert "input() is unavailable" in inbox.texts[-1]


# --- truncation -----------------------------------------------------------------


async def test_output_at_the_limit_is_not_truncated(repl) -> None:
    runtime, inbox = repl

    runtime.run("print('a' * 4096)", name="edge")
    await runtime.join()

    assert inbox.texts[0] == "[Python::edge] " + "a" * 4096


async def test_long_output_is_truncated_and_saved(tmp_path: Path, repl) -> None:
    runtime, inbox = repl

    runtime.run("print('b' * 4000 + 'c' * 1000)", name="big")
    await runtime.join()

    saved = tmp_path / "py-out" / "big" / "out-1.txt"
    assert inbox.texts[0] == (
        "[Python::big] " + "b" * 4000 + "c" * 96 + f"\n... [full output: {saved}]"
    )
    assert saved.read_text() == "b" * 4000 + "c" * 1000


async def test_unnamed_overflow_goes_to_unnamed_and_does_not_overwrite(
    tmp_path: Path, repl
) -> None:
    runtime, inbox = repl
    unnamed = tmp_path / "py-out" / "unnamed"
    unnamed.mkdir(parents=True)
    (unnamed / "out-1.txt").write_text("from an earlier session")

    runtime.run("print('z' * 5000)")
    await runtime.join()

    assert inbox.texts[0].endswith(f"[full output: {unnamed / 'out-2.txt'}]")
    assert (unnamed / "out-1.txt").read_text() == "from an earlier session"


# --- cancel + list ----------------------------------------------------------------


async def test_cancel_stops_a_running_program(tmp_path: Path, repl) -> None:
    runtime, inbox = repl
    meta = _meta(tmp_path, runtime)
    await _call(
        meta,
        code="import asyncio\nwhile True:\n    await asyncio.sleep(0.01)",
        name="forever",
    )
    await asyncio.sleep(0.03)

    text = await _call(meta, action="cancel", name="forever")

    assert text.startswith("Program 'forever' cancelled after ")
    (program,) = runtime.programs
    assert program.status == "cancelled"
    assert program.task is not None and program.task.done()


async def test_cancel_by_id_and_cancel_of_finished_or_unknown(
    tmp_path: Path, repl
) -> None:
    runtime, inbox = repl
    meta = _meta(tmp_path, runtime)
    await _call(meta, code="import asyncio\nawait asyncio.sleep(10)")
    await _call(meta, code="pass", name="quick")
    await asyncio.sleep(0.02)

    assert (await _call(meta, action="cancel", name="#1")).startswith(
        "Program #1 cancelled"
    )
    assert await _call(meta, action="cancel", name="quick") == (
        "Program 'quick' is not running (status: completed)."
    )
    with pytest.raises(ToolError, match="No program called 'ghost'"):
        await _call(meta, action="cancel", name="ghost")
    with pytest.raises(ToolError, match="needs `name`"):
        await _call(meta, action="cancel")


async def test_list_shows_each_program_status(tmp_path: Path, repl) -> None:
    runtime, inbox = repl
    meta = _meta(tmp_path, runtime)
    assert await _call(meta, action="list") == "No Python programs in this session yet."

    runtime.run("pass", name="done")
    runtime.run("1/0", name="broke")
    runtime.run("import asyncio\nawait asyncio.sleep(10)", name="stopped")
    runtime.run("import asyncio\nawait asyncio.sleep(10)")
    await asyncio.sleep(0.02)
    await runtime.cancel("stopped")

    listing = await _call(meta, action="list")

    assert listing.startswith("4 program(s), 1 running:")
    rows = {line.split()[0]: line for line in listing.splitlines()[1:] if line.strip()}
    assert "completed" in rows["done"]
    assert "errored" in rows["broke"]
    assert "cancelled" in rows["stopped"]
    assert "running" in rows["#4"]
    assert "ZeroDivisionError: division by zero" in listing


async def test_a_running_name_cannot_be_reused_but_a_finished_one_can(repl) -> None:
    runtime, inbox = repl
    runtime.run("import asyncio\nawait asyncio.sleep(10)", name="job")

    with pytest.raises(ToolError, match="already running"):
        runtime.run("pass", name="job")
    await runtime.cancel("job")
    second = runtime.run("pass", name="job")

    assert second.id == 2


async def test_invalid_names_and_empty_code_are_refused(tmp_path: Path, repl) -> None:
    runtime, inbox = repl
    meta = _meta(tmp_path, runtime)

    with pytest.raises(ToolError, match="Invalid program name"):
        await _call(meta, code="pass", name="../escape")
    with pytest.raises(ToolError, match="needs `code`"):
        await _call(meta)
    with pytest.raises(ToolError, match="non-empty"):
        await _call(meta, code="   \n")


async def test_multiple_programs_run_simultaneously(repl) -> None:
    runtime, inbox = repl

    runtime.run(
        "import asyncio\nfor i in range(3):\n    print(f'a{i}')\n    await asyncio.sleep(0.1)",
        name="a",
    )
    runtime.run(
        "import asyncio\nawait asyncio.sleep(0.05)\n"
        "for i in range(3):\n    print(f'b{i}')\n    await asyncio.sleep(0.1)",
        name="b",
    )
    await asyncio.sleep(0.02)
    assert sum(program.running for program in runtime.programs) == 2
    await runtime.join()

    output = [text for text in inbox.texts if "✓" not in text]
    assert output == [
        "[Python::a] a0",
        "[Python::b] b0",
        "[Python::a] a1",
        "[Python::b] b1",
        "[Python::a] a2",
        "[Python::b] b2",
    ]


async def test_a_quick_program_never_overtakes_earlier_output(tmp_path: Path) -> None:
    runtime = PythonRuntime(output_root=tmp_path, flush_delay=0.2)
    inbox = _Inbox()
    runtime.bind_delivery(inbox)
    try:
        runtime.run(
            "import asyncio\nprint('slow: first line')\nawait asyncio.sleep(1)",
            name="slow",
        )
        await asyncio.sleep(0.02)  # slow has printed; its flush is still pending
        runtime.run("print('quick')", name="quick")
        await _wait_for(lambda: len(inbox.texts) >= 3)

        assert inbox.texts[0] == "[Python::slow] slow: first line"
        assert inbox.texts[1] == "[Python::quick] quick"
        assert inbox.texts[2].startswith("[Python::quick] ✓ completed")
    finally:
        await runtime.close()


async def test_concurrency_cap(tmp_path: Path) -> None:
    runtime = PythonRuntime(output_root=tmp_path, max_running=2)
    try:
        runtime.run("import asyncio\nawait asyncio.sleep(10)")
        runtime.run("import asyncio\nawait asyncio.sleep(10)")
        with pytest.raises(ToolError, match="limit is 2"):
            runtime.run("pass")
    finally:
        await runtime.close()


async def test_output_before_delivery_is_bound_is_held(tmp_path: Path) -> None:
    runtime = PythonRuntime(output_root=tmp_path, flush_delay=0.01)
    try:
        runtime.run("print('early')")
        await runtime.join()
        inbox = _Inbox()

        runtime.bind_delivery(inbox)
        await runtime.join()

        assert inbox.texts[0] == "[Python] early"
    finally:
        await runtime.close()


async def test_close_cancels_running_programs(tmp_path: Path) -> None:
    runtime = PythonRuntime(output_root=tmp_path)
    program = runtime.run("import asyncio\nawait asyncio.sleep(10)", name="long")
    module_name = runtime.namespace["__name__"]
    assert sys.modules[module_name].__dict__ is runtime.namespace

    await runtime.close()

    assert program.status == "cancelled"
    assert module_name not in sys.modules
    with pytest.raises(ToolError, match="shut down"):
        runtime.run("pass")


# --- gating + config ----------------------------------------------------------


async def test_tool_refuses_when_not_enabled(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="not enabled"):
        await _call(_meta(tmp_path, None), code="print(1)")


async def test_python_tool_is_gated_off_by_default() -> None:
    assert (
        "Python" not in ToolRegistry.build(categories=None, surface="main").tool_names
    )
    assert "Python" not in ToolRegistry.build({"coding"}, surface="main").tool_names


async def test_python_tool_registered_when_enabled_and_always_known() -> None:
    main = ToolRegistry.build(
        categories=None, surface="main", sleep_enabled=True, python_enabled=True
    )
    quantum = ToolRegistry.build(
        categories=None, surface="quantum", sleep_enabled=True, python_enabled=True
    )

    assert main.tools[-1].name == "Python"  # appended last: prefix-cache friendly
    assert [t.name for t in quantum.tools] == [t.name for t in main.tools]
    assert not quantum.is_callable("Python")
    known = KNOWN_TOOL_REGISTRY.get("Python")
    assert known is not None and known.exec is PYTHON_TOOL.exec


async def test_tool_description_ships() -> None:
    assert (TOOL_DESCS_DIR / "Python.md").exists()
    record = tool_to_record(PYTHON_TOOL)
    assert "print()" in record.input_schema["description"]
    assert set(record.input_schema["properties"]) == {"code", "name", "action"}


async def test_metadata_gets_a_runtime_only_when_enabled(tmp_path: Path) -> None:
    off = SpellbookConfig(model="claude-sonnet-4-6", cwd=tmp_path)
    on = off.model_copy(update={"python_enabled": True})

    assert build_python_runtime(off) is None
    runtime = build_python_runtime(on)
    assert isinstance(runtime, PythonRuntime)
    sys.modules.pop(runtime.namespace["__name__"], None)


async def test_toml_and_cli_enable_python(tmp_path: Path) -> None:
    path = tmp_path / "entity.toml"
    path.write_text(
        '[entity]\nmodel = "claude-sonnet-4-6"\n[tools]\npython_enabled = true\n'
    )
    loaded = load_entity_file(path)
    assert build_spellbook_config(loaded).python_enabled is True
    assert (
        build_spellbook_config(
            loaded, ServeOverrides(python_enabled=False)
        ).python_enabled
        is False
    )

    default = tmp_path / "default.toml"
    default.write_text('[entity]\nmodel = "claude-sonnet-4-6"\n')
    assert build_spellbook_config(load_entity_file(default)).python_enabled is False

    args = cli._parse_args(["serve", "entity.toml", "--python-enabled"])
    assert cli._overrides_from_args(args).python_enabled is True
    args = cli._parse_args(["serve", "entity.toml", "--no-python-enabled"])
    assert cli._overrides_from_args(args).python_enabled is False
    args = cli._parse_args(["serve", "entity.toml"])
    assert cli._overrides_from_args(args).python_enabled is None


# --- end to end -----------------------------------------------------------------


async def test_entity_submits_code_and_is_woken_by_its_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    call = IRToolCallBlock(
        origin="model",
        call_id="call_py",
        tool="Python",
        input={
            "name": "greet",
            "code": "import asyncio\nawait asyncio.sleep(0.2)\nprint('hello from the background')",
        },
    )
    backend = _ScriptedBackend(
        [
            _gen([call], stop_reason="tool_use"),
            _gen([IRAssistantTextBlock(text="Started it.")]),
            *[_gen([IRAssistantTextBlock(text="Noted.")]) for _ in range(4)],
        ]
    )
    monkeypatch.setattr(
        "spellbook.session_manager.build_backend", lambda config: backend
    )
    runtime = CoreAppRuntime(
        transcript_path=tmp_path / "transcript.jsonl",
        config=SpellbookConfig(
            model="claude-sonnet-4-6", cwd=tmp_path, python_enabled=True
        ),
        session_builder=cast(SessionBuilder, SessionManager.build),
    )
    await runtime.startup()
    try:
        session = runtime.session
        assert session is not None
        assert "Python" in [
            tool["name"] for tool in backend.build_tool_schemas(session.tool_registry)
        ]
        await runtime.submit_message(_user_msg("run something in the background"))

        def seen(text: str) -> bool:
            return any(text in repr(blocks) for blocks in backend.blocks_seen[2:])

        await _wait_for(
            lambda: (
                seen("[Python::greet] hello from the background")
                and seen("[Python::greet] ✓ completed")
            ),
            timeout=5.0,
        )
        tool_result = repr(backend.blocks_seen[1])
        assert "Program &#x27;greet&#x27; started." in tool_result or (
            "Program 'greet' started." in tool_result
        )
        assert f'source="{PYTHON_CONDUIT_SOURCE}"' in repr(backend.blocks_seen[2])
    finally:
        await runtime.shutdown()

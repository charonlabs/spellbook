"""Python: a background async REPL whose ``print()`` comes home as conduits.

The entity submits code; the tool compiles it, starts it as a task on the
session's own event loop, and returns at once. The entity's turn is free while
the program runs. Everything the program writes to ``sys.stdout`` or
``sys.stderr`` is delivered back to the entity as ``python`` notification
conduits, followed by a final ``✓ completed`` / ``✗ error`` conduit.

Pieces:

* ``PythonRuntime`` — one per session (it lives on ``ToolMetadata``). Owns the
  persistent namespace, the program table, and the courier that hands output to
  the conduit path. ``CoreAppRuntime`` binds its delivery to the same
  ``handle_conduit`` routing the ``POST /conduit`` endpoint uses.
* ``_StreamProxy`` — installed over ``sys.stdout``/``sys.stderr``. Writes made
  inside a program (or any task/``to_thread`` call it spawned, via a context
  variable) go to that program's sink; every other write passes through to the
  real stream untouched, so the server's own output is never captured.
* ``_RecordingNamespace`` — the module-level ``locals`` mapping each program
  runs with. It writes straight through to the shared namespace but remembers
  which top-level names this program bound, so a failed program rolls back
  only its own bindings, never a concurrent program's.

Output written between two ``await`` points is coalesced into one conduit, so
a loop of a hundred ``print`` calls is one message rather than a hundred.
"""

from __future__ import annotations

import ast
import asyncio
import builtins
import contextvars
import importlib
import inspect
import itertools
import linecache
import logging
import re
import sys
import threading
import time
import traceback
import types
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Iterator, MutableMapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, TextIO

from pydantic import BaseModel, Field

from spellbook.ir_types import IRToolTextBlock
from spellbook.tools.common import (
    Tool,
    ToolError,
    ToolExecutionResult,
    ToolMetadata,
)

logger = logging.getLogger(__name__)

PYTHON_CONDUIT_SOURCE = "python"
MAX_CONDUIT_CHARS = 4096
MAX_RUNNING_PROGRAMS = 16
MAX_FINISHED_PROGRAMS = 32
MAX_UNDELIVERED_MESSAGES = 256
FLUSH_DELAY_SECONDS = 0.1
CANCEL_WAIT_SECONDS = 2.0
DEFAULT_OUTPUT_ROOT = Path("/tmp/.python")
UNNAMED_OUTPUT_DIR = "unnamed"

PROGRAM_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_PROGRAM_ID_PATTERN = re.compile(r"^#(\d+)$")

ProgramStatus = Literal["running", "completed", "errored", "cancelled"]
ConduitDelivery = Callable[[str, dict[str, Any]], Awaitable[None]]
"""``deliver(content, metadata)`` — hands one message to the conduit path."""

_MISSING = object()
_runtime_tags = itertools.count(1)

# Libraries programs import by a short name: ``from chorus_sdk import send``.
# They live inside the spellbook package, so they are aliased into
# ``sys.modules`` rather than put on ``sys.path`` (which would also expose
# every spellbook module, ``config`` and ``tools`` included, as top-level names).
SDK_ALIASES: dict[str, str] = {"chorus_sdk": "spellbook.chorus_sdk"}


def install_sdk_aliases() -> None:
    """Make each SDK importable by its short name, submodules included.

    Submodules are aliased too, so ``chorus_sdk.models.EntityHandle`` and
    ``spellbook.chorus_sdk.models.EntityHandle`` are one class, not two.
    Idempotent; never replaces a real top-level module of the same name.
    """

    for alias, target in SDK_ALIASES.items():
        existing = sys.modules.get(alias)
        if existing is not None and existing.__name__ != target:
            continue
        importlib.import_module(target)
        prefix = target + "."
        for name, module in list(sys.modules.items()):
            if name == target or name.startswith(prefix):
                sys.modules.setdefault(alias + name[len(target) :], module)


class PythonInput(BaseModel):
    """Run Python in the background; print() output comes back as conduits."""

    code: str | None = Field(
        default=None,
        description="Python source to run (action='run'). Top-level await works.",
    )
    name: str | None = Field(
        default=None,
        description=(
            "Name for the program: prefixes its conduits as [Python::name] and "
            "is how you cancel it. For cancel, an unnamed program's id like "
            "'#3' also works."
        ),
    )
    action: Literal["run", "cancel", "list"] = Field(
        default="run",
        description=(
            "'run' starts `code` in the background; 'cancel' stops the program "
            "called `name`; 'list' shows this session's programs."
        ),
    )


# --- output capture -------------------------------------------------------

_CURRENT_SINK: contextvars.ContextVar[_OutputSink | None] = contextvars.ContextVar(
    "spellbook_python_sink", default=None
)


class _StreamProxy:
    """Route program writes to their sink; pass every other write through."""

    def __init__(self, wrapped: TextIO) -> None:
        self._wrapped = wrapped

    def write(self, text: str) -> int:
        sink = _CURRENT_SINK.get()
        if sink is None:
            return self._wrapped.write(text)
        if not isinstance(text, str):
            raise TypeError(f"write() argument must be str, not {type(text).__name__}")
        sink.write(text)
        return len(text)

    def writelines(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        if _CURRENT_SINK.get() is None:
            self._wrapped.flush()

    def isatty(self) -> bool:
        if _CURRENT_SINK.get() is not None:
            return False
        return self._wrapped.isatty()

    def writable(self) -> bool:
        return True

    def __getattr__(self, name: str) -> object:
        return getattr(self._wrapped, name)


def _install_stream_proxies() -> None:
    """Wrap the current sys.stdout/sys.stderr (idempotent; inert outside programs).

    Called at every program start, so a stream swapped in later (a test
    harness's capture, a logging redirect) is wrapped again rather than
    silently stealing program output.
    """

    for attr in ("stdout", "stderr"):
        current = getattr(sys, attr)
        if not isinstance(current, _StreamProxy):
            setattr(sys, attr, _StreamProxy(current))


class _OutputSink:
    """One program's pending output. Thread-safe: ``to_thread`` work prints too."""

    def __init__(self, runtime: PythonRuntime, program: PythonProgram) -> None:
        self._runtime = runtime
        self.program = program
        self._chunks: list[str] = []
        self._lock = threading.Lock()
        self._flush_scheduled = False

    def write(self, text: str) -> None:
        if not text:
            return
        with self._lock:
            self._chunks.append(text)
            schedule = not self._flush_scheduled
            self._flush_scheduled = True
        if schedule:
            self._runtime._schedule_flush(self)

    def take(self) -> str:
        with self._lock:
            text = "".join(self._chunks)
            self._chunks.clear()
            self._flush_scheduled = False
        return text


# --- namespace ------------------------------------------------------------


class _RecordingNamespace(MutableMapping[str, object]):
    """Write-through ``locals`` that remembers this program's top-level bindings.

    Module-level code stores names through ``locals`` (``STORE_NAME``), so every
    top-level assignment, import, ``def`` and ``class`` passes through here.
    Functions defined by the program see the shared dict as their globals, so
    the program, later programs, and concurrent programs all share one
    namespace. Writes made via ``global`` inside functions bypass the record and
    are not rolled back.
    """

    def __init__(self, namespace: dict[str, Any]) -> None:
        self._ns = namespace
        self._originals: dict[str, object] = {}
        self._latest: dict[str, object] = {}

    def __getitem__(self, key: str) -> object:
        return self._ns[key]

    def __setitem__(self, key: str, value: object) -> None:
        self._remember(key)
        self._ns[key] = value
        self._latest[key] = value

    def __delitem__(self, key: str) -> None:
        self._remember(key)
        del self._ns[key]
        self._latest[key] = _MISSING

    def __iter__(self) -> Iterator[str]:
        return iter(self._ns)

    def __len__(self) -> int:
        return len(self._ns)

    def __contains__(self, key: object) -> bool:
        return key in self._ns

    def _remember(self, key: str) -> None:
        if key not in self._originals:
            self._originals[key] = self._ns.get(key, _MISSING)

    def rollback(self) -> list[str]:
        """Undo this program's bindings; leave names another program rebound since."""

        restored: list[str] = []
        for key, original in self._originals.items():
            if self._ns.get(key, _MISSING) is not self._latest.get(key, _MISSING):
                continue
            if original is _MISSING:
                self._ns.pop(key, None)
            else:
                self._ns[key] = original
            restored.append(key)
        return sorted(restored)


def _no_input(prompt: object = "") -> str:
    raise RuntimeError(
        "input() is unavailable in background Python programs: nobody is at the "
        "keyboard. Pass values in code, or read them from a file."
    )


# --- programs -------------------------------------------------------------


@dataclass
class PythonProgram:
    id: int
    name: str | None
    filename: str
    started_at: datetime
    started_monotonic: float
    status: ProgramStatus = "running"
    finished_monotonic: float | None = None
    error: str | None = None
    task: asyncio.Task[None] | None = field(default=None, repr=False)

    @property
    def label(self) -> str:
        return self.name if self.name is not None else f"#{self.id}"

    @property
    def prefix(self) -> str:
        return "[Python]" if self.name is None else f"[Python::{self.name}]"

    @property
    def elapsed(self) -> float:
        end = self.finished_monotonic or time.monotonic()
        return end - self.started_monotonic

    @property
    def running(self) -> bool:
        return self.status == "running"


class PythonRuntime:
    """One session's Python REPL: namespace, programs, and conduit courier."""

    def __init__(
        self,
        *,
        output_root: Path = DEFAULT_OUTPUT_ROOT,
        flush_delay: float = FLUSH_DELAY_SECONDS,
        max_conduit_chars: int = MAX_CONDUIT_CHARS,
        max_running: int = MAX_RUNNING_PROGRAMS,
    ) -> None:
        self.output_root = output_root
        self.flush_delay = flush_delay
        self.max_conduit_chars = max_conduit_chars
        self.max_running = max_running
        install_sdk_aliases()
        self._tag = next(_runtime_tags)
        self._module_name = f"__python_{self._tag}__"
        module = types.ModuleType(self._module_name)
        module.__dict__.update({"__builtins__": builtins, "input": _no_input})
        sys.modules[self._module_name] = module
        # A real module's dict, so classes defined here pickle, dataclasses and
        # pydantic resolve their module, and tracebacks name something sane.
        self.namespace: dict[str, Any] = module.__dict__
        self._programs: dict[int, PythonProgram] = {}
        self._next_program_id = 1
        self._message_seq = itertools.count(1)
        self._overflow_seq: dict[str, int] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._deliver: ConduitDelivery | None = None
        self._outbox: deque[tuple[str, dict[str, Any]]] = deque()
        self._outbox_ready = asyncio.Event()
        self._outbox_idle = asyncio.Event()
        self._outbox_idle.set()
        self._courier: asyncio.Task[None] | None = None
        # Insertion-ordered: output leaves in the order it was first written.
        self._pending_flushes: dict[_OutputSink, None] = {}
        self._closed = False

    # -- delivery ----------------------------------------------------------

    def bind_delivery(self, deliver: ConduitDelivery) -> None:
        """Attach the conduit path. Output produced before binding is held."""

        self._deliver = deliver
        if self._outbox:
            self._outbox_ready.set()

    @property
    def programs(self) -> list[PythonProgram]:
        return list(self._programs.values())

    # -- actions -----------------------------------------------------------

    def run(self, code: str, *, name: str | None = None) -> PythonProgram:
        """Compile ``code`` and start it in the background. Raises ToolError."""

        if self._closed:
            raise ToolError("The Python runtime has shut down for this session.")
        if not code.strip():
            raise ToolError("action='run' needs non-empty `code`.")
        if name is not None:
            if not PROGRAM_NAME_PATTERN.match(name):
                raise ToolError(
                    f"Invalid program name {name!r}: use 1-64 letters, digits, "
                    "'.', '_' or '-', starting with a letter or digit."
                )
            clash = self._find_running(name)
            if clash is not None:
                raise ToolError(
                    f"A program named {name!r} is already running. Cancel it "
                    "(action='cancel') or choose another name."
                )
        running = sum(1 for program in self._programs.values() if program.running)
        if running >= self.max_running:
            raise ToolError(
                f"{running} programs are already running (the limit is "
                f"{self.max_running}). Cancel one or wait for one to finish."
            )

        program_id = self._next_program_id  # claimed only once it compiles
        # No angle brackets: conduits XML-escape them into &lt;...&gt; noise.
        filename = (
            f"python#{program_id}" if name is None else f"python#{program_id}:{name}"
        )
        try:
            compiled = compile(
                code,
                filename,
                "exec",
                flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT,
                dont_inherit=True,
            )
        except Exception as exc:  # SyntaxError, null bytes, pathological nesting
            detail = "".join(traceback.format_exception_only(exc)).rstrip()
            raise ToolError(f"Program not started — it does not compile:\n{detail}")

        self._next_program_id += 1
        linecache.cache[filename] = (
            len(code),
            None,
            code.splitlines(keepends=True),
            filename,
        )
        self._loop = asyncio.get_running_loop()
        _install_stream_proxies()
        program = PythonProgram(
            id=program_id,
            name=name,
            filename=filename,
            started_at=datetime.now().astimezone(),
            started_monotonic=time.monotonic(),
        )
        self._programs[program_id] = program
        self._prune_finished()
        sink = _OutputSink(self, program)
        program.task = asyncio.create_task(
            self._execute(program, compiled, sink),
            name=f"spellbook-python-{program.label}",
            # Detached from the submitting turn: interrupting a turn must not
            # kill background programs.
            context=contextvars.Context(),
        )
        program.task.add_done_callback(lambda task: self._settle(program, sink))
        return program

    async def cancel(self, ref: str) -> str:
        program = self._lookup(ref)
        if program is None:
            raise ToolError(f"No program called {ref!r} in this session.")
        if not program.running or program.task is None:
            return (
                f"Program {_quote(program)} is not running (status: {program.status})."
            )
        program.task.cancel()
        await asyncio.wait({program.task}, timeout=CANCEL_WAIT_SECONDS)
        if program.task.done():
            return f"Program {_quote(program)} cancelled after {_duration(program.elapsed)}."
        return (
            f"Cancellation requested for {_quote(program)}, but it has not stopped "
            f"within {CANCEL_WAIT_SECONDS:g}s (it may be blocked in a thread)."
        )

    def describe(self) -> str:
        programs = sorted(self._programs.values(), key=lambda p: p.id)
        if not programs:
            return "No Python programs in this session yet."
        running = sum(1 for program in programs if program.running)
        width = max(len(program.label) for program in programs)
        lines = [f"{len(programs)} program(s), {running} running:"]
        for program in programs:
            started = program.started_at.strftime("%H:%M:%S")
            line = f"  {program.label:<{width}}  {program.status:<9}  started {started}"
            if program.running:
                line += f", running {_duration(program.elapsed)}"
            else:
                line += f", ran {_duration(program.elapsed)}"
            if program.name is not None:
                line += f"  (#{program.id})"
            if program.error:
                line += f"\n  {'':<{width}}  {program.error}"
            lines.append(line)
        return "\n".join(lines)

    async def join(self) -> None:
        """Wait for running programs to finish and their output to be delivered."""

        tasks = [p.task for p in self._programs.values() if p.task is not None]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._flush_pending()
        if self._deliver is not None:
            await self._outbox_idle.wait()

    async def close(self) -> None:
        """Cancel every running program and stop the courier."""

        if self._closed:
            return
        self._closed = True
        tasks = [
            p.task for p in self._programs.values() if p.running and p.task is not None
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=CANCEL_WAIT_SECONDS)
        if self._courier is not None:
            self._courier.cancel()
            try:
                await self._courier
            except asyncio.CancelledError:
                pass
            self._courier = None
        sys.modules.pop(self._module_name, None)

    # -- execution ---------------------------------------------------------

    async def _execute(
        self, program: PythonProgram, compiled: types.CodeType, sink: _OutputSink
    ) -> None:
        # This task runs in its own fresh context, so the sink is visible to the
        # program and anything it spawns, and to nothing else.
        _CURRENT_SINK.set(sink)
        recorder = _RecordingNamespace(self.namespace)
        try:
            result = eval(compiled, self.namespace, recorder)
            if inspect.isawaitable(result):
                await result
        except asyncio.CancelledError:
            self._finish(program, "cancelled", sink)
            raise
        except SystemExit as exc:
            if exc.code in (None, 0):
                self._finish(program, "completed", sink)
            else:
                self._fail(program, sink, recorder, f"SystemExit: {exc.code}", None)
        except BaseException as exc:  # KeyboardInterrupt too: never into the loop
            summary = "".join(traceback.format_exception_only(exc)).strip()
            self._fail(program, sink, recorder, summary, exc)
        else:
            self._finish(program, "completed", sink)

    def _settle(self, program: PythonProgram, sink: _OutputSink) -> None:
        # A task cancelled before its first step never enters _execute, so
        # nothing else would record that it stopped.
        if program.running:
            self._finish(program, "cancelled", sink)

    def _finish(
        self, program: PythonProgram, status: ProgramStatus, sink: _OutputSink
    ) -> None:
        program.status = status
        program.finished_monotonic = time.monotonic()
        self._flush_pending()
        self._flush(sink)
        if status == "completed":
            detail = _duration(program.elapsed)
            if program.name is None:
                detail = f"#{program.id}, {detail}"
            self._post(program, f"✓ completed ({detail})")

    def _fail(
        self,
        program: PythonProgram,
        sink: _OutputSink,
        recorder: _RecordingNamespace,
        summary: str,
        exc: BaseException | None,
    ) -> None:
        program.status = "errored"
        program.finished_monotonic = time.monotonic()
        program.error = summary.splitlines()[-1] if summary else "error"
        restored = recorder.rollback()
        self._flush_pending()
        self._flush(sink)
        body = f"✗ error: {summary}"
        if program.name is None:
            body = f"✗ error (#{program.id}): {summary}"
        if exc is not None:
            trace = _user_traceback(exc, program.filename)
            if trace:
                body += "\n" + trace
        if restored:
            body += f"\n(namespace rolled back: {', '.join(restored)})"
        self._post(program, self._guard_size(program, body))

    # -- output ------------------------------------------------------------

    def _schedule_flush(self, sink: _OutputSink) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            self._arm_flush(sink)
        else:
            loop.call_soon_threadsafe(self._arm_flush, sink)

    def _arm_flush(self, sink: _OutputSink) -> None:
        assert self._loop is not None
        self._pending_flushes.setdefault(sink, None)
        self._loop.call_later(self.flush_delay, self._flush, sink)

    def _flush_pending(self) -> None:
        """Flush every waiting sink, oldest first, so a program's ending never
        overtakes output another program printed before it."""
        for pending in list(self._pending_flushes):
            self._flush(pending)

    def _flush(self, sink: _OutputSink) -> None:
        self._pending_flushes.pop(sink, None)
        text = sink.take().rstrip("\n")
        if not text.strip():
            return
        self._post(sink.program, self._guard_size(sink.program, text))

    def _guard_size(self, program: PythonProgram, text: str) -> str:
        if len(text) <= self.max_conduit_chars:
            return text
        head = text[: self.max_conduit_chars]
        try:
            path = self._write_overflow(program, text)
        except OSError as exc:
            return f"{head}\n... [truncated; full output could not be saved: {exc}]"
        return f"{head}\n... [full output: {path}]"

    def _write_overflow(self, program: PythonProgram, text: str) -> Path:
        directory = self.output_root / (program.name or UNNAMED_OUTPUT_DIR)
        directory.mkdir(parents=True, exist_ok=True)
        key = str(directory)
        seq = self._overflow_seq.get(key, 0)
        while True:
            seq += 1
            path = directory / f"out-{seq}.txt"
            if not path.exists():
                break
        self._overflow_seq[key] = seq
        path.write_text(text, encoding="utf-8")
        return path

    def _post(self, program: PythonProgram, body: str) -> None:
        content = f"{program.prefix} {body}"
        # A unique key: footers with equal keys replace each other, and two
        # identical prints are still two messages.
        metadata = {"key": f"python:{self._tag}:{next(self._message_seq)}"}
        self._outbox.append((content, metadata))
        while len(self._outbox) > MAX_UNDELIVERED_MESSAGES:
            dropped, _ = self._outbox.popleft()
            logger.warning("python.outbox_overflow dropped=%r", dropped[:120])
        self._outbox_idle.clear()
        self._outbox_ready.set()
        if self._closed:
            return
        if self._courier is None or self._courier.done():
            self._courier = asyncio.get_running_loop().create_task(
                self._run_courier(), name="spellbook-python-courier"
            )

    async def _run_courier(self) -> None:
        while True:
            await self._outbox_ready.wait()
            self._outbox_ready.clear()
            while self._outbox and self._deliver is not None:
                content, metadata = self._outbox.popleft()
                try:
                    await self._deliver(content, metadata)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("python.conduit_delivery_failed")
            if not self._outbox:
                self._outbox_idle.set()

    # -- lookup ------------------------------------------------------------

    def _find_running(self, name: str) -> PythonProgram | None:
        for program in self._programs.values():
            if program.name == name and program.running:
                return program
        return None

    def _lookup(self, ref: str) -> PythonProgram | None:
        match = _PROGRAM_ID_PATTERN.match(ref)
        if match is not None:
            return self._programs.get(int(match.group(1)))
        running = self._find_running(ref)
        if running is not None:
            return running
        named = [p for p in self._programs.values() if p.name == ref]
        return max(named, key=lambda p: p.id) if named else None

    def _prune_finished(self) -> None:
        finished = [p for p in self._programs.values() if not p.running]
        excess = len(finished) - MAX_FINISHED_PROGRAMS
        for program in sorted(finished, key=lambda p: p.id)[: max(excess, 0)]:
            del self._programs[program.id]


def _user_traceback(exc: BaseException, filename: str) -> str:
    """The traceback from the program's own frames down, without harness frames."""

    te = traceback.TracebackException.from_exception(exc)
    frames = list(te.stack)
    for index, frame in enumerate(frames):
        if frame.filename.startswith("python#"):
            frames = frames[index:]
            break
    else:
        return ""
    te.stack = traceback.StackSummary.from_list(frames)
    lines = list(te.format())
    # The exception line itself is already in the summary; keep the trace only.
    while lines and not lines[-1].startswith("  "):
        lines.pop()
    return "".join(lines).rstrip()


def _duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m {secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


def _quote(program: PythonProgram) -> str:
    return f"'{program.name}'" if program.name is not None else f"#{program.id}"


# --- tool -----------------------------------------------------------------


async def exec_python(meta: ToolMetadata, input: PythonInput) -> ToolExecutionResult:
    runtime = meta.python_runtime
    if runtime is None:
        raise ToolError("The Python tool is not enabled for this session.")
    match input.action:
        case "run":
            if input.code is None:
                raise ToolError("action='run' needs `code`.")
            program = runtime.run(input.code, name=input.name)
            text = (
                f"Program started (#{program.id})."
                if program.name is None
                else f"Program '{program.name}' started."
            )
        case "cancel":
            if not input.name:
                raise ToolError(
                    "action='cancel' needs `name` (or an unnamed program's id like '#3')."
                )
            text = await runtime.cancel(input.name)
        case "list":
            text = runtime.describe()
    return ToolExecutionResult(
        content=[IRToolTextBlock(text=text)],
        display={"action": input.action, "name": input.name},
    )


PYTHON_TOOL: Tool[PythonInput] = Tool(
    name="Python",
    input_model=PythonInput,
    exec=exec_python,
    category="filesystem",
)

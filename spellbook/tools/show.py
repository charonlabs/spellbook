"""The Show tool: show a human things inside Circle.

Show is a display tool, not a context tool. Every invocation resolves to a
``ShowResult`` — ``render_hint`` + ``render_payload`` + ``text_fallback`` —
flattened onto the ordinary tool-result ``display`` dict as
``{"kind": <render_hint>, **render_payload, "text_fallback": ...}`` so Circle's
existing ``display.kind`` dispatch routes it (``diff`` reuses the Edit diff
renderer). Every other surface (TUI, iMessage, MAIL, and the entity's own
context) sees only the short ``text_fallback``, which is also the tool
result's text content.

"Reference, don't reproduce": diffs are resolved by running git, terminal
output is resolved from the canonical transcript by call_id, images are
copied into transcript blobs. The entity never retypes content that already
exists somewhere.

The payload shapes mirror Circle's contract (``circle/docs/show-tool-contract.md``).
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field

from spellbook.image_blobs import store_image_blob
from spellbook.ir_types import IMAGE_MEDIA_TYPES, IRToolTextBlock
from spellbook.tools.common import (
    Tool,
    ToolError,
    ToolExecutionResult,
    ToolMetadata,
)

ShowDisplay = Literal["file", "diff", "url", "component", "terminal", "image"]
RenderAs = Literal["code", "markdown"]
ComponentMode = Literal["spec", "jsx"]

RESERVED_DISPLAY_KEYS = frozenset({"kind", "text_fallback"})
MAX_DIFF_CHARS = 1_000_000
GIT_TIMEOUT_SECONDS = 30.0
MARKDOWN_SUFFIXES = frozenset({".md", ".markdown", ".mdx"})
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1"})
TERMINAL_TOOLS = frozenset({"Bash"})
MAX_AMBIGUOUS_MATCHES = 8


# ─── The contract ────────────────────────────────────────────────


class _Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FilePayload(_Payload):
    path: str
    content: str
    language: str | None = None
    render_as: RenderAs = "code"
    highlight_lines: list[int] | None = None


class DiffStats(_Payload):
    added: int
    removed: int


class DiffPayload(_Payload):
    diff: str  # a unified patch; Circle's DiffBody reads `display.diff`
    stats: DiffStats
    path: str | None = None
    title: str | None = None


class UrlPayload(_Payload):
    url: str
    title: str | None = None


class TerminalPayload(_Payload):
    call_id: str
    content: str | None = None
    title: str | None = None
    command: str | None = None
    exit_code: int | None = None


class ImagePayload(_Payload):
    url: str
    blob_path: str
    caption: str | None = None
    alt: str | None = None


class ComponentPayload(_Payload):
    mode: ComponentMode
    spec: dict[str, Any] | None = None
    jsx: str | None = None
    height: int | None = None


RenderPayload = (
    FilePayload
    | DiffPayload
    | UrlPayload
    | TerminalPayload
    | ImagePayload
    | ComponentPayload
)


class ShowResult(BaseModel, frozen=True):
    """What a Show invocation produces — the Circle contract envelope."""

    model_config = ConfigDict(extra="forbid")
    render_hint: ShowDisplay
    render_payload: RenderPayload
    text_fallback: str

    def to_display(self) -> dict[str, Any]:
        """The wire shape: ``kind`` is the render hint, payload fields flat."""
        payload = self.render_payload.model_dump(mode="json", exclude_none=True)
        reserved = RESERVED_DISPLAY_KEYS.intersection(payload)
        if reserved:  # a payload model must never shadow the envelope
            raise ValueError(f"Show payload uses reserved keys: {sorted(reserved)}")
        return {
            "kind": self.render_hint,
            **payload,
            "text_fallback": self.text_fallback,
        }

    def to_execution_result(self) -> ToolExecutionResult:
        return ToolExecutionResult(
            content=[IRToolTextBlock(text=self.text_fallback)],
            display=self.to_display(),
        )


# ─── Input ───────────────────────────────────────────────────────


class ShowInput(BaseModel):
    """Show something to the human inside Circle."""

    display: ShowDisplay = Field(description="What kind of thing to show.")
    path: str | None = Field(
        default=None,
        description=(
            "file: the file to show (required). diff: limit the diff to this "
            "path; it may live in any repo or worktree, and the diff runs in "
            "that repo. image: the image file to show (required)."
        ),
    )
    highlight_lines: list[int] | None = Field(
        default=None, description="file: 1-based line numbers to spotlight."
    )
    language: str | None = Field(
        default=None,
        description="file: force a syntax-highlighting language (else inferred).",
    )
    ref: str | None = Field(
        default=None,
        description=(
            "diff: a git ref or range, as you'd pass to `git diff` "
            "(e.g. 'HEAD~1', 'main', 'abc123..def456')."
        ),
    )
    staged: bool = Field(
        default=False, description="diff: show staged changes (`git diff --cached`)."
    )
    url: str | None = Field(
        default=None, description="url: the http(s) page to show (required)."
    )
    call_id: str | None = Field(
        default=None,
        description=(
            "terminal: the call_id of an earlier Bash result (required). "
            "Unique prefixes are accepted."
        ),
    )
    caption: str | None = Field(default=None, description="image: caption.")
    alt: str | None = Field(default=None, description="image: alt text.")
    spec: dict[str, Any] | None = Field(
        default=None,
        description=(
            "component: a registry spec, e.g. {'kind': 'mermaid', ...}. "
            "Provide exactly one of spec or jsx."
        ),
    )
    jsx: str | None = Field(
        default=None, description="component: JSX to render in Circle's sandbox."
    )
    height: int | None = Field(
        default=None, gt=0, description="component: render height in pixels."
    )
    title: str | None = Field(
        default=None, description="file, diff, url, terminal: a header label."
    )
    text_fallback: str | None = Field(
        default=None,
        description=(
            "component: what non-visual surfaces show instead (required for "
            "component; generated automatically for every other display)."
        ),
    )


# Which optional fields each display accepts. Anything else set is an error,
# so a misplaced argument is loud instead of silently ignored.
_ALLOWED_FIELDS: dict[ShowDisplay, frozenset[str]] = {
    "file": frozenset({"path", "highlight_lines", "language", "title"}),
    "diff": frozenset({"path", "ref", "staged", "title"}),
    "url": frozenset({"url", "title"}),
    "terminal": frozenset({"call_id", "title"}),
    "image": frozenset({"path", "caption", "alt"}),
    "component": frozenset({"spec", "jsx", "height", "text_fallback"}),
}


def _check_fields(input: ShowInput) -> None:
    allowed = _ALLOWED_FIELDS[input.display]
    unused = sorted(
        name
        for name in input.model_fields_set
        if name != "display"
        and name not in allowed
        and getattr(input, name) not in (None, False)
    )
    if unused:
        joined = ", ".join(unused)
        raise ToolError(
            f"display='{input.display}' doesn't use: {joined}. "
            f"It accepts: {', '.join(sorted(allowed))}."
        )


async def exec_show(meta: ToolMetadata, input: ShowInput) -> ToolExecutionResult:
    _check_fields(input)
    match input.display:
        case "file":
            result = _show_file(meta, input)
        case "diff":
            result = await _show_diff(meta, input)
        case "url":
            result = _show_url(meta, input)
        case "terminal":
            result = _show_terminal(meta, input)
        case "image":
            result = _show_image(meta, input)
        case "component":
            result = _show_component(input)
    return result.to_execution_result()


# ─── file ────────────────────────────────────────────────────────


def _show_file(meta: ToolMetadata, input: ShowInput) -> ShowResult:
    raw_path = _required(input.path, "path", "file")
    path = _resolve_path(meta, raw_path)
    if path.suffix.lower() in IMAGE_MEDIA_TYPES:
        raise ToolError(f"{raw_path} is an image — use display='image' instead.")
    if not path.exists():
        raise ToolError(f"File not found: {path}")
    if not path.is_file():
        raise ToolError(f"Not a file: {path}")
    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise ToolError(f"File is not valid UTF-8 text: {path}") from e
    except OSError as e:
        raise ToolError(f"Could not read {path}: {e}") from e
    if len(content) > meta.max_read_chars:
        raise ToolError(
            f"{path} is too large to show ({len(content):,} chars; "
            f"limit {meta.max_read_chars:,})."
        )

    line_count = _count_lines(content)
    highlight = _validate_highlight_lines(input.highlight_lines, line_count)
    render_as: RenderAs = (
        "markdown" if path.suffix.lower() in MARKDOWN_SUFFIXES else "code"
    )

    fallback = f"Showing {raw_path} ({_plural(line_count, 'line')}"
    if highlight:
        fallback += f", highlighting {_format_line_ranges(highlight)}"
    fallback += ") in the side panel."

    return ShowResult(
        render_hint="file",
        render_payload=FilePayload(
            path=raw_path,
            content=content,
            language=input.language,
            render_as=render_as,
            highlight_lines=highlight,
        ),
        text_fallback=fallback,
    )


def _validate_highlight_lines(
    lines: list[int] | None, line_count: int
) -> list[int] | None:
    if not lines:
        return None
    out_of_range = [n for n in lines if n < 1 or n > line_count]
    if out_of_range:
        raise ToolError(
            f"highlight_lines out of range (file has {line_count} lines): "
            f"{', '.join(str(n) for n in out_of_range)}"
        )
    return sorted(set(lines))


def _format_line_ranges(lines: list[int]) -> str:
    ranges: list[str] = []
    start = prev = lines[0]
    for n in lines[1:]:
        if n == prev + 1:
            prev = n
            continue
        ranges.append(f"{start}" if start == prev else f"{start}–{prev}")
        start = prev = n
    ranges.append(f"{start}" if start == prev else f"{start}–{prev}")
    return ", ".join(ranges)


# ─── diff ────────────────────────────────────────────────────────


async def _show_diff(meta: ToolMetadata, input: ShowInput) -> ShowResult:
    if input.ref is not None and (not input.ref.strip() or input.ref.startswith("-")):
        raise ToolError(f"Invalid ref: {input.ref!r}")
    ref = input.ref.strip() if input.ref is not None else None

    repo = await _resolve_diff_repo(meta, input.path)
    pathspec = repo.pathspec

    patch = ""
    untracked = False
    if pathspec is not None and ref is None and not input.staged:
        untracked = await _is_untracked(repo.root, pathspec)
    if untracked:
        # Plain `git diff` is silent about new files; diff against nothing.
        assert pathspec is not None
        code, patch, stderr = await _git(
            repo.root,
            "diff",
            "--no-color",
            "--no-ext-diff",
            "--no-index",
            "--",
            "/dev/null",
            pathspec,
        )
        if code not in (0, 1):  # --no-index exits 1 when files differ
            raise ToolError(f"git diff failed: {stderr.strip() or f'exit {code}'}")
    else:
        args = ["diff", "--no-color", "--no-ext-diff"]
        if input.staged:
            args.append("--cached")
        if ref is not None:
            args.append(ref)
        args.append("--")
        if pathspec is not None:
            args.append(pathspec)
        code, patch, stderr = await _git(repo.root, *args)
        if code != 0:
            raise ToolError(f"git diff failed: {stderr.strip() or f'exit {code}'}")

    target = _describe_diff_target(input, ref, repo)
    if not patch.strip():
        raise ToolError(f"No changes to show for {target}.")
    if len(patch) > MAX_DIFF_CHARS:
        raise ToolError(
            f"The diff for {target} is too large to show ({len(patch):,} chars). "
            "Narrow it with path."
        )

    files = _diff_file_stats(patch)
    added = sum(a for _, a, _ in files)
    removed = sum(r for _, _, r in files)
    header = f"Diff of {target}"
    if input.title:
        header += f" — {input.title}"
    lines = [f"{header}: {_plural(len(files), 'file')}, +{added} −{removed}"]
    lines.extend(f"  {name} | +{a} −{r}" for name, a, r in files)

    return ShowResult(
        render_hint="diff",
        render_payload=DiffPayload(
            diff=patch,
            stats=DiffStats(added=added, removed=removed),
            path=input.path,
            title=input.title,
        ),
        text_fallback="\n".join(lines),
    )


async def _git(cwd: Path, *args: str) -> tuple[int, str, str]:
    try:
        proc = await asyncio.create_subprocess_exec(
            "git",
            "-C",
            str(cwd),
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as e:
        raise ToolError("git is not installed.") from e
    try:
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(), timeout=GIT_TIMEOUT_SECONDS
        )
    except TimeoutError as e:
        proc.kill()
        await proc.wait()
        raise ToolError(f"git timed out after {GIT_TIMEOUT_SECONDS:.0f}s.") from e
    return (
        proc.returncode if proc.returncode is not None else -1,
        stdout.decode(errors="replace"),
        stderr.decode(errors="replace"),
    )


async def _is_untracked(cwd: Path, path: str) -> bool:
    code, out, _ = await _git(
        cwd, "ls-files", "--others", "--exclude-standard", "--", path
    )
    return code == 0 and bool(out.strip()) and (cwd / path).is_file()


@dataclass(frozen=True)
class _DiffRepo:
    """Where a diff runs: the work tree that owns ``path`` (else the cwd's)."""

    root: Path  # work-tree toplevel; every git call runs from here
    pathspec: str | None  # ``path`` relative to ``root`` (None = whole tree)
    foreign: bool  # True when ``root`` isn't the entity's own repo


async def _resolve_diff_repo(meta: ToolMetadata, raw_path: str | None) -> _DiffRepo:
    """Find the repo a diff belongs to.

    Without ``path`` that's the repo around the entity's cwd. With ``path``
    it's the repo containing that path — which may be a different repo or
    worktree entirely (``~/code/other-checkout``), so cross-repo diffs work.
    The nearest existing directory anchors the lookup, so a deleted file
    still resolves to its repo. Only the anchor is symlink-resolved; the
    leaf stays as written so a tracked symlink diffs as itself.
    """
    if raw_path is None:
        root = await _toplevel(meta.cwd)
        if root is None:
            raise ToolError(f"{meta.cwd} is not inside a git repository.")
        return _DiffRepo(root=root, pathspec=None, foreign=False)

    target = _resolve_path(meta, raw_path)
    anchor = target if target.is_dir() else target.parent
    while not anchor.is_dir() and anchor != anchor.parent:
        anchor = anchor.parent
    root = await _toplevel(anchor)
    if root is None:
        raise ToolError(f"{anchor} is not inside a git work tree.")

    real = anchor.resolve() / target.relative_to(anchor)
    try:
        pathspec = real.relative_to(root).as_posix()
    except ValueError:
        pathspec = str(real)  # let git explain what's wrong with it
    foreign = root != await _toplevel(meta.cwd)
    return _DiffRepo(root=root, pathspec=pathspec, foreign=foreign)


async def _toplevel(cwd: Path) -> Path | None:
    """The work-tree root containing ``cwd``; None outside one (or in a bare repo)."""
    if not cwd.is_dir():
        return None
    code, out, _ = await _git(cwd, "rev-parse", "--show-toplevel")
    if code != 0 or not out.strip():
        return None
    return Path(out.strip()).resolve()


def _describe_diff_target(input: ShowInput, ref: str | None, repo: _DiffRepo) -> str:
    if repo.foreign:
        # Name the repo-relative path *and* the repo, so a diff from another
        # checkout is never mistaken for one from the entity's own.
        inner = repo.pathspec if repo.pathspec not in (None, ".") else None
        scope = f"{inner or 'the working tree'} in {repo.root.name}"
    else:
        scope = input.path or "the working tree"
    if ref is not None:
        return f"{scope} ({ref})"
    if input.staged:
        return f"{scope} (staged)"
    return scope


def _diff_file_stats(patch: str) -> list[tuple[str, int, int]]:
    files: list[tuple[str, int, int]] = []
    name: str | None = None
    added = removed = 0
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            if name is not None:
                files.append((name, added, removed))
            name = _diff_header_name(line)
            added = removed = 0
        elif line.startswith("+++ ") or line.startswith("--- "):
            continue
        elif line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1
    if name is not None:
        files.append((name, added, removed))
    return files


def _diff_header_name(line: str) -> str:
    # "diff --git a/x b/x" — take the b-side (the new path).
    _, _, rest = line.partition(" b/")
    if rest:
        return rest
    return line.removeprefix("diff --git ").split(" ")[-1]


# ─── url ─────────────────────────────────────────────────────────


def _show_url(meta: ToolMetadata, input: ShowInput) -> ShowResult:
    raw = _required(input.url, "url", "url")
    parts = urlsplit(raw)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ToolError(f"url must be an http(s) URL with a host: {raw!r}")
    url = _rewrite_loopback(raw, meta.show_public_host)
    fallback = f"Showing {input.title} — {url}" if input.title else f"Showing {url}"
    return ShowResult(
        render_hint="url",
        render_payload=UrlPayload(url=url, title=input.title),
        text_fallback=f"{fallback} in the side panel.",
    )


def _rewrite_loopback(url: str, public_host: str | None) -> str:
    """Point loopback URLs at a host the human's browser can actually reach."""
    if public_host is None or not public_host.strip():
        return url
    parts = urlsplit(url)
    host = parts.hostname
    if host is None or host not in LOOPBACK_HOSTS:
        return url
    public = public_host.strip()
    if ":" in public and not public.startswith("["):
        public = f"[{public}]"  # bare IPv6
    netloc = public if parts.port is None else f"{public}:{parts.port}"
    if parts.username is not None:
        userinfo = parts.username
        if parts.password is not None:
            userinfo += f":{parts.password}"
        netloc = f"{userinfo}@{netloc}"
    return urlunsplit(parts._replace(netloc=netloc))


# ─── terminal ────────────────────────────────────────────────────


def _show_terminal(meta: ToolMetadata, input: ShowInput) -> ShowResult:
    call_id = _required(input.call_id, "call_id", "terminal").strip()
    if not call_id:
        raise ToolError("terminal requires call_id.")
    result = _resolve_transcript_tool_result(meta.transcript_path, call_id)
    tool = result.get("tool")
    resolved_id = str(result.get("call_id"))
    if tool not in TERMINAL_TOOLS:
        raise ToolError(
            f"call_id `{resolved_id}` is a {tool} result; display='terminal' "
            "shows Bash output."
        )

    display = result.get("display")
    display = cast(dict[str, Any], display) if isinstance(display, dict) else {}
    stdout = display.get("stdout")
    content = stdout if isinstance(stdout, str) else _result_text(result)
    command = display.get("command")
    command = command if isinstance(command, str) and command else None
    exit_code = display.get("exit_code")
    exit_code = exit_code if isinstance(exit_code, int) else None
    title = input.title or (_clip(command, 80) if command else None)

    status: list[str] = []
    if exit_code is not None:
        status.append(f"exit {exit_code}")
    elif result.get("is_error"):
        status.append("error")
    status.append(_plural(_count_lines(content), "line"))
    subject = f"`{_clip(command, 80)}`" if command else f"`{resolved_id}`"
    fallback = f"Showing output of {subject} ({', '.join(status)}) in the side panel."

    return ShowResult(
        render_hint="terminal",
        render_payload=TerminalPayload(
            call_id=resolved_id,
            content=content,
            title=title,
            command=command,
            exit_code=exit_code,
        ),
        text_fallback=fallback,
    )


def _resolve_transcript_tool_result(
    transcript_path: Path, call_id: str
) -> dict[str, Any]:
    """Find a tool result in the canonical transcript (exact, then prefix).

    Reads the append-only transcript rather than live context, so results
    that were TTL-collapsed or forgotten still resolve to their full output.
    """
    by_id: dict[str, dict[str, Any]] = {}
    try:
        with transcript_path.open(encoding="utf-8") as transcript:
            for line in transcript:
                if call_id not in line or '"tool_result"' not in line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                event = record.get("event") if isinstance(record, dict) else None
                if not isinstance(event, dict):
                    continue
                event = cast(dict[str, Any], event)
                if event.get("type") != "tool_result":
                    continue
                event_call_id = event.get("call_id")
                if isinstance(event_call_id, str) and event_call_id.startswith(call_id):
                    by_id[event_call_id] = event
    except FileNotFoundError:
        pass
    except OSError as e:
        raise ToolError(f"Could not read the transcript: {e}") from e

    if call_id in by_id:
        return by_id[call_id]
    if not by_id:
        raise ToolError(
            f"No tool result found for call_id `{call_id}`. (A result from the "
            "same batch of tool calls isn't recorded yet — Show it in a later step.)"
        )
    if len(by_id) > 1:
        ids = list(by_id)
        options = ", ".join(ids[:MAX_AMBIGUOUS_MATCHES])
        if len(ids) > MAX_AMBIGUOUS_MATCHES:
            options += ", ..."
        raise ToolError(f"call_id `{call_id}` is ambiguous. Matches: {options}")
    return next(iter(by_id.values()))


def _result_text(result: dict[str, Any]) -> str:
    content = result.get("content")
    if not isinstance(content, list):
        return ""
    texts = [
        str(item.get("text", ""))
        for item in cast(list[Any], content)
        if isinstance(item, dict) and item.get("type") == "tool_text"
    ]
    return "\n\n".join(text for text in texts if text)


# ─── image ───────────────────────────────────────────────────────


def _show_image(meta: ToolMetadata, input: ShowInput) -> ShowResult:
    raw_path = _required(input.path, "path", "image")
    path = _resolve_path(meta, raw_path)
    if path.suffix.lower() not in IMAGE_MEDIA_TYPES:
        supported = ", ".join(sorted(IMAGE_MEDIA_TYPES))
        raise ToolError(f"Not a supported image ({supported}): {raw_path}")
    if not path.is_file():
        raise ToolError(f"Image not found: {path}")
    try:
        blob_path = store_image_blob(path, meta.transcript_path)
    except OSError as e:
        raise ToolError(f"Could not store image {path}: {e}") from e

    fallback = f"Showing image: {input.caption} ({raw_path})"
    if not input.caption:
        fallback = f"Showing image: {raw_path}"
    return ShowResult(
        render_hint="image",
        render_payload=ImagePayload(
            url=f"/{blob_path}",
            blob_path=blob_path,
            caption=input.caption,
            alt=input.alt,
        ),
        text_fallback=fallback,
    )


# ─── component ───────────────────────────────────────────────────


def _show_component(input: ShowInput) -> ShowResult:
    has_spec = input.spec is not None
    has_jsx = input.jsx is not None and bool(input.jsx.strip())
    if has_spec == has_jsx:
        raise ToolError("component takes exactly one of spec or jsx.")
    if input.spec is not None:
        kind = input.spec.get("kind")
        if not isinstance(kind, str) or not kind.strip():
            raise ToolError("component spec needs a string 'kind' (e.g. 'mermaid').")
    fallback = input.text_fallback.strip() if input.text_fallback else ""
    if not fallback:
        raise ToolError(
            "component requires text_fallback — a plain-text version of what "
            "you're drawing, for surfaces that can't render it."
        )
    return ShowResult(
        render_hint="component",
        render_payload=ComponentPayload(
            mode="spec" if has_spec else "jsx",
            spec=input.spec,
            jsx=input.jsx if has_jsx else None,
            height=input.height,
        ),
        text_fallback=fallback,
    )


# ─── helpers ─────────────────────────────────────────────────────


def _required(value: str | None, field: str, display: str) -> str:
    if value is None or not value.strip():
        raise ToolError(f"display='{display}' requires {field}.")
    return value


def _resolve_path(meta: ToolMetadata, raw_path: str) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = meta.cwd / path
    return path


def _count_lines(text: str) -> int:
    if not text:
        return 0
    return text.count("\n") + (0 if text.endswith("\n") else 1)


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _clip(value: str, max_chars: int) -> str:
    compact = " ".join(value.split())
    if len(compact) <= max_chars:
        return compact
    return f"{compact[: max_chars - 1]}…"


SHOW_TOOL: Tool[ShowInput] = Tool(
    name="Show",
    input_model=ShowInput,
    exec=exec_show,
    category="show",
)

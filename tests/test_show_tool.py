from __future__ import annotations

import base64
import subprocess
from pathlib import Path
from typing import Any

import pytest

from spellbook.image_blobs import BLOB_NAME_PATTERN, blob_file_for_name
from spellbook.ir_types import IRBlockRecord, IRToolResultBlock, IRToolTextBlock
from spellbook.tools import show as show_tools
from spellbook.tools.common import ToolError, ToolExecutionResult, ToolMetadata
from spellbook.tools.registry import (
    DEFAULT_TOOL_REGISTRY,
    KNOWN_TOOL_REGISTRY,
    QUANTUM_CALLABLE_TOOL_NAMES,
    ToolRegistry,
)
from spellbook.tools.show import ShowInput, exec_show

TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
    "/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)


# ─── fixtures ────────────────────────────────────────────────────


def _meta(tmp_path: Path, **kwargs: Any) -> ToolMetadata:
    session_dir = tmp_path / "session"
    session_dir.mkdir(exist_ok=True)
    return ToolMetadata(
        cwd=tmp_path, transcript_path=session_dir / "transcript.jsonl", **kwargs
    )


async def _show(meta: ToolMetadata, **kwargs: Any) -> ToolExecutionResult:
    return await exec_show(meta, ShowInput.model_validate(kwargs))


def _text(result: ToolExecutionResult) -> str:
    assert len(result.content) == 1
    block = result.content[0]
    assert isinstance(block, IRToolTextBlock)
    return block.text


def _assert_envelope(result: ToolExecutionResult, render_hint: str) -> dict:
    """Check the flat wire shape; return the payload fields (minus envelope)."""
    display = result.display
    assert display["kind"] == render_hint
    assert display["text_fallback"]
    # The model (and every non-Circle surface) sees exactly the fallback.
    assert _text(result) == display["text_fallback"]
    assert "render_hint" not in display and "render_payload" not in display
    _assert_no_nulls(display)
    return {k: v for k, v in display.items() if k not in {"kind", "text_fallback"}}


def _assert_no_nulls(value: object) -> None:
    if isinstance(value, dict):
        for item in value.values():
            assert item is not None
            _assert_no_nulls(item)


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True
    ).stdout


def _init_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "Test")
    _git(root, "config", "commit.gpgsign", "false")
    (root / "a.py").write_text("one\ntwo\nthree\n")
    (root / "b.py").write_text("alpha\n")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "init")
    return root


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return _init_repo(tmp_path)


@pytest.fixture
def other_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A second, unrelated repo — not nested under the entity's cwd."""
    return _init_repo(tmp_path_factory.mktemp("elsewhere") / "other-checkout")


def _write_transcript(path: Path, results: list[IRToolResultBlock]) -> None:
    lines = [
        IRBlockRecord(session_id="s", turn=1, seq=idx, event=block).model_dump_json()
        for idx, block in enumerate(results)
    ]
    path.write_text("\n".join(lines) + "\n")


def _bash_result(call_id: str, output: str, *, exit_code: int = 0) -> IRToolResultBlock:
    return IRToolResultBlock(
        call_id=call_id,
        tool="Bash",
        content=[IRToolTextBlock(text=output)],
        display={
            "kind": "command",
            "command": "pytest -q",
            "exit_code": exit_code,
            "stdout": output,
            "stderr": "",
        },
    )


# ─── file ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_file_shows_snapshot_with_highlights(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("a\nb\nc\nd\ne\n")
    result = await _show(
        _meta(tmp_path), display="file", path="main.py", highlight_lines=[4, 2, 3]
    )
    payload = _assert_envelope(result, "file")
    assert payload == {
        "path": "main.py",
        "content": "a\nb\nc\nd\ne\n",
        "render_as": "code",
        "highlight_lines": [2, 3, 4],
    }
    assert _text(result) == (
        "Showing main.py (5 lines, highlighting 2–4) in the side panel."
    )


@pytest.mark.asyncio
async def test_file_markdown_and_language_override(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("# hi\n")
    (tmp_path / "patch.txt").write_text("+x\n")
    md = _assert_envelope(
        await _show(_meta(tmp_path), display="file", path=str(tmp_path / "notes.md")),
        "file",
    )
    assert md["render_as"] == "markdown"
    txt = _assert_envelope(
        await _show(_meta(tmp_path), display="file", path="patch.txt", language="diff"),
        "file",
    )
    assert txt["language"] == "diff"
    assert txt["render_as"] == "code"


@pytest.mark.parametrize(
    ("setup", "kwargs", "message"),
    [
        (None, {"path": "missing.py"}, "File not found"),
        ("bin", {"path": "blob.bin"}, "not valid UTF-8"),
        ("img", {"path": "pic.png"}, "use display='image'"),
        ("txt", {"path": "f.txt", "highlight_lines": [0, 9]}, "out of range"),
        ("big", {"path": "big.txt"}, "too large"),
        (None, {}, "requires path"),
    ],
)
@pytest.mark.asyncio
async def test_file_errors(
    tmp_path: Path, setup: str | None, kwargs: dict[str, Any], message: str
) -> None:
    (tmp_path / "blob.bin").write_bytes(b"\xff\xfe\x00")
    (tmp_path / "pic.png").write_bytes(TINY_PNG)
    (tmp_path / "f.txt").write_text("x\ny\n")
    (tmp_path / "big.txt").write_text("x" * 50)
    with pytest.raises(ToolError, match=message):
        await _show(_meta(tmp_path, max_read_chars=10), display="file", **kwargs)


# ─── diff ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_diff_working_tree(repo: Path) -> None:
    (repo / "a.py").write_text("one\nTWO\nthree\nfour\n")
    (repo / "b.py").write_text("")
    result = await _show(_meta(repo), display="diff")
    payload = _assert_envelope(result, "diff")
    assert set(payload) == {"diff", "stats"}
    assert payload["stats"] == {"added": 2, "removed": 2}
    assert "-two" in payload["diff"] and "+TWO" in payload["diff"]
    assert _text(result).splitlines() == [
        "Diff of the working tree: 2 files, +2 −2",
        "  a.py | +2 −1",
        "  b.py | +0 −1",
    ]


@pytest.mark.asyncio
async def test_diff_single_path_with_title(repo: Path) -> None:
    (repo / "a.py").write_text("one\n")
    (repo / "b.py").write_text("beta\n")
    result = await _show(_meta(repo), display="diff", path="a.py", title="trim")
    payload = _assert_envelope(result, "diff")
    assert payload["path"] == "a.py"
    assert payload["title"] == "trim"
    assert payload["stats"] == {"added": 0, "removed": 2}
    assert "b.py" not in payload["diff"]
    assert _text(result).startswith("Diff of a.py — trim: 1 file, +0 −2")


@pytest.mark.asyncio
async def test_diff_ref_and_range(repo: Path) -> None:
    (repo / "a.py").write_text("changed\n")
    _git(repo, "commit", "-qam", "second")
    first = _git(repo, "rev-parse", "HEAD~1").strip()
    head = _git(repo, "rev-parse", "HEAD").strip()

    vs_parent = _assert_envelope(
        await _show(_meta(repo), display="diff", ref="HEAD~1"), "diff"
    )
    assert "+changed" in vs_parent["diff"]

    ranged = await _show(_meta(repo), display="diff", ref=f"{first}..{head}")
    assert _assert_envelope(ranged, "diff")["diff"] == vs_parent["diff"]
    assert f"({first}..{head})" in _text(ranged)


@pytest.mark.asyncio
async def test_diff_staged(repo: Path) -> None:
    (repo / "a.py").write_text("staged\n")
    _git(repo, "add", "a.py")
    (repo / "b.py").write_text("unstaged\n")
    payload = _assert_envelope(
        await _show(_meta(repo), display="diff", staged=True), "diff"
    )
    assert "+staged" in payload["diff"]
    assert "unstaged" not in payload["diff"]


@pytest.mark.asyncio
async def test_diff_untracked_new_file(repo: Path) -> None:
    (repo / "new.py").write_text("fresh\nfile\n")
    result = await _show(_meta(repo), display="diff", path="new.py")
    payload = _assert_envelope(result, "diff")
    assert "+fresh" in payload["diff"]
    assert "new.py | +2 −0" in _text(result)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "No changes to show for the working tree"),
        ({"path": "a.py"}, "No changes to show for a.py"),
        ({"ref": "--output=/tmp/x"}, "Invalid ref"),
        ({"ref": "nope-not-a-ref"}, "git diff failed"),
    ],
)
@pytest.mark.asyncio
async def test_diff_errors(repo: Path, kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ToolError, match=message):
        await _show(_meta(repo), display="diff", **kwargs)


@pytest.mark.asyncio
async def test_diff_outside_repo(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="not inside a git repository"):
        await _show(_meta(tmp_path), display="diff")


@pytest.mark.asyncio
async def test_diff_too_large(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(show_tools, "MAX_DIFF_CHARS", 10)
    (repo / "a.py").write_text("much\nlonger\ncontent\n")
    with pytest.raises(ToolError, match="too large"):
        await _show(_meta(repo), display="diff")


@pytest.mark.asyncio
async def test_diff_cross_repo_absolute_path(repo: Path, other_repo: Path) -> None:
    (repo / "a.py").write_text("mine\n")  # the entity's own repo is dirty too
    (other_repo / "a.py").write_text("one\nTWO\nthree\n")
    result = await _show(_meta(repo), display="diff", path=str(other_repo / "a.py"))
    payload = _assert_envelope(result, "diff")
    assert "+TWO" in payload["diff"] and "mine" not in payload["diff"]
    assert "diff --git a/a.py b/a.py" in payload["diff"]  # repo-relative headers
    assert payload["path"] == str(other_repo / "a.py")  # as the entity wrote it
    assert _text(result).startswith("Diff of a.py in other-checkout: 1 file, +1 −1")

    # Pointing at the repo itself shows that whole working tree.
    whole = await _show(_meta(repo), display="diff", path=str(other_repo))
    assert _text(whole).startswith("Diff of the working tree in other-checkout:")


@pytest.mark.asyncio
async def test_diff_cross_repo_untracked_file(repo: Path, other_repo: Path) -> None:
    (other_repo / "pkg").mkdir()
    (other_repo / "pkg" / "new.py").write_text("fresh\n")
    result = await _show(
        _meta(repo), display="diff", path=str(other_repo / "pkg" / "new.py")
    )
    payload = _assert_envelope(result, "diff")
    assert "+fresh" in payload["diff"]
    assert "b/pkg/new.py" in payload["diff"]  # not an absolute /tmp/... header
    assert "pkg/new.py | +1 −0" in _text(result)


@pytest.mark.asyncio
async def test_diff_cross_repo_deleted_file(repo: Path, other_repo: Path) -> None:
    (other_repo / "pkg").mkdir()
    (other_repo / "pkg" / "mod.py").write_text("gone\nsoon\n")
    _git(other_repo, "add", ".")
    _git(other_repo, "commit", "-qm", "add pkg")
    # Remove the file *and* its directory: the anchor has to walk up.
    (other_repo / "pkg" / "mod.py").unlink()
    (other_repo / "pkg").rmdir()
    result = await _show(
        _meta(repo), display="diff", path=str(other_repo / "pkg" / "mod.py")
    )
    payload = _assert_envelope(result, "diff")
    assert "-gone" in payload["diff"]
    assert payload["stats"] == {"added": 0, "removed": 2}
    assert "in other-checkout" in _text(result)


@pytest.mark.asyncio
async def test_diff_ref_resolves_in_a_worktree(
    repo: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    wt = tmp_path_factory.mktemp("wts") / "feature-wt"
    _git(repo, "worktree", "add", "-q", "-b", "feature", str(wt))
    (wt / "a.py").write_text("feature work\n")
    _git(wt, "commit", "-qam", "feature")
    (repo / "b.py").write_text("main-side noise\n")  # must not leak in

    # A shared branch ref, resolved from the worktree's checkout.
    vs_main = await _show(_meta(repo), display="diff", path=str(wt), ref="main")
    payload = _assert_envelope(vs_main, "diff")
    assert "+feature work" in payload["diff"]
    assert "noise" not in payload["diff"]
    assert _text(vs_main).startswith("Diff of the working tree in feature-wt (main)")

    # HEAD is per-worktree: HEAD~1 here is main's tip, not main's parent.
    vs_parent = await _show(_meta(repo), display="diff", path=str(wt), ref="HEAD~1")
    assert _assert_envelope(vs_parent, "diff")["diff"] == payload["diff"]


@pytest.mark.asyncio
async def test_diff_same_repo_path_is_not_labelled_foreign(repo: Path) -> None:
    (repo / "sub").mkdir()
    (repo / "sub" / "c.py").write_text("c\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "sub")
    (repo / "sub" / "c.py").write_text("C\n")
    # Entity cwd is a subdirectory; a relative path still means cwd-relative.
    result = await _show(_meta(repo / "sub"), display="diff", path="c.py")
    assert "diff --git a/sub/c.py" in _assert_envelope(result, "diff")["diff"]
    assert _text(result).startswith("Diff of c.py: 1 file")
    # An absolute path into the entity's own repo isn't "in" anything either.
    absolute = await _show(_meta(repo), display="diff", path=str(repo / "sub"))
    assert " in " not in _text(absolute).splitlines()[0]


@pytest.mark.asyncio
async def test_diff_path_outside_any_work_tree(
    repo: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    loose = tmp_path_factory.mktemp("loose")
    (loose / "x.py").write_text("x\n")
    with pytest.raises(ToolError, match="not inside a git work tree"):
        await _show(_meta(repo), display="diff", path=str(loose / "x.py"))

    bare = tmp_path_factory.mktemp("bare") / "repo.git"
    _git(repo, "clone", "-q", "--bare", str(repo), str(bare))
    with pytest.raises(ToolError, match="not inside a git work tree"):
        await _show(_meta(repo), display="diff", path=str(bare), ref="HEAD")


# ─── url ─────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_url_passthrough_without_public_host(tmp_path: Path) -> None:
    result = await _show(
        _meta(tmp_path), display="url", url="http://localhost:3000/x", title="Demo"
    )
    payload = _assert_envelope(result, "url")
    assert payload == {"url": "http://localhost:3000/x", "title": "Demo"}
    assert _text(result) == "Showing Demo — http://localhost:3000/x in the side panel."


@pytest.mark.parametrize(
    ("url", "public_host", "expected"),
    [
        ("http://localhost:3000/a?b=1", "gpu-box", "http://gpu-box:3000/a?b=1"),
        ("http://127.0.0.1/", "10.0.0.5", "http://10.0.0.5/"),
        ("http://0.0.0.0:8080", "gpu-box", "http://gpu-box:8080"),
        ("http://[::1]:5173/", "gpu-box", "http://gpu-box:5173/"),
        ("http://localhost:3000", "fd00::7", "http://[fd00::7]:3000"),
        ("https://example.com/x", "gpu-box", "https://example.com/x"),
    ],
)
@pytest.mark.asyncio
async def test_url_loopback_rewrite(
    tmp_path: Path, url: str, public_host: str, expected: str
) -> None:
    meta = _meta(tmp_path, show_public_host=public_host)
    payload = _assert_envelope(await _show(meta, display="url", url=url), "url")
    assert payload["url"] == expected


@pytest.mark.parametrize("url", ["file:///etc/passwd", "localhost:3000", "http://"])
@pytest.mark.asyncio
async def test_url_rejects_non_http(tmp_path: Path, url: str) -> None:
    with pytest.raises(ToolError, match="http"):
        await _show(_meta(tmp_path), display="url", url=url)


# ─── terminal ────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_terminal_resolves_prefix_from_transcript(tmp_path: Path) -> None:
    meta = _meta(tmp_path)
    _write_transcript(
        meta.transcript_path,
        [
            _bash_result("toolu_01ABC", "3 passed\n\x1b[32mok\x1b[0m", exit_code=0),
            _bash_result("toolu_02XYZ", "other"),
        ],
    )
    result = await _show(meta, display="terminal", call_id="toolu_01A")
    payload = _assert_envelope(result, "terminal")
    assert payload == {
        "call_id": "toolu_01ABC",
        "content": "3 passed\n\x1b[32mok\x1b[0m",
        "title": "pytest -q",
        "command": "pytest -q",
        "exit_code": 0,
    }
    assert _text(result) == (
        "Showing output of `pytest -q` (exit 0, 2 lines) in the side panel."
    )


@pytest.mark.asyncio
async def test_terminal_exact_match_beats_prefix(tmp_path: Path) -> None:
    meta = _meta(tmp_path)
    _write_transcript(
        meta.transcript_path,
        [_bash_result("toolu_1", "short"), _bash_result("toolu_10", "long")],
    )
    payload = _assert_envelope(
        await _show(meta, display="terminal", call_id="toolu_1", title="T"),
        "terminal",
    )
    assert payload["content"] == "short"
    assert payload["title"] == "T"


@pytest.mark.asyncio
async def test_terminal_error_result_without_display(tmp_path: Path) -> None:
    meta = _meta(tmp_path)
    _write_transcript(
        meta.transcript_path,
        [
            IRToolResultBlock(
                call_id="toolu_T",
                tool="Bash",
                content=[IRToolTextBlock(text="Command timed out after 5s\npartial")],
                is_error=True,
            )
        ],
    )
    result = await _show(meta, display="terminal", call_id="toolu_T")
    payload = _assert_envelope(result, "terminal")
    assert payload == {
        "call_id": "toolu_T",
        "content": "Command timed out after 5s\npartial",
    }
    assert "(error, 2 lines)" in _text(result)


@pytest.mark.asyncio
async def test_terminal_resolves_forgotten_results(tmp_path: Path) -> None:
    """The transcript keeps the original even after the result left context."""
    meta = _meta(tmp_path)
    _write_transcript(meta.transcript_path, [_bash_result("toolu_OLD", "full output")])
    with meta.transcript_path.open("a") as f:
        f.write(
            '{"session_id":"s","ir":"tool_result_ttl","call_id":"toolu_OLD",'
            '"status":"collapsed"}\n'
        )
    payload = _assert_envelope(
        await _show(meta, display="terminal", call_id="toolu_OLD"), "terminal"
    )
    assert payload["content"] == "full output"


@pytest.mark.parametrize(
    ("call_id", "message"),
    [
        ("toolu_0", "ambiguous. Matches: toolu_01, toolu_02"),
        ("toolu_9", "No tool result found"),
        ("toolu_R", "is a Read result"),
    ],
)
@pytest.mark.asyncio
async def test_terminal_errors(tmp_path: Path, call_id: str, message: str) -> None:
    meta = _meta(tmp_path)
    _write_transcript(
        meta.transcript_path,
        [
            _bash_result("toolu_01", "a"),
            _bash_result("toolu_02", "b"),
            IRToolResultBlock(
                call_id="toolu_R", tool="Read", content=[IRToolTextBlock(text="x")]
            ),
        ],
    )
    with pytest.raises(ToolError, match=message):
        await _show(meta, display="terminal", call_id=call_id)


@pytest.mark.asyncio
async def test_terminal_missing_transcript(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="No tool result found"):
        await _show(_meta(tmp_path), display="terminal", call_id="toolu_X")


# ─── image ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_image_is_stored_as_servable_blob(tmp_path: Path) -> None:
    meta = _meta(tmp_path)
    (tmp_path / "Diagram.PNG").write_bytes(TINY_PNG)
    result = await _show(
        meta, display="image", path="Diagram.PNG", caption="Layers", alt="boxes"
    )
    payload = _assert_envelope(result, "image")
    blob_path = payload["blob_path"]
    assert payload["url"] == f"/{blob_path}"
    assert payload["caption"] == "Layers"
    assert payload["alt"] == "boxes"
    name = blob_path.removeprefix("blobs/")
    assert BLOB_NAME_PATTERN.fullmatch(name)
    served = blob_file_for_name(name, meta.transcript_path)
    assert served is not None and served.read_bytes() == TINY_PNG
    # Show is display, not perception: no image bytes enter the entity's context.
    assert _text(result) == "Showing image: Layers (Diagram.PNG)"


@pytest.mark.parametrize(
    ("path", "message"),
    [("notes.txt", "Not a supported image"), ("gone.png", "Image not found")],
)
@pytest.mark.asyncio
async def test_image_errors(tmp_path: Path, path: str, message: str) -> None:
    (tmp_path / "notes.txt").write_text("x")
    with pytest.raises(ToolError, match=message):
        await _show(_meta(tmp_path), display="image", path=path)


def test_blob_file_for_name_refuses_bad_names(tmp_path: Path) -> None:
    transcript = tmp_path / "s" / "transcript.jsonl"
    (tmp_path / "s" / "blobs").mkdir(parents=True)
    (tmp_path / "secret.png").write_bytes(TINY_PNG)
    for name in ["../secret.png", "secret.png", "abcdefabcdef.txt", "0123456789ab.png"]:
        assert blob_file_for_name(name, transcript) is None


# ─── component ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_component_spec(tmp_path: Path) -> None:
    spec = {"kind": "mermaid", "source": "graph TD; A-->B"}
    result = await _show(
        _meta(tmp_path),
        display="component",
        spec=spec,
        height=300,
        text_fallback="A flows to B.",
    )
    payload = _assert_envelope(result, "component")
    assert payload == {"mode": "spec", "spec": spec, "height": 300}
    assert _text(result) == "A flows to B."


@pytest.mark.asyncio
async def test_component_jsx(tmp_path: Path) -> None:
    payload = _assert_envelope(
        await _show(
            _meta(tmp_path), display="component", jsx="<Box />", text_fallback="a box"
        ),
        "component",
    )
    assert payload == {"mode": "jsx", "jsx": "<Box />"}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"text_fallback": "x"}, "exactly one of spec or jsx"),
        (
            {"spec": {"kind": "table"}, "jsx": "<X/>", "text_fallback": "x"},
            "exactly one",
        ),
        ({"spec": {"rows": []}, "text_fallback": "x"}, "string 'kind'"),
        ({"jsx": "<X/>"}, "requires text_fallback"),
        ({"jsx": "<X/>", "text_fallback": "  "}, "requires text_fallback"),
    ],
)
@pytest.mark.asyncio
async def test_component_errors(
    tmp_path: Path, kwargs: dict[str, Any], message: str
) -> None:
    with pytest.raises(ToolError, match=message):
        await _show(_meta(tmp_path), display="component", **kwargs)


# ─── input discipline ────────────────────────────────────────────


@pytest.mark.parametrize(
    ("kwargs", "unused"),
    [
        ({"display": "file", "path": "x", "call_id": "t"}, "call_id"),
        ({"display": "url", "url": "http://a", "staged": True}, "staged"),
        (
            {"display": "terminal", "call_id": "t", "text_fallback": "x"},
            "text_fallback",
        ),
        ({"display": "image", "path": "x.png", "title": "t"}, "title"),
        ({"display": "diff", "highlight_lines": [1]}, "highlight_lines"),
    ],
)
@pytest.mark.asyncio
async def test_fields_from_other_displays_are_rejected(
    tmp_path: Path, kwargs: dict[str, Any], unused: str
) -> None:
    with pytest.raises(ToolError, match=f"doesn't use: {unused}"):
        await _show(_meta(tmp_path), **kwargs)


# ─── registry ────────────────────────────────────────────────────


def test_show_is_a_core_tool() -> None:
    assert "Show" in DEFAULT_TOOL_REGISTRY.tool_names
    assert "Show" in KNOWN_TOOL_REGISTRY.tool_names
    assert "Show" in ToolRegistry.build({"chorus"}).tool_names
    assert "Show" not in ToolRegistry.build({"coding"}).tool_names
    assert "Show" not in QUANTUM_CALLABLE_TOOL_NAMES
    quantum = ToolRegistry.build(surface="quantum")
    assert "Show" in quantum.tool_names
    assert not quantum.is_callable("Show")


def test_show_record_carries_description() -> None:
    tool = DEFAULT_TOOL_REGISTRY.get("Show")
    assert tool is not None
    record = next(r for r in DEFAULT_TOOL_REGISTRY.records if r.name == "Show")
    assert "Show the human something" in record.input_schema["description"]
    assert record.category == "show"


def test_wire_shape_is_flat_for_circle_dispatch() -> None:
    """Circle routes on `display.kind`; payload fields sit beside it."""
    result = show_tools.ShowResult(
        render_hint="diff",
        render_payload=show_tools.DiffPayload(
            diff="--- a\n+++ b\n",
            stats=show_tools.DiffStats(added=1, removed=0),
            path="src/app.ts",
        ),
        text_fallback="Diff of src/app.ts",
    )
    assert result.to_display() == {
        "kind": "diff",
        "diff": "--- a\n+++ b\n",
        "stats": {"added": 1, "removed": 0},
        "path": "src/app.ts",
        "text_fallback": "Diff of src/app.ts",
    }


def test_component_spec_kind_stays_nested() -> None:
    """A spec's own `kind` must not collide with the display's `kind`."""
    display = show_tools.ShowResult(
        render_hint="component",
        render_payload=show_tools.ComponentPayload(
            mode="spec", spec={"kind": "mermaid"}
        ),
        text_fallback="a diagram",
    ).to_display()
    assert display["kind"] == "component"
    assert display["spec"] == {"kind": "mermaid"}

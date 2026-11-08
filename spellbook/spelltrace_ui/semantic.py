"""Semantic understanding of traced requests: classify, view, diff.

Pure functions over provider-shaped JSON. Nothing here touches storage; the
store hands in hash lists and a loader, and gets back JSON-ready dicts.

Vocabulary (what Spellbook renders into context, and how we recognise it):

- footer          ``<spellbook>…</spellbook>`` text blocks (harness footers)
- memory          ``<spellbook-memory … mode="summary">`` block summaries
- dream           ``<spellbook-memory source="dream_chapter" …>`` chapters
- conduit         ``<chorus-conduit …>`` inbound letters
- ttl stub        tool results collapsed to "[… Full output saved to …]"
- cache marker    ``cache_control`` keys moved between blocks

Messages are compared by content hash; changed regions are then paired by a
structural key (role + first block identity) so a tool result whose content
collapsed is reported as *modified* rather than removed-and-added.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from collections.abc import Callable, Sequence
from typing import Any

PREVIEW_CHARS = 600
FULL_PREVIEW_CHARS = 220
MAX_DIFF_LINES = 400
TTL_STUB_MARKER = "Full output saved to"

_MEMORY_RE = re.compile(r"<spellbook-memory\s+([^>]*)>")
_ATTR_RE = re.compile(r'(\w+)="([^"]*)"')
_DREAM_CHAPTER_RE = re.compile(r'dream_chapter="([^"]*)"')
_CONDUIT_RE = re.compile(r"<chorus-conduit\s+([^>]*)>")
_FOOTER_RE = re.compile(r"^\s*<spellbook>\s*(.*?)\s*</spellbook>\s*$", re.DOTALL)

Json = Any
Loader = Callable[[str], Json]


# --- hashing ---------------------------------------------------------------


def canonical(value: Json) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_hash(value: Json) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()[:40]


# --- structure -------------------------------------------------------------


def message_role(message: Json) -> str:
    if isinstance(message, dict):
        role = message.get("role") or message.get("type")
        if isinstance(role, str):
            return role
    return "?"


def message_blocks(message: Json) -> list[Json]:
    """Content blocks of a message across provider shapes.

    Anthropic/Chat: ``{"role", "content": str | [blocks]}`` (+ ``tool_calls``).
    OpenAI Responses: each input item is itself the single block."""
    if not isinstance(message, dict):
        return [message]
    if "role" in message and "content" in message:
        content = message.get("content")
        if isinstance(content, str):
            blocks: list[Json] = [{"type": "text", "text": content}]
        elif isinstance(content, list):
            blocks = list(content)
        else:
            blocks = []
        for call in message.get("tool_calls") or []:
            blocks.append({"type": "tool_call", **call})
        return blocks
    return [message]


def tool_name_index(messages: Sequence[Json]) -> dict[str, str]:
    """tool_use id -> tool name, across provider shapes."""
    names: dict[str, str] = {}
    for message in messages:
        for block in message_blocks(message):
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "tool_use" and isinstance(block.get("id"), str):
                names[block["id"]] = str(block.get("name", "?"))
            elif kind == "function_call" and isinstance(block.get("call_id"), str):
                names[block["call_id"]] = str(block.get("name", "?"))
            elif kind == "tool_call" and isinstance(block.get("id"), str):
                fn = block.get("function") or {}
                names[block["id"]] = str(fn.get("name", "?"))
    return names


def block_text(block: Json) -> str:
    """Human-readable text payload of a block."""
    if not isinstance(block, dict):
        return str(block)
    kind = block.get("type")
    if kind in ("text", "input_text", "output_text"):
        return str(block.get("text", ""))
    if kind == "thinking":
        return str(block.get("thinking", ""))
    if kind == "redacted_thinking":
        return "[redacted thinking]"
    if kind == "tool_use":
        return json.dumps(block.get("input", {}), indent=2, ensure_ascii=False)
    if kind == "tool_result":
        return _content_text(block.get("content"))
    if kind == "function_call":
        return str(block.get("arguments", ""))
    if kind == "function_call_output":
        return _content_text(block.get("output"))
    if kind == "tool_call":
        fn = block.get("function") or {}
        return str(fn.get("arguments", ""))
    if kind == "reasoning":
        parts = [
            s.get("text", "") for s in block.get("summary") or [] if isinstance(s, dict)
        ]
        return "\n\n".join(parts)
    if kind == "message":
        return _content_text(block.get("content"))
    if kind in ("image", "input_image", "image_url"):
        return f"[{kind}]"
    return json.dumps(block, ensure_ascii=False)


def _content_text(content: Json) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(block_text(item) for item in content)
    return json.dumps(content, ensure_ascii=False)


def _attrs(raw: str) -> dict[str, str]:
    return dict(_ATTR_RE.findall(raw))


def classify_block(block: Json, tool_names: dict[str, str]) -> dict[str, Any]:
    """Return ``{kind, label, chars, …}`` for one content block."""
    text = block_text(block)
    kind = block.get("type") if isinstance(block, dict) else None
    part: dict[str, Any] = {"kind": str(kind or "other"), "chars": len(text)}

    if kind in ("text", "input_text", "output_text"):
        footer = _FOOTER_RE.match(text)
        memory = _MEMORY_RE.search(text[:600])
        conduit = _CONDUIT_RE.match(text.lstrip()[:400])
        if footer:
            inner = " ".join(footer.group(1).split())
            part.update(kind="footer", label=inner[:120] or "footer")
        elif memory:
            attrs = _attrs(memory.group(1))
            if attrs.get("source") == "dream_chapter":
                chapter = _DREAM_CHAPTER_RE.search(text)
                part.update(
                    kind="dream",
                    label=(
                        f"dream chapter {chapter.group(1) if chapter else '?'}"
                        f" · {attrs.get('fidelity', '?')}"
                    ),
                    fidelity=attrs.get("fidelity"),
                )
            else:
                headline = next(
                    (
                        line[2:].strip()
                        for line in text.splitlines()
                        if line.startswith("# ")
                    ),
                    "",
                )
                idx = attrs.get("block_idx", "?")
                mode = attrs.get("mode", "?")
                bits = [f"block {idx}", mode]
                if attrs.get("turns"):
                    bits.append(f"turns {attrs['turns']}")
                if attrs.get("continues"):
                    bits.append("continues")
                part.update(
                    kind="memory",
                    label=" · ".join(bits) + (f" — {headline}" if headline else ""),
                    block_idx=idx,
                    mode=mode,
                    continues=bool(attrs.get("continues")),
                )
        elif conduit:
            source = _attrs(conduit.group(1)).get("source", "?")
            part.update(kind="conduit", label=f"conduit from {source}")
        else:
            part["label"] = "text"
    elif kind == "thinking":
        part["label"] = "thinking"
    elif kind == "redacted_thinking":
        part["label"] = "redacted thinking"
    elif kind in ("tool_use", "function_call", "tool_call"):
        name = (
            block.get("name")
            if kind != "tool_call"
            else (block.get("function") or {}).get("name")
        )
        inp = block.get("input") if kind == "tool_use" else None
        hint = ""
        if isinstance(inp, dict):
            for key in ("description", "command", "file_path", "path", "query", "url"):
                if isinstance(inp.get(key), str):
                    hint = inp[key]
                    break
        part.update(
            kind="tool_use",
            label=f"{name or '?'}" + (f" — {hint[:100]}" if hint else ""),
            tool=name,
            tool_use_id=block.get("id") or block.get("call_id"),
        )
    elif kind in ("tool_result", "function_call_output"):
        use_id = block.get("tool_use_id") or block.get("call_id")
        name = tool_names.get(str(use_id), "?")
        collapsed = is_ttl_stub(text)
        bits = [name]
        if collapsed:
            bits.append("collapsed")
        if block.get("is_error"):
            bits.append("error")
        part.update(
            kind="tool_result",
            label=" · ".join(bits),
            tool=name,
            tool_use_id=use_id,
            collapsed=collapsed,
            is_error=bool(block.get("is_error")),
        )
    elif kind in ("image", "input_image", "image_url"):
        part.update(kind="image", label="image")
    elif kind == "reasoning":
        part.update(kind="thinking", label="reasoning")
    else:
        part["label"] = str(kind or "block")
    if isinstance(block, dict) and "cache_control" in block:
        part["cache_control"] = True
    return part


def is_ttl_stub(text: str) -> bool:
    return TTL_STUB_MARKER in text and len(text) < 2000


def message_view(
    message: Json,
    *,
    index: int | None,
    tool_names: dict[str, str],
    preview_chars: int = PREVIEW_CHARS,
    message_hash: str | None = None,
) -> dict[str, Any]:
    parts = []
    total = 0
    for block in message_blocks(message):
        part = classify_block(block, tool_names)
        text = block_text(block)
        part["preview"] = _preview(text, preview_chars)
        total += part["chars"]
        parts.append(part)
    return {
        "hash": message_hash or content_hash(message),
        "index": index,
        "role": message_role(message),
        "chars": total,
        "parts": parts,
    }


def _preview(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + " …"


# --- alignment -------------------------------------------------------------


def _block_key(block: Json) -> str:
    """``<structural kind>:<identity>`` — kind before the colon is what
    positional pairing compares; identity pins exact matches."""
    if not isinstance(block, dict):
        return "?:"
    kind = str(block.get("type", "?"))
    ident = block.get("id") or block.get("tool_use_id") or block.get("call_id")
    if ident:
        return f"{kind}:{ident}"
    text = block_text(block)
    if _FOOTER_RE.match(text):
        return "footer:"
    memory = _MEMORY_RE.search(text[:600])
    if memory:
        attrs = _attrs(memory.group(1))
        sub = "dream" if attrs.get("source") == "dream_chapter" else "memory"
        return f"{sub}:{attrs.get('block_idx', '')}"
    return f"{kind}:{text[:80]}"


def _structure(key: str) -> str:
    return key.split(":", 1)[0]


def _message_key(message: Json) -> str:
    blocks = message_blocks(message)
    first = _block_key(blocks[0]) if blocks else "empty"
    return f"{message_role(message)}|{first}"


def _pair(
    old_keys: Sequence[str], new_keys: Sequence[str]
) -> list[tuple[str, int | None, int | None]]:
    """Align two non-equal regions by structural key.

    Returns ops in sequence order: ("mod", i, j) for same-key pairs,
    ("del", i, None) and ("add", None, j) for the rest."""
    ops: list[tuple[str, int | None, int | None]] = []
    matcher = difflib.SequenceMatcher(None, old_keys, new_keys, autojunk=False)
    for op, a1, a2, b1, b2 in matcher.get_opcodes():
        if op == "equal":
            ops.extend(("mod", a1 + k, b1 + k) for k in range(a2 - a1))
        elif (
            op == "replace"
            and a2 - a1 == b2 - b1
            and all(
                _structure(old_keys[a1 + k]) == _structure(new_keys[b1 + k])
                for k in range(a2 - a1)
            )
        ):
            # same shape, edited content: an in-place modification
            ops.extend(("mod", a1 + k, b1 + k) for k in range(a2 - a1))
        else:
            ops.extend(("del", a, None) for a in range(a1, a2))
            ops.extend(("add", None, b) for b in range(b1, b2))
    return ops


def _common_affixes(old: Sequence[str], new: Sequence[str]) -> tuple[int, int]:
    limit = min(len(old), len(new))
    prefix = 0
    while prefix < limit and old[prefix] == new[prefix]:
        prefix += 1
    suffix = 0
    while (
        suffix < limit - prefix
        and old[len(old) - 1 - suffix] == new[len(new) - 1 - suffix]
    ):
        suffix += 1
    return prefix, suffix


# --- diffing ---------------------------------------------------------------


def text_diff(old: str, new: str, *, context: int = 2) -> dict[str, Any]:
    lines = list(
        difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=context)
    )[2:]  # drop ---/+++ headers
    truncated = len(lines) > MAX_DIFF_LINES
    return {"lines": lines[:MAX_DIFF_LINES], "truncated": truncated}


def diff_message(
    old: Json, new: Json, tool_names: dict[str, str]
) -> list[dict[str, Any]]:
    """Block-level changes between two versions of one message."""
    old_blocks = message_blocks(old)
    new_blocks = message_blocks(new)
    changes: list[dict[str, Any]] = []
    if message_role(old) != message_role(new):
        changes.append(
            {"type": "role_changed", "old": message_role(old), "new": message_role(new)}
        )
    old_h = [content_hash(b) for b in old_blocks]
    new_h = [content_hash(b) for b in new_blocks]
    matcher = difflib.SequenceMatcher(None, old_h, new_h, autojunk=False)
    for op, a1, a2, b1, b2 in matcher.get_opcodes():
        if op == "equal":
            continue
        region = _pair(
            [_block_key(b) for b in old_blocks[a1:a2]],
            [_block_key(b) for b in new_blocks[b1:b2]],
        )
        for kind, i, j in region:
            if kind == "mod":
                assert i is not None and j is not None
                changes.extend(
                    _diff_block(old_blocks[a1 + i], new_blocks[b1 + j], tool_names)
                )
            elif kind == "del":
                assert i is not None
                changes.append(
                    _block_presence("removed", old_blocks[a1 + i], tool_names)
                )
            else:
                assert j is not None
                changes.append(_block_presence("added", new_blocks[b1 + j], tool_names))
    return changes


def _block_presence(
    verb: str, block: Json, tool_names: dict[str, str]
) -> dict[str, Any]:
    part = classify_block(block, tool_names)
    text = block_text(block)
    if part["kind"] == "footer":
        return {"type": f"footer_{verb}", "text": text}
    part["preview"] = _preview(text, PREVIEW_CHARS)
    return {"type": f"block_{verb}", "part": part}


def _strip_cache_control(block: Json) -> Json:
    if isinstance(block, dict) and "cache_control" in block:
        return {k: v for k, v in block.items() if k != "cache_control"}
    return block


def _diff_block(
    old: Json, new: Json, tool_names: dict[str, str]
) -> list[dict[str, Any]]:
    changes: list[dict[str, Any]] = []
    old_core, new_core = _strip_cache_control(old), _strip_cache_control(new)
    if old_core is not old or new_core is not new:
        had = isinstance(old, dict) and "cache_control" in old
        has = isinstance(new, dict) and "cache_control" in new
        if had != has:
            part = classify_block(new, tool_names)
            changes.append(
                {
                    "type": "cache_marker",
                    "detail": "cache_control added" if has else "cache_control removed",
                    "label": part.get("label"),
                }
            )
    if canonical(old_core) == canonical(new_core):
        return changes

    old_part = classify_block(old, tool_names)
    new_part = classify_block(new, tool_names)
    old_text, new_text = block_text(old), block_text(new)
    if (
        new_part["kind"] == "tool_result"
        and new_part.get("collapsed")
        and not old_part.get("collapsed")
    ):
        changes.append(
            {
                "type": "ttl_collapse",
                "tool": new_part.get("tool"),
                "tool_use_id": new_part.get("tool_use_id"),
                "old_chars": len(old_text),
                "new_chars": len(new_text),
                "stub": new_text,
                "old_preview": _preview(old_text, PREVIEW_CHARS),
            }
        )
    elif old_part["kind"] == "footer" and new_part["kind"] == "footer":
        changes.append({"type": "footer_changed", "old": old_text, "new": new_text})
    else:
        changes.append(
            {
                "type": "block_modified",
                "kind": new_part["kind"],
                "label": new_part.get("label"),
                "old_chars": len(old_text),
                "new_chars": len(new_text),
                "diff": text_diff(old_text, new_text),
            }
        )
    return changes


def _is_summary(view: dict[str, Any]) -> bool:
    return any(
        p["kind"] == "memory" and p.get("mode") == "summary" and not p.get("continues")
        for p in view["parts"]
    )


def diff_messages(
    old_hashes: Sequence[str],
    new_hashes: Sequence[str],
    load: Loader,
) -> dict[str, Any]:
    """Semantic diff of two message arrays given as content-hash lists.

    ``load(hash)`` returns the message JSON. Only messages inside changed
    regions are loaded."""
    prefix, suffix = _common_affixes(old_hashes, new_hashes)
    old_mid = old_hashes[prefix : len(old_hashes) - suffix]
    new_mid = new_hashes[prefix : len(new_hashes) - suffix]

    cache: dict[str, Json] = {}

    def get(h: str) -> Json:
        if h not in cache:
            cache[h] = load(h)
        return cache[h]

    hunks: list[dict[str, Any]] = []
    matcher = difflib.SequenceMatcher(None, old_mid, new_mid, autojunk=False)
    for op, a1, a2, b1, b2 in matcher.get_opcodes():
        if op == "equal":
            continue
        old_idx = list(range(prefix + a1, prefix + a2))
        new_idx = list(range(prefix + b1, prefix + b2))
        old_msgs = [get(old_hashes[i]) for i in old_idx]
        new_msgs = [get(new_hashes[j]) for j in new_idx]
        # tool_use usually sits in the message just before its result.
        context = [get(old_hashes[i - 1]) for i in old_idx if i > 0] + [
            get(new_hashes[j - 1]) for j in new_idx if j > 0
        ]
        names = tool_name_index(context + old_msgs + new_msgs)
        events = _region_events(
            old_idx, new_idx, old_msgs, new_msgs, old_hashes, new_hashes, names
        )
        hunks.append(
            {
                "prev_start": prefix + a1,
                "prev_end": prefix + a2,
                "start": prefix + b1,
                "end": prefix + b2,
                "events": events,
            }
        )
    return {
        "prev_count": len(old_hashes),
        "count": len(new_hashes),
        "common_prefix": prefix,
        "common_suffix": suffix,
        "hunks": hunks,
        "stats": _stats(hunks),
    }


def _region_events(
    old_idx: list[int],
    new_idx: list[int],
    old_msgs: list[Json],
    new_msgs: list[Json],
    old_hashes: Sequence[str],
    new_hashes: Sequence[str],
    names: dict[str, str],
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    added: list[dict[str, Any]] = []
    for kind, i, j in _pair(
        [_message_key(m) for m in old_msgs], [_message_key(m) for m in new_msgs]
    ):
        if kind == "mod":
            assert i is not None and j is not None
            if old_hashes[old_idx[i]] == new_hashes[new_idx[j]]:
                continue
            events.append(
                {
                    "type": "modified",
                    "index": new_idx[j],
                    "prev_index": old_idx[i],
                    "prev_hash": old_hashes[old_idx[i]],
                    "message": message_view(
                        new_msgs[j],
                        index=new_idx[j],
                        tool_names=names,
                        message_hash=new_hashes[new_idx[j]],
                    ),
                    "changes": diff_message(old_msgs[i], new_msgs[j], names),
                }
            )
        elif kind == "del":
            assert i is not None
            view = message_view(
                old_msgs[i],
                index=old_idx[i],
                tool_names=names,
                message_hash=old_hashes[old_idx[i]],
            )
            ev = {"type": "removed", "prev_index": old_idx[i], "message": view}
            removed.append(ev)
            events.append(ev)
        else:
            assert j is not None
            view = message_view(
                new_msgs[j],
                index=new_idx[j],
                tool_names=names,
                message_hash=new_hashes[new_idx[j]],
            )
            ev = {"type": "added", "index": new_idx[j], "message": view}
            added.append(ev)
            events.append(ev)

    new_summaries = [e for e in added if _is_summary(e["message"])]
    old_summaries = [e for e in removed if _is_summary(e["message"])]
    if new_summaries and removed and not old_summaries:
        return _group(events, "compaction", new_summaries, removed, added)
    if old_summaries and added and not new_summaries:
        return _group(events, "expansion", old_summaries, removed, added)
    return events


def _group(
    events: list[dict[str, Any]],
    kind: str,
    anchors: list[dict[str, Any]],
    removed: list[dict[str, Any]],
    added: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Fold a region's adds/removes into one compaction/expansion event."""
    blocks = []
    for anchor in anchors:
        for part in anchor["message"]["parts"]:
            if part["kind"] == "memory":
                blocks.append(
                    {"block_idx": part.get("block_idx"), "label": part["label"]}
                )
    grouped = {
        "type": kind,
        "blocks": blocks,
        "removed": [e["message"] for e in removed],
        "added": [e["message"] for e in added],
        "removed_chars": sum(e["message"]["chars"] for e in removed),
        "added_chars": sum(e["message"]["chars"] for e in added),
    }
    rest = [e for e in events if e["type"] == "modified"]
    return [grouped, *rest]


def _stats(hunks: list[dict[str, Any]]) -> dict[str, int]:
    stats = {
        "added": 0,
        "removed": 0,
        "modified": 0,
        "ttl_collapsed": 0,
        "compactions": 0,
        "expansions": 0,
        "footers_added": 0,
        "footers_removed": 0,
        "footers_changed": 0,
        "blocks_modified": 0,
        "cache_markers": 0,
    }
    for hunk in hunks:
        for ev in hunk["events"]:
            kind = ev["type"]
            if kind == "added":
                stats["added"] += 1
            elif kind == "removed":
                stats["removed"] += 1
            elif kind in ("compaction", "expansion"):
                stats["compactions" if kind == "compaction" else "expansions"] += max(
                    1, len(ev["blocks"])
                )
                stats["added"] += len(ev["added"])
                stats["removed"] += len(ev["removed"])
            elif kind == "modified":
                stats["modified"] += 1
                for change in ev["changes"]:
                    ct = change["type"]
                    if ct == "ttl_collapse":
                        stats["ttl_collapsed"] += 1
                    elif ct == "footer_added":
                        stats["footers_added"] += 1
                    elif ct == "footer_removed":
                        stats["footers_removed"] += 1
                    elif ct == "footer_changed":
                        stats["footers_changed"] += 1
                    elif ct in ("block_modified", "block_added", "block_removed"):
                        stats["blocks_modified"] += 1
                    elif ct == "cache_marker":
                        stats["cache_markers"] += 1
    return stats


def diff_tools(old: Sequence[Json], new: Sequence[Json]) -> dict[str, Any]:
    def by_name(tools: Sequence[Json]) -> dict[str, Json]:
        out: dict[str, Json] = {}
        for tool in tools:
            name = tool.get("name") if isinstance(tool, dict) else None
            if not name and isinstance(tool, dict):
                name = (tool.get("function") or {}).get("name")
            out[str(name)] = tool
        return out

    a, b = by_name(old), by_name(new)
    changed = []
    for name in sorted(set(a) & set(b)):
        if canonical(a[name]) != canonical(b[name]):
            changed.append(
                {
                    "name": name,
                    "diff": text_diff(
                        json.dumps(a[name], indent=2, sort_keys=True),
                        json.dumps(b[name], indent=2, sort_keys=True),
                    ),
                }
            )
    return {
        "added": sorted(set(b) - set(a)),
        "removed": sorted(set(a) - set(b)),
        "changed": changed,
        "order_changed": [n for n in a if n in b] != [n for n in b if n in a],
    }


def system_text(system: Json) -> str:
    if system is None:
        return ""
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        return "\n\n".join(block_text(b) for b in system)
    return json.dumps(system, ensure_ascii=False)


def diff_meta(old: dict[str, Any], new: dict[str, Any]) -> dict[str, list[Any]]:
    return {
        key: [old.get(key), new.get(key)]
        for key in sorted(set(old) | set(new))
        if canonical(old.get(key)) != canonical(new.get(key))
    }


def composition(views: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Characters by semantic category across a message list."""
    totals: dict[str, int] = {}
    for view in views:
        for part in view["parts"]:
            kind = part["kind"]
            if kind == "text":
                kind = f"{view['role']}_text"
            totals[kind] = totals.get(kind, 0) + part["chars"]
    return totals

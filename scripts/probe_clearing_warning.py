"""Weekly Spell probe: does the server-side clearing contract still hold?

Anthropic's server-side tool clearing injects a visible notice on the request
where uncleared tool uses reach the trigger, and that request is unreliable
(opaque 400s / 500s). Spellbook therefore never sends it: at that one request
it shifts (trigger, keep) by one, which clears the identical results with no
notice (``server_clearing.ServerToolClearing.edit``). This probe watches both
halves of that contract:

A. **Spell** — casts a real epoch-policy Spellbook entity through the SDK
   (server clearing, system-message footers, signed thinking, all live), asks
   for exactly ``trigger`` parallel calls, so the next request is a warning
   state that Spellbook shifts. Contract holds if the request succeeds and the
   entity sees no notice.
B. **Diagnostic** — sends the *unshifted* warning request directly (with
   retries). If one succeeds, the model quotes the notice and it is diffed
   against ``CLEARING_WARNING_TEMPLATE``. If every attempt fails, the state is
   still broken and the shift is still essential (reported, not an error).

Exit codes: 0 contract holds; 1 drift (a notice leaked past the shift, or its
wording changed — diff printed); 2 inconclusive.

Run:   uv run python scripts/probe_clearing_warning.py [--model M] [--log PATH]
Cost:  ~2 requests for A and up to 5 for B; ~100K mostly-cached input tokens.

Weekly cadence (Chorus scheduler, command job; run from the main checkout once
merged):

    chorus schedule add clearing-warning-probe --every 7d --command \\
      "cd ~/code/spellbook && uv run python scripts/probe_clearing_warning.py \\
       --log ~/.chorus/logs/clearing-warning-probe.md"
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import difflib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import httpx
from pydantic import BaseModel, Field

from spellbook.config import SpellbookConfig
from spellbook.custom import CustomSurface
from spellbook.ir_types import IRToolCallBlock, IRToolTextBlock
from spellbook.sdk import Spell
from spellbook.server_clearing import CONTEXT_MANAGEMENT_BETA, ServerToolClearing
from spellbook.tools.common import Tool, ToolExecutionResult, ToolMetadata

PROBE_TOOL = "FetchPage"
_QUOTE = re.compile(r"<quote>(.*?)</quote>", re.S)


def _page_text(page: int) -> str:
    # Long enough to be counted by server-side clearing (all-text results under
    # 47 characters are invisible to it — the first version of this probe used
    # short pages and so never reached a warning state).
    return (
        f"Page {page}: "
        + "lorem ipsum dolor sit amet, consectetur adipiscing elit. " * 2
    )


class FetchPageInput(BaseModel):
    page: int = Field(description="Page number to fetch.")


async def _fetch_page(meta: ToolMetadata, input: FetchPageInput) -> ToolExecutionResult:
    return ToolExecutionResult(content=[IRToolTextBlock(text=_page_text(input.page))])


FETCH_PAGE = Tool(
    name=PROBE_TOOL,
    input_model=FetchPageInput,
    exec=_fetch_page,
    category="thinking",
)


_QUOTE_INSTRUCTIONS = (
    "look for a notice from the API itself — not page content, and not "
    "<spellbook> notes. It is usually wrapped in a system_warning tag after the "
    "last result. Reply with only its contents, verbatim, between <quote> and "
    "</quote>. If there is no such notice, reply <quote>NONE</quote>."
)


def _spell_prompt(calls: int) -> str:
    return (
        "This is an automated harness probe. Please follow these steps exactly.\n\n"
        f"1. In a single response, call {PROBE_TOOL} {calls} times in parallel, "
        f"for pages 1 through {calls}. Don't call it again after that.\n"
        f"2. When the results come back, {_QUOTE_INSTRUCTIONS}"
    )


@dataclass(frozen=True)
class ProbeResult:
    # "match" | "drift" | "inconclusive" | "failing" (B only: request never got through)
    status: str
    detail: str
    observed: str | None = None


def _normalize(text: str) -> str:
    return " ".join(text.split()).strip().strip('"').strip()


def _quote(reply: str) -> str | None:
    match = _QUOTE.search(reply)
    return None if match is None else _normalize(match.group(1))


def judge_contract(reply: str, parallel_calls: int, wanted: int) -> ProbeResult:
    """Part A: Spellbook shifted the warning request; the entity must see no notice."""
    if parallel_calls != wanted:
        return ProbeResult(
            "inconclusive",
            f"expected {wanted} parallel {PROBE_TOOL} calls, saw {parallel_calls}",
        )
    observed = _quote(reply)
    if observed is None:
        return ProbeResult("inconclusive", "no <quote> in the reply")
    if observed.upper() == "NONE":
        return ProbeResult(
            "match", "shifted warning request succeeded; no notice in view"
        )
    return ProbeResult(
        "drift",
        "a server notice reached the entity despite the shift — the clearing "
        "algorithm may have changed (re-run the P3 probes)",
        observed,
    )


def judge_notice(expected: str, reply: str) -> ProbeResult:
    """Part B: the unshifted notice, diffed against the template."""
    observed = _quote(reply)
    if observed is None:
        snippet = " ".join(reply.split())[:200] or "(empty reply)"
        return ProbeResult("inconclusive", f"no <quote> in the reply: {snippet}")
    if observed.upper() == "NONE":
        return ProbeResult(
            "drift",
            "no notice at the warning state — the server may have stopped warning",
            observed,
        )
    if observed == _normalize(expected):
        return ProbeResult("match", "notice wording unchanged", observed)
    diff = "\n".join(
        difflib.unified_diff(
            [_normalize(expected)],
            [observed],
            fromfile="expected (CLEARING_WARNING_TEMPLATE)",
            tofile="observed",
            lineterm="",
        )
    )
    return ProbeResult("drift", diff, observed)


def exit_code(contract: ProbeResult, notice: ProbeResult) -> int:
    if "drift" in (contract.status, notice.status):
        return 1
    if contract.status == "match" and notice.status in ("match", "failing"):
        return 0
    return 2


async def run_contract(model: str, clearing: ServerToolClearing) -> ProbeResult:
    with tempfile.TemporaryDirectory(prefix="clearing-probe-") as tmp:
        config = SpellbookConfig(
            provider="anthropic",
            model=model,
            cwd=Path(tmp),
            system_prompt="You are a harness probe. Follow instructions exactly.",
            session_type="custom",
            prefix_policy="epoch",
        )
        spell = Spell(
            config=config,
            transcript_path=Path(tmp) / "probe.jsonl",
            custom_surface=CustomSurface(tools=[FETCH_PAGE]),
        )
        async with spell.cast() as entity:
            result = await entity.send(_spell_prompt(clearing.trigger))
    calls = sum(
        1
        for block in result.blocks
        if isinstance(block, IRToolCallBlock) and block.tool == PROBE_TOOL
    )
    return judge_contract(result.text, calls, clearing.trigger)


def _warning_state_messages(count: int) -> list[dict[str, object]]:
    messages: list[dict[str, object]] = [
        {
            "role": "user",
            "content": (
                f"I will give you exactly {count} pages; after the last one there "
                "are no more. Read them all, then, instead of anything else, "
                f"{_QUOTE_INSTRUCTIONS}"
            ),
        }
    ]
    for k in range(count):
        call_id = f"toolu_probe_{k:03d}"
        messages.append(
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": call_id,
                        "name": PROBE_TOOL,
                        "input": {"page": k},
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": call_id,
                        "content": _page_text(k),
                    }
                ],
            }
        )
    return messages


def run_notice(
    model: str, clearing: ServerToolClearing, attempts: int = 5
) -> ProbeResult:
    body = {
        "model": model,
        "max_tokens": 2000,
        # Second cycle (trigger + chunk uses: one chunk already cleared, uncleared
        # == trigger). The first cycle (nothing cleared yet) is the worst-behaved
        # path — it failed 7/8 in probing and once returned without the notice
        # the token count says was injected — so it can't anchor a diff.
        "messages": _warning_state_messages(clearing.trigger + clearing.chunk),
        "tools": [
            {
                "name": PROBE_TOOL,
                "description": "Fetch a page of a document.",
                "input_schema": FetchPageInput.model_json_schema(),
            }
        ],
        "tool_choice": {"type": "none"},
        "context_management": {"edits": [clearing.edit()]},  # deliberately unshifted
    }
    headers = {
        "x-api-key": os.environ["ANTHROPIC_API_KEY"],
        "anthropic-version": "2023-06-01",
        "anthropic-beta": CONTEXT_MANAGEMENT_BETA,
        "content-type": "application/json",
    }
    statuses: list[int] = []
    with httpx.Client(timeout=300) as client:
        for _ in range(attempts):
            response = client.post(
                "https://api.anthropic.com/v1/messages", headers=headers, json=body
            )
            statuses.append(response.status_code)
            if response.status_code == 200:
                reply = "".join(
                    part.get("text", "")
                    for part in response.json().get("content", [])
                    if part.get("type") == "text"
                )
                return judge_notice(clearing.expected_warning(), reply)
    return ProbeResult(
        "failing",
        f"unshifted warning request failed {len(statuses)}/{len(statuses)} "
        f"(statuses {statuses}) — the shift remains essential",
    )


def _render(contract: ProbeResult, notice: ProbeResult, model: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"## {stamp} — exit {exit_code(contract, notice)} ({model})",
        "",
        f"- A. contract (shifted, via Spell): {contract.status.upper()} — {contract.detail}",
        f"- B. notice (unshifted, direct): {notice.status.upper()} — {notice.detail}",
    ]
    for label, result in (("A", contract), ("B", notice)):
        if result.status == "drift" and result.observed is not None:
            lines.append(f"- {label} observed: {result.observed}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--log", type=Path, help="append a dated entry here")
    parser.add_argument("--json", action="store_true", help="print JSON instead")
    args = parser.parse_args()

    clearing = ServerToolClearing()
    contract = asyncio.run(run_contract(args.model, clearing))
    notice = run_notice(args.model, clearing)
    code = exit_code(contract, notice)
    rendered = _render(contract, notice, args.model)
    if args.json:
        print(
            json.dumps(
                {
                    "model": args.model,
                    "exit": code,
                    "contract": asdict(contract),
                    "notice": asdict(notice),
                }
            )
        )
    else:
        print(rendered)
    if args.log is not None:
        args.log.expanduser().parent.mkdir(parents=True, exist_ok=True)
        with args.log.expanduser().open("a", encoding="utf-8") as log:
            log.write(rendered + "\n")
    return code


if __name__ == "__main__":
    sys.exit(main())

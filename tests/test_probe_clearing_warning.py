from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

from spellbook.server_clearing import ServerToolClearing

_spec = importlib.util.spec_from_file_location(
    "probe_clearing_warning",
    Path(__file__).resolve().parents[1] / "scripts" / "probe_clearing_warning.py",
)
assert _spec is not None and _spec.loader is not None
probe = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = probe  # dataclasses resolve their module by name
_spec.loader.exec_module(probe)

EXPECTED = ServerToolClearing().expected_warning()


def test_contract_holds_when_entity_sees_no_notice() -> None:
    result = probe.judge_contract("<quote>NONE</quote>", 20, 20)
    assert result.status == "match"


def test_notice_leaking_past_the_shift_is_drift() -> None:
    result = probe.judge_contract(f"<quote>{EXPECTED}</quote>", 20, 20)
    assert result.status == "drift" and result.observed is not None


def test_contract_inconclusive_without_the_parallel_calls_or_quote() -> None:
    assert probe.judge_contract("<quote>NONE</quote>", 7, 20).status == "inconclusive"
    assert probe.judge_contract("nothing to report", 20, 20).status == "inconclusive"


def test_notice_verbatim_quote_matches_despite_whitespace() -> None:
    reply = f"<quote>\n  {EXPECTED.replace(' cleared ', '  cleared\n')}\n</quote>"
    assert probe.judge_notice(EXPECTED, reply).status == "match"


def test_changed_notice_wording_is_drift_with_a_diff() -> None:
    changed = EXPECTED.replace("write down", "save")
    result = probe.judge_notice(EXPECTED, f"<quote>{changed}</quote>")
    assert result.status == "drift"
    assert "save" in result.detail


def test_exit_codes() -> None:
    ok = probe.ProbeResult("match", "")
    failing = probe.ProbeResult("failing", "")
    drift = probe.ProbeResult("drift", "")
    unclear = probe.ProbeResult("inconclusive", "")
    assert probe.exit_code(ok, ok) == 0
    assert probe.exit_code(ok, failing) == 0  # warning state still broken: shift needed
    assert probe.exit_code(drift, ok) == 1
    assert probe.exit_code(ok, drift) == 1
    assert probe.exit_code(unclear, ok) == 2

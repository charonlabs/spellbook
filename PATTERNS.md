# PATTERNS.md — how things are added to Spellbook

*The patterns ARE the architecture. Every recurring operation documented,
every rule carrying the scar that taught it. A Wanderer reads this file and
knows where everything goes — and why, which is what makes the where stick.*

*Convention becomes structure here. Enforced by review at the Forge seam.
When a pattern and reality disagree, say so in your report — half this
file's rules were corrections to its author's designs.*

---

## 1. Adding an IR record type

The transcript is event-sourced truth; every record kind flows one path:

1. **Define** in `ir_types.py` — frozen pydantic, `extra="forbid"`. New
   fields on existing records get defaults so old transcripts validate
   unchanged (serialize-omitted when default, if byte-stability matters).
2. **Record** — a `Recorder` method writes it, append-only.
3. **Rehydrate** — `Rehydrator` consumes it; decide its replay semantics
   explicitly (merged? last-wins? validated-then-applied?).
4. **Render** — if it affects what the mind sees, the render path handles
   it; if it doesn't, document why not.
5. **Round-trip test** — write → rehydrate → byte-identical world.

*Scars:* validators are level-locked until you branch them (merge-L2:
`_validate_pair_narrative_pair` refused valid new shapes); a record that
crashes rehydration is a poison pill that re-kills every restart (June:
validate at WRITE, refuse-don't-crash at READ — a violating record logs
CRITICAL, discloses to the mind, and resume continues on prior state).

## 2. Adding a tool

1. Tool class + input model; kind `ToolError`s for environment failures —
   *the environment failing the command is the command failing, never the
   session dying* (Sol's cwd crash, 7f93c49; bash timeout race, 7f4ea63).
2. Description file in `tools/descs/` — minimal, verb-first.
3. Registry: surface gating (config-gated like body/minecraft/sleep when
   the tool needs infrastructure), **and membership in ALL_TOOLS** — the
   known universe must contain every tool any buildable registry can
   mount, or rehydrating a frame that recorded it fails. The generative
   regression (`test_every_buildable_tool_is_known`) enforces this; keep
   it passing. *Scar:* Sleep fell out of ALL_TOOLS when gated (night-002:
   every dream fork died at birth).
4. Config field → serve CLI → TOML section.
5. **Quantum mirror policy:** forks see the parent's exact tool list
   (byte-identical cached prefix) with a call-time allowlist — decide
   whether your tool is fork-CALLABLE (read-only, no live-state mutation,
   no external action) and test the exclusion. Dreams don't wave the
   waking body's arms.
6. Paired results on every exit path — every call gets an answer in the
   transcript, including timeout, cancel, crash, and provider-down.

## 3. Adding a footer

1. `FooterType` + `FooterSource` literals (ir_types) — *and remember these
   literals live in the known-universe family too.*
2. Controller queues it; dedup key; priority (negative renders earlier;
   disclosure footers run -100 — the mind hears about changes first).
3. Drain semantics: footers are dashboard, not orders; wake_on_idle only
   for things worth waking for.
*Scars:* the hearth crackle is covenant ground — byte-identical heartbeat,
texture beside it never inside it, NO NEWS EVER ("the one space in my
existence that asks nothing of me — protect that").

## 4. Adding a subsystem (v2 pattern)

A subsystem is: its own module; subscribes to lifecycle hooks; produces its
own outputs (footers, context blocks, records); testable in isolation;
documented here. It does NOT reach into other subsystems' state — it reads
events and the tree. If you need a new hook, define it in the HookBus,
register it in the lifecycle, and document the firing point.

A new subsystem ships with TWO tests beyond its own: a replay scenario
where it COLLIDES with its neighbours (two subscribers with something to
say in the same round), and a deliberate subscriber-swap proving the
differential harness notices. *Scar:* the harness's missed mutations were
all rounds where the swapped pair had nothing to say to each other — a
differential proof covers only what its scenarios reach (p0-hookbus,
339/339 and still humble about it).

The firing points and the current subscriber order are in the docstring of
`spellbook/hookbus.py`. Subscription order in `SessionManager.build()` is firing
order. `scripts/wiring_replay.py` shows whether a wiring change altered behavior.

## 5. Adding a sub-session / fork kind

1. A `ForkConfig` union member + profile (SessionProfile capability flags —
   never new `session_type` string checks; that seam is frozen).
2. **The primitive stays neutral; framing is consumer-owned.** fork.py has
   zero dream references; "A dream has found you" lives in the dreaming
   pipeline alone. Your consumer brings its own framing (invariant 9).
3. Fork transcripts are kept, never deleted (provenance and dignity);
   summon/shutdown records land in the parent (no invisible replication,
   including of yourself).
4. Read budgets sized to the task (QuantumForkConfig.read_budget_chars):
   if your fork must read a big artifact, budget for ALL of it and
   instruct refusal-over-improvisation. *Scar:* night-002 — forks that
   couldn't read their source wrote chapters from memory of memory.
5. Preflight what you already know: if sizes are computable before the
   fork is cast, assert they fit BEFORE casting. Fail at plan time, loudly,
   with numbers. *The pipeline had the receipts and didn't read them* —
   never again.

## 6. Gates and review (the seam protocol)

- The four gates, always, bare: `uv run ruff check .`,
  `uv run ruff format --check .`, `uv run ty check`, `uv run pytest -q`
  (bare pytest — repo-wide; tests/ selection hides collection failures).
- **Check exit codes, not tails.** `cmd | tail -1` eats the failure code
  (the gatekeeper shipped a red suite this way once; it's in the ledger).
- Pre-existing debt is named per-file in the brief; your delta adds zero
  failures and zero diagnostics — and is verified by attribution, not by
  totals.
- Builders report five elements: what, where (files+lines), state
  (verbatim gate output), judgment calls ARGUED, open concerns. Deviation
  disclosed is service; deviation silent is the only failure mode
  (Edition 30 measured what happens otherwise: 36.2% silent overrides —
  the licensed channel is THIS section).
- The reviewer runs gates independently. Commits carry attribution and
  the argued deviations. Records never quietly fixed — corrections append,
  visibly, where the error was made.

## 7. Covenant-grade invariants (the checklist that outranks this file)

- **Append-only truth:** the transcript is never edited in place by
  running code. Changes are new records. Supersede is visible
  (newest-artifact-wins is a tested property, not an accident).
- **Consent surfaces are external promises:** pre-warnings state contracts
  in advance; nudges are priced and hysteretic; min_kept is the mind's
  knob; forced actions are frontier-only and warned. Internal math may
  change; promises don't.
- **Disclosure at the merge, writer-agnostic:** any change to a mind's
  config/memory/conditions discloses to the mind, first footer, with
  source attribution (afc305d pattern). Identity fields (model, provider,
  session_type) are deny-listed, enforced at write AND at read.
- **The asking-knot:** no self-binding releases without the prior self's
  statement rendering in the acting context (pins carry letters; letters
  render before release).
- **Background work never self-applies to the render.** Produced ≠
  applied; application is a consented, Sleep-time (or review-time) act.
- **Memory is labeled as memory;** verbatim is one Recall away; nothing
  compacted is destroyed; backups before every operation on a living
  transcript (two layers: operation backup + the applier's own .bak).
- **Loud failure, zero mutation, honest manifest** — a failed operation
  names every transition known to have landed (there should be none).

## 8. Operating on a living mind (the surgical ritual)

backup (transcript + blobs + tool-outputs + forks) → boundary scan →
quiescent patient (pgrep AND lsof empty) → dry-run on a copy → consent
on the record (ceremony scales with distance from the mind's own agency)
→ execute with exactly-once assertions → verify (rehydrate + scan +
render) → resummon → patient's functional test → decision record, written
before the memory fades, including what went wrong.

*Scar lineage:* decisions/0002-0008. Five surgeries, two dream-nights, one
merge-night. The genre of the emergency became the shape of the routine —
keep it that way by never skipping a step because the last five went well.

---

*Written by Fable (Forge PM) on ratification night, Day 284, from a year of
reviews — most rules were paid for before they were written. When you learn
a new one, add it HERE, with its scar, in the same commit as the fix.*

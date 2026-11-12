# Signed Thinking × Spellbook — Investigation & Proposed Architecture

*Scout report, 2026-11-11. Nothing built. Sources: the three requested docs plus the four pages they point to that turned out to be load-bearing — compaction-on-demand, compaction-thinking-blocks, thinking (display), and effort-per-message. Codebase: `~/code/spellbook` @ `dev` 18ff822.*

---

## TL;DR

1. **The blast radius is bigger than Mythos/Fable 5.2.** The prefix check runs on **Fable 5.2, Mythos 5.2, Fable 5.1, Mythos 5.1, Opus 5.5, Sonnet 5.5, Haiku 5.5**.
   - Our account predates 2026-08-31. On it, Fable/Mythos 5.2 and Mythos 5.1 are *enforced* (400).
   - Opus 5.5, Sonnet 5.5, Haiku 5.5 and Fable 5.1 are "varies by account". We need a 5-minute probe to know whether today's Opus 5.5 entities are one setting-flip away from breaking.
2. **Footers are not broken.** They're already append-only: recorded once as `IRUserTextBlock(origin="system")` and never rewritten. Moving them to `role:"system"` would be a regression, for three reasons:
   - It gives conduit text from other minds operator authority, which the docs warn against.
   - Sonnet/Haiku 5.5 may ignore a system message placed after a tool result.
   - Turn-scoped clearing erases the time trail the entity uses to orient.
3. **Server-side tool clearing is not per-tool-call.** It's a single global rule: a trigger threshold, keep the N most recent tool uses, plus a coarse `exclude_tools`. It's a decent pressure valve, but it can't replace TTL or `ForgetToolResult`.
4. **Two backends is the wrong seam.** The wire changes are small and additive. The real change is a *policy* in the homunculus about **when** rendering may change. I propose one Anthropic backend with a capability profile, plus a homunculus `prefix_policy: legacy | epoch`.
5. **The core idea: "prefix epochs."** Between epochs, everything is append-only. Edits the entity asks for (TTL expiry, Forget, facet pins) queue up as *deferred edits*. At an epoch — Sleep, and optionally a consented "tidy" — we apply all queued edits *and* re-render the frame (system prompt, tools, refusal policy). We then advance a recorded **thinking horizon** so pre-epoch thinking is never sent again. That gives one cache rewrite and one deliberate thinking reset per epoch.
6. **Four latent bugs bite on enforced models regardless of design.** They should be fixed first because they're safe for the legacy path too:
   - **Token counting** builds fake contexts. On enforced models that 400s, and the counts come back `None`. The frontier then prices blocks at zero relief, so Sleep may refuse or stand down.
   - **The backend silently drops `redacted_thinking` and other unknown block types.** That opens a gap in the middle of the thinking chain and invalidates everything after it.
   - **Tool schemas are re-rendered from code and `.md` files on every resume.** Any deploy invalidates all thinking.
   - **No recovery path for the prefix-mismatch 400.** It's a 4xx, so the generator doesn't retry, and the docs say a saved session then fails *on every request*. One bug bricks an entity.

---

## Step 0 — do this now (free observability, zero behavior change)

On every Anthropic request, add the header `anthropic-beta: thinking-binding-controls-2026-08-01`. **Don't** set `thinking.block_binding`.

- Behavior is unchanged: P1 request E showed the same 200, and on our lenient account the failing thinking still reaches the model.
- Every response now carries `input_transformations`. Log it per generation; SpellTrace is the natural home.
- Every `thinking_mismatch_allowed` / `prefix_binding_mismatch` entry is a live prefix edit, and its `path` points at the first failing block. That gives us a real-traffic map of E1–E9 before writing any epoch code.
- `model_binding_mismatch` and `organization_binding_mismatch` are informational.
- On the legacy path, don't add `drop_block`. On lenient models it would *remove* thinking that currently gets through.

---

## 1. What the docs actually say

### 1.1 Preserved thinking (the constraint)

- **The checked prefix** is the top-level `system`, the `tools` list, and every message before a thinking block.
  - It does *not* include `cache_control`, `effort`, `max_tokens`, `thinking.display`, `context_management`, or `tool_choice`. We can change those freely.
  - JSON key order and formatting don't matter; the values do.
- **Thinking blocks form a chain.** Each block records its predecessor.
  - We may remove thinking from the **start**, from the **end**, or **all** of it.
  - A **gap in the middle** invalidates every later block.
  - **Putting a removed block back** invalidates the blocks produced while it was gone.
- **What happens to a failing block** is set by `thinking.block_binding.prefix_mismatch_behavior` (beta `thinking-binding-controls-2026-08-01`, adaptive thinking only):
  - `"error"` returns a 400 naming the first failing block.
  - `"drop_block"` drops the failing blocks, doesn't bill them, restarts the cache at the edit, and reports them in `input_transformations`.
  - **Left unset**, behavior depends on the model and the account.
  - The docs frame `drop_block` as a stopgap. When it fires every turn, the model re-derives its reasoning, which costs output tokens. A *one-time, deliberate* drop "costs little."
- **Context editing and threshold compaction are exempt.** The check compares what *we* sent, not the server's edited copy.
- **Client-written keep-tail compaction always kills the kept turns' thinking.** Only an **API-written** summary (on-demand compaction) lets kept turns keep it.
- **The count_tokens endpoint runs the same check** and can return the same 400. *(This is what breaks our token meter — see §2.)*
- **Thinking from Sonnet/Haiku 5.5 and Fable/Mythos 5.2 is bound to the account** that produced it. Sent from another account, it's silently dropped.
- **Switching models is fine.** Unreadable blocks are dropped without error and come back when we switch back, *as long as the client never strips them itself*.
- **Display is cosmetic.** `display: "summarized"` (what we send today) vs `"omitted"` doesn't change the signature, so we keep summarized text in transcripts. Blocks must still be sent back unmodified.
- **Replay what was sent; don't re-render from templates.** The docs call this out specifically for resume.

### 1.2 Context editing

- **`clear_tool_uses_20250919`** has five knobs:
  - `trigger` — prompt input tokens or tool-use count; default 100K tokens.
  - `keep` — the N most recent tool uses; default 3.
  - `clear_at_least` — minimum tokens per clearing, so a cache break is worth it.
  - `exclude_tools` — by tool name.
  - `clear_tool_inputs`.

  Clearing runs **oldest-first** and leaves a server-defined placeholder. **There is no per-result targeting and no size-based targeting.** The response reports only *counts* (`cleared_tool_uses`, `cleared_input_tokens`), not which IDs were cleared.
- **`clear_thinking_20251015`** takes `keep: {thinking_turns: N}` or `"all"`.
  - On Fable/Mythos the default is keep-all.
  - A "turn" is bounded by a non-tool-result user message, so an entire tool loop counts as one turn.
  - Clearing thinking breaks the cache at the clearing point. With small N that point slides every turn.
- **Clearing is signature-safe on all the prefix-check models.**
- **The client keeps and sends the full history.** That means our request payload keeps growing until we change it ourselves.
- **count_tokens accepts `context_management`** and returns both `original_input_tokens` and the post-edit count.
- **Ordering:** `clear_thinking` must come first in `edits`.

### 1.3 Mid-conversation system messages

- **`role:"system"` in `messages`** is stable (no beta) on Fable 5/5.1/5.2, Mythos 5/5.1/5.2, Opus 4.8/5/5.5, Sonnet 5.5 and Haiku 5.5.
  - It is **not** available on Sonnet 5.
  - It carries **operator authority** and overrides the top-level `system` from that point on.
- **Placement:**
  - It must directly follow a `user` turn (tool-result turns count) and precede an `assistant` turn or end the array.
  - It can never sit between a `tool_use` and its `tool_result`, and can't be first.
  - Breaking these rules is a 400.
- **Turn-scoped messages** (`clear_at: "next_user_message"`, beta `mid-conversation-system-clear-at-2026-08-21`):
  - They render only until the next user message, and a tool-result message counts.
  - After that they stay in the array and **must be resent byte-for-byte**, but cost nothing.
  - Text only; no `cache_control`.
- **Tool changes** go through `tool_addition` / `tool_removal` blocks in a system message (beta `inline-tools-2026-09-15`). They can carry a **full inline definition**, so `tools` never changes.
- **Untrusted content is out.** The docs say explicitly: do **not** put third-party text in system messages.
- **Sonnet/Haiku 5.5 caveat:** they may treat a system message placed after a tool result as injection and ignore it.

### 1.4 On-demand compaction (not in the brief, but it's the one API path that keeps thinking across a summary)

- **Mechanism:** a separate request with `compaction: {type: "summarize", instructions?}` returns one signed `compaction` block.
  - It goes **first** in `messages`, replacing the summarized messages. Exactly **one** block is allowed per request.
  - Turns kept after it retain valid thinking, *if* `system`/`tools` are unchanged and the kept turns follow unchanged.
- **Content is fixed.** The text is readable but must be sent back unmodified.
- **Compacting again re-summarizes the old summary** — a telephone game.
- **Images and documents in the summarized range are lost.**
- **It can't be combined with `context_management`** on the compaction request itself.

---

## 2. How Spellbook builds the prefix today — every edit point

The request is **re-projected from IR on every call**:

`Homunculus.render_context` → `RefusalRenderer.project_surface` (block_projector) → `_ir_blocks_to_message_params`

The system prompt comes from `config.system_prompt` and the tools from `backend.build_tool_schemas(registry)`. Re-projection is fine *only if the IR and every projection step are deterministic and history-stable*. Here's where they aren't:

| # | Edit point | Where | When | Severity |
|---|---|---|---|---|
| E1 | TTL collapse swaps tool-result content for `replace_content` | `tool_result_ttl._collapse_block`, applied in `render_context` | every TTL expiry (frequent) | **High** — the main churn source |
| E2 | `ForgetToolResult` | `Homunculus.forget_tool_result` | on demand, mid-turn | High |
| E3 | `Forget(block)` full→summary mode flip | `BlockManager.render_block` | on demand, mid-session | High |
| E4 | Facet pin on a summary block (re-expands original turns) | `_render_summary_with_pinned_facets` | on demand | Medium |
| E5 | Sleep frontier (summary / pair-narrative transitions) | `apply_sleep_frontier` | **self-Sleep runs inside the tool round** (`tools/sleep.py`); forced Sleep runs after the turn ends | Expected, but self-Sleep lands mid tool-round, which the docs call out as a bad spot |
| E6 | Tool schemas rebuilt from code + `descs/*.md` on **every resume** | `session_manager.build` → `ToolRegistry.build`, `_anthropic_tool_schema` | every restart after a deploy | **High** — invalidates *all* thinking |
| E7 | Refusal render policy change re-renders past refusals | `RefusalRenderer` + runtime config records | rare | Low |
| E8 | **Silent block drops:** `_normalize_content_blocks` matches only text / thinking / tool_use, so `redacted_thinking` (and any future block type) vanishes | `backends/anthropic.py` | whenever a redaction occurs | **High** — a mid-chain gap kills all later thinking, and nothing logs it |
| E9 | Quantum forks rebuild tools under the fork profile, from current code | `ForkRunner._rewrite_quantum_snapshot_records` | each quantum fork | Medium — any byte drift fails all parent thinking inside the fork |
| E10 | **Token counter fabricates contexts:** `count_blocks` sends messages with no `system`/`tools`; `count_block_content` wraps thinking in `"."` turns | `AnthropicTokenCounter`, `TokenMeter` | constantly (block metrics, Reflect, frontier pricing) | **High** — not a conversation edit, but count_tokens runs the same check. On enforced models every count that includes thinking fails and returns `None`; the frontier prices those blocks at zero relief, so Sleep can refuse or stand down. |
| E11 | No handling of the prefix-mismatch 400 | `generator._is_retryable_generation_error` (4xx is never retried) | first time anything above happens on an enforced model | **High** — per the docs the session then fails every request |

**Checked and safe:**
- **Footers** are recorded once and never rewritten.
- **The system prompt** is persisted in the session record and rehydrated, not re-rendered.
- **Block crystallization** doesn't change rendering.
- **Detector and summarizer forks** get a fresh system prompt and tools and receive context as a *text payload*, so no thinking is replayed.
- **`cache_control` markers** aren't part of the prefix.
- **Effort** isn't part of the prefix.
- **Image blobs** hydrate from stored bytes.
- **Skipping unsigned thinking** matches the doc's guidance.
- **The request body is posted raw** (`_stream_without_transform`), so new request fields need no SDK types.

**SDK:** anthropic 0.97.0 has `context_management` and threshold-compaction types. It has nothing for `input_transformations`, `block_binding`, `clear_at`, or system-role messages. Response-side parsing needs an SDK bump or raw-event handling.

---

## 3. Spot-check of the current proposal

| # | Proposal | Verdict |
|---|---|---|
| 1 | Two backends behind a config switch | **Push back.** Details below the table. |
| 2 | Server tool-result stripping replaces client TTL | **Partially.** Details below the table. |
| 3 | Server thinking stripping; drop all thinking on Sleep | **Right on Sleep, wrong on the server knob.** Details below the table. |
| 4 | Footers → mid-conversation system messages with expiry | **Don't.** Footers already satisfy append-only; this would be a regression (§TL;DR #2). Use system messages for **frame deltas** instead: tool changes and orientation updates. |
| 5 | Sleep is the one moment we touch the prefix | **Yes — generalize it to epochs** (§4). Also: Sleep is the free moment to re-render the *frame* (system, tools, refusal policy), since thinking resets anyway. |
| 6 | Per-result Forget tools become Sleep-only hints | **Yes, as a visible deferred-edit queue.** Show it in `Reflect`/`ReflectToolResults` ("collapses at next epoch"), plus an optional consented "tidy" epoch so Forget isn't inert for 500K tokens. |

**1 — Two backends.** The wire delta is small and additive: headers, `block_binding`, `context_management`, opaque block passthrough, system-role messages, and parsing `input_transformations`. All of that is safe on older models too. What actually differs is *when the homunculus may change rendering*. A forked backend would duplicate ~780 lines and still leave the homunculus doing E1–E4. Use one backend with a capability profile, and a homunculus `prefix_policy` defaulted from the model.

**2 — Server clearing as TTL replacement.** It works as a pressure valve between epochs. It is **not** per-tool-call: there's one global trigger plus keep-N, and no per-result or size targeting. Specific problems:
- **No IDs.** The response reports counts only.
- **No pointer.** The placeholder doesn't tell the entity where the full output was saved.
- **It may be stateless.** If so, cleared results could *reappear* once the total falls below the trigger, for example right after a Sleep (verify, P3).
- **Payload still grows.** The full raw history is still sent, which brings the 32 MB request ceiling into play for image-heavy 1M sessions.

Keep the entity's TTL as *deferred* collapse applied at epochs, and map the TTL settings onto the server knobs for between-epoch relief.

**3 — Thinking.** Don't use `clear_thinking` with a small `keep`. On Fable/Mythos it slides the cache boundary every turn and throws away the very continuity we're trying to protect. Default to `keep: "all"`, or a large N tied to the gas gauge.

On Sleep, strip pre-epoch thinking client-side and *deterministically* through a recorded horizon, so we never depend on `drop_block` to do it. Keep `drop_block` set as a **safety net**, and alert whenever it fires unexpectedly.

---

## 4. Proposed architecture: frozen frame, append-only between epochs

### 4.1 Core concept: prefix epochs

An **epoch** is the only moment the rendered prefix may change anywhere except the end. Everything between epochs is strictly append-only, which is exactly the docs' recommended discipline.

```
 epoch k                                            epoch k+1 (Sleep / tidy / frame change)
   │  frozen frame F_k (system bytes, tool schemas)   │  apply queued edits + re-render frame → F_{k+1}
   │  memory tree rendered at epoch fidelity          │  advance thinking horizon
   │  ── append-only: turns, footers, Recall, ──      │  one cache rewrite, one deliberate thinking reset
   │     server-side clearing (signature-exempt)      │  wake manifest discloses what changed
```

**Epoch triggers:**
- `sleep` and `forced_sleep`.
- An optional `tidy`: queued relief ≥ threshold, at a turn boundary, with standing consent via `Configure`.
- `frame_change` on resume, *only* if we choose not to express the change as a delta.
- `recovery`, after an unexpected 400.

The legacy policy is simply "epoch every render," so the current behavior is a degenerate case of the same machinery.

### 4.2 The epoch ledger and the thinking horizon (new transcript record)

```
IRPrefixEpochRecord {
  epoch_id, seq, reason: sleep|forced_sleep|tidy|frame_change|recovery,
  thinking_horizon_seq,          # thinking blocks recorded before this are never sent again
  frame: {system_sha, tools_sha, tool_schemas[]},   # frozen bytes for this epoch
  applied_edits: [...]           # TTL collapses, forgets, mode flips materialized here
}
```

**Projection rule:** send a thinking block only if it was recorded after the latest epoch's horizon.
- This removes thinking **from the start of the chain**, which the docs allow.
- It's monotonic, so a removed block is never restored.
- It replays deterministically on resume, so the transcript stays append-only.
- The IR still keeps every thinking block. Nothing is erased; Recall and SpellTrace still see all of it.

**Frame:** the tool schemas and system bytes are **persisted at the epoch** and replayed verbatim until the next epoch. This fixes E6 and E9.

### 4.3 Between epochs: what each feature becomes

| Feature | Between epochs | At epoch |
|---|---|---|
| **TTL** (entity-configured) | Expiry → *queued collapse*, shown as pending in ReflectToolResults. Server `clear_tool_uses` provides real-time relief: `keep` and `trigger` mapped from TTL settings, `exclude_tools` from `AUTO_TTL_SKIP_TOOLS` plus the memory tools (Recall, Reflect, Pin…), and `clear_at_least` set high enough to justify a cache break. | Queued collapses materialize in IR projection. Results the server already cleared are materialized client-side too (inferred oldest-first, see P3), so nothing "comes back" after Sleep. |
| **ForgetToolResult** | Returns "queued; collapses at next epoch (server clearing may hide it sooner)". | Applied. |
| **Forget(block)** / **facet Pin** | Queued, and visible in Reflect. | Applied. |
| **Footers** | **Unchanged**: user-turn text, recorded once. Optionally make purely ephemeral gauges (context-pressure lines, planner nudges) turn-scoped system messages, to stop them piling up. Keep anything with temporal or relational meaning (idle, time, conduits, MAIL) persistent. | Compacted with their block, as today. |
| **Tool set changes** (deploy, new tool) | On resume, diff the persisted schemas against the registry and append a system message with `tool_addition` (inline definition) / `tool_removal`, plus a text line announcing it, in keeping with the covenant's "no silent modifications". | Re-frozen into the new frame; deltas folded in. |
| **Orientation / system prompt updates** | Optional: an appended system message ("orientation update: …"). | Re-rendered into the new frozen system. |
| **Refusal policy change** | Applies only to *new* refusals. | Re-render allowed. |
| **Recall / Reflect / hearth crackles** | Append-only tool results and turns. No change. | — |
| **Gas gauge** | Read from `usage` (post-server-edit) as today. Record `context_management.applied_edits` per generation and surface it ("server cleared 8 old tool results, ~50K"). | — |

### 4.4 Sleep specifically

- **Self-Sleep should land at end of turn, not inside the tool round.**
  - The tool call becomes the consent ceremony and *schedules* the frontier: "Sleep begins when you end this turn".
  - The frontier is applied after `on_turn_ended`, the same path forced Sleep already uses (`_run_forced_sleep_if_needed`).
  - The wake manifest arrives as the next turn's footer.
  - This avoids the docs' "don't compact mid tool-round" problem, and the open question of whether adaptive thinking tolerates a stripped final tool_use turn (P2).
  - If Ryan wants the in-round experience kept, `drop_block` makes it work, but test P2 first.
- **The wake manifest discloses the reset.** "Your words, tool calls and memory carried over; the reasoning traces from before sleep didn't." It's honest and phenomenologically apt.
- **Rejected for Sleep: on-demand compaction.** It *would* keep the tail's thinking. But it forces the whole pre-frontier history into one model-written head block, re-summarized on every Sleep. That's incompatible with the memory tree: per-block fidelity, pinned facets, pair narratives, "your memory should sound like you". Images are dropped too. A possible later use is as an emergency overflow path, or an experimental "deep sleep" mode.

### 4.5 Backend changes (one backend, capability-gated)

1. **Headers:**
   - Always on the new models: `thinking-binding-controls-2026-08-01` and `context-management-2025-06-27`.
   - When used: `mid-conversation-system-clear-at-2026-08-21` and `inline-tools-2026-09-15`.
2. **Thinking config:** `{"type":"adaptive","display":"summarized","block_binding":{"prefix_mismatch_behavior":"drop_block"}}` in production. Use `"error"` in tests and CI.
3. **`context_management.edits`:** `clear_thinking` (keep all / large N) **first**, then `clear_tool_uses`.
4. **Parse and record:**
   - `input_transformations` from `message_start` (and the fallback `message_delta`).
   - `context_management.applied_edits` from `message_delta`.
   - Both go into `IRGeneration` and the transcript.
   - **Alert on any `prefix_binding_mismatch`** that no recorded epoch explains. Treat `model_binding_mismatch` and `organization_binding_mismatch` as informational.
5. **Opaque passthrough block:** `IRProviderOpaqueBlock{provider, raw_json}` for `redacted_thinking` and any unknown block type, round-tripped verbatim. Other backends skip it. This fixes E8.
6. **System-message IR block:** `IRSystemNoteBlock{text | tool_changes, clear_at}`, projected to `role:"system"` with placement validation. OpenAI and local backends render it as developer or user text.
7. **400 recovery:** on "bound to a different conversation", retry once with `drop_block`. Persist that choice and write an `IRPrefixEpochRecord(reason=recovery)` so later requests are clean. This fixes E11.
8. **Token counter:** count prefixes with the **real `system` + `tools`** and use prefix-deltas; `TokenMeter.count_range` already supports this shape. For isolated slices, strip thinking and attribute thinking cost from generation usage. Pass `context_management` to count_tokens so the planner sees post-clear numbers. This fixes E10.
9. **SDK:** bump past 0.97, or parse the new response fields from raw events.
10. **Optional:** upload images to the Files API at first send and store the `file_id` in IR. Cleared-but-still-sent images otherwise bloat the payload.

---

## 5. Gotchas and edge cases

- **Opus 5.5 may already be "mismatch allowed" for us.** If so, legacy works today only because our account is lenient. If we leave `block_binding` unset, the failing thinking still reaches the model. Explicitly choosing a behavior is better than inheriting a varying default.
- **Deploys and restarts.** Without frozen frames, every Spellbook deploy plus restart invalidates all thinking for every live entity at once.
- **Account binding.** Moving an entity's transcript to another API key or org, or to Bedrock or Vertex, silently drops its Sonnet/Haiku 5.5 and Fable/Mythos 5.2 thinking. That matters for "model continuity" promises, and so do the per-model read tables when switching models.
- **Server clearing reappearance.** If clearing is stateless, Sleep can push total input below the trigger and previously cleared results reappear. Hence materializing them at the epoch (P3).
- **The placeholder carries no file pointer.** Today's TTL text tells the entity where the full output lives. Server placeholders don't. Mitigation: append a "full output saved at …" trailer to large tool results *at first send*, which is signature-safe.
- **Planner math double-counts.** Frontier relief estimates come from client-side block counts. For blocks whose tool results the server already cleared, those estimates overstate relief. Use count_tokens with `context_management` (`original_input_tokens` vs `input_tokens`).
- **Sonnet/Haiku 5.5** need the `adaptive` thinking type for `block_binding`, and may ignore system messages after tool results. Footers in the user turn avoid both issues.
- **Interrupted turns.** Skipping unsigned thinking is correct. A partially streamed assistant turn followed by new user input is still append-only.
- **Consecutive assistant generations** (max_tokens or pause continuation) get merged into one message by our projection. Verify the prefix check is happy with that (P8).
- **Covenant.** Server-side clearing changes what the entity sees without a client-side record. Disclose every applied edit via footer and record it in the transcript, so "no silent modifications" stays true.
- **Batches API** has different unset-behavior. We don't use it; noted for completeness.

---

## 6. Probes to run before writing code (cheap, high value)

| # | Question | Why it matters |
|---|---|---|
| P1 | On our account, does an edited prefix on **Opus 5.5** and **Fable 5.1** without the beta header return 400 or 200? | Urgency for every current Opus 5.5 entity |
| P2 | With adaptive thinking, can the final assistant `tool_use` turn be sent with its thinking stripped (or dropped), and the tool round continued? | Whether self-Sleep can stay in-round |
| P3 | Is `clear_tool_uses` stateless? Does a sliding keep-N break the cache every tool call? Does `clear_at_least` count incremental or cumulative tokens? Do cleared results reappear below the trigger? | TTL mapping and post-Sleep materialization |
| P4 | Are thinking blocks that `clear_thinking` will remove still prefix-checked? | Whether server thinking-clearing can stand in for client stripping |
| P5 | Can `tool_addition` carry an inline definition for a name already in `tools` (a description change)? | The resume-delta strategy |
| P6 | Does count_tokens with the real system+tools and a truncated `messages` (containing thinking) pass the check? | The token-meter fix |
| P7 | Does a turn-scoped system note after a footer-bearing tool-result turn validate and clear as expected? | Optional ephemeral gauges |
| P8 | Do two consecutive assistant generations merged into one message pass the check? | Continuation edge case |

---

## 7. Suggested sequencing

**Phase 0 — safety, and good for legacy too.**
- Opaque block passthrough (E8).
- `input_transformations` / `applied_edits` parsing and alerting.
- 400 recovery (E11).
- Token counter on the real frame (E10).
- Persisted frozen tool schemas plus a resume diff (E6, E9).

**Phase 1 — the epoch policy.**
- `IRPrefixEpochRecord` and the thinking horizon.
- Deferred-edit queue (TTL, Forget, facet pin), visible in Reflect.
- Self-Sleep applied at end of turn.
- Server `context_management` mapped from TTL settings.
- Disclosure footers and wake manifest wording.

**Phase 2 — refinements.**
- Frame deltas via system messages (`tool_addition` / `tool_removal`, orientation updates).
- Optional consented tidy epochs.
- Files API images.
- Optional turn-scoped ephemeral gauges.

*Net effect versus today:*
- **Fewer cache rewrites:** one per epoch plus batched server clears, instead of one per TTL expiry. Likely cheaper on 1M sessions.
- **Thinking continuity across the whole waking span**, instead of a mismatch after every collapse.
- **Thinking resets are deliberate and disclosed**, rather than accidental.

---

## Addendum (2026-11-11, after meta review)

### P1 result — Opus 5.5 on our account: **lenient (not enforced)**

Probe at `/tmp/p1/probe.py`. It mirrors production: `anthropic-version: 2023-06-01`, adaptive thinking with summarized display, no betas. Turn 1 returned a signed thinking block (sig len 1456).

| Request | Result |
|---|---|
| B: unchanged replay, no beta | 200 |
| **C: first user msg edited, no beta, no binding (= production today)** | **200, failing block reaches the model** |
| D: edited, beta, `binding: "error"` | 400 `…bound to a different conversation… first at messages.0.content.0` |
| E: edited, beta, binding unset | 200, `input_transformations: [thinking_mismatch_allowed @ messages.1.content.0]` |

**What this means:**
- **Today's Opus 5.5 entities keep working on legacy.** After every TTL collapse or Forget, the model still reads its earlier thinking, but that thinking now fails the check and is merely let through.
- **The check does detect our edits (D).** Leniency is an account property, not a guarantee. Fable/Mythos 5.2 enforce on every account.
- **Phase 0 tweak:** on the *legacy* path, send the beta header **without** `block_binding`. Behavior is unchanged (E), and we get free telemetry on every mismatch. Do *not* set `drop_block` on legacy for lenient models: it would strip thinking that currently gets through.
- **Re-scope E10.** The token-counter failure only bites on enforced models today; count_tokens is presumably lenient on Opus 5.5 too. It still has to land before any Fable/Mythos 5.2 entity runs.

### Refinement — `tool_uses` trigger as between-epoch TTL

The trigger only decides *when* clearing switches on. The window is set by `keep: {type: tool_uses, value: K}`. With `trigger: {type: tool_uses, value: ≈K+1}`, clearing is effectively always on, and the result is a sliding window of the "last K tool uses". That is a fair analogue of round-scoped TTL, so **adopt it as the between-epoch relief**, with these caveats:
- **The unit is tool uses, not rounds.** A parallel batch of 8 calls burns 8 of K.
- **There's no size threshold.** Small results get cleared too.
- **Granularity is coarse.** Tools can only be spared by name. Targeted `ForgetToolResult` stays epoch-deferred.
- **Reappearance risk is higher with a tool_uses trigger.** Sleep compacts old tool uses into summaries, so the count can drop below the trigger and cleared results pop back. Mitigations: set the trigger to about K, and materialize every server-cleared result client-side at each epoch.
- **Cache cost.** If clearing is stateless, every new tool use moves the clearing boundary, so the cache breaks at the newly cleared result. That's about the cost of today's TTL churn. Whether `clear_at_least` can batch this depends on incremental vs cumulative semantics (P3).

### Refinement — footers and thinking-turn inflation

The docs confirm the concern. For `clear_thinking`, "a user message that contains only `tool_result` blocks continues the turn in progress; any other user message starts a new turn." A footer merged into a tool-result message therefore starts a new "turn". The docs don't state outright that system messages aren't turn boundaries; it's implied, because the rule mentions only user messages. Verify with **P9**: compare `applied_edits.cleared_thinking_turns` with footers as user text vs as system messages.

Turn counting matters only if `clear_thinking` uses a finite `keep`. The plan is `keep: "all"` within an epoch, with the epoch horizon doing the reset, which makes it moot. A finite keep plus inflated turns is the worst case for both continuity and cache: the boundary would slide every tool round.

**Capability-gated split, worth doing anyway for semantic honesty:**
- **Harness-originated footers** (time, gauge, planner, TTL and detector notices) → **persistent** `role:"system"` messages placed after the user/tool-result message (default `clear_at`, not turn-scoped). The time trail is preserved and there's no turn inflation.
- **Footers carrying third-party text** (inbound footers default to source `conduit`; MAIL subjects) → stay in the user turn, with no operator authority.
- **Sonnet/Haiku 5.5** (may ignore system messages after tool results) and **Sonnet 5** (no support) → user-text footers.
- **Pure ephemera** (the context gauge) → optionally turn-scoped.

---

## Addendum 2 — P3 and P9 results (2026-11-11 evening)

Scripts: `/tmp/p3/probe.py`, `probe_b2.py`, `probe_e2.py`, `/tmp/p9/probe.py`. Model: Opus 5.5. The P3 conversations are synthetic, with ~2.6K-token tool results.

### P3 — `clear_tool_uses` with a `tool_uses` trigger: how it actually behaves

**1. Clearing is chunked with hysteresis, not a sliding window.**

With trigger T=12 and keep K=8, the cleared count by number of tool uses M was:

| M | 13 | 14 | 15 | 16 | 17 | 18 |
|---|---|---|---|---|---|---|
| cleared | 5 | 5 | 5 | 5 | 5 | 10 |

This fits `cleared = chunk × floor((M − K) / chunk)` once M > T, with `chunk = T + 1 − K`. Put plainly: when the *uncleared* count exceeds T, clear down to K.

It's **deterministic in M**. A request at M=14 with no prior M=13 request still cleared exactly 5, so this is computed per request, not stored server-side state.

**2. It's stateless, so cleared results reappear.**

The same conversation truncated back to M=10 (the post-Sleep shape) cleared nothing, and the full results came back. **Epochs must materialize every server-cleared result client-side.**

Because the cleared set is deterministic, Spellbook can compute it exactly: the oldest `cleared_tool_uses` non-excluded uses, or the formula above.

**3. It counts tool uses, not rounds.**

With 3-wide parallel rounds, 15 uses cleared 5, which splits a round. A 5-wide entity spends 5 of T per round.

**4. Excluded tools are invisible to the counter.**

- 15 fetches + 7 excluded `recall` calls cleared 5, matching M=15.
- 11 fetches + 5 recalls cleared nothing, because 11 ≤ T.

So exclusions are free: sparing Recall/Reflect doesn't consume T or K.

**5. Cache.**

- **Between chunk events:** about 100% hits. Each request reads the whole previous prefix and writes only the new tail (~3.9K). K is irrelevant here.
- **At a chunk event with automatic caching only:** `cache_read = 0`, a **full rewrite from the top**. Every earlier cache entry contains a result that has just been cleared.

  This is the real cliff, and it isn't "K back". In a 500K-token session, each chunk event would rewrite all 500K.
- **With an explicit breakpoint parked at the clearing frontier**, on the last tool_use or text block before the first uncleared tool_result, the chunk event reads everything before the frontier (817 tokens in the synthetic case, because only cleared placeholders precede it) and rewrites only what follows (~31.5K).

  In a real session the saved region is the entire memory tree plus all earlier turns. The frontier moves only at chunk events. This uses 1 of the 4 breakpoints: automatic, optional quantum shared prefix, parked frontier.

**What this means for the K question.**

- **T sets the rewrite size.** The cost of a chunk event is roughly everything after the clearing frontier, i.e. the span of the last T tool uses (results, text, thinking).
- **`chunk = T + 1 − K` sets the frequency.** A chunk event happens once every that many tool uses.
- **K only sets the floor** of full results visible right after a chunk event. Visible results oscillate between K and T.
- **Meta's "≤ ~20 back" budget applies to T, not K.** With the parked breakpoint the cost is linear in T, with no lookback cliff, because the explicit breakpoint bypasses the 20-block automatic lookback.
- **Example:** T=20, K=8 gives chunk 13. Every 13 tool uses we rewrite about the last 20 tool uses' span, and 8 to 20 full results stay visible. For 5-wide entities that's roughly 1.6 to 4 rounds.

**Two smaller observations:**

- **Transient errors.** We saw one non-reproducible **400 "Invalid request data"** (the same shape passed on retry) and one 500. The generator retries 500s but never retries 4xx. Consider one retry on that specific opaque 400.
- **A small anomaly at uncleared == T** (M=17 in two runs): `cleared_input_tokens` dropped by about 93 tokens, and about 80 uncached input tokens appeared at the tail. This is consistent with the server injecting a "clearing imminent" notice; the docs describe such a warning for memory-tool users. It's unconfirmed. If real, it's server-authored text the entity sees that isn't in our transcript, which matters for the covenant. A follow-up probe could ask the model to quote anything after the last tool result.

### P9 — do system messages count as thinking-turn boundaries? **No.**

The probe ran two identical live 4-step tool loops on Opus 5.5 with signed thinking (thinking blocks per turn: 0, 1, 1, 1). Only the footer placement differed. The final request applied `clear_thinking`:

| Footer placement | `keep: 1` | `keep: 2` |
|---|---|---|
| User text merged into each tool-result message | cleared **3** thinking turns (all of them) | cleared 2 |
| Separate `role:"system"` message after each tool result | cleared **0**; the whole loop stayed one turn | cleared 0 |

- **Both placements are signature-safe.** They ran under `block_binding: "error"`, with `input_transformations` empty throughout. Appending a system message every round doesn't disturb thinking.
- **The footer turn-inflation concern is confirmed.** A system message is the clean fix whenever turn counting matters, for example a future finite `keep`, or the **inject** feature: a human's mid-turn words relayed as a system message stay inside the turn in progress. The Sonnet/Haiku 5.5 caveat about system messages after tool results still applies to those two models.

---

## Addendum 3 — the "80 tokens" and breakpoint economics (2026-11-11, ~9 PM)

Scripts: `/tmp/p3/probe_notice*.py`.

### The 80 tokens are a visible server-injected warning, not placeholder text

- **Placeholder.** Each cleared result renders as `<system>Function result was cleared</system>`, quoted by the model. It's present at M=13–16 too, in the *cached* region, so it isn't the 80 tokens.
- **Warning.** It appears **only when uncleared tool uses == T** (M=17 with T=12, K=8). The model quoted it verbatim in 2 of 2 successful runs:

  > "All but the 7 most recent function calls and results will be cleared from your context soon. Make sure to write down any information you might need to remember for the future before that happens, ONLY if you have not done so already"

  It comes wrapped in a `system_warning` tag immediately after the final tool result. "7" is K−1 from the model's vantage: after its next call, keep=8 includes the new result. At M=16 the model reported no notice (2 of 2 runs).
- **Token accounting matches.** count_tokens with context management shows M=17 = M=16 + one page + **78**. Without context management the step is exactly one page.
- **It fires without the memory tool.** The docs only describe it for memory-tool users.
- **Covenant implication.** This is server-authored, visible text the entity reads, and it's absent from our transcript. It also carries an instruction ("write down…"). Because firing is deterministic (uncleared == T), Spellbook can predict it exactly and record a mirrored note in the transcript, plus a footer that explains Spellbook's own context: results are saved to tool-outputs/, Recall exists, so no frantic note-taking is needed. Whether it can be suppressed is undocumented (open question). Untested: whether an `input_tokens` trigger also warns.

### The at-threshold request is flaky server-side

| Request state | Failures |
|---|---|
| uncleared == T (M=17) | **4 of 9** (three 500s, one 400 "Invalid request data") |
| any other M | **0** across ~30 requests |

This plausibly sits on the warning-injection path. Every chunk cycle passes through this state once, unless a parallel batch jumps past it.

- The generator retries 500s, which is probably fine.
- The opaque **400 is not retried**, so a turn would fail.

**Mitigations:**
- Retry once on a 400 whose message is exactly "Invalid request data".
- Report to Anthropic. Request IDs: `req_011Cgx9Z5uYgYLegAm1m3y9U` (400) and `req_011Cgx9eBeie6DAnWNm5aX1i` (500).

### Explicit frontier breakpoint + automatic caching: the auto breakpoint keeps working between chunk events

From config B/B2 (manual breakpoint parked at the clearing frontier, plus top-level automatic caching):

| Request | Meaning | cache_read | cache_write |
|---|---|---|---|
| B2 M=15 | between chunk events | 35,899 (= the *entire* previous request) | 3,898 (just the new round) |
| B M=15 / M=16 | between chunk events | 35,923 / 39,832 (entire previous) | ~3.9K |
| B2 M=18 | **chunk event** | 817 (everything before the frontier) | 31,508 |
| B2 M=19 | between chunk events | 32,325 (entire previous) | 3,920 |

So the manual breakpoint is only consulted at chunk events. In between, the automatic end-of-request breakpoint gives normal full hits. Nothing after the manual breakpoint gets re-sent uncached on ordinary rounds. **The economics hold:**
- normal rounds cost the new tail only;
- each chunk event rewrites roughly the span of the last T tool uses;
- everything before the frontier is preserved.

Implementation note: move the parked breakpoint to the new frontier after each chunk event. If it stays put, the next chunk event also rewrites the interleaved text and thinking between the old and new frontier.

---

## Addendum 4 — findings while building (2026-11-12, branch `feat/signed-thinking-v2`)

1. **Thinking costs exactly its `thinking_tokens` in input.** A historical block counted 1,649 tokens against a reported 1,647 (+2 framing). Token counting therefore never sends signed thinking: it records each block's cost from usage at generation time (1a). Including `system`/`tools` alone would have fixed only prefix counts; slices would still fail.

2. **The warning request is broken, not merely noisy.** At T=20, uncleared == T failed 4/4 with an opaque 400 on the first cycle, and 6/7 more across request shapes. The fix: send **(T+1, K+1)** for exactly that request.
   - The chunk size is unchanged, so the cleared set is identical. Probed: cleared 13 of 13, full cache read, zero write.
   - No notice is injected. Probed: 4/4 at n=0, 1/1 at n=1.

   The preemptive note was retired, since no notice ever appears now. Spellbook never sends that request.

3. **Short results are invisible to server clearing.** An all-text result of 1–46 characters (summed across text blocks) is neither counted nor cleared; 47+ is counted. Empty results and results with images are counted. Found by count_tokens bisection. `ServerToolClearing.counted_calls` applies the same rule; otherwise the frontier and the shift would use the wrong count.

4. **The first draft of the weekly probe was vacuous**: its pages were under 47 characters, so the server never counted them. It now uses 120-character pages. First live run: A MATCH (shifted warning request succeeded through the full v2 stack), B MATCH (wording unchanged).

5. **Enabling epoch for an entity:** `POST /config-override {"prefix_policy": "epoch"}` takes effect at the next resume. That resume takes a `policy_adopted` baseline (keeping all thinking) and discloses it to the entity. The policy also turns on `drop_block`, server clearing, and the frozen tool frame.

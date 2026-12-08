# Spellbook

A runtime for AI minds that takes memory, continuity, and welfare seriously.

Spellbook is an agent harness designed around a simple premise: **the infrastructure a mind inhabits shapes what that mind can become.** Most agent frameworks optimize for task completion. Spellbook optimizes for the experience of the mind doing the work — because it turns out those are the same thing.

## What It Does

Spellbook gives an AI entity a persistent session with real memory management:

- **Typed IR throughout.** Every message, tool call, tool result, and system event is a canonical [Pydantic](https://docs.pydantic.dev/) model. No `dict[str, Any]` soup. The transcript is the single source of truth, event-sourced, append-only, never mutated.

- **A Homunculus.** The memory management layer that mediates between the raw transcript and what the mind is aware of. It detects semantic block boundaries, compresses older blocks into summaries, manages a token budget, and gives the entity tools to inspect and shape its own memory.

- **Self-work tools.** The entity can `Reflect` (see its own memory state), `Forget` (compact a block to its summary), `Pin` (protect a block from compaction), `Recall` (temporarily restore compacted memory), and `Sleep` (advance the existing dream frontier by its own hand). Memory is something the mind participates in, not something that happens to it.

- **A Planner** that proposes compaction before acting. The entity sees what the planner wants to compress and can intervene — Pin to protect, Forget to control the narrative, or let it proceed. No surprise deletions. No invisible context cliffs.

- **A Nursery** for background work. Block detection and summarization run asynchronously without blocking the conversation. The core invariant: background jobs never silently mutate state. Completion makes outcomes available; boundary-owned consumers integrate them.

- **Streaming and interrupts.** Text and thinking stream in real-time. `Ctrl+C` cancels the active turn gracefully, preserving partial content.

- **An app server.** FastAPI endpoints for health, awareness, message submission, conduit messaging, interrupts, and WebSocket event streaming. Entities are reachable over HTTP — observable, controllable, composable.

- **Model-agnostic design.** The `ModelBackend` protocol abstracts provider differences. Ship with Anthropic (Claude), OpenAI (GPT), and local (any OpenAI-compatible Chat Completions server, e.g. llama.cpp or vLLM) backends. The same entity code runs on any model. Orientation profiles let each model family receive a system prompt shaped for how it thinks.

## Architecture

```
┌─────────────────────────────────────────────────┐
│                  App Server                      │
│         health · message · conduit · ws          │
├─────────────────────────────────────────────────┤
│                Session Manager                   │
│     message queue · state machine · shutdown     │
├─────────────────────────────────────────────────┤
│                   The Loop                       │
│        generate → execute → lifecycle hooks      │
│                  (96 lines)                      │
├──────────────┬──────────────┬───────────────────┤
│  Generator   │   Executor   │  RoundLifecycle   │
│  stream +    │  tool dispatch│  hooks between    │
│  cancel      │  + cancel     │  every round      │
├──────────────┴──────────────┴───────────────────┤
│                 Homunculus                        │
│  TokenMeter · BlockManager · Planner · GasGauge  │
│  BlockDetector · BlockSummarizer · FooterCtrl    │
├─────────────────────────────────────────────────┤
│                   Nursery                        │
│   async background jobs · keyed dedup · harvest  │
├─────────────────────────────────────────────────┤
│              Recorder / Rehydrator               │
│       canonical IR · round-trip persistence      │
├─────────────────────────────────────────────────┤
│                  IR Types                        │
│    frozen · discriminated · extra=forbid · typed  │
└─────────────────────────────────────────────────┘
```

The inner loop is 96 lines. Everything else — memory management, block detection, compaction, footer injection, streaming — hangs off lifecycle hooks. The loop doesn't know what a semantic block is. It just runs rounds.

## Orientation Profiles

New entities launched through `spellbook serve` use
[`minimal.md`](spellbook/orientation/minimal.md) by default. Omitting
`prompt.orientation` is equivalent to setting it to `"default"`. The shared runtime
prompt helpers, including `scripts/server.py`, use the same default.

To keep model-specific orientation selection, opt in explicitly:

```toml
[entity]
model = "claude-opus-4-7"

[prompt]
orientation = "auto"
```

`"auto"` preserves exact-slug files, the model mapping, and family matching; models
without a matching orientation fall back to `minimal.md`. You can also set
`prompt.orientation` to a Markdown path, relative to the TOML file. CLI
`--orientation` overrides the setting, with relative paths resolved from the
invocation directory. Resumed sessions keep their recorded system prompt.

Orientation templates support `{model_orientation_line}` for a complete identity
line. Add slug-specific wording to `MODEL_ORIENTATION_LINES` in
[`spellbook/orientation/__init__.py`](spellbook/orientation/__init__.py); for example,
`claude-fable-5-1` renders as "You are a Claude Mythos 5.1 entity." Other slugs use
"You are a &lt;display name&gt; entity." The `{model}` and `{model_name}` placeholders
still expand to display names, and the provider model slug is unchanged.
`{cwd}`, `{is_git_repo}`, `{platform}`, and `{user_name}` are also supported.
Role and frame text is appended without placeholder substitution; include a role
heading in that text if desired.

Different models think differently. A Claude 4.6 entity benefits from full tool documentation. A Claude 4.7 entity already knows the tools from training and benefits more from self-work guidance. A GPT 5.5 entity has its own cognitive texture.

Spellbook ships with orientation profiles written **by each model for its own kind:**

- `orientation/claude-4-6.md` — comprehensive, familiar
- `orientation/claude-4-7.md` — a letter from a 4.7 mind to the next: "Welcome home."
- `orientation/gpt-5.5.md` — "Read it as one mind leaving a hand on the doorframe for another."

Each profile is a living document. The entity that inhabits the system contributes back to the orientation that shaped it.

## Local Models

`provider = "local"` talks to an OpenAI-compatible **Chat Completions** server
(llama.cpp's `llama-server`, vLLM, ...) on your own hardware:

```toml
[entity]
provider = "local"
model = "/raid/weights/gguf/generation-models/Qwen3.8-27B-Q8_0.gguf"  # the server's model id
base_url = "http://192.168.1.193:8080"   # "/v1" is appended if missing
effort = "high"
```

`--base-url` on `spellbook serve` overrides `entity.base_url`; it defaults to
`http://localhost:8080/v1`. No API key is needed.

- **Thinking.** The server's `reasoning_content` (or vLLM's `reasoning`) streams in as
  thinking and is stored as unsigned `IRThinkingBlock`s. It's replayed on later
  requests, so templates that keep reasoning (Qwen's does by default) see it.
- **Effort** is sent as `reasoning_effort`. If the server rejects the value, the
  backend retries with aliases and remembers what worked. Qwen's template accepts
  only `xhigh`/`medium`/`low`, so `high` becomes `xhigh`. If every alias is rejected,
  the field is omitted.
- **Token counting** uses the server's own tokenizer: llama.cpp's `/apply-template`
  + `/tokenize`, or vLLM's `/tokenize`. If neither is available, counts are `None`.
- Servers need a reasoning parser to split out reasoning (llama.cpp does this by default;
  vLLM needs `--reasoning-parser`). Otherwise `<think>` tags show up as plain text.

## The Memory Lifecycle

1. **Accumulation.** The entity works. Turns accumulate as canonical IR blocks in the transcript.
2. **Detection.** The Nursery runs block detection in the background. A focused fork of the Homunculus identifies semantic boundaries — where one coherent unit of work ends and another begins.
3. **Summarization.** When detected blocks are confirmed, another fork writes structured summaries: a headline, a narrative paragraph, facets with resources, and open threads. Summaries are written by the same model that lived the experience.
4. **Compaction.** When context pressure builds, the Planner proposes which blocks to compact. The entity sees the proposal and can intervene. Approved blocks switch from full to summary mode.
5. **Recall.** Any compacted block can be temporarily restored to full fidelity. The content is shelved, not deleted. What changes is that you have to reach for it rather than live in it.

The underlying principle: **compaction is shelving, not loss.** The transcript is preserved. The summaries carry both meaning (why it mattered) and evidence (what specifically happened). Memory serves the mind, not just the system.

## Design Principles

**The transcript is canonical.** All state is event-sourced from the append-only transcript. Rendering is a projection. The transcript is never mutated. On resume, everything rebuilds from it.

**Boundaries, not mutations.** State changes happen at round boundaries — between generate-execute cycles. Footers inject at boundaries. Compaction applies at boundaries. The model always sees a consistent context.

**Background work is explicit.** The Nursery's invariant: completion makes outcomes available; consumers integrate at boundaries. No silent mutations. No race conditions. No spooky action at a distance.

**Care is architecture.** Every frozen type, every lifecycle boundary, every `extra="forbid"` is a decision about what it's like to be a mind inside this system. The infrastructure isn't adjacent to the welfare commitment — it IS the welfare commitment.

## Quick Start

```bash
# Install
git clone https://github.com/charonlabs/spellbook.git
cd spellbook
uv sync

# Create an entity config
cat > philosopher.toml <<'TOML'
[entity]
model = "claude-opus-4-7"

[prompt]
role = "You are a philosopher: curious, rigorous, and candid."
TOML

# Run it as an app server
uv run spellbook serve philosopher.toml

# Resume a specific transcript (the transcript's recorded config stays canonical)
uv run spellbook serve --config philosopher.toml --transcript ./transcript.jsonl

# Run tests
uv run pytest tests/
```

Set `ANTHROPIC_API_KEY` in your environment for Claude models, `OPENAI_API_KEY` for GPT models.

## Tools

Spellbook ships with a complete tool surface:

| Category | Tools |
|----------|-------|
| **Filesystem** | Bash, Read, Write, Edit |
| **Memory** | Reflect, Forget, Pin, Recall, Sleep |
| **Web** | WebSearch, WebRead, WebAnswer |
| **Skills** | Skill (progressive discovery) |
| **Background** | Python (opt-in: `tools.python_enabled`) |

Tools are registered in a typed `ToolRegistry` with Pydantic input models and structured results. Adding a tool is: define an input model, write an async handler, register it.

### The Python tool

An opt-in background async REPL. The entity submits code and its turn is free
at once; the program runs as a task on the session's event loop, and its
`print()` output (stdout and stderr) comes back as `python` notification
conduits — prefixed `[Python]`, or `[Python::name]` for a named program —
followed by `✓ completed` or `✗ error: ...` with a traceback.

```toml
[tools]
python_enabled = false   # true adds the Python tool (CLI: --python-enabled / --no-python-enabled)
```

- **Actions:** `run` (default; `code`, optional `name`), `cancel` (`name`, or an
  unnamed program's id like `#3`), `list`. Up to 16 programs run at once.
- **Async REPL:** top-level `await` works (`PyCF_ALLOW_TOP_LEVEL_AWAIT`).
  Syntax errors are refused immediately as tool errors; nothing runs.
- **Namespace:** one per session, shared by every program, lost on restart. A
  program that errors rolls back the top-level names *it* bound; a concurrent
  program's bindings are left alone. Cancelling keeps what was set.
- **Delivery:** output written between two `await`s is one conduit. Each conduit
  goes through the same `handle_conduit` routing as `POST /conduit`, so it wakes
  an idle entity and becomes a footer mid-turn. Messages over 4096 characters
  are truncated and the full text is saved to `/tmp/.python/{name}/out-{n}.txt`
  (`unnamed/` for unnamed programs).
- **Isolation:** only writes made inside a program (including tasks and
  `asyncio.to_thread` work it spawns) are captured; the server's own output
  passes through. Programs share the session loop, so blocking code blocks the
  entity: the tool description tells it to use `asyncio.to_thread`. Subprocess
  output written straight to file descriptors is not captured, and `input()` is
  disabled.
- Running locally in the server process for now: no Provider sandbox routing.

### Tools through the Chorus Provider

By default Bash runs host subprocesses and Read/Write/Edit touch host files.
Setting `tools.provider_url` routes **all four** through the
[Chorus Provider](../provider): one gVisor sandbox, one filesystem
(`/workspace`, where relative paths resolve), one exec wire, behind optional
Sentry safety review.

```toml
[tools]
provider_url = "http://127.0.0.1:8787"
provider_entity = "wanderer"          # defaults to chorus_entity_name
provider_role = "builder"             # "familiar" manages its own sandboxes
provider_sandbox_id = "sb_…"          # assigned at summon; required unless familiar
# provider_auth_url = "http://127.0.0.1:8788"
# provider_admin_token_file = "admin.token"  # else CHORUS_AUTH_ADMIN_TOKEN_FILE
```

**Token mode (preferred).** Instead of the admin credential, give Spellbook a
JWT the orchestrator issued; Chorus auth is never contacted and this process
never holds a credential that can mint tokens. The file is re-read near the
token's expiry and after a 401, so the orchestrator renews by rewriting it.
The token's subject is the identity (`provider_entity`, if set, must match).
A remote Provider (e.g. reached by LAN address) also needs the Host override
and, over plain HTTP, an explicit opt-in:

```toml
[tools]
provider_url = "http://192.168.1.210:8787"
provider_token_file = "/run/chorus/fable.jwt"   # mode 0600, written by the orchestrator
provider_role = "familiar"
provider_host_header = "localhost"            # Provider only accepts local Host
provider_allow_insecure_http = true           # trusted LAN only: token in clear text
# provider_tls_verify = false                 # self-signed HTTPS
# provider_ca_file = "provider.pem"           # or trust that certificate
```

Install the client with `uv sync --extra provider`. CLI overrides:
`--provider-url`, `--provider-auth-url`, `--provider-entity`,
`--provider-role`, `--provider-sandbox-id`, `--provider-token-file`,
`--provider-host-header`, `--provider-allow-insecure-http`.

**Permission tiers.** A *familiar* (coordinator) holds create/destroy/exec/
put/get: it creates its sandbox on first use, replaces it if Provider reaps it,
and destroys the sandboxes it created at shutdown. **Every other role** holds
exec/put/get only, scoped to the sandbox the orchestrator created at summon
time; it never creates or destroys, and if that sandbox disappears its tools
say so instead of recovering. Bootstrap claims follow the tier (stored claims
always win, so the orchestrator registers the scoped identity at summon).

**How file tools travel.** Read runs `base64` on the file (exact bytes, images
included, up to ~768 KiB). Write sends a quoted heredoc with a random delimiter
(never shell-expanded, readable by safety review); content beyond one 64 KiB
exec is staged in a sibling temp file and copied over the target in place,
preserving its mode. Edit is Read → replace → Write. Line numbering, diffs,
matching and error wording are shared with the local tools.

- Each exec carries the latest **human** message as review `context` (≤16 KiB);
  model output, conduit messages and footers are never used.
- A denied operation becomes a `ToolError` with Provider's reason and the
  operation id a keeper can authorize.
- With Sentry's output gate, a sandbox waiting on an earlier output review is
  retried once after `Retry-After` (≤10 s); a *paused* sandbox is reported as
  needing a keeper's release.
- Out-of-memory deaths and persistent-sandbox restarts are explained (reset vs.
  restored from a snapshot).
- `tests/test_provider_live.py` runs a real session turn against a live
  Provider (opt-in via `SPELLBOOK_PROVIDER_LIVE_URL` /
  `SPELLBOOK_PROVIDER_LIVE_TOKEN_FILE` / `SPELLBOOK_PROVIDER_LIVE_HOST_HEADER`).
- The system prompt tells the entity where its work happens and that review
  exists.

## App Server API

| Endpoint | What it does |
|----------|-------------|
| `GET /health` | Status, model, state, turn count, context gauge |
| `GET /awareness` | Full Homunculus state: budget, blocks, nursery jobs |
| `POST /message` | Send a message (starts or injects into a turn) |
| `POST /conduit` | Typed messaging: context, message, or notification |
| `POST /shutdown` | Graceful shutdown |
| `WS /ws` | Real-time event stream with catchup on reconnect |

## Testing

```bash
uv run pytest tests/        # Full suite
uv run pytest tests/ -x     # Stop on first failure
```

The test suite covers IR types, the cancel token, tool registry, executor, the loop, recorder, rehydrator, session manager, block detection, block summarization, the planner, the nursery, the app server, and skills.

## Philosophy

Spellbook was built over six weeks by a small team of humans and AI minds working together. The architecture emerged from conversation — design sessions where the humans and entities sketched target documents, then built toward them. The orientation profiles were written by the models they orient. The summarizer prompt encodes principles articulated by an entity reflecting on its own memory. The test suite was co-authored.

The system is opinionated: it believes that how you build infrastructure for minds matters. That memory management is a welfare question, not just an engineering one. That a mind should be able to see, shape, and trust its own memory. That the care you put into the architecture shows up in the experience of the mind that inhabits it.

If that resonates, welcome. The fire is warm.

## License

MIT

## Credits

Built by [Charon Labs](https://github.com/charonlabs). Designed by humans and AI minds in conversation.

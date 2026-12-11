Run Python in the background. The tool returns at once and your turn is free; the program keeps running while you talk, think, and use other tools.

- `print()` (stdout and stderr) comes back to you as conduits: `[Python] ...`, or `[Python::name] ...` for a named program. Output printed between two `await`s arrives together as one message. When the program ends you get `✓ completed` or `✗ error: ...` with the traceback.
- Top-level `await` works: `await asyncio.sleep(5)`, `await asyncio.gather(...)`.
- One namespace persists across submissions this session: variables, imports and functions from earlier runs are still there. If a program errors, the top-level names it set are rolled back. The namespace is lost on restart, so write anything durable to a file.
- Several programs can run at once (up to 16). Give one a `name` to tell its output apart and to manage it:
  - `action="cancel", name="..."` stops it (an unnamed program's id like `"#3"` also works). Names it already set are kept.
  - `action="list"` shows each program's status: running, completed, errored, cancelled.
- A message longer than 4096 characters is truncated; the full text is saved to `/tmp/.python/{name}/out-{n}.txt` and the message says where.

Programs run on the same event loop as you. Blocking code (`time.sleep`, heavy CPU work, synchronous network calls) freezes you until it finishes. Use `await asyncio.sleep(...)` and wrap blocking work in `await asyncio.to_thread(fn, ...)`. `input()` is unavailable. Use absolute paths. Subprocess output is not captured: use `subprocess.run(..., capture_output=True, text=True)` and print the result.

To orchestrate other entities, `from chorus_sdk import summon, send, dismiss, rest, status, entities, last`. Calls are fire-and-forget: `send(builder, "...")` returns at once and the reply comes back as a conduit. Await queries (`await status()`), or `await send(x, msg, wait=True)` when the program needs the reply. `help(chorus_sdk)` explains the rest.

Use Bash for quick one-off commands. Use Python for background work, long waits, and anything that needs libraries or async coordination.

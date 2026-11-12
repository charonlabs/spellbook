Show the human something directly in the conversation, instead of telling them where to go look.

Where Circle is the interface, it renders the thing: in a side panel (`file`, `url`, `terminal`) or inline in the chat (`diff`, `image`, `component`). Other surfaces (terminal UI, iMessage, MAIL) get a short text version. Your own result is that same short line, so showing something large costs you almost no context. Show is for the human's eyes. To read something yourself, use Read or Bash.

You point at things and the tool resolves them. Don't copy content into Show.

Displays:

- `file`: show a text, code, or markdown file in the side panel. Requires `path`. Optional: `highlight_lines` (1-based line numbers to spotlight), `language` (overrides the syntax highlighting inferred from the extension), `title`. The panel shows the file as it is when you call Show; call it again to refresh.
- `diff`: show a git diff inline. Uses the same targets as `git diff`. Optional: `path` (one file or directory, including a new untracked file; it can be in any repo or worktree, not just yours, and the diff runs in that repo), `ref` (e.g. `HEAD~1`, `main`, `abc123..def456`), `staged`, `title`. With no arguments it shows all uncommitted changes. The tool runs git; never write out before/after text yourself.
- `url`: show a live webpage in the side panel. Requires an http(s) `url`. A localhost URL is rewritten to a host the human's browser can reach, if one is configured. Optional: `title`.
- `terminal`: show the output of an earlier Bash call in the side panel. Requires the `call_id` of that Bash result; unique prefixes are accepted. It works even if that result has since been collapsed or forgotten. It can't reference a Bash call made in the same batch as the Show; call Show in a later step. Optional: `title`.
- `image`: show an image file inline. Requires `path` (png, jpg, gif, webp). Optional: `caption`, `alt`.
- `component`: draw something inline. Give exactly one of `spec` (a registry spec such as `{"kind": "mermaid", ...}`) or `jsx` (rendered in Circle's sandbox), plus a required `text_fallback`: a plain-text version for surfaces that can't render it. Optional: `height` in pixels.

Each display only accepts its own fields; passing a field that belongs to another display is an error.

Not to be confused with Body's `show` action, which writes on the physical screen in the room.

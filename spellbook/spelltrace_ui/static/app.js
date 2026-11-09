"use strict";
// SpellTrace — wire trace UI. Vanilla JS, no build step.

const S = {
  sessions: [],
  sessionId: null,
  calls: [],          // newest first
  callId: null,
  tab: "diff",
  against: null,      // call_id to diff against (null = previous)
  openForkGroups: new Set(),
  sessionsSig: "",
  callsSig: "",
  panelReq: 0,
  fullQuery: "",
  fullFilter: "all",
};

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

async function api(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}

// ---------- formatting ----------
function tok(n) {
  if (n == null) return "–";
  const a = Math.abs(n);
  if (a >= 1e6) return (n / 1e6).toFixed(2) + "M";
  if (a >= 1e4) return (n / 1e3).toFixed(1) + "K";
  if (a >= 1e3) return (n / 1e3).toFixed(2) + "K";
  return String(Math.round(n));
}
const chars = (n, compact = false) =>
  (n >= 1e6 ? (n / 1e6).toFixed(2) + "M" : n >= 1e3 ? (n / 1e3).toFixed(1) + "K" : String(n)) + (compact ? "" : " chars");
const ms = (v) => (v == null ? "–" : v >= 10000 ? (v / 1000).toFixed(1) + "s" : v >= 1000 ? (v / 1000).toFixed(2) + "s" : Math.round(v) + "ms");
function ctxTokens(c) {
  if (c.input_tokens == null) return null;
  return (c.input_tokens || 0) + (c.cache_read_tokens || 0) + (c.cache_write_tokens || 0);
}
function hitRatio(c) {
  const t = ctxTokens(c);
  return t ? (c.cache_read_tokens || 0) / t : null;
}
function clock(iso) {
  if (!iso) return "–";
  const d = new Date(iso);
  return d.toLocaleTimeString([], { hour12: false });
}
function ago(unix) {
  if (!unix) return "";
  const s = Date.now() / 1000 - unix;
  if (s < 60) return Math.round(s) + "s";
  if (s < 3600) return Math.round(s / 60) + "m";
  if (s < 86400) return Math.round(s / 3600) + "h";
  return Math.round(s / 86400) + "d";
}
const shortId = (id) => {
  const m = String(id).match(/^([a-z]+)_([0-9a-f]{6})/);
  return m ? `${m[1]}_${m[2]}` : String(id).slice(0, 18);
};

// ---------- URL state ----------
function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  S.sessionId = p.get("session") || null;
  S.callId = p.get("call") || null;
  S.tab = p.get("tab") || "diff";
}
function writeHash() {
  const p = new URLSearchParams();
  if (S.sessionId) p.set("session", S.sessionId);
  if (S.callId) p.set("call", S.callId);
  if (S.callId && S.tab !== "diff") p.set("tab", S.tab);
  history.replaceState(null, "", "#" + p.toString());
}

// ---------- polling ----------
async function poll() {
  try {
    const sessions = await api("/api/sessions");
    const sig = JSON.stringify(sessions);
    if (sig !== S.sessionsSig) {
      S.sessionsSig = sig;
      S.sessions = sessions;
      if (!S.sessionId || !sessions.some((s) => s.session_id === S.sessionId)) {
        const main = sessions.find((s) => !s.is_fork) || sessions[0];
        if (main) selectSession(main.session_id, false);
      }
      renderSidebar();
    }
    if (S.sessionId) await loadCalls();
    $("#live").className = "live ok";
  } catch (e) {
    $("#live").className = "live err";
    console.error(e);
  }
}
async function pollStatus() {
  try {
    const st = await api("/api/status");
    $("#status").innerHTML =
      `${st.calls} calls · ${st.blobs} blobs<br>` +
      `pool: ${st.pool_exists ? `${st.pool_rows} rows, ${st.pool_unconsumed} unconsumed` : "absent"}` +
      (st.last_error ? `<br><span style="color:var(--red)">${esc(st.last_error)}</span>` : "");
    $("#live").title = `last ingest ${st.last_ingest_at ? ago(st.last_ingest_at) + " ago" : "never"}\n${st.pool_path}`;
  } catch (e) { /* poll() already flags */ }
}

async function loadCalls() {
  const sid = S.sessionId;
  const calls = await api(`/api/sessions/${encodeURIComponent(sid)}/calls`);
  if (sid !== S.sessionId) return;
  const sig = JSON.stringify(calls);
  if (sig === S.callsSig) return;
  const prevTopId = S.calls[0]?.call_id;
  S.callsSig = sig;
  S.calls = calls;
  renderHeader();
  renderChart();
  renderTable();
  // keep the panel live if the selected call settled (pending → ok)
  if (S.callId) {
    const c = calls.find((x) => x.call_id === S.callId);
    if (c && S.tab === "meta") renderPanel();
    else if (c) renderPanelHeader();
  }
  void prevTopId;
}

// ---------- sidebar ----------
function renderSidebar() {
  const byEntity = new Map();
  for (const s of S.sessions) {
    if (!byEntity.has(s.display_entity)) byEntity.set(s.display_entity, []);
    byEntity.get(s.display_entity).push(s);
  }
  let html = "";
  for (const [entity, list] of byEntity) {
    const total = list.reduce((a, s) => a + s.calls, 0);
    html += `<div class="entity"><div class="entity-name"><span>${esc(entity)}</span><span>${total}</span></div>`;
    const mains = list.filter((s) => !s.is_fork);
    const mainIds = new Set(mains.map((s) => s.session_id));
    const forks = list.filter((s) => s.is_fork);
    for (const m of mains) {
      html += sessRow(m, false);
      html += forkGroups(forks.filter((f) => f.parent_session_id === m.session_id), m.session_id);
    }
    const orphans = forks.filter((f) => !mainIds.has(f.parent_session_id));
    if (orphans.length) html += forkGroups(orphans, `${entity}:orphans`);
    html += `</div>`;
  }
  $("#sessions").innerHTML = html || `<div class="empty">No traces yet.<br><br>Run Spellbook with<br><span class="mono">SPELLTRACE=1</span></div>`;
}
function sessRow(s, fork) {
  const label = fork ? shortId(s.session_id) : `main · ${shortId(s.session_id)}`;
  const flags = (s.pending ? ` <span class="chip pending">live</span>` : "") +
    (s.errors ? ` <span class="chip err">${s.errors} err</span>` : "");
  return `<div class="sess ${fork ? "fork" : ""} ${s.session_id === S.sessionId ? "sel" : ""}" data-session="${esc(s.session_id)}" title="${esc(s.session_id)}\n${esc(s.transcript_path || "")}">
    <span class="t">${esc(label)}${flags}</span><span class="n">${s.calls} · ${ago(s.last_at)}</span></div>`;
}
function forkGroups(forks, parentKey) {
  if (!forks.length) return "";
  const byType = new Map();
  for (const f of forks) {
    const t = f.fork_type || f.session_type;
    if (!byType.has(t)) byType.set(t, []);
    byType.get(t).push(f);
  }
  let html = "";
  for (const [type, list] of byType) {
    const key = `${parentKey}:${type}`;
    const open = S.openForkGroups.has(key) || list.some((f) => f.session_id === S.sessionId);
    html += `<div class="forkgroup" data-fg="${esc(key)}"><span class="caret ${open ? "open" : ""}">▸</span><span class="tag ${esc(type)}">${esc(type)}</span><span>${list.length}</span></div>`;
    if (open) html += list.map((f) => sessRow(f, true)).join("");
  }
  return html;
}
$("#sessions").addEventListener("click", (e) => {
  const fg = e.target.closest("[data-fg]");
  if (fg) {
    const k = fg.dataset.fg;
    S.openForkGroups.has(k) ? S.openForkGroups.delete(k) : S.openForkGroups.add(k);
    renderSidebar();
    return;
  }
  const row = e.target.closest("[data-session]");
  if (row) selectSession(row.dataset.session, true);
});
function selectSession(id, user) {
  if (S.sessionId === id && !user) return;
  if (S.sessionId !== id) {
    S.calls = [];
    S.callsSig = "";
    if (user) closePanel(false);
  }
  S.sessionId = id;
  writeHash();
  renderSidebar();
  renderHeader();
  loadCalls();
}

// ---------- header / chart ----------
function currentSession() { return S.sessions.find((s) => s.session_id === S.sessionId); }
function renderHeader() {
  const s = currentSession();
  if (!s) { $("#session-header").innerHTML = ""; return; }
  const last = S.calls[0];
  $("#session-header").innerHTML = `
    <h1>${esc(s.display_entity)}</h1>
    <span class="tag ${esc(s.fork_type || s.session_type)}">${esc(s.fork_type || s.session_type)}</span>
    <span class="mono muted" title="${esc(s.transcript_path || "")}">${esc(s.session_id)}</span>
    <span class="mono muted">${esc(s.model || "")}</span>
    <span class="mono muted">${S.calls.length} calls${last ? ` · ctx ${tok(ctxTokens(last))} · ${last.message_count} msgs` : ""}</span>
    ${s.parent_session_id ? `<button class="linkbtn" data-goto="${esc(s.parent_session_id)}">↑ parent ${esc(shortId(s.parent_session_id))}</button>` : ""}`;
}
$("#session-header").addEventListener("click", (e) => {
  const g = e.target.closest("[data-goto]");
  if (g) selectSession(g.dataset.goto, true);
});

function renderChart() {
  const el = $("#chart");
  const calls = [...S.calls].reverse();
  if (calls.length < 2) { el.innerHTML = ""; el.style.display = calls.length ? "none" : "none"; return; }
  el.style.display = "";
  const W = 1000, H = 76;
  const ctx = calls.map(ctxTokens);
  const max = Math.max(...ctx.filter((v) => v != null), 1);
  const min = Math.min(...ctx.filter((v) => v != null), max);
  const lo = Math.max(0, min - (max - min) * 0.25);
  const x = (i) => (calls.length === 1 ? W / 2 : (i / (calls.length - 1)) * W);
  const y = (v) => H - ((v - lo) / (max - lo || 1)) * (H - 6) - 3;
  const writeMax = Math.max(...calls.map((c) => c.cache_write_tokens || 0), 1);
  const bw = Math.max(1, Math.min(10, (W / calls.length) * 0.6));
  let bars = "", dots = "", pts = [];
  calls.forEach((c, i) => {
    const v = ctx[i];
    if (c.cache_write_tokens) {
      const h = Math.max(1, (c.cache_write_tokens / writeMax) * (H * 0.55));
      bars += `<rect x="${x(i) - bw / 2}" y="${H - h}" width="${bw}" height="${h}" fill="#e0af68" opacity=".55"/>`;
    }
    if (v != null) pts.push(`${x(i)},${y(v)}`);
    const sel = c.call_id === S.callId;
    const color = c.status === "error" ? "#f7768e" : sel ? "#ffffff" : "#7aa2f7";
    if (v != null) dots += `<circle cx="${x(i)}" cy="${y(v)}" r="${sel ? 4 : 2.2}" fill="${color}" vector-effect="non-scaling-stroke"/>`;
  });
  el.innerHTML = `<div class="legend"><span><i style="background:#7aa2f7"></i>context tokens</span><span><i style="background:#e0af68"></i>cache write</span><span>${tok(lo)}–${tok(max)}</span></div>
  <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${bars}
    <polyline points="${pts.join(" ")}" fill="none" stroke="#7aa2f7" stroke-width="1.5" vector-effect="non-scaling-stroke"/>
    ${dots}<rect class="hover" x="0" y="0" width="${W}" height="${H}" fill="transparent"/></svg>`;
  const svg = el.querySelector("svg");
  const pick = (ev) => {
    const r = svg.getBoundingClientRect();
    const i = Math.round(((ev.clientX - r.left) / r.width) * (calls.length - 1));
    return calls[Math.max(0, Math.min(calls.length - 1, i))];
  };
  svg.addEventListener("mousemove", (ev) => {
    const c = pick(ev);
    let tip = el.querySelector(".tip");
    if (!tip) { tip = document.createElement("div"); tip.className = "tip"; el.appendChild(tip); }
    tip.textContent = `#${c.seq} ctx ${tok(ctxTokens(c))} · read ${tok(c.cache_read_tokens)} · write ${tok(c.cache_write_tokens)}`;
    const er = el.getBoundingClientRect();
    tip.style.left = Math.min(ev.clientX - er.left + 10, er.width - 260) + "px";
    tip.style.top = "4px";
  });
  svg.addEventListener("mouseleave", () => el.querySelector(".tip")?.remove());
  svg.addEventListener("click", (ev) => selectCall(pick(ev).call_id));
}

// ---------- table ----------
function eventChips(c, prev) {
  const d = c.diff_summary || {};
  let h = "";
  if (c.status === "pending") h += `<span class="chip pending">pending</span>`;
  if (c.status === "error") h += `<span class="chip err" title="${esc(c.error || "")}">error</span>`;
  if (c.status === "cancelled") h += `<span class="chip retry">cancelled</span>`;
  if (c.attempt > 1) h += `<span class="chip retry">retry ${c.attempt}</span>`;
  if (d.system_changed) h += `<span class="chip sys">system Δ</span>`;
  if (d.tools_changed) h += `<span class="chip sys">tools Δ</span>`;
  if (d.meta_changed) h += `<span class="chip knob">knobs Δ</span>`;
  if (d.compactions) h += `<span class="chip compact">compact ×${d.compactions}</span>`;
  if (d.expansions) h += `<span class="chip expand">expand ×${d.expansions}</span>`;
  if (d.ttl_collapsed) h += `<span class="chip ttl">TTL ×${d.ttl_collapsed}</span>`;
  const f = (d.footers_added || 0) + (d.footers_removed || 0) + (d.footers_changed || 0);
  if (f) h += `<span class="chip footer">footer ±${f}</span>`;
  if (d.blocks_modified) h += `<span class="chip mod">edit ×${d.blocks_modified}</span>`;
  if (d.removed && !d.compactions && !d.expansions) h += `<span class="chip mod">−${d.removed} msg</span>`;
  const hit = hitRatio(c);
  if (prev && hit != null && hit < 0.8) h += `<span class="chip miss">cache miss</span>`;
  if (d.prev_count != null && d.common_prefix < d.prev_count && !d.system_changed && !d.tools_changed)
    h += `<span class="dim" title="first changed message">@#${d.common_prefix}</span>`;
  return h;
}
function renderTable() {
  const t = $("#calls");
  if (!S.calls.length) { t.innerHTML = `<tr><td class="empty">No calls in this session yet.</td></tr>`; return; }
  let html = `<thead><tr><th>#</th><th class="l">time</th><th>turn</th><th>msgs</th><th>context</th><th>Δctx</th>
    <th>cache read</th><th>write</th><th>out</th><th>hit</th><th>latency</th><th>ttft</th><th class="l">stop</th><th class="l">events</th></tr></thead><tbody>`;
  S.calls.forEach((c, i) => {
    const prev = S.calls[i + 1];
    const ctx = ctxTokens(c), pctx = prev ? ctxTokens(prev) : null;
    let dctx = "", dcls = "";
    if (ctx != null && pctx != null) {
      const dv = ctx - pctx;
      dctx = (dv > 0 ? "+" : "") + tok(dv);
      dcls = dv > 0 ? (dv > 20000 || dv > pctx * 0.05 ? "up big" : "up") : dv < 0 ? "down" : "dim";
    }
    const dm = prev ? c.message_count - prev.message_count : null;
    const hit = hitRatio(c);
    const hcls = hit == null ? "" : hit >= 0.95 ? "hit-good" : hit >= 0.8 ? "hit-mid" : "hit-bad";
    html += `<tr class="row ${c.call_id === S.callId ? "sel" : ""}" data-call="${c.call_id}">
      <td>${c.seq}</td><td class="l">${clock(c.started_at)}</td><td class="dim">${c.turn_idx ?? "–"}</td>
      <td>${c.message_count}${dm ? ` <span class="${dm > 0 ? "dim" : "down"}">${dm > 0 ? "+" : ""}${dm}</span>` : ""}</td>
      <td>${tok(ctx)}</td><td class="${dcls}">${dctx}</td>
      <td>${tok(c.cache_read_tokens)}</td><td class="${(c.cache_write_tokens || 0) > 20000 ? "up" : ""}">${tok(c.cache_write_tokens)}</td>
      <td>${tok(c.output_tokens)}</td><td class="${hcls}">${hit == null ? "–" : (hit * 100).toFixed(1) + "%"}</td>
      <td>${ms(c.latency_ms)}</td><td class="dim">${ms(c.first_event_ms)}</td>
      <td class="l stop-${esc(c.stop_reason)}">${esc(c.stop_reason || "")}</td>
      <td class="l">${eventChips(c, prev)}</td></tr>`;
  });
  t.innerHTML = html + "</tbody>";
}
$("#calls").addEventListener("click", (e) => {
  const row = e.target.closest("[data-call]");
  if (row) selectCall(row.dataset.call);
});

// ---------- panel ----------
function selectCall(id) {
  if (S.callId !== id) S.against = null;
  S.callId = id;
  writeHash();
  document.querySelectorAll("#calls tr.sel").forEach((r) => r.classList.remove("sel"));
  document.querySelector(`#calls tr[data-call="${id}"]`)?.classList.add("sel");
  renderChart();
  openPanel();
  renderPanel();
}
function openPanel() {
  $("#app").classList.add("panel-open");
  $("#panel").hidden = false;
  $("#resizer").hidden = false;
}
function closePanel(write = true) {
  S.callId = null;
  $("#app").classList.remove("panel-open");
  $("#panel").hidden = true;
  $("#resizer").hidden = true;
  document.querySelectorAll("#calls tr.sel").forEach((r) => r.classList.remove("sel"));
  if (write) { writeHash(); renderChart(); }
}
function currentCall() { return S.calls.find((c) => c.call_id === S.callId); }

function renderPanelHeader() {
  const c = currentCall();
  if (!c) return;
  $("#panel-header").innerHTML = `
    <div class="ph-top">
      <h2>#${c.seq}</h2>
      <span class="muted mono">turn ${c.turn_idx ?? "–"} · ${clock(c.started_at)} · ${c.message_count} msgs · ctx ${tok(ctxTokens(c))}</span>
      <span class="sp"></span>
      <button class="iconbtn" data-nav="1" title="older (j)">↓</button>
      <button class="iconbtn" data-nav="-1" title="newer (k)">↑</button>
      <a class="iconbtn" href="/api/calls/${c.call_id}/request" title="download the full request JSON">⤓ json</a>
      <button class="iconbtn" data-close title="close (esc)">✕</button>
    </div>
    <div class="tabs">
      ${["diff", "full", "meta"].map((t, i) => `<button class="tab ${S.tab === t ? "on" : ""}" data-tab="${t}" title="${i + 1}">${t}</button>`).join("")}
    </div>`;
}
$("#panel-header").addEventListener("click", (e) => {
  const t = e.target.closest("[data-tab]");
  if (t) { S.tab = t.dataset.tab; writeHash(); renderPanel(); return; }
  if (e.target.closest("[data-close]")) { closePanel(); return; }
  const n = e.target.closest("[data-nav]");
  if (n) navCall(Number(n.dataset.nav));
});
function navCall(step) {
  const i = S.calls.findIndex((c) => c.call_id === S.callId);
  const next = S.calls[i + step];
  if (next) {
    selectCall(next.call_id);
    document.querySelector(`#calls tr[data-call="${next.call_id}"]`)?.scrollIntoView({ block: "nearest" });
  }
}

async function renderPanel() {
  const c = currentCall();
  if (!c) {
    if (S.callId) { // deep link before calls loaded, or call from another session
      try { const cc = await api(`/api/calls/${S.callId}`); if (cc.session_id !== S.sessionId) { selectSession(cc.session_id, false); } } catch { closePanel(); }
    }
    return;
  }
  renderPanelHeader();
  const body = $("#panel-body");
  const req = ++S.panelReq;
  const keepScroll = body.dataset.for === `${c.call_id}:${S.tab}` ? body.scrollTop : 0;
  body.dataset.for = `${c.call_id}:${S.tab}`;
  body.innerHTML = `<div class="loading">loading…</div>`;
  try {
    if (S.tab === "diff") {
      const q = S.against ? `?against=${S.against}` : "";
      const d = await api(`/api/calls/${c.call_id}/diff${q}`);
      if (req !== S.panelReq) return;
      body.innerHTML = renderDiff(d, c);
    } else if (S.tab === "full") {
      const q = S.fullQuery ? `?q=${encodeURIComponent(S.fullQuery)}` : "";
      const f = await api(`/api/calls/${c.call_id}/full${q}`);
      if (req !== S.panelReq) return;
      body.innerHTML = renderFull(f);
      applyFullFilter();
    } else {
      body.innerHTML = renderMeta(c);
    }
    body.scrollTop = keepScroll;
  } catch (e) {
    if (req === S.panelReq) body.innerHTML = `<div class="err-box">${esc(e.message)}</div>`;
  }
}

// ---------- diff rendering ----------
function diffLines(d) {
  if (!d) return "";
  const lines = d.lines.map((l) => {
    const cls = l.startsWith("+") ? "a" : l.startsWith("-") ? "d" : l.startsWith("@@") ? "h" : "c";
    return `<span class="${cls}">${esc(l) || " "}</span>`;
  }).join("");
  return `<pre class="diff">${lines}${d.truncated ? `<span class="h">… diff truncated</span>` : ""}</pre>`;
}
function kindTag(p) {
  return `<span class="k k-${esc(p.kind)}">${esc(p.kind)}</span>`;
}
function partsSummary(view) {
  return view.parts.map((p) => `<span class="tag"><span class="k-${esc(p.kind)}">${esc(p.kind)}</span>${p.label && p.label !== p.kind ? ` ${esc(p.label.slice(0, 70))}` : ""}</span>`).join(" ");
}
function partBlocks(view) {
  return view.parts.map((p) => `<div class="part ${esc(p.kind)}">
      <div class="part-h">${kindTag(p)}${p.label && p.label !== p.kind ? `<span>${esc(p.label)}</span>` : ""}<span class="dim">${chars(p.chars)}</span>${p.cache_control ? `<span class="tag">cache_control</span>` : ""}</div>
      <pre>${esc(p.preview)}</pre></div>`).join("");
}
function messageCard(kind, op, view, extra = "", open = true, idxLabel = null) {
  const id = `m${Math.random().toString(36).slice(2)}`;
  return `<div class="card ${kind}">
    <div class="card-h" data-toggle="${id}"><span class="op">${op}</span>
      <span class="idx">#${idxLabel ?? view.index}</span><span class="role ${esc(view.role)}">${esc(view.role)}</span>
      ${partsSummary(view)}<span class="sp"></span><span class="dim mono">${chars(view.chars, true)}</span>
      <button class="linkbtn" data-fullmsg="${view.hash}" data-target="${id}f" data-off="full text" data-on="${extra ? "show changes" : "truncated"}">full text</button></div>
    <div class="card-b" id="${id}" ${open ? "" : "hidden"}>
      <div id="${id}p">${extra || partBlocks(view)}</div>
      <div id="${id}f" class="fulltext" data-replaces="${id}p" hidden></div></div></div>`;
}
function changeHtml(ch, ev) {
  switch (ch.type) {
    case "ttl_collapse":
      return `<div class="change ttl"><div class="change-h">⏳ TTL collapse · ${esc(ch.tool || "?")} result ${chars(ch.old_chars)} → ${chars(ch.new_chars)}
          <button class="linkbtn" data-fullmsg="${ev.prev_hash}" data-target="o${ev.prev_hash}" data-off="show original" data-on="hide original">show original</button></div>
        <pre>${esc(ch.stub)}</pre><div id="o${ev.prev_hash}" hidden></div></div>`;
    case "footer_added":
      return `<div class="change footer"><div class="change-h">+ footer</div><pre class="diff"><span class="a">${esc(ch.text)}</span></pre></div>`;
    case "footer_removed":
      return `<div class="change footer"><div class="change-h">− footer</div><pre class="diff"><span class="d">${esc(ch.text)}</span></pre></div>`;
    case "footer_changed":
      return `<div class="change footer"><div class="change-h">~ footer</div><pre class="diff"><span class="d">${esc(ch.old)}</span><span class="a">${esc(ch.new)}</span></pre></div>`;
    case "block_modified":
      return `<div class="change block"><div class="change-h">~ ${esc(ch.kind)} · ${esc(ch.label || "")} <span class="dim">${chars(ch.old_chars)} → ${chars(ch.new_chars)}</span></div>${diffLines(ch.diff)}</div>`;
    case "block_added":
    case "block_removed": {
      const add = ch.type === "block_added";
      return `<div class="change block"><div class="change-h">${add ? "+" : "−"} ${esc(ch.part.kind)} · ${esc(ch.part.label || "")} <span class="dim">${chars(ch.part.chars)}</span></div>
        <pre class="diff"><span class="${add ? "a" : "d"}">${esc(ch.part.preview)}</span></pre></div>`;
    }
    case "cache_marker":
      return `<div class="change cache"><div class="change-h">◇ ${esc(ch.detail)} · ${esc(ch.label || "")}</div></div>`;
    case "role_changed":
      return `<div class="change block"><div class="change-h">role ${esc(ch.old)} → ${esc(ch.new)}</div></div>`;
    default:
      return `<div class="change"><pre>${esc(JSON.stringify(ch, null, 2))}</pre></div>`;
  }
}
function eventHtml(ev) {
  if (ev.type === "added") return messageCard("added", "+", ev.message);
  if (ev.type === "removed") return messageCard("removed", "−", ev.message, "", false, ev.prev_index);
  if (ev.type === "modified") {
    const body = ev.changes.map((ch) => changeHtml(ch, ev)).join("");
    const label = ev.prev_index !== ev.index ? `${ev.index} <span class="dim">(was #${ev.prev_index})</span>` : ev.index;
    return messageCard("modified", "~", ev.message, body, true, label);
  }
  if (ev.type === "compaction" || ev.type === "expansion") {
    const comp = ev.type === "compaction";
    const id = `g${Math.random().toString(36).slice(2)}`;
    const title = ev.blocks.map((b) => esc(b.label)).join("<br>") || ev.type;
    const list = (views, cls) => views.map((v) => `<div><span class="${cls}">#${v.index}</span> <span class="role ${esc(v.role)}">${esc(v.role)}</span> ${partsSummary(v)} <span class="dim">${chars(v.chars, true)}</span> <span class="muted">${esc((v.parts[0]?.preview || "").replace(/\s+/g, " ").slice(0, 140))}</span></div>`).join("");
    return `<div class="card ${ev.type}">
      <div class="card-h" data-toggle="${id}"><span class="op">${comp ? "▼" : "▲"}</span>
        <b>${comp ? "Compacted to summary" : "Expanded from summary"}</b>
        <span class="mono muted">${ev.removed.length} msgs (${chars(ev.removed_chars)}) → ${ev.added.length} msgs (${chars(ev.added_chars)})</span></div>
      <div class="card-b" id="${id}">
        <div class="part-h" style="margin-top:6px"><span class="k k-memory">${title}</span></div>
        <h3>removed</h3><div class="minilist">${list(ev.removed, "d")}</div>
        <h3>added</h3>${ev.added.map((v) => messageCard("added", "+", v, "", comp)).join("")}
      </div></div>`;
  }
  return `<pre>${esc(JSON.stringify(ev, null, 2))}</pre>`;
}
function cacheCallout(d, c) {
  const cb = d.cache_break;
  const m = d.messages;
  const rw = `<span class="mono muted"> · read ${tok(c.cache_read_tokens)} · write ${tok(c.cache_write_tokens)} · uncached ${tok(c.input_tokens)}</span>`;
  if (cb.at === "tools") return `<div class="callout bad"><b>Tool definitions changed</b> — the whole prompt-cache prefix is invalid (tools come first).${rw}</div>`;
  if (cb.at === "system") return `<div class="callout bad"><b>System prompt changed</b> — cache invalid from the system prompt onward; every message re-cached.${rw}</div>`;
  if (cb.at === "none") return `<div class="callout good"><b>Pure append</b> — ${m.prev_count === 1 ? "the previous message is" : `all ${m.prev_count} previous messages are`} unchanged; prefix fully cacheable.${rw}</div>`;
  const tail = m.prev_count - cb.message;
  return `<div class="callout warn"><b>Prefix broke at message #${cb.message}</b> of ${m.prev_count} — messages before it are cache-readable; the ${tail} previous message${tail === 1 ? "" : "s"} from #${cb.message} on (plus everything new) must be re-written to cache.${rw}</div>`;
}
function renderDiff(d, c) {
  const compare = compareSelect(c, d.base);
  if (d.first) return compare + `<div class="callout">First traced call in this session — nothing to diff against. See <b>full</b> for the complete request.</div>`;
  if (d.identical) {
    const why = c.attempt > 1 ? ` — retry attempt ${c.attempt}${d.base.status === "error" ? " after #" + d.base.seq + " failed" : ""}` : "";
    return compare + `<div class="callout">Identical request to <b>#${d.base.seq}</b>${why}. Nothing in the wire changed; pick an earlier call above to see what led here.</div>` + cacheCallout(d, c);
  }
  const st = d.messages.stats;
  const chips = [];
  if (st.added) chips.push(`<span class="chip mod">+${st.added} msgs</span>`);
  if (st.removed) chips.push(`<span class="chip err">−${st.removed} msgs</span>`);
  if (st.modified) chips.push(`<span class="chip mod">~${st.modified} modified</span>`);
  if (st.ttl_collapsed) chips.push(`<span class="chip ttl">TTL ×${st.ttl_collapsed}</span>`);
  if (st.compactions) chips.push(`<span class="chip compact">compact ×${st.compactions}</span>`);
  if (st.expansions) chips.push(`<span class="chip expand">expand ×${st.expansions}</span>`);
  const fch = st.footers_added + st.footers_removed + st.footers_changed;
  if (fch) chips.push(`<span class="chip footer">footer +${st.footers_added} −${st.footers_removed} ~${st.footers_changed}</span>`);
  if (d.system) chips.push(`<span class="chip sys">system Δ</span>`);
  if (d.tools) chips.push(`<span class="chip sys">tools Δ</span>`);
  if (Object.keys(d.meta).length) chips.push(`<span class="chip knob">knobs Δ</span>`);
  let html = compare + `<div class="summary">${chips.join("") || `<span class="muted">no changes</span>`}
    <span class="mono dim">${d.messages.prev_count} → ${d.messages.count} msgs</span></div>`;
  html += cacheCallout(d, c);
  if (d.system) html += `<h3>system prompt</h3>${diffLines(d.system)}`;
  if (d.tools) {
    html += `<h3>tools</h3>`;
    if (d.tools.added.length) html += `<div class="change block"><div class="change-h">+ ${d.tools.added.map(esc).join(", ")}</div></div>`;
    if (d.tools.removed.length) html += `<div class="change block"><div class="change-h">− ${d.tools.removed.map(esc).join(", ")}</div></div>`;
    for (const t of d.tools.changed) html += `<div class="change block"><div class="change-h">~ ${esc(t.name)}</div>${diffLines(t.diff)}</div>`;
    if (d.tools.order_changed) html += `<div class="change cache"><div class="change-h">tool order changed</div></div>`;
  }
  const meta = Object.entries(d.meta);
  if (meta.length) {
    html += `<h3>request knobs</h3><div class="meta-grid">` +
      meta.map(([k, [a, b]]) => `<div class="k">${esc(k)}</div><div class="v"><span style="color:var(--red)">${esc(JSON.stringify(a))}</span> → <span style="color:var(--green)">${esc(JSON.stringify(b))}</span></div>`).join("") + `</div>`;
  }
  if (d.messages.hunks.length) {
    html += `<h3>messages</h3>`;
    for (const h of d.messages.hunks) {
      const range = (a, b) => (b - a <= 1 ? `#${a}` : `#${a}–${b - 1}`);
      html += `<div class="hunk"><div class="hunk-h">@@ prev ${h.prev_end > h.prev_start ? range(h.prev_start, h.prev_end) : "∅"} → now ${h.end > h.start ? range(h.start, h.end) : "∅"}</div>`;
      html += h.events.map(eventHtml).join("") + `</div>`;
    }
  }
  return html;
}
function compareSelect(c, base) {
  const older = S.calls.filter((x) => x.pool_id < c.pool_id);
  if (!older.length) return "";
  const opts = older.slice(0, 400).map((x, i) =>
    `<option value="${x.call_id}" ${base && base.call_id === x.call_id ? "selected" : ""}>#${x.seq} · ${clock(x.started_at)}${i === 0 ? " (previous)" : ""}</option>`).join("");
  return `<div class="compare">compare against <select id="against">${opts}</select></div>`;
}
document.addEventListener("change", (e) => {
  if (e.target.id === "against") {
    const prev = S.calls.filter((x) => x.pool_id < currentCall().pool_id)[0];
    S.against = e.target.value === prev?.call_id ? null : e.target.value;
    renderPanel();
  }
  if (e.target.id === "fullfilter") { S.fullFilter = e.target.value; applyFullFilter(); }
});

// ---------- full view ----------
const COMP_COLORS = {
  system: "#565f89", tools: "#3d59a1", memory: "#bb9af7", dream: "#9d7cd8", user_text: "#7dcfff",
  assistant_text: "#9ece6a", thinking: "#ff9ec7", tool_use: "#2ac3de", tool_result: "#73daca",
  conduit: "#e0af68", footer: "#414868", image: "#ff9e64",
};
function renderFull(f) {
  const total = Object.values(f.composition).reduce((a, b) => a + b, 0) || 1;
  const entries = Object.entries(f.composition).sort((a, b) => b[1] - a[1]);
  const color = (k) => COMP_COLORS[k] || "#737aa2";
  let html = `<h3>context composition <span class="dim" style="text-transform:none;letter-spacing:0">· ${chars(total)} ≈ ${tok(total / 4)} tok (chars/4)</span></h3>
    <div class="compbar">${entries.map(([k, v]) => `<div title="${esc(k)} ${chars(v)}" style="width:${(v / total) * 100}%;background:${color(k)}"></div>`).join("")}</div>
    <div class="complegend">${entries.map(([k, v]) => `<span><i style="background:${color(k)}"></i>${esc(k)} <b>${chars(v)}</b> ${((v / total) * 100).toFixed(1)}%</span>`).join("")}</div>`;
  html += `<h3>request</h3>
    <details><summary>system prompt <span class="dim mono">${chars(f.system.chars)}</span></summary><div class="body"><div class="part"><pre>${esc(f.system.text)}</pre></div></div></details>
    <details><summary>tools <span class="dim mono">${f.tools.length} · ${chars(f.tools.reduce((a, t) => a + t.chars, 0))}</span></summary><div class="body">
      ${f.tools.map((t) => `<details><summary class="mono">${esc(t.name)} <span class="dim">${chars(t.chars)}</span></summary><div class="body part"><pre>${esc(JSON.stringify(t.schema, null, 2))}</pre></div></details>`).join("")}
    </div></details>`;
  html += `<div class="fullbar"><h3 style="margin:0">messages <span class="dim" style="text-transform:none;letter-spacing:0">· ${f.messages.length}</span></h3>
    <input type="search" id="fullq" placeholder="search full text…" value="${esc(S.fullQuery)}">
    ${f.matches ? `<span class="mono muted">${f.matches.length} match${f.matches.length === 1 ? "" : "es"}</span>${f.matches.length ? ` <button class="linkbtn" id="nextmatch">next ↓</button>` : ""}` : ""}
    <select id="fullfilter">
      ${[["all", "all"], ["user", "user"], ["assistant", "assistant"], ["memory", "memory / dream"], ["tool_result", "tool results"], ["tool_use", "tool calls"], ["footer", "with footers"], ["thinking", "thinking"], ["collapsed", "TTL-collapsed"], ["match", "matches only"]]
        .map(([v, l]) => `<option value="${v}" ${S.fullFilter === v ? "selected" : ""}>${l}</option>`).join("")}
    </select></div><div id="msglist">`;
  const matches = new Set(f.matches || []);
  for (const m of f.messages) {
    const kinds = [...new Set(m.parts.map((p) => p.kind))];
    const seg = kinds.includes("memory") || kinds.includes("dream");
    const main = m.parts.find((p) => !["footer"].includes(p.kind)) || m.parts[0];
    const segPart = m.parts.find((p) => p.kind === "memory" || p.kind === "dream");
    const pv = segPart ? segPart.label
      : main ? (main.kind === "tool_use" || main.kind === "tool_result" ? `${main.label} — ` : "") + main.preview.replace(/\s+/g, " ") : "";
    const collapsed = m.parts.some((p) => p.collapsed);
    html += `<div class="msgrow ${seg ? "seg" : ""} ${matches.has(m.index) ? "match" : ""}" data-msg="${m.hash}" data-idx="${m.index}" data-role="${esc(m.role)}" data-kinds="${esc(kinds.join(" "))}${collapsed ? " collapsed" : ""}${matches.has(m.index) ? " match" : ""}">
      <span class="i">${m.index}</span><span class="r ${esc(m.role)}">${m.role === "assistant" ? "A" : m.role === "user" ? "U" : esc(m.role.slice(0, 2))}</span>
      <span class="ks">${kinds.map((k) => `<span class="kdot" title="${esc(k)}" style="background:${color(k === "text" ? m.role + "_text" : k)}"></span>`).join("")}</span>
      <span class="pv">${esc(pv)}</span><span class="c">${chars(m.chars, true)}</span></div>`;
  }
  return html + `</div>`;
}
function applyFullFilter() {
  const f = S.fullFilter;
  document.querySelectorAll("#msglist .msgrow").forEach((r) => {
    let show = true;
    if (f === "user" || f === "assistant") show = r.dataset.role === f;
    else if (f === "memory") show = /\b(memory|dream)\b/.test(r.dataset.kinds);
    else if (f !== "all") show = r.dataset.kinds.split(" ").includes(f);
    r.classList.toggle("hidden", !show);
    const exp = r.nextElementSibling;
    if (exp?.classList.contains("msgexp")) exp.hidden = !show;
  });
}
let fullqTimer = null;
document.addEventListener("input", (e) => {
  if (e.target.id !== "fullq") return;
  clearTimeout(fullqTimer);
  fullqTimer = setTimeout(() => { S.fullQuery = e.target.value.trim(); renderPanel().then(() => $("#fullq")?.focus()); }, 350);
});

// ---------- meta ----------
function renderMeta(c) {
  const hit = hitRatio(c);
  const rows = [
    ["identity", null],
    ["entity", c.display_entity], ["session_id", c.session_id], ["session_type", c.session_type],
    ["fork_type", c.fork_type], ["parent_session_id", c.parent_session_id], ["transcript", c.transcript_path],
    ["call_id", c.call_id], ["pid", c.pid], ["seq / turn / attempt", `${c.seq} / ${c.turn_idx ?? "–"} / ${c.attempt}`],
    ["timing", null],
    ["started", c.started_at], ["completed", c.completed_at], ["latency", ms(c.latency_ms)], ["first event (ttft)", ms(c.first_event_ms)],
    ["tokens", null],
    ["context total", tok(ctxTokens(c))], ["uncached input", c.input_tokens], ["cache read", c.cache_read_tokens],
    ["cache write", c.cache_write_tokens], ["output", c.output_tokens], ["cache hit", hit == null ? "–" : (hit * 100).toFixed(2) + "%"],
    ["request", null],
    ["provider / model", `${c.provider} / ${c.model}`], ["max_output_tokens", c.max_output_tokens],
    ["messages", c.message_count], ["tools", c.tool_count], ["request size", chars(c.request_bytes) + " (raw JSON bytes)"],
    ["request_meta", c.request_meta ? JSON.stringify(c.request_meta, null, 1) : "–"],
    ["response", null],
    ["status", c.status], ["stop_reason", c.stop_reason],
    ["response_meta", c.response_meta ? JSON.stringify(c.response_meta, null, 1) : "–"],
    ["error", c.error],
    ["diff summary", c.diff_summary ? JSON.stringify(c.diff_summary, null, 1) : "–"],
  ];
  let html = "";
  for (const [k, v] of rows) {
    if (v === null && ["identity", "timing", "tokens", "request", "response"].includes(k)) {
      html += (html ? "</div>" : "") + `<h3>${k}</h3><div class="meta-grid">`;
      continue;
    }
    html += `<div class="k">${esc(k)}</div><div class="v">${typeof v === "string" && v.includes("\n") ? `<pre>${esc(v)}</pre>` : esc(v ?? "–")}</div>`;
  }
  return html + "</div>";
}

// ---------- shared click handling in panel ----------
$("#panel-body").addEventListener("click", async (e) => {
  const fm = e.target.closest("[data-fullmsg]");
  if (fm) {
    e.stopPropagation();
    const target = document.getElementById(fm.dataset.target);
    if (!target || fm.dataset.busy) return;
    target.closest(".card-b")?.removeAttribute("hidden");
    // "full text" swaps the truncated preview out in place; "show original" (TTL) has no
    // data-replaces and reveals alongside the stub for comparison.
    const preview = target.dataset.replaces ? document.getElementById(target.dataset.replaces) : null;
    const setOpen = (open) => {
      target.hidden = !open;
      if (preview) preview.hidden = open;
      if (fm.dataset.on) fm.textContent = open ? fm.dataset.on : fm.dataset.off;
    };
    if (target.dataset.loaded === fm.dataset.fullmsg) { setOpen(target.hidden); return; }
    fm.dataset.busy = "1";
    target.innerHTML = `<div class="loading">loading…</div>`;
    setOpen(true);
    try {
      const v = await api(`/api/message/${fm.dataset.fullmsg}`);
      target.dataset.loaded = fm.dataset.fullmsg;
      target.innerHTML = partBlocks(v) + rawToggle(fm.dataset.fullmsg);
    } catch (err) {
      target.innerHTML = `<div class="err-box">${esc(err.message)}</div>`;
    } finally {
      delete fm.dataset.busy;
    }
    return;
  }
  const raw = e.target.closest("[data-raw]");
  if (raw) {
    const box = raw.nextElementSibling;
    if (!box.dataset.loaded) {
      box.innerHTML = `<pre>${esc(JSON.stringify(await api(`/api/blob/${raw.dataset.raw}`), null, 2))}</pre>`;
      box.dataset.loaded = "1";
    }
    box.hidden = !box.hidden;
    return;
  }
  const tg = e.target.closest("[data-toggle]");
  if (tg) {
    const el = document.getElementById(tg.dataset.toggle);
    if (el) el.hidden = !el.hidden;
    return;
  }
  if (e.target.id === "nextmatch") {
    const rows = [...document.querySelectorAll("#msglist .msgrow.match")];
    const body = $("#panel-body");
    const top = body.getBoundingClientRect().top + 40;
    const next = rows.find((r) => r.getBoundingClientRect().top > top + 2) || rows[0];
    next?.scrollIntoView({ block: "start" });
    body.scrollTop -= 40;
    return;
  }
  const row = e.target.closest("[data-msg]");
  if (row) {
    let exp = row.nextElementSibling;
    if (exp?.classList.contains("msgexp")) { exp.remove(); return; }
    exp = document.createElement("div");
    exp.className = "msgexp";
    exp.innerHTML = `<div class="loading">loading…</div>`;
    row.after(exp);
    const v = await api(`/api/message/${row.dataset.msg}`);
    exp.innerHTML = partBlocks(v) + rawToggle(row.dataset.msg);
  }
});
const rawToggle = (h) => `<div style="margin-top:6px"><button class="linkbtn" data-raw="${h}">raw JSON</button><div hidden></div></div>`;

// ---------- resizer ----------
(() => {
  const rz = $("#resizer");
  const saved = localStorage.getItem("spelltrace.panelW");
  if (saved) document.documentElement.style.setProperty("--panel-w", saved);
  rz.addEventListener("mousedown", (e) => {
    e.preventDefault();
    rz.classList.add("drag");
    const move = (ev) => {
      const w = Math.max(360, Math.min(window.innerWidth - 640, window.innerWidth - ev.clientX));
      document.documentElement.style.setProperty("--panel-w", w + "px");
    };
    const up = () => {
      rz.classList.remove("drag");
      localStorage.setItem("spelltrace.panelW", getComputedStyle(document.documentElement).getPropertyValue("--panel-w"));
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
    };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
  });
})();

// ---------- keyboard ----------
document.addEventListener("keydown", (e) => {
  if (e.target.matches("input, select, textarea")) return;
  if (e.key === "Escape" && S.callId) closePanel();
  else if ((e.key === "j" || e.key === "ArrowDown") && S.callId) { e.preventDefault(); navCall(1); }
  else if ((e.key === "k" || e.key === "ArrowUp") && S.callId) { e.preventDefault(); navCall(-1); }
  else if ((e.key === "j" || e.key === "k") && !S.callId && S.calls.length) selectCall(S.calls[0].call_id);
  else if (S.callId && ["1", "2", "3"].includes(e.key)) { S.tab = ["diff", "full", "meta"][Number(e.key) - 1]; writeHash(); renderPanel(); }
});

// ---------- boot ----------
readHash();
(async () => {
  await poll();
  pollStatus();
  if (S.callId) { openPanel(); renderPanel(); }
  setInterval(poll, 2000);
  setInterval(pollStatus, 5000);
})();

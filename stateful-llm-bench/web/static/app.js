const $ = (s, root = document) => root.querySelector(s);
const $$ = (s, root = document) => Array.from(root.querySelectorAll(s));
const fmt = (n, d = 0) => (n == null || Number.isNaN(Number(n))) ? '—' : Number(n).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = n => `${Math.round(n * 100)}%`;
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

const state = {
  overview: null,
  conversations: [],
  conv: null,
  turnIndex: 0,
  playing: false,
  timer: null,
  renderedUpTo: -1,
  speed: 500,
};

async function boot() {
  const [overview, conversations] = await Promise.all([
    fetch('/api/overview').then(r => r.json()),
    fetch('/api/conversations').then(r => r.json()),
  ]);
  state.overview = overview;
  state.conversations = conversations;
  renderOverview();
  renderResultCharts();
  renderBinTable();
  renderDataset();
  populateSelect();
  populateFilters();
  renderConversationTable();
  await loadConversation(121, false);
  wireControls();
}

function renderOverview() {
  const o = state.overview;
  const top = o.top_bin || {};
  const byLen = Object.fromEntries((o.by_length || []).map(x => [x.length, x]));
  const l80 = byLen[80] || {};
  const kpis = [
    { value: `${fmt(top.ratio, 2)}×`, label: 'Latency ratio at the top context bin',
      sub: `stateless ${fmt(top.latency_stateless_ms)} ms vs stateful ${fmt(top.latency_stateful_ms)} ms at ~${fmt(top.context_tokens)} tokens · 95% CI ${fmt(top.ratio_lo, 2)}–${fmt(top.ratio_hi, 2)}`,
      color: 'var(--stateless)' },
    { value: `${fmt(o.prefill_reduction_pct, 1)}%`, label: 'Less prefill work with cache reuse',
      sub: `${fmt(o.mean_prefill_stateless)} → ${fmt(o.mean_prefill_stateful)} tokens freshly prefilled per turn on average`,
      color: 'var(--stateful)' },
    { value: `${fmt(l80.stateless_s, 1)}s → ${fmt(l80.stateful_s, 1)}s`, label: 'Total time for an 80-turn conversation',
      sub: `${fmt(l80.speedup, 2)}× faster with persistent KV-state · mean over conversation sessions`,
      color: 'var(--gold)' },
    { value: `${fmt(o.stateless_cached_tokens)}`, label: 'Cached tokens in the stateless baseline',
      sub: `contamination gate passed · ${fmt(o.paired_turns)} matched pairs · ${fmt(o.raw_rows)} turn records`,
      color: 'var(--accent)' },
  ];
  $('#kpi-grid').innerHTML = kpis.map(k => `
    <div class="kpi" style="--kcolor:${k.color}">
      <div class="kpi-value">${k.value}</div>
      <div class="kpi-label">${k.label}</div>
      <div class="kpi-sub">${k.sub}</div>
    </div>`).join('');
  $('#run-meta').textContent = `Recorded run ${o.run_id} · ${o.backend} · ${o.hw} · ${fmt(o.raw_rows)} turn records (${fmt(o.paired_turns)} matched pairs) · ` +
    `${o.dataset.conversations} conversations · ${fmt(o.dataset.turns)} turns · dataset seed 42`;
  $('#results-sub').textContent =
    `Measured on ${o.backend} (${o.hw}): per-turn latency and freshly prefilled tokens versus context length, ` +
    `with 95% bootstrap confidence intervals clustered by conversation.`;
  $('#run-pill').textContent = `Qwen2.5-1.5B · llama.cpp · ${o.hw}`;
}

function svgEl(host, w, h, inner) {
  host.innerHTML = `<svg viewBox="0 0 ${w} ${h}" role="img">${inner}</svg>`;
}

function niceTicks(max, count = 5) {
  const raw = max / count;
  const mag = Math.pow(10, Math.floor(Math.log10(raw || 1)));
  const step = [1, 2, 2.5, 5, 10].map(x => x * mag).find(x => x >= raw) || raw;
  const out = [];
  for (let v = 0; v <= max + step * 0.01; v += step) out.push(v);
  return out;
}

function axisLeft(ticks, sy, padL, padR, w, fmtTick) {
  return ticks.map(t => {
    const y = sy(t);
    return `<line x1="${padL}" x2="${w - padR}" y1="${y}" y2="${y}" stroke="rgba(148,184,202,.12)"/>` +
      `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="#8fa6b5" font-size="10.5">${fmtTick(t)}</text>`;
  }).join('');
}

function axisBottom(ticks, sx, padL, padB, h, w, fmtTick) {
  return ticks.map(t => {
    const x = sx(t);
    return `<line x1="${x}" x2="${x}" y1="${padB}" y2="${h - 28}" stroke="rgba(148,184,202,.08)"/>` +
      `<text x="${x}" y="${h - 12}" text-anchor="middle" fill="#8fa6b5" font-size="10.5">${fmtTick(t)}</text>`;
  }).join('');
}

function renderResultCharts() {
  const bins = state.overview.summary_bins || [];
  if (!bins.length) return;
  const w = 560, h = 300, padL = 58, padR = 18, padT = 18, padB = 40;
  const xs = bins.map(b => b.ctx_bin);
  const xmax = Math.max(...xs) * 1.06;
  const sx = v => padL + (v / xmax) * (w - padL - padR);

  // 1. latency with CI bands
  {
    const vals = bins.flatMap(b => [b.lat_stateless_hi, b.lat_stateful_hi]);
    const ymax = Math.max(...vals) * 1.08;
    const sy = v => padT + (1 - v / ymax) * (h - padT - padB);
    const yt = niceTicks(ymax, 5), xt = [0, 1000, 2000, 3000, 4000, 5000];
    let s = axisLeft(yt, sy, padL, padR, w, v => fmt(v)) + axisBottom(xt, sx, padL, padB, h, w, v => v ? `${v / 1000}k` : '0');
    for (const [mode, col] of [['stateless', '#ff6b5e'], ['stateful', '#2dd4bf']]) {
      const lo = `lat_${mode}_lo`, hi = `lat_${mode}_hi`, mid = `lat_${mode}`;
      const line = bins.map((b, i) => `${i ? 'L' : 'M'} ${sx(b.ctx_bin).toFixed(1)} ${sy(b[mid]).toFixed(1)}`).join(' ');
      const band = bins.map((b, i) => `${i ? 'L' : 'M'} ${sx(b.ctx_bin).toFixed(1)} ${sy(b[hi]).toFixed(1)}`).join(' ') +
        ' ' + [...bins].reverse().map(b => `L ${sx(b.ctx_bin).toFixed(1)} ${sy(b[lo]).toFixed(1)}`).join(' ') + ' Z';
      s += `<path d="${band}" fill="${col}" opacity=".13"/>`;
      s += `<path d="${line}" fill="none" stroke="${col}" stroke-width="2.4" stroke-linejoin="round"/>`;
      s += bins.map(b => `<circle cx="${sx(b.ctx_bin).toFixed(1)}" cy="${sy(b[mid]).toFixed(1)}" r="3.2" fill="${col}"><title>${mode} · ${fmt(b.ctx_bin)} tok: ${fmt(b[mid], 1)} ms (95% CI ${fmt(b[lo], 1)}–${fmt(b[hi], 1)})</title></circle>`).join('');
    }
    s += `<text x="${w / 2}" y="${h - 1}" text-anchor="middle" fill="#647b89" font-size="10.5">Context length (tokens)</text>`;
    s += `<text x="14" y="${h / 2}" transform="rotate(-90 14 ${h / 2})" text-anchor="middle" fill="#647b89" font-size="10.5">Per-turn latency (ms)</text>`;
    svgEl($('#chart-latency-ctx'), w, h, s);
  }

  // 2. prefill work
  {
    const ymax = Math.max(...bins.map(b => Math.max(b.prefill_stateless, b.prefill_stateful))) * 1.08;
    const sy = v => padT + (1 - v / ymax) * (h - padT - padB);
    const yt = niceTicks(ymax, 5), xt = [0, 1000, 2000, 3000, 4000, 5000];
    let s = axisLeft(yt, sy, padL, padR, w, v => fmt(v)) + axisBottom(xt, sx, padL, padB, h, w, v => v ? `${v / 1000}k` : '0');
    s += `<line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(Math.min(xmax, ymax))}" y2="${sy(Math.min(xmax, ymax))}" stroke="#93a9b7" stroke-width="1.3" stroke-dasharray="5 5" opacity=".65"/>`;
    for (const [mode, col] of [['stateless', '#ff6b5e'], ['stateful', '#2dd4bf']]) {
      const key = `prefill_${mode}`;
      const line = bins.map((b, i) => `${i ? 'L' : 'M'} ${sx(b.ctx_bin).toFixed(1)} ${sy(b[key]).toFixed(1)}`).join(' ');
      s += `<path d="${line}" fill="none" stroke="${col}" stroke-width="2.4" stroke-linejoin="round"/>`;
      s += bins.map(b => `<circle cx="${sx(b.ctx_bin).toFixed(1)}" cy="${sy(b[key]).toFixed(1)}" r="3.2" fill="${col}"><title>${mode} · ${fmt(b.ctx_bin)} tok context: ${fmt(b[key])} tokens freshly prefilled</title></circle>`).join('');
    }
    s += `<text x="${w / 2}" y="${h - 1}" text-anchor="middle" fill="#647b89" font-size="10.5">Context length (tokens)</text>`;
    s += `<text x="14" y="${h / 2}" transform="rotate(-90 14 ${h / 2})" text-anchor="middle" fill="#647b89" font-size="10.5">Freshly prefilled tokens / turn</text>`;
    svgEl($('#chart-prefill-ctx'), w, h, s);
  }

  // 3. total time by conversation length
  {
    const data = state.overview.by_length || [];
    const w2 = 1100, h2 = 300, pl = 60, pr = 22, pt = 22, pb = 42;
    const ymax = Math.max(...data.map(d => d.stateless_s)) * 1.14;
    const sy = v => pt + (1 - v / ymax) * (h2 - pt - pb);
    const band = (w2 - pl - pr) / data.length;
    const bw = Math.min(50, band * 0.32);
    const yt = niceTicks(ymax, 5);
    let s = axisLeft(yt, sy, pl, pr, w2, v => `${fmt(v, 0)}s`);
    data.forEach((d, i) => {
      const cx = pl + band * (i + 0.5);
      const x1 = cx - bw - 3, x2 = cx + 3;
      const y1 = sy(d.stateless_s), y2 = sy(d.stateful_s);
      s += `<rect x="${x1}" y="${y1}" width="${bw}" height="${Math.max(0, sy(0) - y1)}" rx="4" fill="#ff6b5e"><title>${d.length} turns · stateless: ${fmt(d.stateless_s, 2)} s</title></rect>`;
      s += `<rect x="${x2}" y="${y2}" width="${bw}" height="${Math.max(0, sy(0) - y2)}" rx="4" fill="#2dd4bf"><title>${d.length} turns · stateful: ${fmt(d.stateful_s, 2)} s</title></rect>`;
      s += `<text x="${x1 + bw / 2}" y="${y1 - 5}" text-anchor="middle" fill="#ffb4ad" font-size="10">${fmt(d.stateless_s, 1)}s</text>`;
      s += `<text x="${x2 + bw / 2}" y="${y2 - 5}" text-anchor="middle" fill="#a7f3e8" font-size="10">${fmt(d.stateful_s, 1)}s</text>`;
      s += `<text x="${cx}" y="${h2 - 16}" text-anchor="middle" fill="#8fa6b5" font-size="11.5">${d.length} turns · ${fmt(d.speedup, 2)}×</text>`;
    });
    s += `<line x1="${pl}" x2="${w2 - pr}" y1="${sy(0)}" y2="${sy(0)}" stroke="rgba(148,184,202,.25)"/>`;
    s += `<text x="14" y="${h2 / 2}" transform="rotate(-90 14 ${h2 / 2})" text-anchor="middle" fill="#647b89" font-size="10.5">Mean total conversation time (s)</text>`;
    svgEl($('#chart-total-time'), w2, h2, s);
  }
}

function renderBinTable() {
  const bins = state.overview.summary_bins || [];
  const tbody = $('#bin-table tbody');
  tbody.innerHTML = bins.map(b => {
    const lo = b.ctx_bin - 250, hi = b.ctx_bin + 250;
    return `<tr>
      <td>${fmt(lo)}–${fmt(hi)}</td>
      <td class="num">${fmt(b.n_conv)}</td>
      <td class="num">${fmt(b.lat_stateless, 1)}</td>
      <td class="num">${fmt(b.lat_stateful, 1)}</td>
      <td class="num ratio-cell">${fmt(b.ratio, 2)}× <span class="muted">[${fmt(b.ratio_lo, 2)}–${fmt(b.ratio_hi, 2)}]</span></td>
      <td class="num">${fmt(b.prefill_stateless)}</td>
      <td class="num">${fmt(b.prefill_stateful)}</td>
    </tr>`;
  }).join('');
}

function renderDataset() {
  const d = state.overview.dataset;
  const lengths = Object.keys(d.lengths).map(Number).sort((a, b) => a - b);
  const stats = [
    [fmt(d.conversations), 'conversations'],
    [fmt(d.turns), 'total turns'],
    [Object.keys(d.topics).length, 'robot domains'],
    [`${lengths[0]}–${lengths[lengths.length - 1]}`, 'turns per conversation'],
    ['42', 'deterministic seed'],
  ];
  $('#dataset-stats').innerHTML = stats.map(([v, l]) => `<div class="dstat"><strong>${v}</strong><span>${l}</span></div>`).join('');

  const maxTopic = Math.max(...Object.values(d.topics));
  $('#topic-bars').innerHTML = Object.entries(d.topics).map(([topic, count]) => `
    <div class="bar-row"><span>${esc(topic)}</span><div class="track"><div class="fill" style="width:${count / maxTopic * 100}%"></div></div><span class="val">${count}</span></div>`).join('');

  const maxLen = Math.max(...Object.values(d.lengths));
  $('#length-bars').innerHTML = lengths.map(L => `
    <div class="bar-row"><span>${L}-turn sessions</span><div class="track"><div class="fill" style="width:${d.lengths[L] / maxLen * 100}%"></div></div><span class="val">${d.lengths[L]}</span></div>`).join('');
}

function populateSelect() {
  const sel = $('#conversation-select');
  const byLen = {};
  state.conversations.forEach(c => (byLen[c.target_length] ||= []).push(c));
  sel.innerHTML = Object.keys(byLen).sort((a, b) => a - b).map(L => `
    <optgroup label="${L}-turn conversations">
      ${byLen[L].map(c => `<option value="${c.conversation_id}">#${c.conversation_id} · ${c.target_length} turns · ${esc(c.topic)}</option>`).join('')}
    </optgroup>`).join('');
  sel.value = '121';
}

function populateFilters() {
  const topics = [...new Set(state.conversations.map(c => c.topic))].sort();
  const lengths = [...new Set(state.conversations.map(c => c.target_length))].sort((a, b) => a - b);
  $('#filter-topic').innerHTML = '<option value="">All topics</option>' + topics.map(t => `<option>${esc(t)}</option>`).join('');
  $('#filter-length').innerHTML = '<option value="">All lengths</option>' + lengths.map(l => `<option value="${l}">${l} turns</option>`).join('');
}

function renderConversationTable() {
  const q = $('#conv-search').value.trim().toLowerCase();
  const len = $('#filter-length').value;
  const topic = $('#filter-topic').value;
  const rows = state.conversations.filter(c => {
    if (len && String(c.target_length) !== len) return false;
    if (topic && c.topic !== topic) return false;
    if (q && !(`${c.conversation_id} ${c.topic}`.toLowerCase().includes(q))) return false;
    return true;
  });
  const tbody = $('#conv-table tbody');
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="5" class="empty">No conversations match these filters.</td></tr>';
    return;
  }
  tbody.innerHTML = rows.map(c => `<tr>
    <td>#${c.conversation_id}</td>
    <td class="num">${c.target_length}</td>
    <td>${esc(c.topic)}</td>
    <td class="wrap">${esc(c.first_user)}</td>
    <td><button class="btn replay-btn" data-id="${c.conversation_id}">▶ Replay</button></td>
  </tr>`).join('');
  $$('.replay-btn', tbody).forEach(btn => btn.addEventListener('click', () => {
    const id = Number(btn.dataset.id);
    $('#conversation-select').value = String(id);
    loadConversation(id, true);
    $('#replay').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }));
}

function setSample(conv) {
  const turns = conv.turns.slice(0, 2);
  $('#sample-meta').textContent = `#${conv.conversation_id} · ${conv.topic} · ${conv.target_length} turns`;
  $('#sample-turns').innerHTML = turns.map((t, i) => `
    <div class="sample-turn">
      <div class="q"><b>USER ${i + 1}</b>${esc(t.user)}</div>
      <div class="a"><b>ASSISTANT</b> ${esc(t.assistant)}</div>
    </div>`).join('');
}

async function loadConversation(id, autoplay = false) {
  pause();
  state.conv = await fetch(`/api/conversation/${id}`).then(r => r.json());
  if (state.conv.error) return;
  state.turnIndex = 0;
  state.renderedUpTo = -1;
  $('#chat-scroll').innerHTML = '';
  $('#turn-topic').textContent = `#${state.conv.conversation_id} · ${state.conv.topic}`;
  $('#replay-session-tag').textContent = state.conv.session;
  setSample(state.conv);
  renderReplay();
  if (autoplay) startPlay();
}

function addMessagesUpTo(turnIndex, rebuild = false) {
  const scroll = $('#chat-scroll');
  if (rebuild) {
    scroll.innerHTML = '';
    state.renderedUpTo = -1;
  }
  const frag = document.createDocumentFragment();
  for (let i = state.renderedUpTo + 1; i <= turnIndex; i++) {
    const t = state.conv.turns[i];
    const u = document.createElement('div');
    u.className = 'msg user';
    u.innerHTML = `<div class="who"><span>User · turn ${t.turn_number}</span><span class="turn-tag">${fmt(t.user_tokens_target)} target tok</span></div><div class="txt">${esc(t.user)}</div>`;
    const a = document.createElement('div');
    a.className = 'msg assistant';
    a.innerHTML = `<div class="who"><span>Assistant · scripted reply</span><span class="turn-tag">${fmt(t.assistant_tokens_target)} target tok</span></div><div class="txt">${esc(t.assistant)}</div>`;
    frag.appendChild(u);
    frag.appendChild(a);
  }
  scroll.appendChild(frag);
  state.renderedUpTo = turnIndex;
  scroll.scrollTop = scroll.scrollHeight;
}

function renderReplay() {
  if (!state.conv) return;
  const turns = state.conv.turns;
  const idx = Math.min(state.turnIndex, turns.length - 1);
  const t = turns[idx];
  const sl = t.stateless, sf = t.stateful;
  addMessagesUpTo(idx, idx < 0 || state.renderedUpTo > idx);

  $('#turn-label').textContent = `Turn ${idx + 1} / ${turns.length}`;
  $('#turn-progress').style.width = `${(idx + 1) / turns.length * 100}%`;

  const slCtx = sl?.context_tokens || 0, sfCtx = sf?.context_tokens || 0;
  const slCachedPct = slCtx ? (sl.cached_tokens / slCtx) : 0;
  const sfCachedPct = sfCtx ? (sf.cached_tokens / sfCtx) : 0;
  setText('#sl-latency', fmt(sl?.latency_ms, 1));
  setText('#sl-context', `${fmt(slCtx)} tok`);
  setText('#sl-prefill', `${fmt(sl?.prefill_tokens)} tok`);
  setText('#sl-cached', `${fmt(sl?.cached_tokens)} (${pct(slCachedPct)})`);
  setText('#sf-latency', fmt(sf?.latency_ms, 1));
  setText('#sf-context', `${fmt(sfCtx)} tok`);
  setText('#sf-prefill', `${fmt(sf?.prefill_tokens)} tok`);
  setText('#sf-cached', `${fmt(sf?.cached_tokens)} (${pct(sfCachedPct)})`);
  setText('#sl-cum', `${fmt(sl?.cumulative_s, 2)} s`);
  setText('#sf-cum', `${fmt(sf?.cumulative_s, 2)} s`);
  $('#sl-bar').style.width = `${slCtx ? Math.min(100, sl.prefill_tokens / slCtx * 100) : 0}%`;
  $('#sf-bar').style.width = `${sfCtx ? Math.min(100, sf.prefill_tokens / sfCtx * 100) : 0}%`;

  const ratio = sl && sf && sf.latency_ms ? sl.latency_ms / sf.latency_ms : null;
  const saved = sl && sf ? sl.cumulative_s - sf.cumulative_s : 0;
  const callout = $('#replay-callout');
  if (sl && sf) {
    callout.innerHTML = `At turn <strong>${idx + 1}</strong> (~${fmt(slCtx)} tokens in context), stateless took ` +
      `<strong>${fmt(sl.latency_ms, 1)} ms</strong> versus <strong>${fmt(sf.latency_ms, 1)} ms</strong> with stateful serving ` +
      `(<strong>${fmt(ratio, 2)}×</strong> slower). Stateless re-prefilled <strong>${fmt(sl.prefill_tokens)} tokens</strong>; ` +
      `stateful only processed <strong>${fmt(sf.prefill_tokens)}</strong> because ${fmt(sf.cached_tokens)} tokens ` +
      `(${pct(sfCachedPct)}) came from the KV-cache. Cumulative wasted time so far: <strong>${fmt(saved, 2)} s</strong>.`;
  } else {
    callout.textContent = 'No measured row for this turn.';
  }

  renderReplayCharts(idx);
  $('#btn-prev').disabled = idx === 0;
  $('#btn-next').disabled = idx === turns.length - 1;
}

function setText(sel, text) { const el = $(sel); if (el) el.textContent = text; }

function renderReplayCharts(upto) {
  const turns = state.conv.turns;
  const w = 360, h = 165, pl = 42, pr = 10, pt = 12, pb = 26;
  const n = turns.length;
  const sx = i => pl + (i / Math.max(1, n - 1)) * (w - pl - pr);

  // cumulative time chart
  {
    const maxCum = Math.max(...turns.map(t => Math.max(t.stateless?.cumulative_s || 0, t.stateful?.cumulative_s || 0)), 0.001);
    const sy = v => pt + (1 - v / (maxCum * 1.08)) * (h - pt - pb);
    const yt = niceTicks(maxCum * 1.08, 3);
    let s = axisLeft(yt, sy, pl, pr, w, v => `${fmt(v, 1)}s`);
    for (const [mode, col] of [['stateless', '#ff6b5e'], ['stateful', '#2dd4bf']]) {
      const pts = turns.map((t, i) => ({ x: sx(i), y: sy(t[mode]?.cumulative_s || 0) }));
      const full = pts.map((p, i) => `${i ? 'L' : 'M'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ');
      s += `<path d="${full}" fill="none" stroke="${col}" stroke-width="1.4" opacity=".22"/>`;
      const active = pts.slice(0, upto + 1);
      if (active.length) {
        s += `<path d="${active.map((p, i) => `${i ? 'L' : 'M'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ')}" fill="none" stroke="${col}" stroke-width="2.1" stroke-linejoin="round"/>`;
        const p = active[active.length - 1];
        s += `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="3.4" fill="${col}" stroke="#0a1621" stroke-width="1.5"/>`;
      }
    }
    s += `<text x="${w / 2}" y="${h - 4}" text-anchor="middle" fill="#647b89" font-size="9.5">turn</text>`;
    s += `<text x="10" y="${h / 2}" transform="rotate(-90 10 ${h / 2})" text-anchor="middle" fill="#647b89" font-size="9.5">seconds</text>`;
    svgEl($('#chart-cumulative'), w, h, s);
  }

  // per-turn latency chart
  {
    const maxLat = Math.max(...turns.map(t => Math.max(t.stateless?.latency_ms || 0, t.stateful?.latency_ms || 0)), 1);
    const sy = v => pt + (1 - v / (maxLat * 1.08)) * (h - pt - pb);
    const yt = niceTicks(maxLat * 1.08, 3);
    let s = axisLeft(yt, sy, pl, pr, w, v => `${fmt(v)}ms`);
    for (const [mode, col] of [['stateless', '#ff6b5e'], ['stateful', '#2dd4bf']]) {
      const pts = turns.map((t, i) => ({ x: sx(i), y: sy(t[mode]?.latency_ms || 0) }));
      const full = pts.map((p, i) => `${i ? 'L' : 'M'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ');
      s += `<path d="${full}" fill="none" stroke="${col}" stroke-width="1.4" opacity=".22"/>`;
      const active = pts.slice(0, upto + 1);
      if (active.length) {
        s += `<path d="${active.map((p, i) => `${i ? 'L' : 'M'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ')}" fill="none" stroke="${col}" stroke-width="2.1" stroke-linejoin="round"/>`;
        const p = active[active.length - 1];
        s += `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="3.4" fill="${col}" stroke="#0a1621" stroke-width="1.5"/>`;
      }
    }
    s += `<text x="${w / 2}" y="${h - 4}" text-anchor="middle" fill="#647b89" font-size="9.5">turn</text>`;
    s += `<text x="10" y="${h / 2}" transform="rotate(-90 10 ${h / 2})" text-anchor="middle" fill="#647b89" font-size="9.5">milliseconds</text>`;
    svgEl($('#chart-latency'), w, h, s);
  }
}

function wireControls() {
  const sel = $('#conversation-select');
  sel.addEventListener('change', () => loadConversation(Number(sel.value), false));
  $('#btn-play').addEventListener('click', () => state.playing ? pause() : startPlay());
  $('#btn-restart').addEventListener('click', () => { pause(); state.turnIndex = 0; renderReplay(); });
  $('#btn-prev').addEventListener('click', () => { pause(); if (state.turnIndex > 0) { state.turnIndex--; renderReplay(); } });
  $('#btn-next').addEventListener('click', () => { pause(); if (state.conv && state.turnIndex < state.conv.turns.length - 1) { state.turnIndex++; renderReplay(); } });
  $('#speed-select').addEventListener('change', e => {
    state.speed = Number(e.target.value);
    if (state.playing) { clearInterval(state.timer); state.timer = setInterval(tick, state.speed); }
  });
  $('#conv-search').addEventListener('input', renderConversationTable);
  $('#filter-length').addEventListener('change', renderConversationTable);
  $('#filter-topic').addEventListener('change', renderConversationTable);
}

function tick() {
  if (!state.conv) return;
  if (state.turnIndex >= state.conv.turns.length - 1) { pause(); return; }
  state.turnIndex++;
  renderReplay();
}

function startPlay() {
  if (!state.conv) return;
  if (state.turnIndex >= state.conv.turns.length - 1) { state.turnIndex = 0; renderReplay(); }
  state.playing = true;
  $('#btn-play').textContent = '⏸ Pause';
  clearInterval(state.timer);
  state.timer = setInterval(tick, state.speed);
}

function pause() {
  state.playing = false;
  clearInterval(state.timer);
  state.timer = null;
  const b = $('#btn-play');
  if (b) b.textContent = '▶ Play';
}

boot().catch(err => {
  console.error(err);
  document.body.insertAdjacentHTML('beforeend', `<div style="position:fixed;bottom:16px;left:16px;right:16px;background:#3b1d1d;border:1px solid #ff6b5e;color:#ffd7d3;padding:12px 16px;border-radius:12px;z-index:99">Demo failed to load data: ${esc(err.message)}</div>`);
});

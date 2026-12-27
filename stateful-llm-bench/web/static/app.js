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
  mode: 'recorded',
  live: {
    status: null,
    sessionId: null,
    results: [],
    view: -1,
    auto: false,
    busy: false,
    starting: false,
    error: null,
    generation: 0,
  },
  custom: {
    busy: false,
    pending: null,
    sessionId: null,
    history: [],
    error: null,
  },
};
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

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
  renderCustom();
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
    `recorded core ${fmt(o.dataset.recorded_conversations)} conversations / ${fmt(o.dataset.recorded_turns)} turns · ` +
    `full dataset ${fmt(o.dataset.conversations)} conversations / ${fmt(o.dataset.turns)} turns · seed 42`;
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
    return `<line x1="${padL}" x2="${w - padR}" y1="${y}" y2="${y}" stroke="var(--svg-grid)"/>` +
      `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="var(--svg-text)" font-size="10.5">${fmtTick(t)}</text>`;
  }).join('');
}

function axisBottom(ticks, sx, padL, padB, h, w, fmtTick) {
  return ticks.map(t => {
    const x = sx(t);
    return `<line x1="${x}" x2="${x}" y1="${padB}" y2="${h - 28}" stroke="var(--svg-grid-soft)"/>` +
      `<text x="${x}" y="${h - 12}" text-anchor="middle" fill="var(--svg-text)" font-size="10.5">${fmtTick(t)}</text>`;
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
    for (const [mode, col] of [['stateless', 'var(--stateless)'], ['stateful', 'var(--stateful)']]) {
      const lo = `lat_${mode}_lo`, hi = `lat_${mode}_hi`, mid = `lat_${mode}`;
      const line = bins.map((b, i) => `${i ? 'L' : 'M'} ${sx(b.ctx_bin).toFixed(1)} ${sy(b[mid]).toFixed(1)}`).join(' ');
      const band = bins.map((b, i) => `${i ? 'L' : 'M'} ${sx(b.ctx_bin).toFixed(1)} ${sy(b[hi]).toFixed(1)}`).join(' ') +
        ' ' + [...bins].reverse().map(b => `L ${sx(b.ctx_bin).toFixed(1)} ${sy(b[lo]).toFixed(1)}`).join(' ') + ' Z';
      s += `<path d="${band}" fill="${col}" opacity=".13"/>`;
      s += `<path d="${line}" fill="none" stroke="${col}" stroke-width="2.4" stroke-linejoin="round"/>`;
      s += bins.map(b => `<circle cx="${sx(b.ctx_bin).toFixed(1)}" cy="${sy(b[mid]).toFixed(1)}" r="3.2" fill="${col}"><title>${mode} · ${fmt(b.ctx_bin)} tok: ${fmt(b[mid], 1)} ms (95% CI ${fmt(b[lo], 1)}–${fmt(b[hi], 1)})</title></circle>`).join('');
    }
    s += `<text x="${w / 2}" y="${h - 1}" text-anchor="middle" fill="var(--svg-muted)" font-size="10.5">Context length (tokens)</text>`;
    s += `<text x="14" y="${h / 2}" transform="rotate(-90 14 ${h / 2})" text-anchor="middle" fill="var(--svg-muted)" font-size="10.5">Per-turn latency (ms)</text>`;
    svgEl($('#chart-latency-ctx'), w, h, s);
  }

  // 2. prefill work
  {
    const ymax = Math.max(...bins.map(b => Math.max(b.prefill_stateless, b.prefill_stateful))) * 1.08;
    const sy = v => padT + (1 - v / ymax) * (h - padT - padB);
    const yt = niceTicks(ymax, 5), xt = [0, 1000, 2000, 3000, 4000, 5000];
    let s = axisLeft(yt, sy, padL, padR, w, v => fmt(v)) + axisBottom(xt, sx, padL, padB, h, w, v => v ? `${v / 1000}k` : '0');
    s += `<line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(Math.min(xmax, ymax))}" y2="${sy(Math.min(xmax, ymax))}" stroke="var(--svg-muted)" stroke-width="1.3" stroke-dasharray="5 5" opacity=".65"/>`;
    for (const [mode, col] of [['stateless', 'var(--stateless)'], ['stateful', 'var(--stateful)']]) {
      const key = `prefill_${mode}`;
      const line = bins.map((b, i) => `${i ? 'L' : 'M'} ${sx(b.ctx_bin).toFixed(1)} ${sy(b[key]).toFixed(1)}`).join(' ');
      s += `<path d="${line}" fill="none" stroke="${col}" stroke-width="2.4" stroke-linejoin="round"/>`;
      s += bins.map(b => `<circle cx="${sx(b.ctx_bin).toFixed(1)}" cy="${sy(b[key]).toFixed(1)}" r="3.2" fill="${col}"><title>${mode} · ${fmt(b.ctx_bin)} tok context: ${fmt(b[key])} tokens freshly prefilled</title></circle>`).join('');
    }
    s += `<text x="${w / 2}" y="${h - 1}" text-anchor="middle" fill="var(--svg-muted)" font-size="10.5">Context length (tokens)</text>`;
    s += `<text x="14" y="${h / 2}" transform="rotate(-90 14 ${h / 2})" text-anchor="middle" fill="var(--svg-muted)" font-size="10.5">Freshly prefilled tokens / turn</text>`;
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
      s += `<rect x="${x1}" y="${y1}" width="${bw}" height="${Math.max(0, sy(0) - y1)}" rx="4" fill="var(--stateless)"><title>${d.length} turns · stateless: ${fmt(d.stateless_s, 2)} s</title></rect>`;
      s += `<rect x="${x2}" y="${y2}" width="${bw}" height="${Math.max(0, sy(0) - y2)}" rx="4" fill="var(--stateful)"><title>${d.length} turns · stateful: ${fmt(d.stateful_s, 2)} s</title></rect>`;
      s += `<text x="${x1 + bw / 2}" y="${y1 - 5}" text-anchor="middle" fill="var(--stateless)" font-size="10">${fmt(d.stateless_s, 1)}s</text>`;
      s += `<text x="${x2 + bw / 2}" y="${y2 - 5}" text-anchor="middle" fill="var(--stateful)" font-size="10">${fmt(d.stateful_s, 1)}s</text>`;
      s += `<text x="${cx}" y="${h2 - 16}" text-anchor="middle" fill="var(--svg-text)" font-size="11.5">${d.length} turns · ${fmt(d.speedup, 2)}×</text>`;
    });
    s += `<line x1="${pl}" x2="${w2 - pr}" y1="${sy(0)}" y2="${sy(0)}" stroke="var(--svg-axis)"/>`;
    s += `<text x="14" y="${h2 / 2}" transform="rotate(-90 14 ${h2 / 2})" text-anchor="middle" fill="var(--svg-muted)" font-size="10.5">Mean total conversation time (s)</text>`;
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
      ${byLen[L].map(c => `<option value="${c.conversation_id}">#${c.conversation_id} · ${c.target_length} turns · ${esc(c.topic)}${c.recorded ? '' : ' · live-only'}</option>`).join('')}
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
    <td>#${c.conversation_id}${c.recorded ? '' : ' <span class="live-only-tag">live</span>'}</td>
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
  $('#sample-meta').textContent = `#${conv.conversation_id} · ${conv.topic} · ${conv.target_length} turns${conv.recorded === false ? ' · live-only' : ''}`;
  $('#sample-turns').innerHTML = turns.map((t, i) => `
    <div class="sample-turn">
      <div class="q"><b>USER ${i + 1}</b>${esc(t.user)}</div>
      <div class="a"><b>ASSISTANT</b> ${esc(t.assistant)}</div>
    </div>`).join('');
}

async function loadConversation(id, autoplay = false) {
  if (state.custom.busy) return;
  pause();
  stopLiveAuto();
  resetLiveSession(true);
  resetCustomSession(true);
  state.renderedUpTo = -1;
  const conv = await fetch(`/api/conversation/${id}`).then(r => r.json());
  if (conv.error) return;
  state.conv = conv;
  state.turnIndex = 0;
  state.live.view = -1;
  $('#chat-scroll').innerHTML = '';
  $('#turn-topic').textContent = `#${state.conv.conversation_id} · ${state.conv.topic}`;
  $('#replay-session-tag').textContent = state.mode === 'live' ? 'live GPU inference' : state.conv.session;
  setSample(state.conv);
  renderReplay();
  if (state.mode === 'live') {
    renderLiveBar();
    refreshLiveStatus();
  } else if (autoplay) {
    startPlay();
  }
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
  if (state.mode === 'live') renderLiveReplay();
  else renderRecordedReplay();
}

function renderRecordedReplay() {
  const turns = state.conv.turns;
  const idx = Math.min(state.turnIndex, turns.length - 1);
  const t = turns[idx];
  addMessagesUpTo(idx, idx < 0 || state.renderedUpTo > idx);
  $('#chat-tag').textContent = 'scripted replies · teacher-forced';
  $('#sl-mode-badge').textContent = 're-prefills everything';
  $('#sf-mode-badge').textContent = 'KV-cache reused';
  $('#turn-label').textContent = `Turn ${idx + 1} / ${turns.length}`;
  $('#turn-progress').style.width = `${(idx + 1) / turns.length * 100}%`;
  updateRaceCards(t);
  renderCallout(t, idx, false);
  renderReplayCharts(idx, turns);
  const customLocked = state.custom.busy;
  $('#btn-prev').disabled = customLocked || idx === 0;
  $('#btn-next').disabled = customLocked || idx === turns.length - 1;
  $('#btn-restart').disabled = customLocked;
  $('#conversation-select').disabled = customLocked;
  $('#mode-recorded').disabled = customLocked;
  $('#mode-live').disabled = customLocked;
  const play = $('#btn-play');
  const playable = state.conv.recorded !== false;
  play.textContent = state.playing ? '⏸ Pause' : '▶ Play';
  play.disabled = customLocked || !playable;
  play.title = playable ? 'Play recorded replay' : 'Live-only conversation: switch to Live GPU inference';
  syncCustomButton();
}

function updateRaceCards(t) {
  const sl = t?.stateless, sf = t?.stateful;
  const slCtx = sl?.context_tokens || 0, sfCtx = sf?.context_tokens || 0;
  const slCachedPct = slCtx ? (sl.cached_tokens / slCtx) : 0;
  const sfCachedPct = sfCtx ? (sf.cached_tokens / sfCtx) : 0;
  setText('#sl-latency', sl ? fmt(sl.latency_ms, 1) : '—');
  setText('#sl-context', sl ? `${fmt(slCtx)} tok` : '—');
  setText('#sl-prefill', sl ? `${fmt(sl.prefill_tokens)} tok` : '—');
  setText('#sl-cached', sl ? `${fmt(sl.cached_tokens)} (${pct(slCachedPct)})` : '—');
  setText('#sl-gpu', sl?.gpu_memory_mb != null ? `${fmt(sl.gpu_memory_mb)} MB` : '—');
  setText('#sl-cum', sl?.cumulative_s != null ? `${fmt(sl.cumulative_s, 2)} s` : '—');
  setText('#sf-latency', sf ? fmt(sf.latency_ms, 1) : '—');
  setText('#sf-context', sf ? `${fmt(sfCtx)} tok` : '—');
  setText('#sf-prefill', sf ? `${fmt(sf.prefill_tokens)} tok` : '—');
  setText('#sf-cached', sf ? `${fmt(sf.cached_tokens)} (${pct(sfCachedPct)})` : '—');
  setText('#sf-gpu', sf?.gpu_memory_mb != null ? `${fmt(sf.gpu_memory_mb)} MB` : '—');
  setText('#sf-cum', sf?.cumulative_s != null ? `${fmt(sf.cumulative_s, 2)} s` : '—');
  $('#sl-bar').style.width = `${slCtx ? Math.min(100, sl.prefill_tokens / slCtx * 100) : 0}%`;
  $('#sf-bar').style.width = `${sfCtx ? Math.min(100, sf.prefill_tokens / sfCtx * 100) : 0}%`;
  return { sl, sf, slCtx, sfCtx, slCachedPct, sfCachedPct };
}

function renderCallout(t, idx, live) {
  const callout = $('#replay-callout');
  if (live && state.live.error) {
    callout.innerHTML = `<strong>Live inference failed.</strong> ${esc(state.live.error)}`;
    return;
  }
  const sl = t?.stateless, sf = t?.stateful;
  if (!(sl && sf)) {
    if (live) {
      if (!state.live.results.length) {
        if (state.live.busy) {
          callout.textContent = state.live.starting
            ? 'Starting llama-server on the NVIDIA GPU and loading Qwen2.5-1.5B-Instruct Q4_K_M…'
            : 'Running real Qwen2.5-1.5B inference on the NVIDIA GPU…';
        } else {
          callout.innerHTML = 'Live GPU mode: click <strong>▶ Run live</strong> or <strong>›</strong> to execute real Qwen2.5-1.5B inference on this machine’s NVIDIA GPU. Stateless and stateful requests run back-to-back with byte-identical prompts.';
        }
      } else if (state.live.busy) {
        callout.textContent = 'Running the next live turn on the GPU…';
      } else {
        callout.textContent = 'No live result for this turn yet.';
      }
    } else if (state.conv && state.conv.recorded === false) {
      callout.innerHTML = `<strong>Live-only conversation.</strong> #${state.conv.conversation_id} is outside the recorded run (IDs 1–150). Switch to <strong>Live GPU inference</strong> to measure this conversation on this machine’s GPU; recorded rows cover the 150-conversation core.`;
    } else {
      callout.textContent = 'No measured row for this turn.';
    }
    return;
  }
  const slCtx = sl.context_tokens || 0;
  const sfCtx = sf.context_tokens || 0;
  const sfCachedPct = sfCtx ? (sf.cached_tokens / sfCtx) : 0;
  const ratio = sf.latency_ms ? sl.latency_ms / sf.latency_ms : null;
  const saved = (sl.cumulative_s ?? 0) - (sf.cumulative_s ?? 0);
  callout.innerHTML = `At turn <strong>${idx + 1}</strong> (~${fmt(slCtx)} tokens in context), stateless took ` +
    `<strong>${fmt(sl.latency_ms, 1)} ms</strong> versus <strong>${fmt(sf.latency_ms, 1)} ms</strong> with stateful serving ` +
    `(<strong>${fmt(ratio, 2)}×</strong> slower). Stateless re-prefilled <strong>${fmt(sl.prefill_tokens)} tokens</strong>; ` +
    `stateful only processed <strong>${fmt(sf.prefill_tokens)}</strong> because ${fmt(sf.cached_tokens)} tokens ` +
    `(${pct(sfCachedPct)}) came from the KV-cache. Cumulative wasted time so far: <strong>${fmt(saved, 2)} s</strong>.` +
    (live ? ' <span class="live-note">· live GPU inference</span>' : '');
}

function liveResultToTurn(r) {
  return {
    turn_number: r.turn_number,
    user: r.user,
    assistant: r.scripted_reply,
    stateless: { ...r.stateless, cumulative_s: r.cumulative_s.stateless },
    stateful: { ...r.stateful, cumulative_s: r.cumulative_s.stateful },
  };
}

function liveResultEntries() {
  return state.live.results.map(liveResultToTurn);
}

function renderLiveChat(entries, view) {
  const scroll = $('#chat-scroll');
  scroll.innerHTML = '';
  $('#chat-tag').textContent = 'scripted history · actual live GPU outputs';
  if (view < 0) {
    scroll.innerHTML = `<div class="chat-empty">${state.live.busy
      ? 'Running the first live turn on the GPU…'
      : 'Click <strong>▶ Run live</strong> to execute a real turn on the NVIDIA GPU. Prompts and history are teacher-forced so both modes see identical ChatML.'}</div>`;
    return;
  }
  const frag = document.createDocumentFragment();
  for (let i = 0; i <= view && i < entries.length; i++) {
    const t = entries[i], raw = state.live.results[i];
    const u = document.createElement('div');
    u.className = 'msg user';
    u.innerHTML = `<div class="who"><span>User · turn ${t.turn_number}</span><span class="turn-tag">live turn</span></div><div class="txt">${esc(t.user)}</div>`;
    const a = document.createElement('div');
    a.className = 'msg assistant';
    a.innerHTML = `<div class="who"><span>Assistant · scripted history</span><span class="turn-tag">teacher-forced</span></div><div class="txt">${esc(t.assistant)}</div>`;
    const g = document.createElement('div');
    g.className = 'msg live-gen';
    g.innerHTML = `<div class="who"><span>Live model output · generated on GPU</span><span class="turn-tag">${fmt(raw.stateless.tokens_generated)} / ${fmt(raw.stateful.tokens_generated)} tokens</span></div>
      <div class="gen-pair">
        <div class="gen-box stateless"><span class="gen-label">Stateless · slot 0</span><div class="gen-text">${esc(raw.stateless.response_text) || '<span class="muted">(empty)</span>'}</div></div>
        <div class="gen-box stateful"><span class="gen-label">Stateful · slot 1</span><div class="gen-text">${esc(raw.stateful.response_text) || '<span class="muted">(empty)</span>'}</div></div>
      </div>`;
    frag.append(u, a, g);
  }
  scroll.appendChild(frag);
  scroll.scrollTop = scroll.scrollHeight;
}

function renderLiveReplay() {
  if (!state.conv) return;
  const total = state.conv.turns.length;
  const entries = liveResultEntries();
  let view = state.live.view;
  if (view > entries.length - 1) view = entries.length - 1;
  state.live.view = view;
  const t = view >= 0 ? entries[view] : null;
  renderLiveChat(entries, view);
  if (view >= 0) {
    $('#turn-label').textContent = `Turn ${t.turn_number} / ${total} · live GPU`;
    $('#turn-progress').style.width = `${(t.turn_number / total) * 100}%`;
  } else {
    $('#turn-label').textContent = `Live GPU · 0 / ${total}`;
    $('#turn-progress').style.width = '0%';
  }
  updateRaceCards(t);
  renderCallout(t, view, true);
  $('#sl-mode-badge').textContent = 'live · slot 0';
  $('#sf-mode-badge').textContent = 'live · slot 1';
  renderReplayCharts(view, entries);
  renderLiveControls();
  renderLiveBar();
}

function renderLiveControls() {
  const line = state.live;
  const total = state.conv?.turns.length || 0;
  const count = line.results.length;
  const view = line.view;
  const busy = line.busy;
  const done = total > 0 && count >= total;
  const locked = busy || line.auto;
  const play = $('#btn-play'), prev = $('#btn-prev'), next = $('#btn-next'), restart = $('#btn-restart');
  const customBusy = state.custom.busy;
  if (line.auto) {
    play.textContent = busy ? '⏸ Stop after turn' : '⏸ Stop';
    play.disabled = customBusy;
    play.title = 'Stop live run';
  } else {
    play.textContent = done ? '✓ Live run done' : (count ? '▶ Continue live' : '▶ Run live');
    play.disabled = busy || done || customBusy;
    play.title = 'Run real GPU inference';
  }
  prev.disabled = busy || customBusy || view <= 0;
  prev.title = 'Previous turn';
  const atLatest = view >= count - 1;
  next.disabled = busy || customBusy || (atLatest && done);
  next.title = atLatest ? 'Run next turn on GPU' : 'Next turn';
  restart.disabled = busy || customBusy;
  restart.title = 'Reset live session';
  $('#mode-recorded').disabled = locked || customBusy;
  $('#mode-live').disabled = locked || customBusy;
  $('#conversation-select').disabled = locked || customBusy;
  syncCustomButton();
}

function renderLiveBar() {
  const bar = $('#live-bar');
  if (!bar) return;
  bar.hidden = state.mode !== 'live';
  if (bar.hidden) return;
  const line = state.live, st = line.status, gpu = st?.gpu;
  const active = line.busy || st?.running || line.starting;
  bar.classList.toggle('running', !!active && !line.error);
  bar.classList.toggle('error', !!line.error);
  let stateText, gpuText, meta;
  if (line.error) {
    stateText = 'Live GPU error';
    gpuText = gpu ? gpu.name : 'GPU unavailable';
    meta = line.error;
  } else if (line.starting) {
    stateText = 'Starting llama-server on GPU…';
    gpuText = gpu ? `${gpu.name} · ${fmt(gpu.memory_used_mb)} / ${fmt(gpu.memory_total_mb)} MB VRAM` : (st?.model || 'Qwen2.5-1.5B');
    meta = `loading ${st?.model || 'Qwen2.5-1.5B Q4_K_M'} · Vulkan · 3 slots`;
  } else if (line.busy) {
    stateText = 'Running live inference…';
    gpuText = gpu ? `${gpu.name} · ${fmt(gpu.memory_used_mb)} / ${fmt(gpu.memory_total_mb)} MB VRAM · ${fmt(gpu.utilization_pct)}% util` : 'GPU';
    meta = `turn ${line.results.length + 1} / ${state.conv?.turns.length || 0} · stateless + stateful back-to-back`;
  } else if (st?.running) {
    stateText = 'llama-server running';
    gpuText = gpu ? `${gpu.name} · ${fmt(gpu.memory_used_mb)} / ${fmt(gpu.memory_total_mb)} MB VRAM · ${fmt(gpu.utilization_pct)}% util` : 'GPU ready';
    meta = `pid ${st.server_pid ?? '—'} · ${st.backend} · ${st.slots} slots · ${st.model}`;
  } else {
    stateText = 'Live GPU offline';
    gpuText = gpu ? `${gpu.name} · ${fmt(gpu.memory_total_mb)} MB VRAM` : 'NVIDIA GPU';
    meta = `first GPU run auto-starts ${st?.backend || 'llama.cpp Vulkan'} (3 slots, full GPU offload)`;
  }
  setText('#live-state', stateText);
  setText('#live-gpu', gpuText);
  setText('#live-meta', meta);
}

function resetLiveSession(closeRemote = true) {
  state.live.generation++;
  if (closeRemote && state.live.sessionId) closeLiveSession(state.live.sessionId);
  state.live.sessionId = null;
  state.live.results = [];
  state.live.view = -1;
  state.live.auto = false;
  state.live.starting = false;
  state.live.error = null;
  renderCustom();
}

function closeLiveSession(sid) {
  fetch('/api/live/close', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sid }),
  }).catch(() => {});
}

function toggleModeUI() {
  const live = state.mode === 'live';
  $('#mode-recorded').classList.toggle('active', !live);
  $('#mode-live').classList.toggle('active', live);
  $('#mode-recorded').setAttribute('aria-selected', String(!live));
  $('#mode-live').setAttribute('aria-selected', String(live));
  $('#live-bar').hidden = !live;
}

async function refreshLiveStatus() {
  try {
    const st = await fetch('/api/live/status').then(r => r.json());
    if (state.mode !== 'live') return;
    state.live.status = st;
    renderLiveBar();
  } catch (err) {
    if (state.mode === 'live') renderLiveBar();
  }
}

function setMode(mode) {
  if (state.mode === mode || state.live.busy || state.live.auto || state.custom.busy) return;
  if (mode === 'live') {
    pause();
    state.mode = 'live';
    state.renderedUpTo = -1;
    resetLiveSession(true);
    toggleModeUI();
    if (state.conv) $('#replay-session-tag').textContent = 'live GPU inference';
    renderLiveBar();
    renderReplay();
    refreshLiveStatus();
  } else {
    pause();
    stopLiveAuto();
    resetLiveSession(true);
    state.mode = 'recorded';
    toggleModeUI();
    state.renderedUpTo = -1;
    $('#chat-scroll').innerHTML = '';
    if (state.conv) $('#replay-session-tag').textContent = state.conv.session;
    renderReplay();
  }
}

async function ensureLiveSession(gen) {
  if (state.live.sessionId) return;
  if (!state.conv) throw new Error('No conversation selected');
  const cid = state.conv.conversation_id;
  const wasRunning = !!(state.live.status && state.live.status.running);
  state.live.starting = !wasRunning;
  renderLiveBar();
  try {
    const res = await fetch('/api/live/session', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ conversation_id: cid }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    if (gen !== state.live.generation) {
      if (data.session_id) closeLiveSession(data.session_id);
      throw new Error('stale live session');
    }
    state.live.sessionId = data.session_id;
    if (data.server) state.live.status = data.server;
    renderLiveBar();
  } finally {
    state.live.starting = false;
    if (state.mode === 'live') renderLiveBar();
  }
}

async function runLiveTurn() {
  if (!state.conv || state.live.busy || state.custom.busy) return false;
  const total = state.conv.turns.length;
  if (state.live.results.length >= total) return false;
  const gen = state.live.generation;
  state.live.busy = true;
  state.live.error = null;
  if (state.mode === 'live') renderReplay();
  try {
    await ensureLiveSession(gen);
    if (gen !== state.live.generation) return false;
    const res = await fetch('/api/live/turn', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: state.live.sessionId }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    if (gen !== state.live.generation) return false;
    if (!data || !data.stateless || !data.stateful) return false;
    state.live.results.push(data);
    state.live.view = state.live.results.length - 1;
    if (data.server) state.live.status = data.server;
    return true;
  } catch (err) {
    if (gen === state.live.generation) {
      const old = state.live.sessionId;
      state.live.sessionId = null;
      state.live.error = err.message || String(err);
      if (old && err.message !== 'stale live session') closeLiveSession(old);
      if (state.mode === 'live') renderReplay();
    }
    return false;
  } finally {
    state.live.busy = false;
    if (state.mode === 'live') renderReplay();
    else renderLiveBar();
  }
}

async function startLiveAuto() {
  if (state.mode !== 'live' || !state.conv) return;
  if (state.live.auto || state.live.busy || state.custom.busy) return;
  const total = state.conv.turns.length;
  if (state.live.results.length >= total) return;
  state.live.auto = true;
  if (state.live.results.length) state.live.view = state.live.results.length - 1;
  renderReplay();
  while (state.live.auto && state.mode === 'live' && state.conv && state.live.results.length < total) {
    const before = state.live.results.length;
    await runLiveTurn();
    if (state.live.results.length === before) break;
    if (state.live.auto && state.live.results.length < total) await sleep(state.speed);
  }
  state.live.auto = false;
  if (state.mode === 'live') renderReplay();
}

function stopLiveAuto() {
  if (!state.live.auto) return;
  state.live.auto = false;
  if (state.mode === 'live') renderReplay();
}

function setText(sel, text) { const el = $(sel); if (el) el.textContent = text; }

function renderReplayCharts(upto, turnsArg) {
  const turns = turnsArg || state.conv.turns;
  const cumHost = $('#chart-cumulative'), latHost = $('#chart-latency');
  if (state.mode === 'recorded' && state.conv && state.conv.recorded === false) {
    const msg = '<div class="chart-empty">Recorded run covers IDs 1–150. Switch to Live GPU inference to measure this conversation.</div>';
    cumHost.innerHTML = msg;
    latHost.innerHTML = msg;
    return;
  }
  if (!turns.length) {
    const empty = `<div class="chart-empty">${state.mode === 'live'
      ? (state.live.busy ? 'Waiting for GPU result…' : 'Run a live turn to see real timings.')
      : 'No data.'}</div>`;
    cumHost.innerHTML = empty;
    latHost.innerHTML = empty;
    return;
  }
  const w = 360, h = 165, pl = 42, pr = 10, pt = 12, pb = 26;
  const n = turns.length;
  const sx = i => pl + (i / Math.max(1, n - 1)) * (w - pl - pr);

  // cumulative time chart
  {
    const maxCum = Math.max(...turns.map(t => Math.max(t.stateless?.cumulative_s || 0, t.stateful?.cumulative_s || 0)), 0.001);
    const sy = v => pt + (1 - v / (maxCum * 1.08)) * (h - pt - pb);
    const yt = niceTicks(maxCum * 1.08, 3);
    let s = axisLeft(yt, sy, pl, pr, w, v => `${fmt(v, 1)}s`);
    for (const [mode, col] of [['stateless', 'var(--stateless)'], ['stateful', 'var(--stateful)']]) {
      const pts = turns.map((t, i) => ({ x: sx(i), y: sy(t[mode]?.cumulative_s || 0) }));
      const full = pts.map((p, i) => `${i ? 'L' : 'M'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ');
      s += `<path d="${full}" fill="none" stroke="${col}" stroke-width="1.4" opacity=".22"/>`;
      const active = pts.slice(0, upto + 1);
      if (active.length) {
        s += `<path d="${active.map((p, i) => `${i ? 'L' : 'M'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ')}" fill="none" stroke="${col}" stroke-width="2.1" stroke-linejoin="round"/>`;
        const p = active[active.length - 1];
        s += `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="3.4" fill="${col}" stroke="var(--paper-2)" stroke-width="1.5"/>`;
      }
    }
    s += `<text x="${w / 2}" y="${h - 4}" text-anchor="middle" fill="var(--svg-muted)" font-size="9.5">turn</text>`;
    s += `<text x="10" y="${h / 2}" transform="rotate(-90 10 ${h / 2})" text-anchor="middle" fill="var(--svg-muted)" font-size="9.5">seconds</text>`;
    svgEl($('#chart-cumulative'), w, h, s);
  }

  // per-turn latency chart
  {
    const maxLat = Math.max(...turns.map(t => Math.max(t.stateless?.latency_ms || 0, t.stateful?.latency_ms || 0)), 1);
    const sy = v => pt + (1 - v / (maxLat * 1.08)) * (h - pt - pb);
    const yt = niceTicks(maxLat * 1.08, 3);
    let s = axisLeft(yt, sy, pl, pr, w, v => `${fmt(v)}ms`);
    for (const [mode, col] of [['stateless', 'var(--stateless)'], ['stateful', 'var(--stateful)']]) {
      const pts = turns.map((t, i) => ({ x: sx(i), y: sy(t[mode]?.latency_ms || 0) }));
      const full = pts.map((p, i) => `${i ? 'L' : 'M'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ');
      s += `<path d="${full}" fill="none" stroke="${col}" stroke-width="1.4" opacity=".22"/>`;
      const active = pts.slice(0, upto + 1);
      if (active.length) {
        s += `<path d="${active.map((p, i) => `${i ? 'L' : 'M'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ')}" fill="none" stroke="${col}" stroke-width="2.1" stroke-linejoin="round"/>`;
        const p = active[active.length - 1];
        s += `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="3.4" fill="${col}" stroke="var(--paper-2)" stroke-width="1.5"/>`;
      }
    }
    s += `<text x="${w / 2}" y="${h - 4}" text-anchor="middle" fill="var(--svg-muted)" font-size="9.5">turn</text>`;
    s += `<text x="10" y="${h / 2}" transform="rotate(-90 10 ${h / 2})" text-anchor="middle" fill="var(--svg-muted)" font-size="9.5">milliseconds</text>`;
    svgEl($('#chart-latency'), w, h, s);
  }
}

function syncCustomButton() {
  const btn = $('#btn-custom-run');
  const reset = $('#btn-custom-reset');
  const locked = state.custom.busy || state.live.busy || state.live.auto;
  if (btn) {
    btn.disabled = locked;
    btn.textContent = state.custom.busy ? 'Running…' : '↑ Send';
  }
  if (reset) {
    reset.disabled = locked || (!state.custom.history.length && !state.custom.sessionId);
  }
}

function customHistoryNote(r) {
  const n = r.context_turns || 0;
  const turns = `${n} prior turn${n === 1 ? '' : 's'}`;
  if (r.history_source === 'dataset') {
    if (r.cache_branch && r.cache_branch.tokens_restored) {
      return `inherited ${turns} · KV snapshot restored (${fmt(r.cache_branch.restore_ms, 1)} ms)`;
    }
    return `inherited ${turns} from live session`;
  }
  if (r.history_source === 'custom') return `continued chat · ${turns}`;
  return 'fresh chat · 0 prior turns';
}

function welcomeHtml() {
  const suggestions = [
    ['Test memory', 'My name is Ada. Remember it.'],
    ['Explain a concept', 'Explain what a KV-cache is in two short sentences.'],
    ['Robot task', 'Write a three-point safety checklist for a warehouse robot.'],
  ];
  return `<div class="chat-welcome">
    <div class="welcome-mark">✦</div>
    <h4>Start a live GPU chat</h4>
    <p>Send a message and watch it run through both inference modes side by side on the same
      model and prompt. Differences you see in speed and cache reuse are real GPU measurements.</p>
    <div class="suggestion-grid">
      ${suggestions.map(([label, prompt]) =>
        `<button class="suggestion" type="button" data-prompt="${esc(prompt)}"><span>${label}</span>${esc(prompt)}</button>`).join('')}
    </div>
  </div>`;
}

function pendingRoundHtml(prompt) {
  return `<div class="chat-round">
    <div class="user-row"><div class="user-bubble">${esc(prompt)}</div></div>
    <div class="assistant-row">
      <div class="assistant-avatar">AI</div>
      <div class="assistant-body">
        <div class="typing-bubble"><span class="typing-dots"><i></i><i></i><i></i></span>Running stateless and stateful inference on the GPU…</div>
      </div>
    </div>
  </div>`;
}

function answerColumnHtml(mode, data) {
  const stateful = mode === 'stateful';
  const label = stateful ? 'Stateful' : 'Stateless';
  const slot = stateful ? 'slot 2 · cache on' : 'slot 0 · cache off';
  const text = data.response_text ? esc(data.response_text) : '<span class="muted">(empty response)</span>';
  const ctx = data.context_tokens || 0;
  const cachedPct = ctx ? data.cached_tokens / ctx : 0;
  const tokPerSec = data.gen_ms > 0 ? data.tokens_generated / (data.gen_ms / 1000) : null;
  return `<section class="inference-col ${mode}">
    <div class="inference-head"><span class="dot"></span><strong>${label}</strong><span class="slot-chip">${slot}</span></div>
    <div class="answer-text">${text}</div>
    <div class="answer-stats">
      <div class="answer-stat"><span>Latency</span><strong>${fmt(data.latency_ms, 1)} ms</strong></div>
      <div class="answer-stat"><span>KV-cache hit</span><strong>${pct(cachedPct)} · ${fmt(data.cached_tokens)} tok</strong></div>
      <div class="answer-stat"><span>Fresh prefill</span><strong>${fmt(data.prefill_tokens)} tok</strong></div>
      <div class="answer-stat"><span>Gen speed</span><strong>${tokPerSec != null ? `${fmt(tokPerSec, 1)} tok/s` : '—'}</strong></div>
    </div>
  </section>`;
}

function diffHtml(cmp) {
  if (cmp.identical) return '<span class="diff-note">Answers are byte-for-byte identical (greedy decoding on the same prompt).</span>';
  return (cmp.diff || []).map(seg => {
    if (seg.type === 'equal') return `<span class="diff-eq">${esc(seg.text)}</span>`;
    if (seg.type === 'replace') return `<span class="diff-del">${esc(seg.stateless)}</span><span class="diff-ins">${esc(seg.stateful)}</span>`;
    if (seg.type === 'delete') return `<span class="diff-del">${esc(seg.stateless)}</span>`;
    return `<span class="diff-ins">${esc(seg.stateful)}</span>`;
  }).join('');
}

function hardwareCardHtml(label, data, mode) {
  const tokPerSec = data.gen_ms > 0 ? data.tokens_generated / (data.gen_ms / 1000) : null;
  const row = (name, value) => `<div class="hw-row"><span>${name}</span><strong>${value}</strong></div>`;
  return `<div class="hw-card ${mode}">
    <div class="hw-head"><span class="dot"></span><strong>${label}</strong></div>
    <div class="hw-rows">
      ${row('Latency', `${fmt(data.latency_ms, 1)} ms`)}
      ${row('Prefill / prompt time', `${fmt(data.prompt_ms, 1)} ms`)}
      ${row('Generation time', `${fmt(data.gen_ms, 1)} ms`)}
      ${row('Context tokens', fmt(data.context_tokens))}
      ${row('Freshly prefilled', `${fmt(data.prefill_tokens)} tok`)}
      ${row('KV-cache reused', `${fmt(data.cached_tokens)} tok (${pct(data.context_tokens ? data.cached_tokens / data.context_tokens : 0)})`)}
      ${row('Generation speed', tokPerSec != null ? `${fmt(tokPerSec, 1)} tok/s` : '—')}
      ${row('GPU VRAM peak', `${fmt(data.gpu_memory_mb, 1)} MB`)}
    </div>
  </div>`;
}

function customRoundHtml(r, index) {
  const sl = r.stateless, sf = r.stateful, cmp = r.comparison, hw = r.hardware;
  const identical = !!cmp.identical;
  const gpu = hw.gpu || {};
  const speedup = hw.latency_speedup != null
    ? Number(hw.latency_speedup)
    : (sf.latency_ms ? sl.latency_ms / sf.latency_ms : null);
  const hwStats = [
    ['Latency ratio (stateless / stateful)', speedup != null ? `${fmt(speedup, 2)}×` : '—'],
    ['Prefill work saved', `${fmt(hw.prefill_reduction_pct, 1)}%`],
    ['Stateful KV-cache hit', `${fmt(hw.cached_pct_stateful, 1)}%`],
    ['GPU VRAM peak', `${fmt(sl.gpu_memory_mb, 1)} MB`],
  ];
  const perfChips = [
    `<span class="perf-chip"><b>${fmt(sl.latency_ms, 1)} ms</b> stateless</span>`,
    `<span class="perf-chip"><b>${fmt(sf.latency_ms, 1)} ms</b> stateful</span>`,
    speedup != null ? (speedup >= 1
      ? `<span class="perf-chip"><b>${fmt(speedup, 2)}×</b> faster stateful</span>`
      : `<span class="perf-chip"><b>${fmt(1 / speedup, 2)}×</b> faster stateless</span>`) : '',
    `<span class="perf-chip"><b>${fmt(hw.prefill_reduction_pct, 1)}%</b> less prefill</span>`,
    `<span class="perf-chip"><b>${fmt(hw.cached_pct_stateful, 1)}%</b> KV-cache hit</span>`,
  ].filter(Boolean).join('');
  const noCacheNote = sf.cached_tokens === 0
    ? `<div class="hw-note">Stateful had no cached prefix on this turn (new chat or cold slot), so both modes prefilled the full context. Follow-up prompts should reuse this round's KV-cache.</div>`
    : '';
  const diffBlock = identical ? '' :
    `<div class="diff-panel"><span class="diff-label">Word diff</span>${diffHtml(cmp)}</div>`;
  const note = identical
    ? 'Same model, same prompt, greedy decoding — cache reuse changes speed, not wording.'
    : 'The outputs diverged; the stateful reply is stored as the shared assistant turn for the next round.';
  return `<div class="chat-round">
    <div class="user-row"><div class="user-bubble">${esc(r.prompt)}</div></div>
    <div class="assistant-row">
      <div class="assistant-avatar">AI</div>
      <div class="assistant-body">
        <div class="assistant-meta">
          <span class="round-label">Round ${r.round ?? (index + 1)}</span>
          <span class="tag">${esc(customHistoryNote(r))}</span>
          <span class="tag">${fmt(sl.context_tokens)} context tok</span>
          <span class="tag">max ${fmt(r.max_tokens)} new tok</span>
        </div>
        <div class="dual-answers">${answerColumnHtml('stateless', sl)}${answerColumnHtml('stateful', sf)}</div>
        <div class="answer-compare">
          <div class="compare-status">
            <span class="match-badge ${identical ? 'identical' : 'different'}">${identical ? '✓ Identical answer' : '≠ Answers differ'} · ${fmt(cmp.similarity_pct, 1)}% similarity</span>
            <span class="compare-note">${note}</span>
          </div>
          <div class="perf-chips">${perfChips}</div>
        </div>
        ${diffBlock}
        <details class="round-details">
          <summary>Performance &amp; hardware details</summary>
          <div class="details-body">
            <div class="compare-metrics">
              <div class="cm"><span>Word-sequence similarity</span><strong>${fmt(cmp.similarity_pct, 1)}%</strong></div>
              <div class="cm"><span>Character similarity</span><strong>${fmt(cmp.char_similarity_pct, 1)}%</strong></div>
              <div class="cm"><span>Token Jaccard overlap</span><strong>${fmt(cmp.token_jaccard_pct, 1)}%</strong></div>
              <div class="cm"><span>Exact match</span><strong>${identical ? 'Yes' : 'No'}</strong></div>
            </div>
            <div class="hw-summary">
              ${hwStats.map(([label, val]) => `<div class="hw-stat"><span>${label}</span><strong>${esc(String(val))}</strong></div>`).join('')}
            </div>
            <div class="hw-cards">
              ${hardwareCardHtml('Stateless · slot 0 · cache off', sl, 'stateless')}
              ${hardwareCardHtml('Stateful · slot 2 · cache on', sf, 'stateful')}
            </div>
            ${noCacheNote}
            <div class="hw-note">${esc(gpu.name || 'NVIDIA GPU')} · ${esc(hw.backend || 'llama.cpp Vulkan')} · ${fmt(hw.slots || 3)} slots · ${esc(hw.model || 'Qwen2.5-1.5B')}</div>
          </div>
        </details>
      </div>
    </div>
  </div>`;
}

function renderCustom() {
  const c = state.custom;
  const ctx = $('#custom-context-tag'), status = $('#custom-status'), results = $('#custom-results');
  if (!ctx || !status || !results) return;
  syncCustomButton();
  const last = c.history[c.history.length - 1];
  if (last) {
    const turns = last.history_turns_after ?? ((last.context_turns || 0) + 1);
    ctx.textContent = `persistent chat · ${turns} turn${turns === 1 ? '' : 's'} in history`;
  } else if (state.live.sessionId) {
    ctx.textContent = 'new chat · will inherit live session history';
  } else {
    ctx.textContent = 'new chat · empty history';
  }
  status.classList.toggle('error', !!c.error);
  if (c.error) {
    status.textContent = c.error;
  } else if (c.busy) {
    status.textContent = c.history.length
      ? `Running round ${c.history.length + 1} on both slots…`
      : 'Running your prompt through stateless and stateful inference on the GPU…';
  } else if (c.history.length) {
    status.textContent = `Persistent chat · ${c.history.length} round${c.history.length === 1 ? '' : 's'} · follow-up prompts keep history and stateful KV-cache warm.`;
  } else if (state.mode === 'live' && state.live.sessionId) {
    status.textContent = 'Type a message to start a custom chat; the active live session history is inherited as the first context.';
  } else {
    status.textContent = 'Live GPU inference runs both slots on the same prompt; only the KV-cache policy differs.';
  }
  if (!c.history.length && !c.busy) {
    results.innerHTML = welcomeHtml();
    results.scrollTop = 0;
    return;
  }
  results.innerHTML = c.history.map((r, i) => customRoundHtml(r, i)).join('') +
    (c.busy ? pendingRoundHtml(c.pending || '') : '');
  results.scrollTop = results.scrollHeight;
}

function autoResizeCustomPrompt() {
  const el = $('#custom-prompt');
  if (!el) return;
  el.style.height = 'auto';
  el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
}

async function runCustomPrompt() {
  if (state.custom.busy || state.live.busy || state.live.auto) return;
  if (!state.conv) return;
  const promptEl = $('#custom-prompt');
  const prompt = promptEl.value.trim();
  if (!prompt) {
    state.custom.error = 'Enter a prompt first.';
    renderCustom();
    return;
  }
  const maxTokens = Number($('#custom-max-tokens').value) || 128;
  const priorSessionId = state.custom.sessionId;
  state.custom.busy = true;
  state.custom.pending = prompt;
  state.custom.error = null;
  renderCustom();
  renderReplay();
  try {
    const res = await fetch('/api/live/prompt', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        prompt,
        max_tokens: maxTokens,
        session_id: state.live.sessionId || null,
        custom_session_id: state.custom.sessionId || null,
      }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    if (priorSessionId && data.custom_session_id !== priorSessionId) {
      state.custom.history = [];
    }
    state.custom.sessionId = data.custom_session_id;
    state.custom.history.push(data);
    promptEl.value = '';
    autoResizeCustomPrompt();
    if (data.server) state.live.status = data.server;
  } catch (err) {
    state.custom.error = err.message || String(err);
  } finally {
    state.custom.busy = false;
    state.custom.pending = null;
    renderCustom();
    if (state.conv) renderReplay();
  }
}

function resetCustomSession(clearInput = true) {
  if (state.custom.busy) return;
  if (state.custom.sessionId) closeLiveSession(state.custom.sessionId);
  state.custom.sessionId = null;
  state.custom.pending = null;
  state.custom.history = [];
  state.custom.error = null;
  if (clearInput) {
    const p = $('#custom-prompt');
    if (p) p.value = '';
    autoResizeCustomPrompt();
  }
  renderCustom();
}

function wireControls() {
  const themeBtn = $('#theme-toggle');
  const syncThemeToggle = () => {
    if (!themeBtn) return;
    const night = document.documentElement.dataset.theme === 'night';
    themeBtn.textContent = night ? '☀ Day' : '☾ Night';
    themeBtn.setAttribute('aria-label', night ? 'Switch to day mode' : 'Switch to night mode');
  };
  if (themeBtn) {
    themeBtn.addEventListener('click', () => {
      const night = document.documentElement.dataset.theme === 'night';
      if (night) delete document.documentElement.dataset.theme;
      else document.documentElement.dataset.theme = 'night';
      try { localStorage.setItem('slb-theme', night ? 'day' : 'night'); } catch (e) {}
      syncThemeToggle();
    });
    syncThemeToggle();
  }
  const sel = $('#conversation-select');
  sel.addEventListener('change', () => loadConversation(Number(sel.value), false));
  $('#btn-play').addEventListener('click', () => {
    if (state.mode === 'live') {
      if (state.live.auto) stopLiveAuto();
      else startLiveAuto();
    } else {
      state.playing ? pause() : startPlay();
    }
  });
  $('#mode-recorded').addEventListener('click', () => setMode('recorded'));
  $('#mode-live').addEventListener('click', () => setMode('live'));
  $('#btn-custom-run').addEventListener('click', runCustomPrompt);
  $('#btn-custom-reset').addEventListener('click', () => resetCustomSession(true));
  const customPrompt = $('#custom-prompt');
  customPrompt.addEventListener('input', autoResizeCustomPrompt);
  customPrompt.addEventListener('keydown', e => {
    if (e.isComposing) return;
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      runCustomPrompt();
    }
  });
  $('#custom-results').addEventListener('click', e => {
    const suggestion = e.target.closest('.suggestion');
    if (!suggestion || state.custom.busy || state.live.busy || state.live.auto) return;
    customPrompt.value = suggestion.dataset.prompt || '';
    autoResizeCustomPrompt();
    customPrompt.focus();
    runCustomPrompt();
  });
  $('#btn-restart').addEventListener('click', () => {
    if (state.mode === 'live') {
      if (state.live.busy) return;
      resetLiveSession(true);
      renderReplay();
    } else {
      pause();
      state.turnIndex = 0;
      renderReplay();
    }
  });
  $('#btn-prev').addEventListener('click', () => {
    if (state.mode === 'live') {
      if (state.live.busy) return;
      if (state.live.view > 0) {
        state.live.view--;
        renderReplay();
      }
    } else {
      pause();
      if (state.turnIndex > 0) {
        state.turnIndex--;
        renderReplay();
      }
    }
  });
  $('#btn-next').addEventListener('click', () => {
    if (state.mode === 'live') {
      if (state.live.busy) return;
      const count = state.live.results.length;
      if (state.live.view < count - 1) {
        state.live.view++;
        renderReplay();
      } else if (state.conv && count < state.conv.turns.length) {
        runLiveTurn();
      }
    } else {
      pause();
      if (state.conv && state.turnIndex < state.conv.turns.length - 1) {
        state.turnIndex++;
        renderReplay();
      }
    }
  });
  $('#speed-select').addEventListener('change', e => {
    state.speed = Number(e.target.value);
    if (state.playing) {
      clearInterval(state.timer);
      state.timer = setInterval(tick, state.speed);
    }
  });
  $('#conv-search').addEventListener('input', renderConversationTable);
  $('#filter-length').addEventListener('change', renderConversationTable);
  $('#filter-topic').addEventListener('change', renderConversationTable);
}

function tick() {
  if (!state.conv || state.mode !== 'recorded') return;
  if (state.turnIndex >= state.conv.turns.length - 1) { pause(); return; }
  state.turnIndex++;
  renderReplay();
}

function startPlay() {
  if (!state.conv || state.mode !== 'recorded' || state.custom.busy || state.conv.recorded === false) return;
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
  if (state.mode === 'recorded') {
    const b = $('#btn-play');
    if (b) b.textContent = '▶ Play';
  }
}

boot().catch(err => {
  console.error(err);
  document.body.insertAdjacentHTML('beforeend', `<div style="position:fixed;bottom:16px;left:16px;right:16px;background:var(--coral-soft);border:3px solid var(--ink);color:var(--ink);box-shadow:var(--shadow);padding:12px 16px;font-family:var(--mono);font-weight:700;z-index:99">Demo failed to load data: ${esc(err.message)}</div>`);
});

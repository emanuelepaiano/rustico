// Dashboard: live throughput, latency, memory, caches, speculation, expert heatmap, router, requests.
import { $, fmt, mb, esc, onStats, api, toast, getRefresh, setRefresh, onRefresh, refreshNow } from './util.js';

const N = 240;
const hist = { dec: [], pre: [], hit: [] };
let prev = null;
const push = (a, v) => { a.push(v); if (a.length > N) a.shift(); };

function chart(c, series, unit = '') {
  const d = devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight;
  if (!w) return;
  c.width = w * d; c.height = h * d;
  const x = c.getContext('2d'); x.scale(d, d); x.clearRect(0, 0, w, h);
  const st = getComputedStyle(document.body), mut = st.getPropertyValue('--mut'), line = st.getPropertyValue('--line');
  let mx = 0;
  for (const s of series) for (const v of s.data) if (v != null && v > mx) mx = v;
  mx = (mx || 1) * 1.1;
  const L = 38, B = 14;
  x.font = '11px system-ui'; x.fillStyle = mut; x.strokeStyle = line; x.lineWidth = 1;
  for (let i = 0; i <= 3; i++) {
    const y = 4 + (h - B - 8) * i / 3;
    x.beginPath(); x.moveTo(L, y); x.lineTo(w, y); x.stroke();
    x.fillText(fmt(mx * (1 - i / 3), mx < 10 ? 1 : 0) + unit, 0, y + 3);
  }
  for (const s of series) {
    x.strokeStyle = st.getPropertyValue(s.color); x.fillStyle = x.strokeStyle; x.lineWidth = 1.6;
    if (s.bars) {
      const n = s.data.length, bw = Math.min(18, Math.max(2, (w - L) / Math.max(n, 1) - 2));
      s.data.forEach((v, i) => { if (v != null) { const bh = (h - B - 8) * v / mx; x.fillRect(L + i * (bw + 2), h - B - bh, bw, bh); } });
      continue;
    }
    x.beginPath(); let pen = false;
    s.data.forEach((v, i) => {
      if (v == null) { pen = false; return; }
      const px = L + (w - L) * i / Math.max(s.n - 1, 1), py = 4 + (h - B - 8) * (1 - v / mx);
      pen ? x.lineTo(px, py) : x.moveTo(px, py); pen = true;
    });
    x.stroke();
  }
  c._meta = { series, unit, L, w };
  if (!c._tip) {
    c._tip = true;
    c.addEventListener('mousemove', e => {
      const m = c._meta;
      if (!m || !m.series.length) return;
      const r = c.getBoundingClientRect(), rel = (e.clientX - r.left - m.L) / Math.max(m.w - m.L, 1);
      if (rel < 0 || rel > 1) { c.title = ''; return; }
      const parts = m.series.map(s => {
        const n = s.n || s.data.length;
        const idx = Math.min(s.data.length - 1, Math.max(0, Math.round(rel * Math.max(n - 1, 1))));
        const v = s.data[idx];
        return v == null ? null : (s.label ? s.label + ': ' : '') + fmt(v, v < 10 ? 1 : 0) + m.unit;
      }).filter(Boolean);
      c.title = parts.join(' · ');
    });
  }
}

function heat(c, s) {
  const hm = s.device.heatmap;
  if (!hm) return;
  const d = devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight;
  c.width = w * d; c.height = h * d;
  const x = c.getContext('2d'); x.scale(d, d);
  const cw = w / hm.experts, ch = h / hm.layers;
  for (let l = 0; l < hm.layers; l++) for (let e = 0; e < hm.experts; e++) {
    const i = l * hm.experts + e, v = hm.heat[i] / 255, r = hm.resident[i] == '1';
    x.fillStyle = r ? `rgba(27,170,140,${.25 + .75 * v})` : `rgba(217,119,6,${.05 + .9 * v})`;
    x.fillRect(e * cw, l * ch, Math.ceil(cw), Math.ceil(ch));
  }
}

const kv = (e, rows) => { e.innerHTML = rows.map(([k, v]) => `<span>${k}</span><span>${v}</span>`).join(''); };
const pc = v => fmt(100 * v, 1) + ' %';

// CPU/GPU clocks and temperatures, with the reasons when the machine is slowing down: a
// throttled run says nothing about the engine (M4, D-029).
export function hardware(box, warn, hw, device) {
  if (!hw) { box.innerHTML = ''; return; }
  const rows = [], w = [];
  const c = hw.cpu, gpus = hw.gpus || [];
  if (c && c.mhz_mean != null) {
    rows.push(['CPU clock (mean / peak / limit)', `${fmt(c.mhz_mean, 0)} / ${fmt(c.mhz_peak, 0)} / ${fmt(c.mhz_limit, 0)} MHz`]);
    if (c.mhz_mean < 0.6 * c.mhz_limit && c.temp_c > 88) w.push(`CPU throttling: ${fmt(c.mhz_mean, 0)} MHz at ${fmt(c.temp_c, 0)} °C`);
  }
  if (c && c.temp_c != null) rows.push(['CPU temperature', fmt(c.temp_c, 0) + ' °C']);
  // The GPU the engine runs on comes from the backend name ("cuda", "sycl:Intel(R) …", "vulkan:…").
  const d = (device || '').toLowerCase();
  const inUse = g => g.vendor === 'nvidia' ? d.startsWith('cuda') || d.includes('nvidia') : g.vendor === 'intel' ? d.includes('intel') : false;
  const num = (v, unit) => v == null ? '–' : fmt(v, 0) + unit;
  for (const g of gpus) {
    const use = inUse(g);
    rows.push([`<b>${esc(g.name)}</b>`, use ? '<b class="ok">in use</b>' : '<span class="mut">idle (not used)</span>']);
    rows.push(['GPU clock', `${num(g.mhz, '')} / ${num(g.mhz_max, '')} MHz`], ['GPU temperature', num(g.temp_c, ' °C') + (g.vram_temp_c != null ? ` · VRAM ${num(g.vram_temp_c, ' °C')}` : '')], ['GPU power', num(g.power_w, ' W')], ['GPU utilization', num(g.util_pct, ' %')]);
    if (g.fan_rpm != null) rows.push(['Fan', num(g.fan_rpm, ' rpm')]);
    if (g.throttle && g.throttle.length) w.push(`${g.name} throttling: ${g.throttle.join(', ')}`);
  }
  if (!rows.length) rows.push(['', 'no sensors available']);
  warn.innerHTML = w.map(t => `<p class="err" style="margin:0 0 6px"><b>⚠ ${esc(t)}</b></p>`).join('');
  kv(box, rows);
}

export function mount(root) {
  root.innerHTML = `
  <div class="refresh"><label>Refresh <select id="rf" aria-label="Refresh period">
    <option value="500">every 0.5 s</option><option value="1000">every 1 s</option><option value="2000">every 2 s</option>
    <option value="5000">every 5 s</option><option value="10000">every 10 s</option><option value="30000">every 30 s</option><option value="0">paused</option></select></label>
   <button id="rn" class="s" title="Fetch the stats now">Refresh now</button>
   <span class="mstate" id="ms"></span><button id="mu" class="s" hidden></button>
   <span class="mut" id="upd"></span></div>
  <div class="card" style="margin-bottom:14px"><div class="big" id="top"></div></div>
  <div class="grid">
   <div class="card"><h2>Throughput (tokens/s)</h2><canvas id="c-tp"></canvas><div class="legend"><span><i style="background:var(--a)"></i>decode</span><span><i style="background:var(--c)"></i>prefill</span></div></div>
   <div class="card"><h2>Latency per request (ms)</h2><canvas id="c-lat"></canvas><div class="legend"><span><i style="background:var(--b)"></i>time to first token</span><span><i style="background:var(--a)"></i>inter-token (decode)</span></div></div>
   <div class="card"><h2>Memory</h2><div id="mem"></div></div>
   <div class="card"><h2>Hardware</h2><div id="hwwarn"></div><div class="kv" id="hw"></div></div>
   <div class="card"><h2>Caches</h2><div class="kv" id="cache"></div></div>
   <div class="card"><h2>Speculative decoding</h2><div class="kv" id="spec"></div></div>
   <div class="card"><h2>Expert cache hit rate (bytes)</h2><canvas id="c-hit"></canvas></div>
   <div class="card wide"><h2>Experts per layer</h2><canvas id="c-heat" style="height:260px"></canvas>
    <div class="legend"><span><i style="background:#1baa8c"></i>in VRAM</span><span><i style="background:#d97706"></i>in RAM</span><span>brightness: recent use</span></div></div>
   <div class="card wide hide" id="advice-card"><h2>Suggestions</h2><div id="advice"></div></div>
   <div class="card wide hide" id="router-card"><h2>Router (upstreams)</h2><div style="overflow:auto"><table id="router"></table></div></div>
   <div class="card wide"><h2>Running now</h2><div style="overflow:auto"><table id="live"></table></div></div>
   <div class="card wide"><h2>Recent requests</h2><div style="overflow:auto"><table id="reqs"></table></div></div>
  </div>`;
  const q = s => $(s, root);
  const rf = q('#rf');
  rf.value = String(getRefresh());
  if (rf.value !== String(getRefresh())) { rf.append(new Option(`every ${getRefresh() / 1000} s`, getRefresh())); rf.value = String(getRefresh()); }
  rf.onchange = () => setRefresh(+rf.value);
  q('#rn').onclick = () => refreshNow().catch(() => {});

  // Model: loaded / unloaded by hand (or after --idle-unload); the next request loads it again.
  const mu = q('#mu'), ms = q('#ms');
  let model = null, modelTimer = 0;
  function showModel(m) {
    if (!m) return;
    model = m;
    const st = m.state;
    ms.innerHTML = `<i class="mdot ${esc(st)}"></i><span>model ${esc(st)}${st === 'loaded' && m.idle_unload_s ? ` · unloads after ${fmt(m.idle_unload_s, 1)} s idle` : ''}${m.error ? ' · ' + esc(m.error) : ''}</span>`;
    mu.hidden = !m.can_unload;
    mu.textContent = { loaded: 'Unload model', unloaded: 'Load model', loading: 'Loading…', unloading: 'Unloading…' }[st] || st;
    mu.disabled = st === 'loading' || st === 'unloading';
    mu.title = st === 'loaded' ? 'Stops the running requests and frees the RAM and the GPU memory' : 'Loads the model (a request does it too)';
    // While it changes, ask often: the stats stream may be paused.
    clearTimeout(modelTimer);
    if (st === 'loading' || st === 'unloading') modelTimer = setTimeout(() => api('/api/model').then(showModel).catch(() => {}), 700);
  }
  mu.onclick = async () => {
    try {
      if (model?.state === 'loaded') {
        const busy = prev && prev.load.decoding + prev.load.prefilling + prev.load.queued;
        if (busy && !confirm('Requests are running: unloading the model stops them. Unload anyway?')) return;
        showModel(await api('/api/model/unload', { method: 'POST' }));
      } else if (model?.state === 'unloaded') {
        showModel(await api('/api/model/load', { method: 'POST' }));
      }
    } catch (e) { toast(e.message); }
  };
  api('/api/model').then(showModel).catch(() => {});
  const offRf = onRefresh(ms => { rf.value = String(ms); restartLive(); });

  function onSnap(s) {
    const st = s.stats;
    if (prev && prev !== s) {
      const p = prev.stats, dd = st.decode_seconds - p.decode_seconds, dp = st.prefill_seconds - p.prefill_seconds;
      push(hist.dec, dd > 0 ? (st.generated_tokens - p.generated_tokens) / dd : null);
      push(hist.pre, dp > 0 ? ((st.prompt_tokens - st.cached_tokens) - (p.prompt_tokens - p.cached_tokens)) / dp : null);
      const g = s.device.gauges, o = prev.device.gauges;
      const hb = g.expert_cache_hit_bytes - o.expert_cache_hit_bytes, mbs = g.expert_cache_miss_bytes - o.expert_cache_miss_bytes;
      push(hist.hit, g.expert_cache_hit_bytes != null && hb + mbs > 0 ? 100 * hb / (hb + mbs) : null);
    }
    prev = s;
    showModel(s.lifecycle);
    q('#upd').textContent = 'updated ' + new Date().toLocaleTimeString();
    const rec = s.recent.filter(r => r.reason != 'cancelled'), hasD = rec.filter(r => r.decode_tok_s > 0);
    const mean = a => a.length ? a.reduce((x, y) => x + y, 0) / a.length : null;
    q('#top').innerHTML = [
      [s.load.decoding + s.load.prefilling + ' / ' + s.n_slots, 'slots busy (' + s.load.queued + ' queued)'],
      [fmt(hist.dec.filter(v => v != null).slice(-1)[0]), 'decode tok/s'],
      [fmt(mean(hasD.slice(0, 20).map(r => r.decode_tok_s))), 'decode tok/s (last 20 requests)'],
      [fmt(mean(rec.slice(0, 20).map(r => r.ttft_ms)), 0) + ' ms', 'TTFT (last 20)'],
      [fmt(st.generated_tokens, 0), 'tokens generated'],
      [st.requests_done + ' / ' + st.requests_failed, 'done / failed'],
      [fmt(s.uptime_s / 60, 0) + ' min', s.model + ' · ' + s.n_slots + '×' + s.n_ctx + ' ctx'],
    ].map(([b, l]) => `<div><b>${esc(b)}</b><span>${esc(l)}</span></div>`).join('');
    hist.dec.n = hist.pre.n = hist.hit.n = N;
    chart(q('#c-tp'), [{ data: hist.dec, color: '--a', n: N, label: 'decode' }, { data: hist.pre, color: '--c', n: N, label: 'prefill' }], ' tok/s');
    const rr = rec.slice(0, 60).reverse();
    chart(q('#c-lat'), [{ data: rr.map(r => r.ttft_ms), color: '--b', bars: true, label: 'TTFT' }, { data: rr.map(r => r.decode_tok_s > 0 ? 1000 / r.decode_tok_s : null), color: '--a', n: rr.length, label: 'inter-token' }], ' ms');
    chart(q('#c-hit'), [{ data: hist.hit, color: '--a', n: N, label: 'hit rate' }], '%');
    const g = s.device.gauges, c0 = s.cache;
    const bar = (l, v, m) => `<div>${l}: ${mb(v)}${m ? ' / ' + mb(m) : ''}</div><div class="bar"><i style="width:${m ? Math.min(100, 100 * v / m) : 0}%"></i></div>`;
    const hs = s.host, pin = g.host_pinned_bytes;
    q('#mem').innerHTML = (g.vram_pool_in_use_bytes == null ? '<div class="mut">no memory report from this backend</div>'
      : '<div class="mut" style="font-size:12px">GPU</div>' + bar('VRAM pool in use', g.vram_pool_in_use_bytes, g.vram_pool_budget_bytes) + bar('VRAM pool peak', g.vram_pool_peak_bytes, g.vram_pool_budget_bytes)
      + (g.kv_paged_used_bytes != null ? bar('K/V rows (paged)', g.kv_paged_used_bytes, g.kv_paged_mapped_bytes) : '')
      + (g.expert_cache_uploads != null ? `<div class="kv"><span>experts uploaded to VRAM</span><span>${fmt(g.expert_cache_uploads, 0)} (${mb(g.expert_cache_upload_bytes)})</span></div>` : ''))
      + (hs ? '<div class="mut" style="font-size:12px;margin-top:10px">Host RAM</div>' + bar('machine in use', hs.total - hs.available, hs.total) + bar('process heap (caches, buffers)', hs.rss_anon, hs.total) + bar('process mapped model (resident)', hs.rss_file, hs.total) + (pin != null ? bar('pinned (DMA, staging, K/V in RAM)', pin, g.host_pinned_peak_bytes) : '') : '')
      + (c0.prefix_ram ? bar('prefix cache (RAM tier)', c0.prefix_ram.bytes_used, c0.prefix_ram.bytes_budget) : '');
    const pr = c0.prefix_ram, dk = c0.prefix_disk, ng = c0.ngram;
    kv(q('#cache'), [['slot reuse (prompt tokens)', pc(c0.slot_hit_rate)], ['prefix cache restores', c0.prefix_restores + ' (' + fmt(c0.prefix_restored_tokens, 0) + ' tokens)'], ['prefix cache hit rate', pc(c0.prefix_hit_rate)],
      ...(pr ? [['RAM tier', mb(pr.bytes_used) + ' / ' + mb(pr.bytes_budget)], ['RAM blocks inserted / evicted', pr.inserted_blocks + ' / ' + pr.evicted_blocks]] : []),
      ...(dk ? [['disk tier hit rate', pc(dk.hit_rate)], ['disk written', mb(dk.written_bytes)]] : []),
      ...(ng ? [['n-gram contexts', fmt(ng.contexts, 0)], ['n-gram hit rate', pc(ng.hit_rate)]] : [])]);
    const sp = s.spec;
    kv(q('#spec'), sp ? [['mode', (sp.mtp ? 'mtp + ' : '') + 'n-gram' + (sp.force ? ' (forced)' : ' (cost-gated)')], ['acceptance (drafted tokens)', pc(st.spec_drafted ? st.spec_accepted / st.spec_drafted : 0)], ['verification passes', fmt(st.spec_verifies, 0)], ['rollbacks', fmt(st.spec_rollbacks, 0)], ['decode step', fmt(sp.decode_ms) + ' ms'], ['verify per token', fmt(sp.verify_ms_per_token) + ' ms'], ['rollback', fmt(sp.rollback_ms) + ' ms'], ...(sp.draft_ms != null ? [['MTP draft step', fmt(sp.draft_ms) + ' ms']] : [])] : [['speculation', 'off (--spec ngram|mtp)']]);
    hardware(q('#hw'), q('#hwwarn'), s.hw, s.backend);
    heat(q('#c-heat'), s);
    q('#advice-card').classList.toggle('hide', !(s.advice && s.advice.length));
    if (s.advice) q('#advice').innerHTML = s.advice.map(a => `<p style="margin:6px 0"><b style="color:${a.level == 'warn' ? 'var(--bad)' : 'var(--a)'}">${a.level == 'warn' ? '⚠' : 'ℹ'} ${esc(a.title)}</b><br><span class="mut">${esc(a.detail)}</span></p>`).join('');
    q('#router-card').classList.toggle('hide', !s.router);
    if (s.router) q('#router').innerHTML = '<tr><th>upstream</th><th>state</th><th>priority</th><th>weight</th><th>in flight</th><th>requests</th><th>failures</th><th>as fallback</th><th>avg to first byte ms</th><th>models</th><th>last error</th></tr>' + s.router.map(u => `<tr><td>${esc(u.name)}</td><td style="color:${u.state == 'up' ? 'var(--a)' : u.state == 'unknown' ? 'var(--mut)' : 'var(--bad)'}">${esc(u.state)}</td><td>${u.priority}</td><td>${u.weight}</td><td>${u.in_flight}</td><td>${u.requests}</td><td>${u.failures}</td><td>${u.fallbacks_in}</td><td>${fmt(u.avg_ms, 0)}</td><td style="text-align:left">${esc((u.models || []).slice(0, 4).join(', '))}</td><td style="text-align:left">${esc(u.last_error || '')}</td></tr>`).join('');
    q('#reqs').innerHTML = '<tr><th>id</th><th>finish</th><th>prompt</th><th>cached</th><th>generated</th><th>queued ms</th><th>TTFT ms</th><th>prefill tok/s</th><th>decode tok/s</th></tr>' + s.recent.slice(0, 25).map(r => `<tr><td>${r.id}</td><td>${esc(r.reason)}</td><td>${r.prompt_tokens}</td><td>${r.cached_tokens}</td><td>${r.generated}</td><td>${fmt(r.queued_ms, 0)}</td><td>${fmt(r.ttft_ms, 0)}</td><td>${fmt(r.prefill_tok_s, 0)}</td><td>${fmt(r.decode_tok_s)}</td></tr>`).join('');
  }

  // Running requests: polled faster than the snapshot, with a cancel button.
  async function live() {
    try {
      const j = await api('/api/requests');
      const t = q('#live');
      if (!t) return;
      t.innerHTML = '<tr><th>id</th><th>kind</th><th>state</th><th>prompt</th><th>generated</th><th>thinking tokens</th><th>decode tok/s</th><th>elapsed ms</th><th>TTFT ms</th><th></th></tr>' + (j.running.length ? j.running.map(r => `<tr><td>${r.id}</td><td>${r.kind}${r.stream ? ' (stream)' : ''}</td><td>${r.state}</td><td>${r.prompt_tokens}</td><td>${r.generated}</td><td>${r.think_tokens || '–'}</td><td>${r.decode_tok_s != null ? fmt(r.decode_tok_s) : '–'}</td><td>${r.elapsed_ms}</td><td>${r.ttft_ms ?? '–'}</td><td><button class="d" data-c="${r.id}">Cancel</button></td></tr>`).join('') : '<tr><td colspan="10" class="mut" style="text-align:left">nothing running</td></tr>');
    } catch { /* offline: the header shows it */ }
  }
  root.addEventListener('click', async e => {
    const id = e.target.dataset && e.target.dataset.c;
    if (id) { try { await api(`/api/requests/${id}/cancel`, { method: 'POST' }); } catch { /* already done */ } live(); }
  });
  // "Running now" follows the same period as the stats (at least every 5 s, so a stop is not stale).
  let t = 0;
  function restartLive() { clearInterval(t); const ms = getRefresh(); t = ms ? setInterval(live, Math.max(ms, 1000)) : 0; }
  restartLive(); live();
  q('#rn').addEventListener('click', live);
  const off = onStats(onSnap);
  return () => { clearInterval(t); clearTimeout(modelTimer); off(); offRf(); };
}

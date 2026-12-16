// Config: what the server runs with, the model's capabilities and the hardware it reports.
import { $, api, fmt, mb, esc, onStats } from './util.js';

export function mount(root) {
  root.innerHTML = `<div class="grid">
   <div class="card"><h2>Server</h2><div class="kv" id="cfg"></div></div>
   <div class="card"><h2>Engine</h2><div class="kv" id="eng"></div></div>
   <div class="card"><h2>Device</h2><div class="kv" id="dev"></div></div>
   <div class="card"><h2>Props</h2><pre class="raw" id="props"></pre></div></div>`;
  const q = s => $(s, root);
  const kv = (e, rows) => { e.innerHTML = rows.map(([k, v]) => `<span>${esc(k)}</span><span>${esc(v)}</span>`).join(''); };
  const yn = b => b ? 'yes' : 'no';
  api('/api/config').then(c => kv(q('#cfg'), [['model', c.model], ['version', c.version], ['context per slot', fmt(c.n_ctx, 0)], ['slots', c.n_slots], ['vocabulary', fmt(c.n_vocab, 0)],
    ['chat template', yn(c.chat_template)], ['vision (--mmproj)', yn(c.vision)], ['router', yn(c.router)], ['API key required', yn(c.api_key)],
    ['slot files', c.slot_save_path || 'off (--slot-save-path)'], ['request capture', c.capture_requests ? 'on' : 'off (--capture-requests N)'], ['log capture', yn(c.logs)], ['UI served from', c.ui_dir || 'embedded']])).catch(e => { q('#cfg').textContent = e.message; });
  api('/props').then(p => { q('#props').textContent = JSON.stringify(p, null, 2); }).catch(() => {});
  const off = onStats(s => {
    const g = s.device.gauges, st = s.stats;
    kv(q('#eng'), [['uptime', fmt(s.uptime_s / 60, 1) + ' min'], ['requests done / cancelled / failed / rejected', `${st.requests_done} / ${st.requests_cancelled} / ${st.requests_failed} / ${st.requests_rejected}`],
      ['prompt tokens (cached)', `${fmt(st.prompt_tokens, 0)} (${fmt(st.cached_tokens, 0)})`], ['generated tokens', fmt(st.generated_tokens, 0)], ['speculation', s.spec ? (s.spec.mtp ? 'mtp + n-gram' : 'n-gram') : 'off']]);
    kv(q('#dev'), Object.entries(g).map(([k, v]) => [k, k.endsWith('_bytes') ? mb(v) : fmt(v, 2)]));
  });
  return off;
}

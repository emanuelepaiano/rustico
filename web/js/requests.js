// Requests: running (with cancel), finished with their timings, and the captured prompt/answer
// of the last N when the server runs with --capture-requests.
import { $, el, fmt, esc, api, onStats, toast, copy } from './util.js';

export function mount(root) {
  root.innerHTML = `
   <div class="card" style="margin-bottom:14px"><h2>Running</h2><div style="overflow:auto"><table id="run"></table></div></div>
   <div class="card" style="margin-bottom:14px"><h2>Finished <span class="mut" id="n"></span></h2>
    <div class="tools"><input type="search" data-filter placeholder="filter by id / finish reason (/)" id="f"><select id="reason"><option value="">all</option><option>stop</option><option>length</option><option>cancelled</option></select><button id="csv">Export CSV</button></div>
    <div style="overflow:auto"><table id="done"></table></div></div>
   <div class="card hide" id="det"><h2>Captured request <span id="did"></span></h2><div id="dbody"></div></div>`;
  const q = s => $(s, root);
  let rec = [], captured = new Map(), capture = false, sort = { k: 'id', d: -1 };
  const cols = [['id', 'id'], ['reason', 'finish'], ['prompt_tokens', 'prompt'], ['cached_tokens', 'cached'], ['generated', 'generated'], ['queued_ms', 'queued ms'], ['ttft_ms', 'TTFT ms'], ['prefill_tok_s', 'prefill tok/s'], ['decode_tok_s', 'decode tok/s']];

  function drawDone() {
    const f = q('#f').value.toLowerCase(), rs = q('#reason').value;
    let v = rec.filter(r => (!rs || r.reason === rs) && (!f || String(r.id).includes(f) || r.reason.includes(f)));
    v = [...v].sort((a, b) => (a[sort.k] > b[sort.k] ? 1 : a[sort.k] < b[sort.k] ? -1 : 0) * sort.d);
    q('#n').textContent = `(${v.length} of ${rec.length})`;
    q('#done').innerHTML = '<tr>' + cols.map(([k, t]) => `<th data-k="${k}" style="cursor:pointer">${t}${sort.k === k ? (sort.d > 0 ? ' ▲' : ' ▼') : ''}</th>`).join('') + '</tr>'
      + v.map(r => `<tr class="${captured.has(r.id) ? 'click' : ''}" data-id="${r.id}"><td>${r.id}${captured.has(r.id) ? ' 🔍' : ''}</td><td>${esc(r.reason)}</td><td>${r.prompt_tokens}</td><td>${r.cached_tokens}</td><td>${r.generated}</td><td>${fmt(r.queued_ms, 0)}</td><td>${fmt(r.ttft_ms, 0)}</td><td>${fmt(r.prefill_tok_s, 0)}</td><td>${fmt(r.decode_tok_s)}</td></tr>`).join('');
  }
  q('#f').oninput = q('#reason').onchange = drawDone;
  q('#done').addEventListener('click', async e => {
    const th = e.target.closest('th');
    if (th) { const k = th.dataset.k; sort = { k, d: sort.k === k ? -sort.d : -1 }; drawDone(); return; }
    const tr = e.target.closest('tr[data-id]');
    if (!tr || !captured.has(+tr.dataset.id)) return;
    try {
      const d = await api('/api/requests/' + tr.dataset.id);
      q('#det').classList.remove('hide'); q('#did').textContent = '#' + d.id;
      q('#dbody').replaceChildren(
        el('div', { class: 'tools' }, el('button', { text: 'Copy prompt', onclick: () => copy(d.prompt || '') }), el('button', { text: 'Copy answer', onclick: () => copy(d.answer || '') }),
          el('span', { class: 'mut', text: `${d.kind} · ${d.state} · ${d.prompt_tokens} prompt / ${d.generated} generated tokens` })),
        el('h2', { text: 'Parameters' }), el('pre', { class: 'raw', text: JSON.stringify(d.params, null, 2) }),
        el('h2', { text: 'Prompt (as the model saw it)' }), el('pre', { class: 'raw', text: d.prompt ?? '' }),
        el('h2', { text: 'Answer' }), el('pre', { class: 'raw', text: d.answer ?? '' }));
      q('#det').scrollIntoView({ behavior: 'smooth' });
    } catch (err) { toast(err.message); }
  });
  q('#csv').onclick = () => {
    const rows = [cols.map(c => c[1]), ...rec.map(r => cols.map(([k]) => r[k]))];
    const a = el('a', { href: URL.createObjectURL(new Blob([rows.map(r => r.join(',')).join('\n') + '\n'], { type: 'text/csv' })), download: 'rustico-requests.csv' });
    a.click(); URL.revokeObjectURL(a.href);
  };
  root.addEventListener('click', async e => {
    const id = e.target.dataset && e.target.dataset.c;
    if (id) { try { await api(`/api/requests/${id}/cancel`, { method: 'POST' }); toast('Cancelling #' + id); } catch (err) { toast(err.message); } poll(); }
  });
  async function poll() {
    try {
      const j = await api('/api/requests');
      capture = j.capture; captured = new Map(j.captured.map(c => [c.id, c]));
      q('#run').innerHTML = '<tr><th>id</th><th>kind</th><th>state</th><th>prompt</th><th>generated</th><th>elapsed ms</th><th>TTFT ms</th><th></th></tr>'
        + (j.running.length ? j.running.map(r => `<tr><td>${r.id}</td><td>${r.kind}${r.stream ? ' (stream)' : ''}</td><td>${r.state}</td><td>${r.prompt_tokens}</td><td>${r.generated}</td><td>${r.elapsed_ms}</td><td>${r.ttft_ms ?? '–'}</td><td><button class="d" data-c="${r.id}">Cancel</button></td></tr>`).join('') : '<tr><td colspan="8" class="mut" style="text-align:left">nothing running</td></tr>');
      if (!capture) q('#det').classList.add('hide');
      drawDone();
    } catch { /* the header shows the connection */ }
  }
  const t = setInterval(poll, 1000); poll();
  const off = onStats(s => { rec = s.recent; drawDone(); });
  return () => { clearInterval(t); off(); };
}

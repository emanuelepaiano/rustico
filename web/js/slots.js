// Slots: what each sequence slot holds (state, tokens evaluated, running request, checkpoint),
// with save / restore / erase (llama.cpp style files; erase always works).
import { $, el, fmt, api, toast, esc } from './util.js';

export function mount(root) {
  root.innerHTML = `<div class="card"><h2>Slots</h2><div style="overflow:auto"><table id="t"></table></div>
   <p class="mut" style="margin-bottom:0">A slot keeps the tokens of its last conversation: a request that extends them skips the prefill (<i>n_past</i>).
   Save and restore need <code>--slot-save-path</code>; erase empties an idle slot.</p></div>`;
  const t = $('#t', root);
  let busyOp = false;

  async function op(id, action) {
    let body = {};
    if (action !== 'erase') {
      const f = prompt(`File name in the slot save directory (${action})`, `slot${id}.bin`);
      if (!f) return;
      body = { filename: f };
    } else if (!confirm(`Erase slot ${id}?`)) return;
    busyOp = true;
    try {
      const r = await api(`/slots/${id}?action=${action}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      toast(`${action}: ${r.n_saved ?? r.n_restored ?? r.n_erased ?? 'ok'} tokens`);
    } catch (e) { toast(e.message); }
    busyOp = false; poll();
  }
  t.addEventListener('click', e => { const b = e.target.closest('button[data-a]'); if (b) op(+b.dataset.id, b.dataset.a); });

  async function poll() {
    try {
      const v = await api('/slots');
      t.innerHTML = '<tr><th>slot</th><th>state</th><th>context used</th><th>n_past</th><th>request</th><th>prompt</th><th>generated</th><th>priority</th><th>checkpoint</th><th></th></tr>'
        + v.map(s => `<tr><td>${s.id}</td><td class="${s.state === 'idle' ? 'mut' : 'ok'}">${esc(s.state)}</td>
          <td style="min-width:120px"><div class="bar"><i style="width:${Math.min(100, 100 * s.n_past / s.n_ctx)}%"></i></div></td>
          <td>${fmt(s.n_past, 0)} / ${fmt(s.n_ctx, 0)}</td><td>${s.id_task ?? '–'}</td><td>${s.prompt_tokens ?? '–'}</td><td>${s.generated ?? '–'}</td><td>${s.priority ?? '–'}</td><td>${s.checkpoint ?? '–'}</td>
          <td>${['save', 'restore', 'erase'].map(a => `<button data-id="${s.id}" data-a="${a}" ${s.is_processing ? 'disabled' : ''}>${a}</button>`).join(' ')}</td></tr>`).join('');
    } catch (e) { if (!busyOp) t.innerHTML = `<tr><td class="err">${esc(e.message)}</td></tr>`; }
  }
  const timer = setInterval(poll, 1000); poll();
  return () => clearInterval(timer);
}

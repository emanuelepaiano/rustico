// Logs: history + live stream, level and text/regex filters, autoscroll that lets go when you
// scroll up, pause, wrap, copy, download, clear. A strip above shows what each slot is doing now:
// prefill with its progress, or decode with the speed.
import { $, el, sse, store, copy, esc, api, fmt, onStats } from './util.js';

const MAX = 5000; // lines kept in the view

export function mount(root) {
  root.classList.add('page-full');
  const st = store.get('logs', { level: '', q: '', regex: false, wrap: true });
  const level = el('select', { 'aria-label': 'Level' }, ...[['', 'all levels'], ['warn', 'warnings+'], ['error', 'errors']].map(([v, t]) => el('option', { value: v, text: t })));
  const filter = el('input', { type: 'search', placeholder: 'filter (/)  text or /regex/', 'data-filter': '', value: st.q });
  const regex = el('input', { type: 'checkbox', id: 'rx' });
  const wrap = el('input', { type: 'checkbox', id: 'wr' });
  const pause = el('button', { text: 'Pause' });
  const clear = el('button', { text: 'Clear' });
  const cp = el('button', { text: 'Copy' });
  const dl = el('button', { text: 'Download' });
  const count = el('span', { class: 'mut' });
  level.value = st.level; regex.checked = st.regex; wrap.checked = st.wrap;
  const box = el('div', { class: 'logbox', tabindex: '0', role: 'log', 'aria-live': 'off' });
  const jump = el('button', { class: 'jump p hide', text: 'Jump to latest ↓' });
  const phase = el('div', { class: 'phase', role: 'status', 'aria-live': 'off' });
  root.append(
    phase,
    el('div', { class: 'tools' }, level, filter,
      el('label', {}, regex, ' regex'), el('label', {}, wrap, ' wrap'), pause, clear, cp, dl, count),
    box, jump);

  let lines = [], last = 0, paused = false, stick = true, queued = [];
  const matcher = () => {
    const q = filter.value;
    if (!q) return () => true;
    if (regex.checked) { try { const r = new RegExp(q, 'i'); return t => r.test(t); } catch { return () => true; } }
    const lq = q.toLowerCase();
    return t => t.toLowerCase().includes(lq);
  };
  const rank = l => l === 'error' ? 2 : l === 'warn' ? 1 : 0;
  const visible = (l, m) => rank(l.level) >= rank(level.value) && m(l.text);
  const lineEl = l => {
    const d = new Date(l.t);
    return el('div', { class: 'ln ' + l.level }, el('span', { class: 't', text: d.toLocaleTimeString() }), document.createTextNode(l.text));
  };
  function redraw() {
    const m = matcher();
    const shown = lines.filter(l => visible(l, m));
    box.replaceChildren(...shown.map(lineEl));
    count.textContent = `${shown.length} / ${lines.length} lines`;
    if (stick) box.scrollTop = box.scrollHeight;
  }
  function add(batch) {
    if (!batch.length) return;
    lines.push(...batch);
    if (lines.length > MAX) lines.splice(0, lines.length - MAX);
    last = lines[lines.length - 1].seq;
    const m = matcher();
    const vis = batch.filter(l => visible(l, m));
    for (const l of vis) box.append(lineEl(l));
    while (box.childElementCount > MAX) box.firstChild.remove();
    count.textContent = `${box.childElementCount} / ${lines.length} lines`;
    if (stick) box.scrollTop = box.scrollHeight;
  }
  function persist() { store.set('logs', { level: level.value, q: filter.value, regex: regex.checked, wrap: wrap.checked }); }
  box.classList.toggle('nowrap', !wrap.checked);
  box.onscroll = () => {
    stick = box.scrollHeight - box.scrollTop - box.clientHeight < 24;
    jump.classList.toggle('hide', stick);
  };
  jump.onclick = () => { stick = true; box.scrollTop = box.scrollHeight; jump.classList.add('hide'); };
  level.onchange = filter.oninput = regex.onchange = () => { persist(); redraw(); };
  wrap.onchange = () => { box.classList.toggle('nowrap', !wrap.checked); persist(); };
  pause.onclick = () => {
    paused = !paused; pause.textContent = paused ? 'Resume' : 'Pause';
    if (!paused) { add(queued); queued = []; }
  };
  clear.onclick = () => { lines = []; box.replaceChildren(); count.textContent = ''; };
  const text = () => lines.filter(l => visible(l, matcher())).map(l => `${new Date(l.t).toISOString()} ${l.text}`).join('\n');
  cp.onclick = () => copy(text());
  dl.onclick = () => {
    const a = el('a', { href: URL.createObjectURL(new Blob([text() + '\n'], { type: 'text/plain' })), download: 'rustico.log' });
    a.click(); URL.revokeObjectURL(a.href);
  };

  // What the model is doing: /slots says prefill or decode, how many prompt tokens are evaluated
  // (n_past grows by one batch per step during the prefill) and how many tokens are generated. Rates
  // are the average since the phase was first seen.
  let waiting = 0;
  const seen = new Map();
  const off = onStats(s => { waiting = s.load ? s.load.queued : 0; });
  async function poll() {
    if (document.hidden) return;
    try {
      const slots = await api('/slots'), now = performance.now(), parts = [];
      for (const s of slots) {
        if (!s.is_processing) { seen.delete(s.id); continue; }
        const pre = s.state === 'prefill', n = pre ? s.n_past : s.generated || 0;
        const key = s.id_task + ':' + s.state;
        let p = seen.get(s.id);
        if (!p || p.key !== key) { p = { key, n0: n, t0: now }; seen.set(s.id, p); }
        const dt = (now - p.t0) / 1000, rate = dt >= 1 && n > p.n0 ? (n - p.n0) / dt : null;
        const done = pre ? (s.prompt_tokens ? Math.min(100, 100 * s.n_past / s.prompt_tokens) : 0) : Math.min(100, 100 * s.n_past / s.n_ctx);
        const text = pre
          ? `slot ${s.id} · prefill ${fmt(done, 0)}% · ${fmt(s.n_past, 0)} / ${fmt(s.prompt_tokens, 0)} tokens${rate ? ` · ${fmt(rate, 0)} tok/s` : ''}`
          : `slot ${s.id} · decode · ${fmt(s.generated, 0)} tokens${rate ? ` · ${fmt(rate)} tok/s` : ''} · context ${fmt(done, 0)}%`;
        parts.push(el('div', { class: 'ph' }, el('i', { class: 'dot ' + (pre ? 'pre' : 'dec') }), text,
          el('div', { class: 'bar', title: pre ? 'prompt evaluated' : 'slot context used' }, el('i', { style: `width:${done.toFixed(1)}%` }))));
      }
      if (!parts.length) parts.push(el('div', { class: 'ph mut' }, el('i', { class: 'dot' }), 'idle'));
      if (waiting) parts.push(el('div', { class: 'ph' }, `${waiting} queued`));
      phase.replaceChildren(...parts);
    } catch { phase.replaceChildren(); }
  }
  poll();
  const timer = setInterval(poll, 500);

  const stop = sse(() => '/api/logs/stream?since=' + last + (last ? '' : '&tail=1000'), j => {
    if (paused) queued.push(...j.lines); else add(j.lines);
  });
  return () => { stop(); clearInterval(timer); off(); };
}

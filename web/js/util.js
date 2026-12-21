// Shared helpers: DOM, formatting, API calls with the key, SSE over fetch, the stats bus.
export const $ = (s, r = document) => r.querySelector(s);
export const $$ = (s, r = document) => [...r.querySelectorAll(s)];
export const fmt = (v, d = 1) => v == null || isNaN(v) ? '–' : Number(v).toLocaleString(undefined, { maximumFractionDigits: d });
export const mb = b => b == null ? '–' : b >= 2 ** 30 ? fmt(b / 2 ** 30, 2) + ' GiB' : fmt(b / 2 ** 20, 0) + ' MiB';
export const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

export function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) e.setAttribute(k, v === true ? '' : v);
  }
  for (const k of kids.flat()) if (k != null) e.append(k);
  return e;
}

// ---- persistence ----
export const store = {
  get(k, d) { try { const v = localStorage.getItem('rustico.' + k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem('rustico.' + k, JSON.stringify(v)); } catch { /* full or blocked */ } },
};

// ---- API key ----
let key = localStorage.getItem('rk') || '';
export const getKey = () => key;
export function setKey(k) { key = k; localStorage.setItem('rk', k); }
// The model the pages show when the server serves several (`serve --config`); '' = the server's default.
export const getView = () => { try { return localStorage.getItem('rustico.view') || ''; } catch { return ''; } };
export const setView = v => { try { localStorage.setItem('rustico.view', v); } catch { /* blocked */ } };
export const headers = (extra = {}) => ({ ...(key ? { Authorization: 'Bearer ' + key } : {}), ...(getView() ? { 'X-Rustico-Model': getView() } : {}), ...extra });

export async function api(path, opts = {}) {
  const r = await fetch(path, { ...opts, headers: headers(opts.headers) });
  if (r.status === 401) throw new Error('API key needed');
  if (!r.ok) {
    let m = r.statusText;
    try { m = (await r.json()).error?.message || m; } catch { /* not JSON */ }
    throw new Error(m);
  }
  return r.json();
}

export function toast(text) {
  const t = $('#toast');
  t.textContent = text; t.classList.add('on');
  clearTimeout(toast.t); toast.t = setTimeout(() => t.classList.remove('on'), 2200);
}

export async function copy(text) {
  try { await navigator.clipboard.writeText(text); toast('Copied'); } catch { toast('Copy failed'); }
}

// ---- SSE over fetch (EventSource cannot send the Authorization header) ----
// Calls onData(parsedJson) for each event; reconnects with backoff until the returned stop() runs.
// `url` may be a function, called on every (re)connection (to resume from the last line seen).
export function sse(url, onData, onState = () => {}) {
  let ctl = null, stopped = false, delay = 500;
  async function run() {
    ctl = new AbortController();
    try {
      const r = await fetch(typeof url === 'function' ? url() : url, { headers: headers(), signal: ctl.signal });
      if (r.status === 401) { onState('auth'); return; }
      if (!r.ok) throw new Error(r.statusText);
      onState('open'); delay = 500;
      const rd = r.body.getReader(), dec = new TextDecoder();
      let buf = '';
      for (;;) {
        const { value, done } = await rd.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf('\n\n')) >= 0) {
          const ev = buf.slice(0, i); buf = buf.slice(i + 2);
          const d = ev.split('\n').filter(l => l.startsWith('data:')).map(l => l.slice(5).trim()).join('');
          if (d && d !== '[DONE]') { try { onData(JSON.parse(d)); } catch { /* ignore a bad event */ } }
        }
      }
    } catch (e) { if (e.name === 'AbortError') return; }
    if (stopped) return;
    onState('retry');
    setTimeout(run, delay); delay = Math.min(delay * 2, 8000);
  }
  run();
  return () => { stopped = true; ctl && ctl.abort(); };
}

// ---- the stats stream, shared by the header and the dashboard ----
const subs = new Set();
export let lastStats = null;
let stopStats = null;
export function onStats(fn) { subs.add(fn); if (lastStats) fn(lastStats); return () => subs.delete(fn); }
let stateFn = () => {};
const refreshSubs = new Set();
// Refresh period of the stats stream in ms (0: paused), kept across visits.
export const getRefresh = () => store.get('refresh', 500);
export function onRefresh(fn) { refreshSubs.add(fn); return () => refreshSubs.delete(fn); }
export function startStats(onState) {
  if (onState) stateFn = onState;
  stopStats && stopStats(); stopStats = null;
  const ms = getRefresh();
  if (!ms) { stateFn('paused'); return; }
  stopStats = sse(`/api/stats/stream?interval=${ms}`, s => { lastStats = s; lastAt = Date.now(); subs.forEach(f => f(s)); }, stateFn);
}
export function setRefresh(ms) { store.set('refresh', ms); startStats(); refreshSubs.forEach(f => f(ms)); }
// One snapshot now, whatever the period (also while paused).
export async function refreshNow() {
  const s = await api('/api/stats'); lastStats = s; lastAt = Date.now(); subs.forEach(f => f(s));
}
export let lastAt = 0;

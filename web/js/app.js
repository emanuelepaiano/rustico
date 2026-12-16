// Shell: hash routes, theme, API key, connection state, shortcuts.
import { $, $$, fmt, getKey, setKey, startStats, onStats, store, api } from './util.js';

const routes = {
  dashboard: () => import('./dashboard.js'),
  playground: () => import('./playground.js'),
  slots: () => import('./slots.js'),
  logs: () => import('./logs.js'),
  requests: () => import('./requests.js'),
  config: () => import('./config.js'),
};
let current = null, token = 0;

async function go() {
  const name = (location.hash.match(/^#\/(\w+)/) || [])[1];
  const route = routes[name] ? name : (store.get('route', 'dashboard'));
  if (!routes[name]) { location.replace('#/' + route); return; }
  store.set('route', route);
  $$('#nav a').forEach(a => a.classList.toggle('on', a.dataset.r === route));
  const my = ++token;
  if (current) { try { current(); } catch { /* page cleanup failed: ignore */ } current = null; }
  const page = $('#page');
  page.replaceChildren();
  page.className = '';
  const mod = await routes[route]();
  if (my !== token) return;
  current = mod.mount(page) || null;
}

function theme(t) {
  document.documentElement.dataset.theme = t;
  store.set('theme', t);
}
theme(store.get('theme', matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'));
$('#theme').onclick = () => theme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');

$('#key').value = getKey();
$('#key').onchange = e => { setKey(e.target.value); startStats(connState); go(); };

function connState(s) {
  const c = $('#conn');
  c.className = 'conn ' + (s === 'open' ? 'ok' : 'bad');
  c.textContent = s === 'open' ? 'connected' : s === 'auth' ? 'API key needed' : 'reconnecting…';
}
onStats(s => { document.title = `rustico · ${s.model}`; });

// Sidebar: context in use per slot, whoever fills it (coding agent, API client, playground).
const ctxBox = $('#ctx');
onStats(s => {
  const sl = s.slots || [];
  if (!s.n_ctx || !sl.length) { ctxBox.classList.add('hide'); return; }
  ctxBox.classList.remove('hide');
  while (ctxBox.children.length < sl.length) { const row = document.createElement('div'); row.innerHTML = '<div class="bar"><i></i></div><span class="mut"></span>'; ctxBox.append(row); }
  while (ctxBox.children.length > sl.length) ctxBox.lastChild.remove();
  sl.forEach((x, i) => {
    const f = Math.min(x.n_past / s.n_ctx, 1), row = ctxBox.children[i], bar = row.querySelector('i');
    bar.style.width = (100 * f).toFixed(1) + '%';
    bar.style.background = f > .95 ? 'var(--bad)' : f > .8 ? 'var(--b)' : '';
    const state = x.prefilling ? 'prefill' : x.busy ? 'generating' : 'idle';
    row.querySelector('span').textContent = `${sl.length > 1 ? 'slot ' + x.id + ' · ' : ''}context ${fmt(x.n_past, 0)} / ${fmt(s.n_ctx, 0)} (${fmt(100 * f, 0)}%) · ${state}`;
  });
});

// g d / g p / g s / g l / g r / g c: go to a page; "/" focuses the page's filter box; Esc leaves a field.
let g = false;
addEventListener('keydown', e => {
  const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName);
  if (e.key === 'Escape' && typing) { e.target.blur(); return; }
  if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
  if (g) {
    g = false;
    const r = { d: 'dashboard', p: 'playground', s: 'slots', l: 'logs', r: 'requests', c: 'config' }[e.key];
    if (r) location.hash = '#/' + r;
    return;
  }
  if (e.key === 'g') { g = true; setTimeout(() => (g = false), 900); }
  else if (e.key === '/') { const f = $('[data-filter]'); if (f) { e.preventDefault(); f.focus(); } }
});

addEventListener('hashchange', go);
startStats(connState);
api('/api/config').then(c => { $('#ver').textContent = 'v' + c.version; }).catch(() => {});
go();

// Shell: hash routes, theme, API key, connection state, shortcuts.
import { $, $$, fmt, getKey, setKey, getView, setView, startStats, onStats, store, api } from './util.js';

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
  c.className = 'conn ' + (s === 'open' ? 'ok' : s === 'paused' ? '' : 'bad');
  c.textContent = s === 'open' ? 'connected' : s === 'paused' ? 'updates paused' : s === 'auth' ? 'API key needed' : 'reconnecting…';
}
onStats(s => { document.title = `rustico · ${s.model}`; });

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

// Several models (`serve --config`): a selector for the model the pages show.
api('/api/models').then(j => {
  const sel = $('#view');
  const fill = d => {
    sel.replaceChildren(...[{ id: '', state: '' }, ...d].map(m => { const o = document.createElement('option'); o.value = m.id; o.textContent = m.id ? `${m.id} · ${m.status.state}` : 'default model'; return o; }));
    sel.value = getView();
  };
  fill(j.data); sel.hidden = false;
  sel.onchange = () => { setView(sel.value); location.reload(); };
  setInterval(() => document.activeElement === sel || api('/api/models').then(x => fill(x.data)).catch(() => {}), 5000);
}).catch(() => {});

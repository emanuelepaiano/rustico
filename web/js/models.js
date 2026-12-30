// Models page of `serve --config`: state of every model, load / unload, reload of models.yaml,
// device memory of each swap group.
import { $, api, el, getKey, setKey, mb, toast } from './util.js';

const page = $('#page');
$('#key').value = getKey();
$('#key').onchange = e => { setKey(e.target.value); refresh(); };
const theme = localStorage.getItem('rustico.theme');
document.documentElement.dataset.theme = theme ? JSON.parse(theme) : (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');

const post = (path, body) => api(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });

async function act(path, model) {
  try { await post(path, { model }); } catch (e) { toast(e.message); }
  refresh();
}

function groupCard(g) {
  const used = g.total_bytes != null ? g.total_bytes - g.free_bytes : null;
  const pct = used != null ? Math.round(100 * used / g.total_bytes) : 0;
  return el('div', { class: 'card' },
    el('h2', { text: 'Group ' + g.name }),
    el('div', { text: g.holder ? 'on the device: ' + g.holder : 'device free' }),
    g.total_bytes != null
      ? [el('div', { class: 'bar' }, el('i', { style: `width:${pct}%` })), el('div', { text: `${mb(used)} used of ${mb(g.total_bytes)}` })]
      : el('div', { class: 'mut', text: 'device memory not reported' }));
}

function modelRow(m) {
  const s = m.status || {};
  const busy = s.state === 'loading' || s.state === 'unloading';
  return el('tr', {},
    el('td', { class: 'l', text: m.id }),
    el('td', { class: 'l', text: m.aliases.join(', ') }),
    el('td', { class: 'l', text: (m.group || '–') + (m.pinned ? ' (pinned)' : '') }),
    el('td', { class: 'l', title: s.error || '', text: s.state + (s.error ? ' – ' + s.error : '') }),
    el('td', { text: s.loads ?? 0 }),
    el('td', {},
      el('button', { class: 'p', disabled: busy || s.state === 'loaded', text: 'Load', onclick: () => act('/api/models/load', m.id) }), ' ',
      el('button', { class: 'd', disabled: busy || s.state === 'unloaded', text: 'Unload', onclick: () => act('/api/models/unload', m.id) })));
}

async function refresh() {
  let r;
  try { r = await api('/api/models'); } catch (e) { page.replaceChildren(el('p', { text: e.message })); return; }
  page.replaceChildren(
    el('h1', { text: 'Models' }),
    el('div', { class: 'grid' }, ...(r.groups || []).map(groupCard)),
    el('div', { class: 'card' },
      el('table', {},
        el('thead', {}, el('tr', {}, ...['model', 'aliases', 'group', 'state', 'loads', ''].map((h, i) => el('th', { class: i < 4 ? 'l' : '', text: h })))),
        el('tbody', {}, ...r.data.map(modelRow)))),
    el('p', {}, el('button', {
      text: 'Reload models.yaml', onclick: async () => {
        try {
          const x = await post('/api/config/reload');
          toast(x.restart_needed.length ? 'Reloaded; restart needed: ' + x.restart_needed.join('; ') : 'Reloaded');
        } catch (e) { toast(e.message); }
      },
    })));
}

refresh();
setInterval(refresh, 2000);

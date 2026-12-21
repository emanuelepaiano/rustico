// Playground: conversations (IndexedDB), Enter to send, stop, markdown, reasoning blocks,
// edit / regenerate / continue / delete, presets, token counts and per-message statistics, temporary
// attachments (images and text files, kept in memory only) and a live indicator while it thinks.
import { $, el, fmt, api, headers, store, copy, toast, onStats, sse } from './util.js';
import { renderStreaming, render } from './md.js';

// ---- storage: conversations in IndexedDB ----
const db = (() => {
  let p;
  const open = () => p ||= new Promise((res, rej) => {
    const r = indexedDB.open('rustico', 1);
    r.onupgradeneeded = () => r.result.createObjectStore('convs', { keyPath: 'id' });
    r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
  });
  const tx = async (mode, f) => { const d = await open(); return new Promise((res, rej) => { const t = d.transaction('convs', mode), rq = f(t.objectStore('convs')); t.oncomplete = () => res(rq && rq.result); t.onerror = () => rej(t.error); }); };
  return { all: () => tx('readonly', s => s.getAll()), put: c => tx('readwrite', s => s.put(c)), del: id => tx('readwrite', s => s.delete(id)) };
})();

const DEFAULTS = { temperature: 0.7, top_p: 0.95, top_k: 40, min_p: 0, max_tokens: 8192, seed: -1, repeat_penalty: 1, presence_penalty: 0, frequency_penalty: 0, top_logprobs: 0, priority: 0, stop: '' };
const PARAMS = [['temperature', 'temperature', .1], ['top_p', 'top_p', .05], ['top_k', 'top_k', 1], ['min_p', 'min_p', .01], ['max_tokens', 'max tokens', 1], ['seed', 'seed (-1 random)', 1], ['repeat_penalty', 'repeat penalty', .05], ['presence_penalty', 'presence penalty', .1], ['frequency_penalty', 'frequency penalty', .1], ['top_logprobs', 'top probabilities (hover a token)', 1], ['priority', 'priority', 1]];

// The conversations and the running generation live here, not in mount(): leaving the page only
// detaches the view. The stream goes on in the background and the page picks it up on return.
const state = { convs: null, conv: null };

// Attachments of the user messages: only in memory, never written to IndexedDB (a chat that is
// reloaded keeps the file names, not the contents). Keyed by the message object.
const files = new WeakMap(); // message -> [{ name, type, size, url?, text? }]
const MAX_FILES = 8, MAX_TEXT = 1 << 20, MAX_IMAGE = 20 << 20;
const readAs = (f, how) => new Promise((res, rej) => { const r = new FileReader(); r.onload = () => res(r.result); r.onerror = () => rej(r.error); r[how](f); });
async function loadFile(f) {
  if (f.type.startsWith('image/')) {
    if (f.size > MAX_IMAGE) throw new Error(`${f.name}: larger than ${MAX_IMAGE >> 20} MB`);
    return { name: f.name, type: f.type, size: f.size, url: await readAs(f, 'readAsDataURL') };
  }
  if (f.size > MAX_TEXT) throw new Error(`${f.name}: larger than ${MAX_TEXT >> 20} MB`);
  const text = await readAs(f, 'readAsText');
  if (text.includes('\u0000')) throw new Error(`${f.name}: not a text file`);
  return { name: f.name, type: f.type || 'text/plain', size: f.size, text };
}
// What goes on the wire for a message: text files are appended to the text, images become parts.
function wire(m) {
  const fs = files.get(m);
  if (!fs || !fs.length) return { role: m.role, content: m.content };
  const txt = fs.filter(f => f.text != null).map(f => `\n\n[file: ${f.name}]\n\`\`\`\n${f.text}\n\`\`\``).join('');
  const imgs = fs.filter(f => f.url);
  if (!imgs.length) return { role: m.role, content: m.content + txt };
  return { role: m.role, content: [...imgs.map(f => ({ type: 'image_url', image_url: { url: f.url } })), { type: 'text', text: m.content + txt }] };
}
const fmtSecs = ms => ms < 10000 ? fmt(ms / 1000, 1) + ' s' : fmt(ms / 1000, 0) + ' s';
let live = null; // { conv, m, ctl, t0, tf, tr, n, base, ui }: the generation in progress

function saveConv(c) {
  c.updated = Date.now();
  if (!c.messages.length) return;
  if (c.title === 'New chat') { const f = c.messages.find(m => m.role === 'user'); if (f) c.title = f.content.slice(0, 40) || 'Chat'; }
  db.put(c);
  if (state.convs && !state.convs.includes(c)) state.convs.push(c);
}

// Reads the reply stream into live.m and tells the attached view (if any) after each event.
async function pump(run, url, b) {
  const { conv, m, ctl } = run;
  let pend = '';
  try {
    const r = await fetch(url, { method: 'POST', headers: headers({ 'Content-Type': 'application/json' }), body: JSON.stringify(b), signal: ctl.signal });
    m.via = r.headers.get('x-rustico-upstream') || undefined;
    if (!r.ok) { let msg = await r.text(); try { msg = JSON.parse(msg).error.message; } catch { /* plain */ } throw new Error(msg); }
    const rd = r.body.getReader(), dec = new TextDecoder(); let buf = '';
    for (;;) {
      const { value, done } = await rd.read(); if (done) break;
      buf += dec.decode(value, { stream: true }); let i;
      while ((i = buf.indexOf('\n\n')) >= 0) {
        const ev = buf.slice(0, i).trim(); buf = buf.slice(i + 2);
        if (!ev.startsWith('data:') || ev.includes('[DONE]')) continue;
        const j = JSON.parse(ev.slice(5));
        if (j.error) throw new Error(j.error.message);
        if (j.timings) m.timings = j.timings;
        const ch = j.choices && j.choices[0]; if (!ch) continue;
        if (ch.finish_reason) m.finish = ch.finish_reason;
        const d = ch.delta || {};
        if (d.reasoning_content) { m.reasoning += d.reasoning_content; run.nr++; if (run.tr == null) run.tr = performance.now(); }
        const piece = conv.mode === 'chat' ? d.content : ch.text;
        if (piece) { if (run.tf == null) run.tf = performance.now(); m.content += piece; run.n++; }
        if (run.tr != null && m.thinkMs == null && (run.tf != null || ch.finish_reason)) { m.thinkMs = Math.round((run.tf ?? performance.now()) - run.tr); m.thinkN = run.nr; }
        const lp = ch.logprobs && ch.logprobs.content;
        if (lp && lp.length) pend = lp[0].top_logprobs.map(t => JSON.stringify(t.token) + ' ' + fmt(100 * Math.exp(t.logprob), 1) + '%').join('\n');
        run.ui && run.ui.tick();
      }
    }
  } catch (e) {
    if (e.name === 'AbortError') m.stopped = true;
    else { m.error = e.message; toast(e.message); m.content += (m.content ? '\n\n' : '') + '⚠ ' + e.message; }
  }
  if (m.reasoning && m.thinkMs == null && run.tr != null) { m.thinkMs = Math.round(performance.now() - run.tr); m.thinkN = run.nr; }
  if (!m.reasoning) delete m.reasoning;
  live = null;
  saveConv(conv);
  run.ui && run.ui.end();
}

const newConv = () => ({ id: Date.now().toString(36) + Math.random().toString(36).slice(2, 5), title: 'New chat', updated: Date.now(), system: '', mode: 'chat', model: '', params: { ...DEFAULTS }, messages: [] });

export function mount(root) {
  root.classList.add('page-full');
  let convs = state.convs || [], conv = null, nctx = 0;
  const setConvs = c => { convs = state.convs = c; };
  const enterSends = () => store.get('enterSends', true);

  // ---- layout ----
  const list = el('div', { class: 'convlist' });
  const side = el('div', { class: 'convs' },
    el('button', { class: 'p', text: 'New chat', onclick: () => select(newConv(), true) }), list,
    el('div', { class: 'tools' }, el('button', { text: 'Export', onclick: exportAll }), el('button', { text: 'Import', onclick: () => fileIn.click() })));
  const fileIn = el('input', { type: 'file', accept: '.json', class: 'hide', onchange: importAll });
  const mode = el('select', { 'aria-label': 'Mode' }, el('option', { value: 'chat', text: 'Chat' }), el('option', { value: 'comp', text: 'Completion' }));
  const model = el('select', { 'aria-label': 'Model', title: 'model / upstream (router)' }, el('option', { value: '', text: 'default model' }));
  const sys = el('textarea', { rows: '2', placeholder: 'System prompt (chat)' });
  const presetSel = el('select', { 'aria-label': 'Preset' }, el('option', { value: '', text: 'presets…' }));
  const settings = el('details', { class: 'sets' }, el('summary', { text: 'Settings' }));
  const pin = {};
  const grid = el('div', { class: 'params' });
  for (const [k, label, step] of PARAMS) { pin[k] = el('input', { type: 'number', step }); grid.append(el('div', {}, el('label', { text: label }), pin[k])); }
  pin.stop = el('input', { type: 'text', placeholder: 'comma separated' });
  grid.append(el('div', {}, el('label', { text: 'stop strings' }), pin.stop));
  const enterChk = el('input', { type: 'checkbox' }); enterChk.checked = enterSends();
  enterChk.onchange = () => { store.set('enterSends', enterChk.checked); hint(); };
  settings.append(grid, el('div', { class: 'tools', style: 'margin-top:8px' }, presetSel,
    el('button', { text: 'Save preset', onclick: savePreset }), el('button', { class: 'd', text: 'Delete preset', onclick: delPreset }),
    el('label', {}, enterChk, ' Enter sends (Shift+Enter: new line)')));
  const msgsEl = el('div', { id: 'msgs', 'aria-live': 'polite' });
  const input = el('textarea', { rows: '1', 'aria-label': 'Message' });
  const sendBtn = el('button', { class: 'p', text: 'Send' });
  const info = el('div', { class: 'mut', style: 'font-size:12px;padding:4px 6px;min-height:20px' });
  const ctxFill = el('i'), ctxText = el('span', { class: 'mut' });
  const ctxBar = el('div', { class: 'ctxbar', title: 'Context used by the conversation (exact after a reply, estimated while typing) out of the slot size' },
    el('div', { class: 'bar' }, ctxFill), ctxText);
  const pending = []; // attachments of the message being written
  const chips = el('div', { class: 'chips' });
  const pick = el('input', { type: 'file', multiple: '', class: 'hide', accept: 'image/*,text/*,.md,.json,.csv,.log,.py,.rs,.js,.ts,.c,.cpp,.h,.java,.go,.sh,.toml,.yaml,.yml,.xml,.html,.css,.sql,.txt', onchange: () => { addFiles([...pick.files]); pick.value = ''; } });
  const attachBtn = el('button', { class: 's', text: '📎', title: 'Attach files (images, text): kept in memory for this session only, never stored', 'aria-label': 'Attach files', onclick: () => pick.click() });
  const composer = el('div', { class: 'composer' }, attachBtn, input, sendBtn);
  const main = el('div', { class: 'chat-main' }, el('div', { class: 'tools' }, mode, model, sys.parentNode ? '' : '', el('span', { class: 'grow' })), el('div', { style: 'margin-bottom:8px' }, sys), settings, msgsEl, info, ctxBar, chips, composer);
  root.append(fileIn, pick, el('div', { class: 'chat-wrap' }, side, main));

  function drawChips() {
    chips.replaceChildren(...pending.map((f, i) => el('span', { class: 'chip', title: `${f.name} · ${fmt(f.size / 1024, 0)} KB · not stored` },
      f.url ? el('img', { src: f.url, alt: '' }) : '', el('span', { text: f.name }),
      el('button', { text: '✕', 'aria-label': 'Remove', onclick: () => { pending.splice(i, 1); drawChips(); } }))));
    chips.classList.toggle('hide', !pending.length);
  }
  async function addFiles(list) {
    if (conv && conv.mode === 'comp') { toast('Attachments need the Chat mode'); return; }
    for (const f of list) {
      if (pending.length >= MAX_FILES) { toast(`At most ${MAX_FILES} files`); break; }
      try { pending.push(await loadFile(f)); } catch (e) { toast(e.message); }
    }
    drawChips();
  }
  // Drop files on the chat, or paste an image.
  const hasFiles = e => e.dataTransfer && [...e.dataTransfer.types].includes('Files');
  main.addEventListener('dragover', e => { if (hasFiles(e)) e.preventDefault(); });
  main.addEventListener('drop', e => { if (hasFiles(e)) { e.preventDefault(); addFiles([...e.dataTransfer.files]); } });
  input.addEventListener('paste', e => { const fs = [...(e.clipboardData?.files || [])]; if (fs.length) { e.preventDefault(); addFiles(fs); } });
  drawChips();

  function hint() { input.placeholder = (conv && conv.mode === 'comp' ? 'Text to complete… ' : 'Message… ') + (enterSends() ? '(Enter to send, Shift+Enter for a new line)' : '(Ctrl+Enter to send)'); }

  // ---- presets (settings + system prompt, by name) ----
  const presets = () => store.get('presets', {});
  function drawPresets() {
    const p = presets();
    presetSel.replaceChildren(el('option', { value: '', text: 'presets…' }), ...Object.keys(p).map(n => el('option', { value: n, text: n })));
  }
  presetSel.onchange = () => {
    const p = presets()[presetSel.value]; if (!p) return;
    conv.params = { ...DEFAULTS, ...p.params }; conv.system = p.system || ''; syncSettings(); save();
  };
  function savePreset() {
    const n = prompt('Preset name'); if (!n) return;
    readSettings(); const p = presets(); p[n] = { params: conv.params, system: conv.system }; store.set('presets', p); drawPresets(); presetSel.value = n; toast('Preset saved');
  }
  function delPreset() { const n = presetSel.value; if (!n) return; const p = presets(); delete p[n]; store.set('presets', p); drawPresets(); }

  // ---- conversation list ----
  function drawList() {
    list.replaceChildren(...[...convs].sort((a, b) => b.updated - a.updated).map(c => el('div', { class: 'it' + (c === conv ? ' on' : ''), onclick: () => select(c) },
      el('span', { text: c.title, title: c.title }),
      el('button', { text: '✎', title: 'Rename', onclick: e => { e.stopPropagation(); const t = prompt('Title', c.title); if (t) { c.title = t; db.put(c); drawList(); } } }),
      el('button', { text: '✕', title: 'Delete', onclick: async e => { e.stopPropagation(); if (!confirm('Delete this conversation?')) return; await db.del(c.id); setConvs(convs.filter(x => x !== c)); if (c === conv) select(convs[0] || newConv(), true); else drawList(); } }))));
  }
  function save() { if (!conv) return; saveConv(conv); drawList(); }
  async function exportAll() { const a = el('a', { href: URL.createObjectURL(new Blob([JSON.stringify(await db.all())], { type: 'application/json' })), download: 'rustico-chats.json' }); a.click(); URL.revokeObjectURL(a.href); }
  async function importAll() { try { const v = JSON.parse(await fileIn.files[0].text()); for (const c of v) { await db.put(c); } setConvs(await db.all()); drawList(); toast(`Imported ${v.length}`); } catch { toast('Not a valid export'); } }

  function select(c, fresh, reattach) {
    if (live && !reattach) stop();
    conv = state.conv = c; if (fresh && !convs.includes(c) && !c.messages.length) { /* not stored until it has messages */ }
    mode.value = c.mode; sys.value = c.system; model.value = c.model; syncSettings(); hint(); redraw(); drawList(); input.focus();
  }
  function syncSettings() { for (const [k] of PARAMS) pin[k].value = conv.params[k] ?? DEFAULTS[k]; pin.stop.value = conv.params.stop ?? ''; sys.value = conv.system; }
  function readSettings() {
    for (const [k] of PARAMS) { const v = pin[k].value; conv.params[k] = v === '' ? DEFAULTS[k] : +v; }
    conv.params.stop = pin.stop.value; conv.system = sys.value; conv.mode = mode.value; conv.model = model.value;
  }
  mode.onchange = () => { readSettings(); hint(); redraw(); save(); };
  model.onchange = sys.onchange = () => { readSettings(); save(); };
  for (const k of Object.keys(pin)) pin[k].onchange = () => { readSettings(); save(); };

  // ---- messages ----
  function reasoningOf(m) {
    // `<think>…</think>` left in the content (reasoning_format none) is shown as a block too.
    let think = m.reasoning || '', text = m.content || '';
    const mm = /^\s*(?:<think>)?([\s\S]*?)<\/think>\s*/.exec(text);
    if (mm && (text.includes('</think>'))) { think = (think ? think + '\n' : '') + mm[1]; text = text.slice(mm[0].length); }
    return { think, text };
  }
  function bodyHTML(m, streaming) {
    if (m.role !== 'assistant' || conv.mode === 'comp') return null;
    const { text } = reasoningOf(m);
    return (streaming ? renderStreaming : render)(text);
  }
  function drawMsg(m, i) {
    const box = el('div', { class: 'msg ' + m.role, 'data-i': i });
    const body = el('div', { class: 'body' });
    box.append(body);
    if (m.attached && m.attached.length) {
      const fs = files.get(m) || [];
      box.insertBefore(el('div', { class: 'chips' }, ...m.attached.map(n => {
        const f = fs.find(x => x.name === n);
        return el('span', { class: 'chip' + (f ? '' : ' gone'), title: f ? 'in memory for this session only' : 'content not kept (files are never stored)' },
          f && f.url ? el('img', { src: f.url, alt: '' }) : '', el('span', { text: '📎 ' + n }));
      })), body);
    }
    fill(box, m, false);
    return box;
  }
  function fill(box, m, streaming) {
    const body = $('.body', box);
    const { think } = m.role === 'assistant' ? reasoningOf(m) : { think: '' };
    let th = $('.think', box);
    if (think) {
      if (!th) { th = el('details', { class: 'think', open: streaming }, el('summary', { text: 'Thinking' }), el('div', { class: 'tb' })); box.insertBefore(th, body); }
      $('.tb', th).textContent = think;
      const run = streaming && live && live.m === m ? live : null;
      const isThinking = !!run && run.tf == null;
      th.classList.toggle('on', isThinking);
      const sm = $('summary', th);
      if (isThinking) {
        const dt = performance.now() - run.tr, rate = run.nr > 1 ? (run.nr - 1) / Math.max(dt / 1000, .001) : 0;
        sm.textContent = `Thinking… ${fmtSecs(dt)} · ${run.nr} tokens${rate ? ' · ' + fmt(rate) + ' tok/s' : ''}`;
      } else if (m.thinkMs != null) sm.textContent = `Thought for ${fmtSecs(m.thinkMs)} · ${m.thinkN} tokens${m.thinkMs > 500 && m.thinkN > 1 ? ' · ' + fmt((m.thinkN - 1) / (m.thinkMs / 1000)) + ' tok/s' : ''}`;
      else sm.textContent = 'Thinking';
    }
    const h = bodyHTML(m, streaming);
    if (h == null) { body.classList.add('raw'); body.textContent = m.content || ''; }
    else { body.classList.remove('raw'); body.innerHTML = h; }
    if (m.probs) for (const [k, t] of m.probs) { /* title set while streaming only */ }
    if (!streaming) {
      for (const pre of body.querySelectorAll('pre')) pre.append(el('button', { class: 'cp', text: 'copy', onclick: () => copy(pre.querySelector('code').textContent) }));
      let s = $('.stats', box); s && s.remove();
      const bits = [];
      if (m.via) bits.push('via ' + m.via);
      if (m.timings) bits.push(`${fmt(m.timings.predicted_per_second)} tok/s decode · ${fmt(m.timings.prompt_per_second)} tok/s prompt (${m.timings.prompt_n} tokens, ${m.timings.cache_n} cached) · ${m.timings.predicted_n} generated`);
      if (m.thinkMs != null && m.timings && m.timings.predicted_n) bits.push(`thinking ${fmt(100 * m.thinkN / m.timings.predicted_n, 0)} % of the tokens`);
      if (m.finish && m.finish !== 'stop') bits.push('finish: ' + m.finish);
      if (m.stopped) bits.push('stopped');
      if (bits.length) box.append(el('div', { class: 'stats', text: bits.join(' · ') }));
      let a = $('.acts', box); a && a.remove();
      box.append(actions(m, +box.dataset.i));
    }
  }
  function actions(m, i) {
    const b = [el('button', { text: 'Copy', onclick: () => copy(m.content) }), el('button', { text: 'Edit', onclick: () => edit(i) })];
    if (m.role === 'assistant') {
      b.push(el('button', { text: 'Regenerate', onclick: () => regenerate(i) }));
      if (conv.mode === 'comp') b.push(el('button', { text: 'Continue', onclick: () => generate({ cont: i }) }));
    } else if (m.role === 'user') b.push(el('button', { text: 'Resend', onclick: () => resend(i) }));
    b.push(el('button', { text: 'Delete from here', onclick: () => { if (live) return; conv.messages.length = i; save(); redraw(); } }));
    return el('div', { class: 'acts' }, b);
  }
  function redraw() {
    msgsEl.replaceChildren(...conv.messages.map(drawMsg));
    if (!conv.messages.length) msgsEl.append(el('div', { class: 'msg system', text: conv.mode === 'comp' ? 'Raw completion: the text is sent as it is.' : 'Say something.' }));
    scroll(true); count();
  }
  const scroll = force => { if (force || msgsEl.scrollHeight - msgsEl.scrollTop - msgsEl.clientHeight < 80) msgsEl.scrollTop = msgsEl.scrollHeight; };
  function edit(i) {
    if (live) return;
    const m = conv.messages[i], box = msgsEl.children[i];
    const ta = el('textarea', { rows: '4' }); ta.value = m.content;
    const go = el('button', { class: 'p', text: m.role === 'user' ? 'Save & resend' : 'Save', onclick: () => { m.content = ta.value; if (m.role === 'user') { conv.messages.length = i + 1; save(); redraw(); generate({}); } else { m.reasoning = m.reasoning; save(); redraw(); } } });
    box.replaceChildren(ta, el('div', { class: 'tools', style: 'margin-top:6px' }, go, el('button', { text: 'Cancel', onclick: redraw })));
    ta.focus();
  }
  function regenerate(i) { if (live) return; conv.messages.length = i; save(); redraw(); generate({}); }
  function resend(i) { if (live) return; conv.messages.length = i + 1; save(); redraw(); generate({}); }

  // ---- sending ----
  function body(upTo, cont) {
    readSettings();
    const p = conv.params, msgs = conv.messages.slice(0, upTo);
    const b = { stream: true, stream_options: { include_usage: true }, temperature: p.temperature, top_p: p.top_p, top_k: p.top_k, min_p: p.min_p, max_tokens: p.max_tokens, seed: p.seed, repeat_penalty: p.repeat_penalty, presence_penalty: p.presence_penalty, frequency_penalty: p.frequency_penalty, priority: p.priority };
    if (conv.model) b.model = conv.model;
    const stops = String(p.stop || '').split(',').map(s => s.replace(/\\n/g, '\n')).filter(Boolean);
    if (stops.length) b.stop = stops;
    if (p.top_logprobs > 0) { b.logprobs = true; b.top_logprobs = p.top_logprobs; }
    if (conv.mode === 'chat') {
      b.messages = [...(conv.system ? [{ role: 'system', content: conv.system }] : []), ...msgs.map(wire)];
      return ['/v1/chat/completions', b];
    }
    // completion: the last user text, plus what is already generated when continuing
    const last = msgs.filter(m => m.role === 'user').pop();
    b.prompt = (last ? last.content : '') + (cont ? cont.content : '');
    return ['/v1/completions', b];
  }

  async function generate({ cont }) {
    if (live) return;
    let m, upTo;
    if (cont != null) { m = conv.messages[cont]; upTo = cont; } else { m = { role: 'assistant', content: '', reasoning: '' }; conv.messages.push(m); upTo = conv.messages.length - 1; }
    redraw();
    const [url, b] = body(upTo, cont != null ? m : null);
    const run = { conv, m, ctl: new AbortController(), t0: performance.now(), tf: null, tr: null, n: 0, nr: 0, base: ctxBase, ui: null };
    live = run;
    attach(run);
    await pump(run, url, b);
  }
  // Connects the view to the generation in progress (at its start, or when the page is opened again).
  function attach(run) {
    const box = () => msgsEl.children[run.conv.messages.indexOf(run.m)];
    let raf = 0;
    const paint = () => { raf = 0; const x = box(); if (x) { fill(x, run.m, true); scroll(); } };
    run.ui = {
      tick() {
        raf ||= requestAnimationFrame(paint);
        if (run.tf) ctxShow(run.base + run.n);
        info.textContent = run.tf ? `${fmt(run.n / Math.max((performance.now() - run.tf) / 1000, .001))} chunks/s · first chunk ${fmt(run.tf - run.t0, 0)} ms · ${run.n} chunks`
          : run.tr ? `thinking… ${fmt(Math.max(run.nr - 1, 0) / Math.max((performance.now() - run.tr) / 1000, .001))} tok/s decode · ${run.nr} tokens · first token ${fmt(run.tr - run.t0, 0)} ms` : 'waiting (queue, prefill)…';
      },
      end() {
        if (raf) cancelAnimationFrame(raf);
        clearInterval(tickTimer); run.ui = null; busy(false); info.textContent = '';
        const x = box(); if (x) fill(x, run.m, false);
        scroll(); count(); drawList(); input.focus();
      },
      detach() { clearInterval(tickTimer); if (raf) cancelAnimationFrame(raf); run.ui = null; },
    };
    const tickTimer = setInterval(() => { if (run.ui && run.tr != null && run.tf == null) run.ui.tick(); }, 500);
    const x = box();
    if (x) { x.querySelector('.acts')?.remove(); x.querySelector('.stats')?.remove(); }
    busy(true);
    run.ui.tick();
  }
  function stop() { live && live.ctl.abort(); }
  function busy(on) { sendBtn.textContent = on ? 'Stop' : 'Send'; sendBtn.classList.toggle('p', !on); sendBtn.classList.toggle('d', on); }
  function send() {
    if (live) { stop(); return; }
    const t = input.value.trim(); if (!t && !pending.length) return;
    readSettings();
    input.value = ''; grow();
    const um = { role: 'user', content: t };
    if (pending.length) { files.set(um, pending.splice(0)); um.attached = files.get(um).map(f => f.name); drawChips(); }
    conv.messages.push(um); save(); generate({});
  }
  sendBtn.onclick = send;
  input.addEventListener('keydown', e => {
    if (e.key === 'ArrowUp' && !input.value && conv.messages.length) { const u = [...conv.messages].reverse().find(m => m.role === 'user'); if (u) { input.value = u.content; e.preventDefault(); } return; }
    if (e.key !== 'Enter' || e.isComposing || e.keyCode === 229) return; // not while an IME composes
    const plain = !e.shiftKey && !e.ctrlKey && !e.metaKey && !e.altKey;
    if ((enterSends() && plain) || ((e.ctrlKey || e.metaKey) && !e.shiftKey)) { e.preventDefault(); send(); }
  });
  const grow = () => { input.style.height = 'auto'; input.style.height = Math.min(input.scrollHeight, 240) + 'px'; };
  let tk = 0;
  input.addEventListener('input', () => { grow(); clearTimeout(tk); tk = setTimeout(count, 300); });
  addEventListener('keydown', escStop);
  function escStop(e) { if (e.key === 'Escape' && live) stop(); }

  // ---- token counts ----
  let ctxBase = 0;
  function ctxShow(used) {
    if (!nctx) { ctxBar.classList.add('hide'); return; }
    ctxBar.classList.remove('hide');
    const f = Math.min(used / nctx, 1);
    ctxFill.style.width = (100 * f).toFixed(1) + '%';
    ctxFill.style.background = f > .95 ? 'var(--bad)' : f > .8 ? 'var(--b)' : '';
    ctxText.textContent = `context ${fmt(used, 0)} / ${fmt(nctx, 0)} tokens (${fmt(100 * f, 0)}%)${f > .95 ? ' · nearly full' : ''}`;
  }
  async function tok(text) {
    if (!text.trim()) return 0;
    const r = await api('/tokenize', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ content: text }) });
    return r.tokens.length;
  }
  async function count() {
    if (live) return;
    try {
      const last = conv.messages[conv.messages.length - 1];
      const t = last && last.role === 'assistant' && last.timings;
      const base = t ? t.prompt_n + t.cache_n + t.predicted_n
        : await tok(conv.messages.map(m => m.content).join('\n') + (conv.system ? '\n' + conv.system : ''));
      const draft = await tok(input.value);
      if (live) return;
      ctxBase = base + draft;
      ctxShow(ctxBase);
    } catch { /* offline */ }
  }

  // ---- models ----
  async function loadModels() {
    try {
      const j = await api('/v1/models'); const cur = model.value;
      model.replaceChildren(el('option', { value: '', text: 'default model' }), ...j.data.map(m => el('option', { value: m.id, text: m.id + (m.owned_by && m.owned_by !== 'rustico' ? ` (${m.owned_by})` : '') + (typeof m.status === 'string' ? ` · ${m.status}` : '') })));
      model.value = cur || (conv && conv.model) || '';
    } catch { /* needs a key */ }
  }
  const mt = setInterval(loadModels, 15000);
  // A generation this page did not start (another tab, a client, a page reload): follow it.
  let foreign = null; // { id, box, stop }
  async function followRunning() {
    if (foreign || live) return;
    let j; try { j = await api('/api/requests'); } catch { return; }
    const r = (j.running || []).find(x => x.stream && x.state !== 'cancelling');
    if (!r || foreign || live) return;
    const body = el('div', { class: 'body raw' });
    const head = el('div', { class: 'stats' });
    const stopBtn = el('button', { class: 'd', text: 'Stop', onclick: () => api(`/api/requests/${r.id}/cancel`, { method: 'POST' }).catch(e => toast(e.message)) });
    const box = el('div', { class: 'msg assistant', 'data-foreign': r.id }, head, body, stopBtn);
    const scrollDown = () => { msgsEl.scrollTop = msgsEl.scrollHeight; };
    let text = '';
    const label = (g) => { head.textContent = `Request #${r.id} (${r.kind}) is running — started elsewhere · ${r.prompt_tokens} prompt tokens · ${g ?? r.generated} generated`; };
    label();
    msgsEl.append(box); scrollDown();
    const close = sse(`/api/requests/${r.id}/live`, d => {
      if (d.text) { text += d.text; body.textContent = text; label(d.generated); scrollDown(); }
      if (d.done) end();
    });
    function end() { close(); stopBtn.remove(); head.textContent = `Request #${r.id} finished (started elsewhere; not saved in a chat).`; foreign = null; }
    foreign = { id: r.id, box, stop: () => { close(); box.remove(); foreign = null; } };
  }
  const off = onStats(s => {
    const first = !nctx; nctx = s.n_ctx; if (first) count();
    if (!foreign && !live && s.load && s.load.decoding + s.load.prefilling > 0) followRunning();
  });

  (async () => {
    if (!state.convs) { try { setConvs(await db.all()); } catch { setConvs([]); } }
    // chats saved while the default output limit was 1024 get the new default
    for (const c of convs) if (c.params && c.params.max_tokens === 1024) { c.params.max_tokens = DEFAULTS.max_tokens; db.put(c); }
    drawPresets(); drawList(); await loadModels();
    select(live ? live.conv : state.conv || convs.sort((a, b) => b.updated - a.updated)[0] || newConv(), false, true);
    if (live) attach(live); else followRunning();
  })();
  // Leaving the page: the generation goes on, only the view lets go of it.
  return () => { clearInterval(mt); off(); foreign && foreign.stop(); removeEventListener('keydown', escStop); if (live && live.ui) live.ui.detach(); };
}

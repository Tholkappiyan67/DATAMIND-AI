const $ = id => document.getElementById(id);
const session = localStorage.getItem('dm_session') || crypto.randomUUID().replaceAll('-', '');
localStorage.setItem('dm_session', session);
let datasets = [], active = '', view = 'datasets';
const chats = {};

// Dataset values are only ever set as text, never as HTML
function el(tag, cls = '', text) {
  const node = document.createElement(tag);
  node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function api(path, options = {}) {
  const res = await fetch(path, { ...options, headers: { 'X-Session-ID': session, ...options.headers } });
  if (res.status === 204) return null;
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof body.detail === 'string' ? body.detail : `Request failed (${res.status})`);
  return body;
}

async function guard(task) {
  $('error').classList.add('hidden');
  try { await task(); } catch (err) {
    $('error').textContent = err.message;
    $('error').classList.remove('hidden');
  }
}

function table(rows) {
  const wrap = el('div', 'overflow-auto max-h-96'), t = el('table', 'w-full text-sm');
  const keys = Object.keys(rows[0] || {});
  const head = t.insertRow();
  keys.forEach(k => head.append(el('th', 'text-mute font-medium', k)));
  rows.forEach(row => {
    const tr = t.insertRow();
    keys.forEach(k => tr.append(el('td', '', row[k] === null ? '—' : String(row[k]))));
  });
  wrap.append(t);
  return wrap;
}

function card(title, ...children) {
  const c = el('div', 'card');
  c.append(el('h2', 'mb-3 font-semibold', title), ...children);
  return c;
}

async function refresh(select) {
  datasets = await api('/datasets');
  active = select || (datasets.some(d => d.dataset_id === active) ? active : datasets[0]?.dataset_id || '');
  $('picker').replaceChildren(...datasets.map(d => new Option(d.name, d.dataset_id, false, d.dataset_id === active)));
  if (!datasets.length) $('picker').add(new Option('No active dataset', ''));
  $('list').replaceChildren(...datasets.map(d => {
    const row = el('div', 'card flex items-center justify-between gap-3');
    const del = el('button', 'ghost', 'Delete');
    del.onclick = () => guard(async () => {
      await api(`/datasets/${d.dataset_id}`, { method: 'DELETE' });
      await refresh();
    });
    row.append(el('span', 'text-sm', `${d.name}: ${d.row_count.toLocaleString()} rows, ${d.column_count} columns`), del);
    return row;
  }));
}

async function overview() {
  const box = $('overview'), id = active;
  box.replaceChildren(el('p', 'text-mute', id ? 'Loading…' : 'Upload a dataset to see its overview.'));
  if (!id) return;
  const [p, preview] = await Promise.all([api(`/datasets/${id}/profile`), api(`/datasets/${id}/preview?n_rows=10`)]);
  if (id !== active) return;

  const metrics = el('div', 'grid grid-cols-2 lg:grid-cols-4 gap-4');
  [['Total records', p.row_count], ['Total columns', p.column_count],
   ['Missing values', p.missing_cell_count], ['Duplicate records', p.duplicate_row_count]]
    .forEach(([label, value]) => metrics.append(card(label, el('div', 'text-3xl font-bold', value.toLocaleString()))));

  const complete = (100 - p.missing_cell_pct).toFixed(1);
  const bar = el('div', 'mb-3 h-2 rounded bg-line'), fill = el('div', 'h-2 rounded bg-teal-500');
  fill.style.width = `${complete}%`;
  bar.append(fill);
  const warnings = p.warnings.length ? p.warnings : ['No quality warnings were triggered.'];
  box.replaceChildren(metrics, card('Data quality', el('p', 'mb-1 text-sm', `Cell completeness: ${complete}%`), bar,
    ...warnings.map(w => el('p', 'text-sm text-mute', w))));

  const names = Object.keys(p.correlations);
  if (names.length) {
    const heat = table(names.map(r => ({ column: r, ...p.correlations[r] })));
    heat.querySelectorAll('td').forEach(td => {
      const v = Number(td.textContent);
      if (td.cellIndex && !Number.isNaN(v))
        td.style.background = v < 0 ? `rgba(20,184,166,${-v * .6})` : `rgba(79,70,229,${v * .6})`;
    });
    box.append(card('Correlation heatmap (Pearson)', heat));
  }
  box.append(card('Column statistics', table(p.columns.map(({ numeric, ...c }) =>
    ({ column: c.name, type: c.dtype, missing: c.missing_count, unique: c.unique_count,
       mean: numeric?.mean ?? null, min: numeric?.minimum ?? null, max: numeric?.maximum ?? null })))),
    card('Data preview', table(preview.rows)));
}

function answerCard(reply) {
  const c = el('div', 'card space-y-3');
  if (!reply.steps.length) c.append(el('p', '', reply.answer));
  reply.steps.forEach(step => {
    if (step.status !== 'ok') return c.append(el('p', 'text-red-600', `${step.tool_name} failed: ${step.error}`));
    const data = step.data, single = [];
    Object.entries(data).forEach(([k, v]) => { if (v === null || typeof v !== 'object') single.push({ measure: k, value: v }); });
    if (single.length) c.append(table(single));
    Object.entries(data).forEach(([k, v]) => {
      if (!Array.isArray(v) || !v.length) return;
      if (Array.isArray(v[0])) c.append(table(v.map(r => Object.fromEntries(data.columns.map((n, i) => [n, r[i]])))));
      else if (typeof v[0] === 'object') c.append(table(v));
    });
    c.append(el('p', 'font-mono text-xs text-mute', `${step.tool_name} ${JSON.stringify(step.arguments)}`));
  });
  reply.notes.forEach(n => c.append(el('p', 'text-xs text-mute', n)));
  return c;
}

function drawChat() {
  $('log').replaceChildren(...(chats[active] || []).flatMap(m => [
    el('p', 'ml-auto w-fit rounded-xl bg-brand px-4 py-2 text-sm text-white', m.question),
    m.reply ? answerCard(m.reply) : el('p', 'text-sm text-mute', m.error || 'Calculating…')]));
}

function show(name) {
  view = name;
  ['datasets', 'overview', 'analyst'].forEach(s => $(s).hidden = s !== name);
  document.querySelectorAll('.nav').forEach(b => b.classList.toggle('on', b.dataset.view === name));
  $('title').textContent = { datasets: 'Turn your data into insights', overview: 'Analytics overview', analyst: 'AI Analyst' }[name];
  if (name === 'overview') guard(overview);
  if (name === 'analyst') drawChat();
}

async function ask(question) {
  const id = active;
  if (!id) throw new Error('Upload a dataset first.');
  const message = { question };
  (chats[id] ||= []).push(message);
  drawChat();
  $('send').disabled = true;
  try {
    message.reply = await api('/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dataset_id: id, question }) });
  } catch (err) {
    message.error = err.message;
  } finally {
    $('send').disabled = false;
    drawChat();
  }
}

function upload(file) {
  if (!file) return;
  guard(async () => {
    const form = new FormData();
    form.append('file', file);
    if ($('sheet').value.trim()) form.append('sheet_name', $('sheet').value.trim());
    $('progress').textContent = `Uploading ${file.name}…`;
    try {
      const created = await api('/datasets', { method: 'POST', body: form });
      await refresh(created.dataset_id);
      show('overview');
    } finally {
      $('progress').textContent = '';
      $('file').value = '';
    }
  });
}

document.querySelectorAll('.nav').forEach(b => b.onclick = () => show(b.dataset.view));
$('picker').onchange = e => { active = e.target.value; show(view); };
$('file').onchange = e => upload(e.target.files[0]);
$('drop').ondragover = e => e.preventDefault();
$('drop').ondrop = e => { e.preventDefault(); upload(e.dataTransfer.files[0]); };
$('newChat').onclick = () => { delete chats[active]; show('analyst'); };
$('theme').onclick = () => document.documentElement.classList.toggle('dark');
$('ask').onsubmit = e => {
  e.preventDefault();
  const q = $('question').value.trim();
  if (!q || $('send').disabled) return;
  $('question').value = '';
  guard(() => ask(q));
};
['How many records are there?', 'Are there any missing values?', 'Are there duplicate rows?'].forEach(q => {
  const chip = el('button', 'ghost', q);
  chip.onclick = () => { if (!$('send').disabled) guard(() => ask(q)); };
  $('chips').append(chip);
});

guard(async () => {
  await refresh();
  show(datasets.length ? 'overview' : 'datasets');
  const health = await api('/health');
  $('health').textContent = health.ollama_available ? '● Local model ready' : '○ Local model unavailable';
});
show('datasets');

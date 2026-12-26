// Visualizations page. Loaded after app.js and reuses its helpers.
function picker(label, options) {
  const wrap = el('label', 'text-sm text-mute', label), select = el('select', 'field block');
  select.append(...options.map(o => new Option(o, o)));
  wrap.append(select);
  return [wrap, select];
}

async function chartsPage() {
  const page = $('charts'), id = active;
  page.replaceChildren(el('p', 'text-mute', id ? 'Loading…' : 'Upload a dataset first.'));
  if (!id) return;
  const profile = await api(`/datasets/${id}/profile`);
  if (id !== active) return;

  const all = profile.columns.map(c => c.name), numbers = profile.numeric_columns;
  const [typeBox, type] = picker('Chart', ['bar', 'line', 'pie', 'histogram', 'scatter', 'box']);
  const [xBox, x] = picker('X column', all);
  const [yBox, y] = picker('Y column', numbers.length ? numbers : all);
  const [fnBox, fn] = picker('Calculation', ['sum', 'mean', 'count']);
  const draw = el('button', 'btn self-end', 'Draw chart');
  const controls = el('div', 'card flex flex-wrap gap-3'), plot = el('div', 'h-96');
  const note = el('p', 'text-sm text-mute'), save = el('button', 'ghost', 'Download data (CSV)');
  controls.append(typeBox, xBox, yBox, fnBox, draw);
  const result = card('Chart', plot, note, save);
  result.hidden = true;
  page.replaceChildren(controls, result);

  // Start X on a column that suits the chart, and hide controls it does not use
  type.onchange = () => {
    const t = type.value;
    yBox.hidden = ['histogram', 'box'].includes(t);
    fnBox.hidden = !['bar', 'line', 'pie'].includes(t);
    const fit = ['histogram', 'box', 'scatter'].includes(t) ? numbers[0]
      : t === 'line' ? all.find(n => /date|time|month/i.test(n))
      : profile.categorical_columns.find(n => !/id$|date/i.test(n));
    if (fit) x.value = fit;
  };
  type.onchange();

  draw.onclick = () => guard(async () => {
    result.hidden = true;
    const data = await api('/analysis/chart', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dataset_id: id, chart_type: type.value, x: x.value, y: y.value, function: fn.value }) });
    const safe = v => typeof v === 'string' ? v.replaceAll('<', '&lt;') : v;
    const xs = data.x.map(safe), t = type.value;
    const trace = t === 'pie' ? { type: 'pie', labels: xs, values: data.y, hole: 0.5 }
      : t === 'box' ? { type: 'box', y: data.y, name: safe(data.x_title) }
      : t === 'line' ? { type: 'scatter', mode: 'lines+markers', x: xs, y: data.y }
      : t === 'scatter' ? { type: 'scatter', mode: 'markers', x: xs, y: data.y }
      : { type: 'bar', x: xs, y: data.y };
    result.hidden = false;
    const title = t === 'box' || t === 'histogram' ? `Distribution of ${data.x_title}`
      : `${data.y_title} by ${data.x_title}`;
    result.firstChild.textContent = title;
    Plotly.newPlot(plot, [{ ...trace, marker: { color: t === 'pie' ? undefined : '#4F46E5' } }], {
      margin: { t: 20 }, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: { color: '#64748B' },
      xaxis: { title: { text: t === 'box' ? '' : safe(data.x_title) }, automargin: true,
               type: t === 'bar' ? 'category' : undefined },
      yaxis: { title: { text: safe(data.y_title) }, automargin: true },
    }, { responsive: true });
    note.textContent = data.note;
    save.onclick = () => {
      // The leading quote stops spreadsheet apps from running text as a formula
      const cell = v => `"${(typeof v === 'string' && /^[=+\-@]/.test(v) ? "'" + v : String(v)).replaceAll('"', '""')}"`;
      const rows = t === 'box' ? [[data.x_title], ...data.y.map(v => [v])]
        : [[data.x_title, data.y_title], ...data.x.map((v, i) => [v, data.y[i]])];
      const link = el('a');
      link.href = URL.createObjectURL(new Blob([rows.map(r => r.map(cell).join(',')).join('\n')], { type: 'text/csv' }));
      link.download = 'chart_data.csv';
      link.click();
      URL.revokeObjectURL(link.href);
    };
  });
}

const showBase = show;
show = name => {
  showBase(name);
  $('charts').hidden = name !== 'charts';
  if (name === 'charts') {
    $('title').textContent = 'Visualizations';
    guard(chartsPage);
  }
};

// Adds charts and follow-ups to the chat. Loaded after app.js and charts.js.
const agentCard = answerCard;

answerCard = reply => {
  if (reply.handled !== true) return agentCard(reply);
  const c = el('div', 'card space-y-3');
  c.append(el('p', '', reply.answer));
  const d = reply.chart;
  if (d) {
    const plot = el('div', 'h-80');
    const safe = v => typeof v === 'string' ? v.replaceAll('<', '&lt;') : v;
    const x = d.x.map(safe);
    const trace = d.type === 'pie' ? { type: 'pie', labels: x, values: d.y, hole: 0.5 }
      : d.type === 'line' ? { type: 'scatter', mode: 'lines+markers', x, y: d.y }
      : { type: 'bar', x, y: d.y };
    c.append(plot);
    // Draw after the card is on the page, so Plotly can measure it
    setTimeout(() => Plotly.newPlot(plot, [trace], {
      margin: { t: 10 }, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
      font: { color: '#64748B' },
      xaxis: { title: { text: safe(d.x_title) }, automargin: true, type: d.type === 'bar' ? 'category' : undefined },
      yaxis: { title: { text: safe(d.y_title) }, automargin: true },
    }, { responsive: true }));
  }
  return c;
};

ask = async question => {
  const id = active;
  if (!id) throw new Error('Upload a dataset first.');
  const history = (chats[id] ||= []);
  const message = { question, context: history.at(-1)?.context || {} };
  history.push(message);
  drawChat();
  $('send').disabled = true;
  const post = (path, body) => api(path, { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body) });
  try {
    let reply = await post('/assistant', { dataset_id: id, question, context: message.context });
    if (reply.handled) message.context = reply.context;
    else reply = await post('/chat', { dataset_id: id, question });
    message.reply = reply;
  } catch (err) {
    message.error = err.message;
  } finally {
    $('send').disabled = false;
    drawChat();
  }
};

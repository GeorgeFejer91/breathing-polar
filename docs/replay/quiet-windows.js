// The four-second rest intervals use their recorded clocks and one common vertical scale.
function plotScale(data, methods) {
  if (data.columns?.length !== methods.length || methods.some(({id}, i) => data.columns[i] !== id)
      || !Array.isArray(data.windows) || !data.windows.length) throw new Error('Invalid quiet-window data');
  let low = 0, high = 1;
  for (const w of data.windows) {
    if (![1, 2].includes(w.pilot) || !(Number.isInteger(w.after) || w.after === 'final')
        || !Number.isFinite(w.start_s) || w.t?.length !== 40 || w.polar?.length !== methods.length
        || w.t.some((t, i) => !Number.isFinite(t) || t < 0 || t > 4 || (i && t <= w.t[i - 1]))
        || [w.spread, w.mae].some(values => values?.length !== methods.length
          || values.some(v => v !== null && (!Number.isFinite(v) || v < 0)))) throw new Error('Invalid interval');
    for (const wave of [w.vernier, ...w.polar]) {
      if (wave?.length !== w.t.length) throw new Error('Incomplete quiet-window trace');
      for (const v of wave) {
        if (v === null) continue;
        if (!Number.isFinite(v)) throw new Error('Invalid level');
        low = Math.min(low, v);
        high = Math.max(high, v);
      }
    }
  }
  return [Math.floor(low * 2) / 2, Math.ceil(high * 2) / 2];
}

function intervalLabel(w) {
  const block = w.after === 'final' ? 'final rest' : 'break after trial ' + w.after;
  return `Pilot ${w.pilot} · ${block} · ${w.start_s}–${w.start_s + 4} s`;
}

export function createQuietReplay(methods, belt, drawPanel) {
  const details = document.getElementById('quiet-window-replay');
  const method = document.getElementById('quiet-method');
  const interval = document.getElementById('quiet-interval');
  const chart = document.getElementById('quiet-window-chart');
  const status = document.getElementById('quiet-window-status');
  for (const {id, label} of methods) method.add(new Option(label, id));
  const sharedMethod = new URLSearchParams(location.search).get('quiet');
  method.value = methods.some(({id}) => id === sharedMethod) ? sharedMethod : 'control_projection_matched';
  let windows, scale, loading = false;

  function draw() {
    if (!windows) return;
    const w = windows[interval.selectedIndex];
    const col = method.selectedIndex;
    const signal = methods[col];
    const trace = (channel, wave, recording) => ({...channel, recording,
      points: w.t.map((t, i) => [t * 1000, wave[i]])});
    const waves = [trace(belt, w.vernier, 0), trace(signal, w.polar[col], 1)];
    const {panel, yAt} = drawPanel(waves, null, scale, {duration: 4, playback: false});
    panel.querySelector('svg').setAttribute('aria-describedby', status.id);
    const levels = document.createElement('div');
    levels.className = 'quiet-level-axis';
    levels.setAttribute('aria-hidden', 'true');
    const height = panel.querySelector('svg').viewBox.baseVal.height;
    for (const value of new Set([scale[1], 1, 0, scale[0]])) {
      const tick = document.createElement('span');
      tick.style.top = `${100 * yAt(value) / height}%`;
      tick.textContent = value;
      levels.append(tick);
    }
    panel.querySelector('.comparison-plot').before(levels);
    chart.replaceChildren(panel);
    const spread = w.spread[col], mae = w.mae[col];
    const outcome = spread === null || mae === null ? 'Polar coverage was incomplete.'
      : `Polar movement ${spread.toFixed(3)} spans (${spread <= 0.1 ? 'steady' : 'above the 0.10 limit'}). Mean height error ${mae.toFixed(3)} spans.`;
    status.textContent = `${intervalLabel(w)}. Solid blue shows Vernier. The dashed line shows ${signal.label}. ${outcome}`;
  }

  async function load() {
    if (!details.open || windows || loading) return;
    loading = true;
    status.textContent = 'Loading recorded quiet windows…';
    try {
      const response = await fetch(new URL('pilot-quiet-windows.json?v=normal-midpoint', import.meta.url));
      if (!response.ok) throw new Error('Quiet-window traces unavailable');
      const data = await response.json();
      scale = plotScale(data, methods);
      windows = data.windows;
      windows.forEach((w, i) => interval.add(new Option(intervalLabel(w), String(i))));
      document.getElementById('quiet-window-controls').hidden = false;
      draw();
    } catch {
      status.textContent = 'The recorded traces could not load. Close and reopen this plot to retry.';
    } finally { loading = false; }
  }
  method.addEventListener('change', draw);
  interval.addEventListener('change', draw);
  details.addEventListener('toggle', load);
  if (location.hash === '#' + details.id) details.open = true;

  function countLink(id, count) {
    const link = document.createElement('a');
    const url = new URL(location.href);
    url.hash = details.id;
    url.searchParams.set('quiet', id);
    link.href = url;
    link.textContent = count;
    const label = methods.find(m => m.id === id).label;
    link.setAttribute('aria-label', `${count} steady. Plot quiet intervals for ${label}`);
    link.addEventListener('click', event => {
      if (event.ctrlKey || event.shiftKey || event.metaKey || event.altKey || event.button) return;
      event.preventDefault();
      method.value = id;
      details.open = true;
      if (windows) draw();
      else load();
      history.replaceState(history.state, '', url);
      details.querySelector('summary').focus();
      details.scrollIntoView({block: 'start'});
    });
    return link;
  }
  return {countLink};
}

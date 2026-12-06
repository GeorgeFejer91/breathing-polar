// The four-second rest intervals share a fixed scale unless the viewer selects interval zoom.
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

const NORMAL = 'control_stage_normal_center';
const LIMITED = 'control_hold_stable';
const DIRECT = {id: 'control_normal_direct', label: 'Tilt without timing correction', color: '#075e49'};
const windowKey = w => [w.pilot, w.after, w.start_s].join('-');

function intervalScale(waves, fallback, allowedBand) {
  const levels = waves.flatMap(w => w.points.map(([, value]) => value).filter(Number.isFinite));
  if (allowedBand) for (const [, low, high] of allowedBand) levels.push(low, high);
  if (!levels.length) return fallback;
  // Keep the original setup units. Round outward to 0.05 spans with 0.025 spans of margin.
  return [Math.floor(Math.min(...levels) * 20 - 0.5) / 20, Math.ceil(Math.max(...levels) * 20 + 0.5) / 20];
}

export function createQuietReplay(methods, belt, drawPanel) {
  const details = document.getElementById('quiet-window-replay');
  const method = document.getElementById('quiet-method');
  const interval = document.getElementById('quiet-interval');
  const chart = document.getElementById('quiet-window-chart');
  const status = document.getElementById('quiet-window-status');
  const bandStatus = document.getElementById('quiet-band-status');
  const direct = document.getElementById('quiet-direct');
  const directOption = document.getElementById('quiet-direct-option');
  const zoom = document.getElementById('quiet-zoom');
  for (const {id, label} of methods) method.add(new Option(label, id));
  const query = new URLSearchParams(location.search);
  const sharedMethod = query.get('quiet');
  method.value = methods.some(({id}) => id === sharedMethod) ? sharedMethod : 'control_projection_matched';
  direct.checked = query.get('direct') === '1' && method.value === NORMAL;
  zoom.checked = query.get('quietZoom') === '1';
  let windows, scale, loading = false;
  let directRows, directLoading = false, directFailed = false;
  let bandRows, bandRadius, bandLoading = false, bandFailed = false;

  function draw() {
    if (!windows) return;
    const w = windows[interval.selectedIndex];
    const col = method.selectedIndex;
    const signal = methods[col];
    directOption.hidden = signal.id !== NORMAL;
    const showDirect = !directOption.hidden && direct.checked;
    const trace = (channel, wave, recording) => ({...channel, recording,
      points: w.t.map((t, i) => [t * 1000, wave[i]])});
    const waves = [trace(belt, w.vernier, 0), trace(signal, w.polar[col], 1)];
    const extra = showDirect && directRows?.get(windowKey(w));
    if (extra) waves.push(trace(DIRECT, extra.direct, 2));
    const band = signal.id === LIMITED && bandRows?.get(windowKey(w));
    const allowedBand = band ? band.static.map((v, i) => [1000 * w.t[i], v - bandRadius, v + bandRadius]) : undefined;
    const bounds = zoom.checked ? intervalScale(waves, scale, allowedBand) : scale;
    const {panel, yAt} = drawPanel(waves, null, bounds, {duration: 4, playback: false,
      scaleLabel: zoom.checked ? 'Zoomed level scale' : 'Fixed level scale', allowedBand});
    bandStatus.hidden = signal.id !== LIMITED;
    panel.querySelector('svg').setAttribute('aria-describedby', bandStatus.hidden ? status.id : status.id + ' ' + bandStatus.id);
    const levels = document.createElement('div');
    levels.className = 'quiet-level-axis';
    levels.setAttribute('aria-hidden', 'true');
    const height = panel.querySelector('svg').viewBox.baseVal.height;
    const ticks = zoom.checked ? [bounds[1], Number(((bounds[1] + bounds[0]) / 2).toFixed(3)), bounds[0]]
      : [bounds[1], 1, 0, bounds[0]];
    for (const value of new Set(ticks)) {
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
    const directNote = extra
      ? ` Dotted green shows tilt without timing correction. Its movement was ${extra.spread.toFixed(3)} spans (${extra.spread <= 0.1 ? 'steady' : 'above the 0.10 limit'}).`
      : showDirect ? (directFailed ? ' The direct tilt trace could not load. Clear and reselect the comparison to retry.' : ' Loading direct tilt…') : '';
    status.textContent = `${intervalLabel(w)}. Solid blue shows Vernier. The dashed line shows ${signal.label}. ${outcome}${directNote}`;
    if (band) {
      const minimum = document.createElement('data');
      minimum.value = band.min_spread;
      minimum.textContent = band.min_spread.toFixed(3);
      minimum.title = 'The full-precision minimum is ' + band.min_spread + ' setup spans.';
      const possible = band.min_spread <= 0.10 ? 'A steady trace could fit.' : 'Every trace in this band exceeds the 0.10-span steady limit.';
      bandStatus.replaceChildren(`Amber shading shows the allowed heights, ±${bandRadius} setup spans from each Polar reading’s settled level. The smallest possible 5th–95th percentile spread was `, minimum, ' spans. ' + possible);
    } else if (!bandStatus.hidden) {
      bandStatus.textContent = bandFailed ? 'The allowed-height band could not load. Close and reopen the plot to retry.' : 'Loading allowed heights…';
    }
  }

  async function loadBand() {
    if (bandRows || bandLoading) return;
    bandLoading = true;
    try {
      const response = await fetch(new URL('pilot-quiet-packet-band.json?v=1', import.meta.url));
      if (!response.ok) throw new Error('Allowed heights unavailable');
      const data = await response.json();
      if (data.radius !== 0.05 || data.windows?.length !== windows.length) throw new Error('Invalid band data');
      const rows = new Map(data.windows.map(w => [windowKey(w), w]));
      for (const w of windows) {
        const row = rows.get(windowKey(w));
        if (row?.static?.length !== w.t.length || !Number.isFinite(row.min_spread) || row.min_spread < 0 ||
            row.static.some(v => !Number.isFinite(v) || v - data.radius < scale[0] || v + data.radius > scale[1])) throw new Error('Invalid allowed heights');
      }
      bandRows = rows;
      bandRadius = data.radius;
    } catch { bandFailed = true; }
    finally { bandLoading = false; draw(); }
  }

  async function drawSelection() {
    directFailed = false;
    bandFailed = false;
    draw();
    if (windows && method.value === LIMITED) return loadBand();
    if (!windows || method.value !== NORMAL || !direct.checked || directRows || directLoading) return;
    directLoading = true;
    try {
      const response = await fetch(new URL('pilot-quiet-direct.json?v=1', import.meta.url));
      if (!response.ok) throw new Error('Direct tilt unavailable');
      const data = await response.json();
      if (data.method !== NORMAL || data.windows?.length !== windows.length) throw new Error('Invalid direct tilt data');
      const rows = new Map(data.windows.map(w => [windowKey(w), w]));
      for (const w of windows) {
        const row = rows.get(windowKey(w));
        if (row?.direct?.length !== w.t.length || !Number.isFinite(row.spread) || row.spread < 0 ||
            row.direct.some(v => !Number.isFinite(v) || v < scale[0] || v > scale[1])) throw new Error('Invalid direct tilt interval');
      }
      directRows = rows;
    } catch { directFailed = true; }
    finally { directLoading = false; draw(); }
  }

  async function load() {
    if (!details.open || loading) return;
    if (windows) return drawSelection();
    loading = true;
    status.textContent = 'Loading recorded quiet windows…';
    try {
      const response = await fetch(new URL('pilot-quiet-windows.json?v=pose-midpoint-v1', import.meta.url));
      if (!response.ok) throw new Error('Quiet-window traces unavailable');
      const data = await response.json();
      scale = plotScale(data, methods);
      windows = data.windows;
      windows.forEach((w, i) => interval.add(new Option(intervalLabel(w), String(i))));
      const selectedWindow = windows.findIndex(w => windowKey(w) === query.get('quietWindow'));
      if (selectedWindow !== -1) interval.selectedIndex = selectedWindow;
      document.getElementById('quiet-window-controls').hidden = false;
      drawSelection();
    } catch {
      status.textContent = 'The recorded traces could not load. Close and reopen this plot to retry.';
    } finally { loading = false; }
  }
  method.addEventListener('change', drawSelection);
  direct.addEventListener('change', drawSelection);
  zoom.addEventListener('change', draw);
  interval.addEventListener('change', draw);
  details.addEventListener('toggle', load);
  if (location.hash === '#' + details.id) details.open = true;

  function countLink(id, count) {
    const link = document.createElement('a');
    const url = new URL(location.href);
    url.hash = details.id;
    url.searchParams.set('quiet', id);
    if (id !== NORMAL) url.searchParams.delete('direct');
    link.href = url;
    link.textContent = count;
    const label = methods.find(m => m.id === id).label;
    link.setAttribute('aria-label', `${count} steady. Plot quiet intervals for ${label}`);
    link.addEventListener('click', event => {
      if (event.ctrlKey || event.shiftKey || event.metaKey || event.altKey || event.button) return;
      event.preventDefault();
      method.value = id;
      details.open = true;
      if (windows) drawSelection();
      else load();
      history.replaceState(history.state, '', url);
      details.querySelector('summary').focus();
      details.scrollIntoView({block: 'start'});
    });
    return link;
  }
  return {countLink};
}

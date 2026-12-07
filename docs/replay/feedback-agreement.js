import {measureNaturalWidth, prepareWithSegments} from './pretext/layout.js';
import {mountLivePlayground} from './live/playground.js?v=live-candidate-filters';

const controls = document.querySelector('.benchmark-controls');
const scroll = document.querySelector('.benchmark-scroll');
const status = document.getElementById('bench-status');
const groupSelect = document.getElementById('bench-group');
const modeSelect = document.getElementById('bench-mode');
const tabs = document.getElementById('tracker-tabs');
const panel = document.getElementById('tracker-panel');
const scaleSelect = document.getElementById('bench-scale');
const rankSelect = document.getElementById('bench-rank');
const all = document.getElementById('bench-all');
const body = document.getElementById('bench-rows');
const caption = document.querySelector('.benchmark-caption');
const reservedTrials = 'Reserved repeats · all replay candidates';
const laterTrials = 'Later trials · replay ranking';
const trialNames = {
  [laterTrials]: '70 later trials',
  [reservedTrials]: '24 reserved trials',
  'Condition-balanced pilot ranking': 'Original joint ranking',
  normal: 'Normal · color target', deep: 'Deep · color target', shallow: 'Shallow · color target',
  normal_no_feedback: 'Normal · gray target', deep_no_feedback: 'Deep · gray target',
  shallow_no_feedback: 'Shallow · gray target',
};
const methodKey = method => JSON.stringify(method);
const lowerIsBetter = new Set([4, 7, 8]);
const compareScores = metric => (a, b) => b[1] - a[1] || (a[metric] - b[metric]) * (lowerIsBetter.has(metric) ? 1 : -1);
const vernierCorrelation = 5;

function rankSubset(rows) {
  const total = new Map(rows.map(([id]) => [id, 0]));
  for (let metric = 2; metric <= 7; metric++) {
    const compare = compareScores(metric);
    const ordered = [...rows].sort(compare);
    for (let start = 0; start < ordered.length;) {
      let end = start + 1;
      while (end < ordered.length && compare(ordered[start], ordered[end]) === 0) end++;
      for (const [id] of ordered.slice(start, end)) total.set(id, total.get(id) + (start + end + 1) / 2);
      start = end;
    }
  }
  return rows.map(row => [...row.slice(0, 8), total.get(row[0]) / 6]);
}

function matchesMode(categories, mode) {
  return mode === 'polar' ? categories[0] !== 'paired' : categories.includes(mode);
}

function mountTabs() {
  if (!tabs.hidden) return;
  for (const option of modeSelect.options) {
    const tab = document.createElement('button');
    tab.type = 'button';
    tab.id = `tracker-tab-${option.value}`;
    tab.value = option.value;
    tab.textContent = option.textContent;
    tab.setAttribute('role', 'tab');
    tab.setAttribute('aria-controls', panel.id);
    tab.addEventListener('click', () => {
      if (modeSelect.closest('label').hidden) groupSelect.selectedIndex = 0;
      modeSelect.value = tab.value;
      modeSelect.dispatchEvent(new Event('change'));
    });
    tabs.append(tab);
  }
  tabs.addEventListener('keydown', event => {
    const index = [...tabs.children].indexOf(event.target);
    const count = tabs.children.length;
    const next = {ArrowLeft: (index + count - 1) % count, ArrowRight: (index + 1) % count, Home: 0, End: count - 1};
    if (!Object.hasOwn(next, event.key)) return;
    event.preventDefault();
    const tab = tabs.children[next[event.key]];
    tab.click();
    tab.focus();
  });
  panel.setAttribute('role', 'tabpanel');
  tabs.hidden = false;
}

function updateTabs(mode) {
  for (const tab of tabs.children) {
    const selected = tab.value === mode;
    tab.setAttribute('aria-selected', selected);
    tab.tabIndex = selected ? 0 : -1;
    if (selected) panel.setAttribute('aria-labelledby', tab.id);
  }
}

function renderRow(method, scores, winner, rank, liveIds) {
  const [family, name] = method;
  const reference = family === 'Reference';
  const row = document.createElement('tr');
  row.insertCell().textContent = rank ?? '—';
  const label = document.createElement('th');
  label.scope = 'row';
  if (winner) {
    const link = document.createElement('a');
    link.href = `?readout=${encodeURIComponent(winner.id)}#waveform-comparison`;
    link.textContent = winner.label;
    label.append(link);
  } else {
    label.textContent = name;
  }
  const familyLabel = document.createElement('small');
  familyLabel.textContent = family;
  label.append(familyLabel);
  const liveId = winner?.id ?? `benchmark-${scores[0]}`;
  if (liveIds.has(liveId)) {
    const liveLink = document.createElement('a');
    liveLink.className = 'live-row-link';
    liveLink.href = `?live=${encodeURIComponent(liveId)}#breathing-live-playground`;
    liveLink.textContent = 'Try live';
    liveLink.setAttribute('aria-label', `Try ${winner?.label ?? name} live`);
    liveLink.addEventListener('click', event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      const live = document.getElementById('breathing-live-playground');
      const selector = document.getElementById('live-candidate');
      if (document.getElementById('live-waveform-filter').disabled) return;
      event.preventDefault();
      live.dispatchEvent(new CustomEvent('live-candidate', {detail: liveId}));
      const url = new URL(location.href);
      url.searchParams.set('live', liveId);
      url.hash = live.id;
      history.replaceState(history.state, '', url);
      selector.focus();
    });
    label.append(liveLink);
  }
  row.append(label);
  const [, trials, ...metrics] = scores;
  const joint = metrics.pop();
  metrics.forEach((value, i) => {
    row.insertCell().textContent = (reference && i >= 3) || value === null ? '—' : value.toFixed(i % 3 === 2 ? 2 : 3);
  });
  row.insertCell().textContent = reference || joint === null ? '—' : joint.toFixed(1);
  row.insertCell().textContent = trials;
  return row;
}

function render(data, winners, previewOrder, onRankChange, liveIds) {
  const group = data.groups[groupSelect.value];
  const scored = group[scaleSelect.value];
  const reference = scored.find(([id]) => data.methods[id][0] === 'Reference');
  const reserved = groupSelect.value === reservedTrials;
  const hasModes = Boolean(data.trackingModes) && (reserved || groupSelect.value === laterTrials);
  modeSelect.closest('label').hidden = !hasModes;
  all.closest('label').hidden = reserved;
  const mode = hasModes ? modeSelect.value : 'overall';
  updateTabs(mode);
  let eligible = scored.filter(row => row !== reference);
  if (mode !== 'overall') {
    const matches = eligible.filter(([id]) => matchesMode(data.trackingModes[id], mode));
    eligible = [...rankSubset(matches.filter(row => row[8] !== null)), ...matches.filter(row => row[8] === null)];
  }
  const candidates = eligible.sort(compareScores(Number(rankSelect.value)))
    .map(scores => {
      const method = data.methods[scores[0]];
      return {method, scores, winner: winners.get(methodKey(method))};
    });
  const shortlist = candidates.filter(({winner}) => winner);
  const preview = mode === 'overall' ? previewOrder
    : previewOrder.filter(([id]) => matchesMode(data.trackingModes[id], mode));
  const ranks = new Map(preview.map(([, id], index) => [id, index + 1]));
  const visible = reserved || all.checked || !winners.size ? candidates : shortlist;
  const rows = visible.map(({method, scores, winner}) => renderRow(method, scores, winner, ranks.get(winner?.id), liveIds));
  if (reference) rows.unshift(renderRow(data.methods[reference[0]], reference, null, null, liveIds));
  body.replaceChildren(...rows);
  onRankChange(ranks, mode !== 'overall');
  caption.textContent = group.balanced ? 'Equal-weight condition scores' : 'Median trial scores';
  scroll.hidden = !rows.length;
  status.textContent = `${visible.length} of ${candidates.length} Polar configurations shown · ${group.scored} of ${group.trials} trial windows scored.`
    + (visible.some(({scores}) => scores[8] === null)
      ? ' Display gain flattened some waveforms. Those rows show how many trials remained scorable.' : '');
}

function vernierPreviewOrder(data, winners) {
  const raw = data.groups[reservedTrials]?.raw ?? [];
  return raw.filter(row => Number.isFinite(row[vernierCorrelation]))
    .sort(compareScores(vernierCorrelation))
    .flatMap(([method]) => {
      const winner = winners.get(methodKey(data.methods[method]));
      return winner ? [[method, winner.id]] : [];
    });
}

export async function loadFeedbackAgreement(winnerCatalog, onRankChange, showVernierLeaders) {
  try {
    const [response, winners] = await Promise.all([
      fetch(new URL('pilot-feedback-agreement.json?v=pose-midpoint-v1', import.meta.url)), winnerCatalog,
    ]);
    if (!response.ok) throw new Error('Scores unavailable');
    const data = await response.json();
    if (data.format !== 'respyra-feedback-agreement-v1') throw new Error('Unexpected score format');
    const winnerMethods = new Map(winners.map(entry => [methodKey(entry.method), entry]));
    const previewOrder = vernierPreviewOrder(data, winnerMethods);
    const laterOrder = [...(data.groups[laterTrials]?.raw ?? [])]
      .filter(row => Number.isFinite(row[vernierCorrelation]))
      .sort(compareScores(vernierCorrelation)).map(row => row[0]);
    const liveIds = await mountLivePlayground(data, winnerMethods, previewOrder, laterOrder);
    const recorded = document.createElement('optgroup');
    const synthetic = document.createElement('optgroup');
    recorded.label = 'Recorded pilot trials';
    synthetic.label = 'Generated signals';
    for (const name of Object.keys(data.groups)) {
      const group = name.startsWith('Synthetic ') ? synthetic : recorded;
      group.append(new Option(trialNames[name] ?? name, name));
    }
    groupSelect.append(recorded, synthetic);
    function selectVernierRanking() {
      if (data.groups[reservedTrials]) groupSelect.value = reservedTrials;
      scaleSelect.value = 'raw';
      rankSelect.value = String(vernierCorrelation);
    }
    selectVernierRanking();
    if (data.trackingModes) mountTabs();
    const renderScores = () => render(data, winnerMethods, previewOrder, onRankChange, liveIds);
    modeSelect.addEventListener('change', () => {
      const overall = modeSelect.value === 'overall';
      if (overall) selectVernierRanking();
      renderScores();
      if (overall) showVernierLeaders();
    });
    for (const control of [groupSelect, scaleSelect, rankSelect, all]) {
      control.addEventListener('change', renderScores);
    }
    controls.hidden = false;
    renderScores();
    await document.fonts.ready;
    const selectStyle = getComputedStyle(groupSelect);
    const selectFont = `${selectStyle.fontWeight} ${selectStyle.fontSize} Arial`;
    const optionWidth = Math.max(...[...groupSelect.options].map(option =>
      measureNaturalWidth(prepareWithSegments(option.textContent, selectFont))));
    const selectInsets = ['paddingLeft', 'paddingRight', 'borderLeftWidth', 'borderRightWidth']
      .reduce((sum, name) => sum + parseFloat(selectStyle[name]), 0);
    groupSelect.style.setProperty('--benchmark-trials-width', `${Math.ceil(optionWidth + selectInsets + 24)}px`);
    const headers = [...scroll.querySelectorAll('.benchmark-rank, thead tr:last-child th')];
    const style = getComputedStyle(headers[0]);
    const font = `${style.fontWeight} ${style.fontSize} Arial`;
    const textWidth = Math.max(...headers.map(header => measureNaturalWidth(prepareWithSegments(header.textContent, font))));
    const padding = parseFloat(style.paddingLeft) + parseFloat(style.paddingRight);
    scroll.style.setProperty('--benchmark-score-width', `${Math.ceil(textWidth + padding + 2)}px`);
    for (const tab of tabs.children) {
      const style = getComputedStyle(tab);
      const width = measureNaturalWidth(prepareWithSegments(tab.textContent, `${style.fontWeight} ${style.fontSize} Arial`));
      const insets = ['paddingLeft', 'paddingRight', 'borderLeftWidth', 'borderRightWidth']
        .reduce((sum, name) => sum + parseFloat(style[name]), 0);
      tab.style.setProperty('--tracker-tab-width', `${Math.ceil(width + insets + 2)}px`);
    }
  } catch {
    status.textContent = 'Candidate scores could not be loaded.';
  }
}

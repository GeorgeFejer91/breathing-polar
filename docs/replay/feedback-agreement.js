import {measureNaturalWidth, prepareWithSegments} from './pretext/layout.js';

const controls = document.querySelector('.benchmark-controls');
const scroll = document.querySelector('.benchmark-scroll');
const status = document.getElementById('bench-status');
const groupSelect = document.getElementById('bench-group');
const scaleSelect = document.getElementById('bench-scale');
const rankSelect = document.getElementById('bench-rank');
const all = document.getElementById('bench-all');
const body = document.getElementById('bench-rows');
const caption = document.querySelector('.benchmark-caption');
const trialNames = {
  normal: 'Normal · color target', deep: 'Deep · color target', shallow: 'Shallow · color target',
  normal_no_feedback: 'Normal · gray target', deep_no_feedback: 'Deep · gray target',
  shallow_no_feedback: 'Shallow · gray target',
};
const methodKey = method => JSON.stringify(method);

function renderRow(method, scores, winner, rank) {
  const [family, name] = method;
  const reference = family === 'Reference';
  const row = document.createElement('tr');
  row.insertCell().textContent = rank ?? '—';
  const label = document.createElement('th');
  label.scope = 'row';
  label.textContent = winner?.label ?? name;
  const familyLabel = document.createElement('small');
  familyLabel.textContent = family;
  label.append(familyLabel);
  row.append(label);
  const [, trials, ...metrics] = scores;
  const joint = metrics.pop();
  metrics.forEach((value, i) => {
    row.insertCell().textContent = reference && i >= 3 ? '—' : value.toFixed(i % 3 === 2 ? 2 : 3);
  });
  row.insertCell().textContent = reference ? '—' : joint.toFixed(1);
  row.insertCell().textContent = trials;
  return row;
}

function render(data, winners, onRankChange) {
  const group = data.groups[groupSelect.value];
  const scored = group[scaleSelect.value];
  const reference = scored.find(([id]) => data.methods[id][0] === 'Reference');
  const lowerIsBetter = new Set([4, 7, 8]);
  const metric = Number(rankSelect.value);
  const direction = lowerIsBetter.has(metric) ? 1 : -1;
  const candidates = scored.filter(row => row !== reference)
    .sort((a, b) => b[1] - a[1] || direction * (a[metric] - b[metric]))
    .map(scores => {
      const method = data.methods[scores[0]];
      return {method, scores, winner: winners.get(methodKey(method))};
    });
  const shortlist = candidates.filter(({winner}) => winner);
  const ranks = new Map(shortlist.map(({winner}, index) => [winner.id, index + 1]));
  const visible = all.checked || !winners.size ? candidates : shortlist;
  const rows = visible.map(({method, scores, winner}) => renderRow(method, scores, winner, ranks.get(winner?.id)));
  if (reference) rows.unshift(renderRow(data.methods[reference[0]], reference));
  body.replaceChildren(...rows);
  onRankChange(ranks);
  caption.textContent = group.balanced ? 'Equal-weight condition scores' : 'Median trial scores';
  scroll.hidden = !rows.length;
  status.textContent = `${visible.length} of ${candidates.length} Polar configurations shown · ${group.scored} of ${group.trials} trial windows scored.`;
}

export async function loadFeedbackAgreement(winnerCatalog, onRankChange) {
  try {
    const [response, winners] = await Promise.all([
      fetch(new URL('pilot-feedback-agreement.json', import.meta.url)), winnerCatalog,
    ]);
    if (!response.ok) throw new Error('Scores unavailable');
    const data = await response.json();
    if (data.format !== 'respyra-feedback-agreement-v1') throw new Error('Unexpected score format');
    const winnerMethods = new Map(winners.map(entry => [methodKey(entry.method), entry]));
    const recorded = document.createElement('optgroup');
    const synthetic = document.createElement('optgroup');
    recorded.label = 'Recorded pilot trials';
    synthetic.label = 'Generated signals';
    for (const name of Object.keys(data.groups)) {
      const group = name.startsWith('Synthetic ') ? synthetic : recorded;
      group.append(new Option(trialNames[name] ?? name, name));
    }
    groupSelect.append(recorded, synthetic);
    for (const control of [groupSelect, scaleSelect, rankSelect, all]) {
      control.addEventListener('change', () => render(data, winnerMethods, onRankChange));
    }
    controls.hidden = false;
    render(data, winnerMethods, onRankChange);
    await document.fonts.ready;
    const headers = [...scroll.querySelectorAll('.benchmark-rank, thead tr:last-child th')];
    const style = getComputedStyle(headers[0]);
    const font = `${style.fontWeight} ${style.fontSize} Arial`;
    const textWidth = Math.max(...headers.map(header => measureNaturalWidth(prepareWithSegments(header.textContent, font))));
    const padding = parseFloat(style.paddingLeft) + parseFloat(style.paddingRight);
    scroll.style.setProperty('--benchmark-score-width', `${Math.ceil(textWidth + padding + 2)}px`);
  } catch {
    status.textContent = 'Candidate scores could not be loaded.';
  }
}

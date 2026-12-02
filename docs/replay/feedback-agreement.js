import {measureNaturalWidth, prepareWithSegments} from './pretext/layout.js';
import {loadWinnerCatalog} from './comparison.js?v=homepage';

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
const winnerNames = new Map();
const methodKey = method => JSON.stringify(method);

function renderRow(method, scores) {
  const [family, name] = method;
  const reference = family === 'Reference';
  const row = document.createElement('tr');
  const label = document.createElement('th');
  label.scope = 'row';
  label.textContent = winnerNames.get(methodKey(method)) ?? name;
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

function render(data) {
  const group = data.groups[groupSelect.value];
  const scored = group[scaleSelect.value];
  const reference = scored.find(([id]) => data.methods[id][0] === 'Reference');
  const candidates = scored.filter(row => row !== reference);
  const lowerIsBetter = new Set([4, 7, 8]);
  const order = metric => (a, b) => b[1] - a[1] || (lowerIsBetter.has(metric) ? a[metric] - b[metric] : b[metric] - a[metric]);
  const shortlist = candidates.filter(([id]) => winnerNames.has(methodKey(data.methods[id])));
  const visible = (all.checked || !winnerNames.size ? candidates : shortlist).sort(order(Number(rankSelect.value)));
  const rows = reference ? [reference, ...visible] : visible;
  body.replaceChildren(...rows.map(scores => renderRow(data.methods[scores[0]], scores)));
  caption.textContent = group.balanced ? 'Equal-weight condition scores' : 'Median trial scores';
  scroll.hidden = !rows.length;
  status.textContent = `${visible.length} of ${candidates.length} Polar configurations shown · ${group.scored} of ${group.trials} trial windows scored.`;
}

async function load() {
  try {
    const [response, winners] = await Promise.all([
      fetch(new URL('pilot-feedback-agreement.json', import.meta.url)), loadWinnerCatalog().catch(() => []),
    ]);
    if (!response.ok) throw new Error('Scores unavailable');
    const data = await response.json();
    if (data.format !== 'respyra-feedback-agreement-v1') throw new Error('Unexpected score format');
    for (const entry of winners) winnerNames.set(methodKey(entry.method), entry.label);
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
      control.addEventListener('change', () => render(data));
    }
    controls.hidden = false;
    render(data);
    await document.fonts.ready;
    const headers = [...scroll.querySelectorAll('thead tr:last-child th')];
    const style = getComputedStyle(headers[0]);
    const font = `${style.fontWeight} ${style.fontSize} Arial`;
    const textWidth = Math.max(...headers.map(header => measureNaturalWidth(prepareWithSegments(header.textContent, font))));
    const padding = parseFloat(style.paddingLeft) + parseFloat(style.paddingRight);
    scroll.style.setProperty('--benchmark-score-width', `${Math.ceil(textWidth + padding + 2)}px`);
  } catch {
    status.textContent = 'Candidate scores could not be loaded.';
  }
}

load();

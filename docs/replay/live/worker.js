// Load the science runtime on demand, off the participant display thread.
const version = '0.29.3';
const indexURL = `https://cdn.jsdelivr.net/pyodide/v${version}/full/`;
let runtime;
let tracker;

async function load() {
  const [{loadPyodide}, bundle] = await Promise.all([
    import(`${indexURL}pyodide.mjs`),
    fetch(new URL('./trackers.zip?v=live-v2', import.meta.url)),
  ]);
  if (!bundle.ok) throw new Error('The live tracker bundle could not load.');
  const py = await loadPyodide({indexURL});
  await py.loadPackage('scipy');
  py.unpackArchive(await bundle.arrayBuffer(), 'zip');
  py.runPython('from live_playground import Tracker, trial_scores');
  return py;
}

self.addEventListener('message', async ({data}) => {
  const {id, action, method, phase, rows} = data;
  try {
    const py = await (runtime ??= load());
    if (action === 'setup') {
      tracker?.destroy();
      const Tracker = py.globals.get('Tracker');
      try {
        tracker = Tracker(method);
      } finally {
        Tracker.destroy();
      }
    } else if (action === 'begin') {
      tracker.begin(phase);
    } else if (action === 'finish') {
      tracker.finish(phase);
    }
    let levels;
    if (action === 'ticks') {
      levels = rows.map(([packet, age]) => {
        const samples = packet === null ? null : py.toPy(packet);
        try {
          return tracker.step(samples, age);
        } finally {
          samples?.destroy();
        }
      });
    } else if (action === 'score') {
      const score = py.globals.get('trial_scores');
      const input = py.toPy(rows);
      let output;
      try {
        output = score(input);
        levels = output.toJs();
      } finally {
        score.destroy();
        input.destroy();
        output?.destroy();
      }
    }
    self.postMessage({id, levels});
  } catch (error) {
    const message = error.message.trim().split('\n').at(-1).replace(/^\w+Error:\s*/, '');
    self.postMessage({id, error: message});
  }
});

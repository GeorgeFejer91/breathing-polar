const waveformNotes = {
  harmonic: 'Paced harmonic · Uses Polar motion to estimate a wave near six breaths per minute.',
  smoothed: 'Smoothed chest motion · The wearer’s measured motion drives the timing and height of the trace.',
  fixed: 'Fixed-scale smoothed motion · Follows measured movement on a scale set during setup.',
  direct: 'Direct packet readout · Starts with the latest sample or a short average from its packet.',
  other: 'Archived benchmark configuration.',
};

const harmonicNotes = {
  harmonic_unguarded: 'The waveform can continue during a hold.',
  harmonic_guarded: 'The motion guard reduces the waveform when chest movement is weak.',
  harmonic_off_rate: 'Uses a motion guard and blends toward direct feedback when another breathing rate dominates.',
};

export function liveCandidates(data, winners, ranking, laterOrder, plans) {
  const defaultRanking = new Set(ranking.map(([index]) => index));
  const ranked = new Set([...defaultRanking, ...laterOrder]);
  const ordered = new Set([...ranked, ...data.methods.keys()]);
  const entries = new Map();
  let number = 0;
  for (const index of ordered) {
    const method = data.methods[index];
    if (method[0] === 'Reference') continue;
    const winner = winners.get(JSON.stringify(method));
    const id = winner?.id ?? `benchmark-${index}`;
    const label = winner?.label ?? method.join(' · ');
    const tag = ranked.has(index) ? `#${++number}` : `Archive ${index + 1}`;
    const [setup = 'other', processing] = data.trackingModes?.[index] ?? [];
    const waveform = method[0] === 'Paced harmonic' ? 'harmonic'
      : processing === 'direct' || id.startsWith('control_packet_mean_') ? 'direct'
        : method[0] === 'Fixed-scale Polar' ? 'fixed'
          : processing === 'smoothed' ? 'smoothed' : 'other';
    const note = [waveformNotes[waveform], harmonicNotes[id]].filter(Boolean).join(' ');
    const reason = setup === 'paired' ? 'Needs paired Polar and Vernier setup.' : 'Available in the recorded benchmark.';
    entries.set(id, {label: `${tag} · ${label}`, setup, waveform, note, reason,
      live: Object.hasOwn(plans, id), defaultRanked: defaultRanking.has(index)});
  }
  return entries;
}

export function topLiveCandidates(entries) {
  return [...entries].filter(([, entry]) => entry.live && entry.defaultRanked).slice(0, 3);
}

export function matchesCandidate(entry, waveform, setup) {
  return (waveform === 'all' || waveform === entry.waveform || (waveform === 'smoothed' && entry.waveform === 'fixed'))
    && (setup === 'all' || setup === entry.setup);
}

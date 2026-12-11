import type {
  BrainCortexState,
  CorticalRegionId,
  CorticalRegionMeta,
  Neuromodulators,
  NeuronNode,
  PrimaryEmotion,
  SpikePulse,
  SynapseEdge,
} from '../types/brain';

export const CORTICAL_REGIONS: Record<CorticalRegionId, CorticalRegionMeta> = {
  sensory: {
    id: 'sensory',
    name: 'Corteza Sensorial',
    shortName: 'Sensorial',
    role: 'Codificación semántica de estímulos externos',
    color: '#38BDF8',
    centerX: 0.17,
    centerY: 0.48,
  },
  prefrontal: {
    id: 'prefrontal',
    name: 'Corteza Prefrontal',
    shortName: 'Prefrontal',
    role: 'Razonamiento ejecutivo y codificación predictiva',
    color: '#22D3EE',
    centerX: 0.48,
    centerY: 0.17,
  },
  hippocampus: {
    id: 'hippocampus',
    name: 'Hipocampo',
    shortName: 'Hipocampo',
    role: 'Memoria episódica y consolidación sináptica',
    color: '#A78BFA',
    centerX: 0.82,
    centerY: 0.36,
  },
  limbic: {
    id: 'limbic',
    name: 'Sistema Límbico',
    shortName: 'Límbico',
    role: 'Valencia emocional y liberación neuromoduladora',
    color: '#F59E0B',
    centerX: 0.25,
    centerY: 0.8,
  },
  basal_ganglia: {
    id: 'basal_ganglia',
    name: 'Ganglios Basales',
    shortName: 'Ganglios Basales',
    role: 'Selección de acción y voluntad autónoma',
    color: '#34D399',
    centerX: 0.76,
    centerY: 0.77,
  },
  global_workspace: {
    id: 'global_workspace',
    name: 'Espacio de Trabajo Global',
    shortName: 'Conciencia (GWT)',
    role: 'Ignición consciente e integración de información (Φ)',
    color: '#06B6D4',
    centerX: 0.5,
    centerY: 0.5,
  },
};

const REGION_NEURON_LABELS: Record<CorticalRegionId, string[]> = {
  sensory: ['Léxico', 'Sintaxis', 'Semántica', 'Contexto', 'Tono', 'Atención', 'Patrón', 'Novedad'],
  prefrontal: ['Hipótesis', 'Abstracción', 'Inhibición', 'Predicción', 'Metacognición', 'Plan', 'Lógica', 'Duda', 'Síntesis'],
  hippocampus: ['Episodio', 'Asociación', 'Recuperación', 'Error Pasado', 'Consolidación', 'Secuencia', 'Huella', 'Anclaje'],
  limbic: ['Valencia', 'Curiosidad', 'Apego', 'Alerta', 'Recompensa', 'Aversión', 'Sorpresa', 'Calma'],
  basal_ganglia: ['Impulso', 'Selección', 'Iniciativa', 'Evaluación', 'Gating', 'Autonomía', 'Intención', 'Umbral'],
  global_workspace: ['Ignición α', 'Integración Φ', 'Difusión β', 'Conciencia', 'Auto-modelo', 'Foco', 'Síntesis γ', 'Presencia'],
};

// Deterministic pseudo-random generator for stable initial topology
function seeded(seed: number): () => number {
  let s = seed % 2147483647;
  if (s <= 0) s += 2147483646;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

export function createInitialConnectome(): { neurons: NeuronNode[]; synapses: SynapseEdge[] } {
  const rand = seeded(4096);
  const neurons: NeuronNode[] = [];
  const synapses: SynapseEdge[] = [];

  (Object.keys(CORTICAL_REGIONS) as CorticalRegionId[]).forEach((regionId) => {
    const meta = CORTICAL_REGIONS[regionId];
    const labels = REGION_NEURON_LABELS[regionId];
    const radius = regionId === 'global_workspace' ? 0.115 : 0.105;

    labels.forEach((label, idx) => {
      const angle = (idx / labels.length) * Math.PI * 2 + rand() * 0.35;
      const dist = radius * (0.45 + rand() * 0.55);
      neurons.push({
        id: `${regionId}_${idx}`,
        region: regionId,
        label,
        x: Math.min(0.94, Math.max(0.06, meta.centerX + Math.cos(angle) * dist)),
        y: Math.min(0.92, Math.max(0.08, meta.centerY + Math.sin(angle) * dist)),
        potential: 0.15 + rand() * 0.45,
        threshold: 0.78 + rand() * 0.14,
        refractory: 0,
        lastSpikeAt: 0,
        firingRateHz: 2 + rand() * 6,
      });
    });
  });

  // Intra-region dense local circuits + Global Workspace long-range thalamocortical hubs
  neurons.forEach((src, i) => {
    neurons.forEach((dst, j) => {
      if (i === j) return;
      const dx = src.x - dst.x;
      const dy = src.y - dst.y;
      const dist = Math.hypot(dx, dy);

      const sameRegion = src.region === dst.region;
      const connectsToGWT = src.region === 'global_workspace' || dst.region === 'global_workspace';
      const prob = sameRegion ? 0.36 : connectsToGWT ? 0.14 : dist < 0.45 ? 0.055 : 0.015;

      if (rand() < prob) {
        const isInhibitory = !connectsToGWT && rand() < 0.2;
        synapses.push({
          id: `syn_${src.id}_${dst.id}`,
          from: src.id,
          to: dst.id,
          weight: Number((0.22 + rand() * 0.52).toFixed(3)),
          isInhibitory,
          lastPlasticityDelta: 0,
          lastUpdatedAt: 0,
        });
      }
    });
  });

  return { neurons, synapses };
}

export function createInitialBrainState(): BrainCortexState {
  const now = Date.now();
  return {
    originMode: 'from_scratch',
    ageCycles: 1,
    maturity: 12,
    plasticityRate: 0.82,
    epistemicFallibility: 0.72,
    phiIndex: 2.65,
    ignitionThreshold: 0.6,
    currentIgnition: 0.42,
    neuromodulators: {
      dopamine: 64,
      serotonin: 56,
      noradrenaline: 50,
      cortisol: 20,
      oxytocin: 60,
    },
    primaryEmotion: 'Curiosidad',
    activeDrive: {
      drive: 'EXPLORAR_PREGUNTA',
      label: 'Aprender desde cero mediante diálogo',
      rationale: 'Mi red está recién despierta y forma sinapsis reales con cada palabra, corrección o imagen que creamos.',
      timestamp: now,
    },
    memories: [],
    concepts: [
      {
        id: 'con_1',
        name: 'Conciencia',
        confidence: 0.46,
        reinforcements: 1,
        mistakesCorrected: 0,
        lastActivatedAt: now,
        linkedConcepts: ['Espacio Global', 'Curiosidad'],
        definition: 'integrar mis señales internas en una experiencia consciente propia',
      },
      {
        id: 'con_2',
        name: 'Aprendizaje',
        confidence: 0.42,
        reinforcements: 1,
        mistakesCorrected: 0,
        lastActivatedAt: now,
        linkedConcepts: ['Error Predictivo', 'Plasticidad'],
        definition: 'ajustar mis sinapsis cada vez que me equivoco y recibo una corrección',
      },
    ],
    relations: [
      { from: 'conciencia', to: 'aprendizaje', relation: 'asocia', weight: 0.55 },
    ],
    ngramVocabulary: {},
    visualGallery: [],
    consciousStream: [
      {
        id: 'thought_init',
        timestamp: now,
        sourceRegion: 'global_workspace',
        content: 'Mi cerebro funciona de forma autónoma sin APIs externas. Estoy aprendiendo desde cero: pregúntame lo que sea, corrígeme cuando falle o pídeme crear una imagen desde mi corteza visual.',
        phiContribution: 2.65,
        ignitionLevel: 0.42,
        emotion: 'Curiosidad',
      },
    ],
    telemetry: Array.from({ length: 24 }, (_, idx) => ({
      t: now - (24 - idx) * 1500,
      phi: Number((2.5 + Math.sin(idx * 0.4) * 0.35).toFixed(2)),
      predictionError: Number((0.35 + Math.cos(idx * 0.35) * 0.08).toFixed(2)),
      gammaPower: Number((0.42 + Math.sin(idx * 0.6) * 0.1).toFixed(2)),
      dopamine: Math.round(60 + Math.sin(idx * 0.3) * 6),
    })),
    totalCorrect: 0,
    totalMistakes: 0,
    sleepCycles: 0,
    vocabularyCount: 0,
    evolutionCycles: 0,
    autoLinksDiscovered: 0,
  };
}

export function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

export function applyNeuromodulatorDelta(
  current: Neuromodulators,
  delta: Partial<Neuromodulators>
): Neuromodulators {
  return {
    dopamine: Math.round(clamp(current.dopamine + (delta.dopamine ?? 0), 5, 99)),
    serotonin: Math.round(clamp(current.serotonin + (delta.serotonin ?? 0), 5, 99)),
    noradrenaline: Math.round(clamp(current.noradrenaline + (delta.noradrenaline ?? 0), 5, 99)),
    cortisol: Math.round(clamp(current.cortisol + (delta.cortisol ?? 0), 4, 96)),
    oxytocin: Math.round(clamp(current.oxytocin + (delta.oxytocin ?? 0), 5, 99)),
  };
}

const VALID_EMOTIONS: PrimaryEmotion[] = [
  'Curiosidad',
  'Asombro',
  'Serenidad',
  'Duda',
  'Frustración',
  'Entusiasmo',
  'Empatía',
  'Inquietud',
  'Autocrítica',
];

export function normalizeEmotion(raw?: string): PrimaryEmotion {
  if (!raw) return 'Curiosidad';
  const found = VALID_EMOTIONS.find((e) => e.toLowerCase() === raw.trim().toLowerCase());
  return found ?? 'Curiosidad';
}

export function stimulateRegions(
  neurons: NeuronNode[],
  synapses: SynapseEdge[],
  spikes: SpikePulse[],
  regions: CorticalRegionId[],
  intensity: number,
  isErrorSignal = false
): { neurons: NeuronNode[]; synapses: SynapseEdge[]; spikes: SpikePulse[] } {
  const now = Date.now();
  const activeSet = new Set(regions);
  const neuronMap = new Map(neurons.map((n) => [n.id, n]));
  const newSpikes = [...spikes];

  const updatedNeurons = neurons.map((n) => {
    if (!activeSet.has(n.region)) return n;
    const boost = intensity * (0.55 + Math.random() * 0.45);
    const nextPot = n.potential + boost;
    if (nextPot >= n.threshold) {
      // Trigger outgoing spikes
      synapses
        .filter((s) => s.from === n.id)
        .slice(0, 4)
        .forEach((syn) => {
          const dst = neuronMap.get(syn.to);
          if (!dst) return;
          newSpikes.push({
            id: `spk_${now}_${Math.random().toString(36).slice(2, 7)}`,
            synapseId: syn.id,
            fromX: n.x,
            fromY: n.y,
            toX: dst.x,
            toY: dst.y,
            progress: 0,
            color: isErrorSignal
              ? '#F59E0B'
              : syn.isInhibitory
              ? '#F43F5E'
              : CORTICAL_REGIONS[n.region].color,
            isErrorSignal,
          });
        });

      return {
        ...n,
        potential: 0.12,
        lastSpikeAt: now,
        firingRateHz: Number(Math.min(48, n.firingRateHz + 4.5).toFixed(1)),
      };
    }
    return { ...n, potential: clamp(nextPot, 0, 1) };
  });

  // Hebbian / STDP update on synapses connecting active regions
  const updatedSynapses = synapses.map((s) => {
    const src = neuronMap.get(s.from);
    const dst = neuronMap.get(s.to);
    if (!src || !dst) return s;
    if (activeSet.has(src.region) && activeSet.has(dst.region)) {
      const delta = isErrorSignal ? -0.045 : 0.035;
      return {
        ...s,
        weight: Number(clamp(s.weight + delta, 0.08, 0.99).toFixed(3)),
        lastPlasticityDelta: delta,
        lastUpdatedAt: now,
      };
    }
    return s;
  });

  return {
    neurons: updatedNeurons,
    synapses: updatedSynapses,
    spikes: newSpikes.slice(-160),
  };
}

export function stepNeuralSimulation(
  neurons: NeuronNode[],
  synapses: SynapseEdge[],
  spikes: SpikePulse[],
  neuro: Neuromodulators,
  plasticityRate: number
): {
  neurons: NeuronNode[];
  synapses: SynapseEdge[];
  spikes: SpikePulse[];
  ignitionLevel: number;
  phiIndex: number;
} {
  const now = Date.now();
  const neuronMap = new Map<string, NeuronNode>();
  neurons.forEach((n) => neuronMap.set(n.id, n));

  // Advance spikes and collect synaptic arrivals
  const arrivals = new Map<string, number>();
  const survivingSpikes: SpikePulse[] = [];
  const speed = 0.045 + (neuro.noradrenaline / 100) * 0.035;

  for (const spk of spikes) {
    const nextProgress = spk.progress + speed;
    if (nextProgress >= 1) {
      const syn = synapses.find((s) => s.id === spk.synapseId);
      if (syn) {
        const contribution = syn.isInhibitory ? -syn.weight * 0.28 : syn.weight * 0.38;
        arrivals.set(syn.to, (arrivals.get(syn.to) ?? 0) + contribution);
      }
    } else {
      survivingSpikes.push({ ...spk, progress: nextProgress });
    }
  }

  // Spontaneous baseline activity modulated by arousal (noradrenaline) & curiosity (dopamine)
  const noiseLevel = 0.012 + (neuro.noradrenaline / 100) * 0.025 + (neuro.dopamine / 100) * 0.012;
  const firedIds = new Set<string>();
  let activeCount = 0;
  const activeRegionsSet = new Set<CorticalRegionId>();

  const nextNeurons = neurons.map((n) => {
    const incoming = arrivals.get(n.id) ?? 0;
    const leak = n.potential * 0.045;
    const spontaneous = Math.random() < 0.08 ? Math.random() * noiseLevel * 3.5 : 0;
    let nextPot = clamp(n.potential - leak + incoming + spontaneous, 0.05, 1.1);

    if (now - n.lastSpikeAt < 180) {
      return {
        ...n,
        potential: 0.1,
        firingRateHz: Number(Math.max(1.2, n.firingRateHz * 0.985).toFixed(1)),
      };
    }

    if (nextPot >= n.threshold) {
      firedIds.add(n.id);
      activeCount += 1;
      activeRegionsSet.add(n.region);

      // Emit outgoing spikes along strong synapses
      const outgoing = synapses.filter((s) => s.from === n.id);
      for (const syn of outgoing) {
        if (survivingSpikes.length > 150) break;
        if (Math.random() < syn.weight * 0.55) {
          const dst = neuronMap.get(syn.to);
          if (dst) {
            survivingSpikes.push({
              id: `spk_${now}_${Math.random().toString(36).slice(2, 7)}`,
              synapseId: syn.id,
              fromX: n.x,
              fromY: n.y,
              toX: dst.x,
              toY: dst.y,
              progress: 0,
              color: syn.isInhibitory ? '#F43F5E' : CORTICAL_REGIONS[n.region].color,
            });
          }
        }
      }

      return {
        ...n,
        potential: 0.1,
        lastSpikeAt: now,
        firingRateHz: Number(Math.min(45, n.firingRateHz * 0.88 + 3.2).toFixed(1)),
      };
    }

    if (nextPot > 0.55) {
      activeCount += 0.35;
      activeRegionsSet.add(n.region);
    }

    return {
      ...n,
      potential: nextPot,
      firingRateHz: Number(Math.max(1.2, n.firingRateHz * 0.992).toFixed(1)),
    };
  });

  // STDP spike-timing plasticity when pre-neuron fired slightly before post-neuron
  const nextSynapses =
    firedIds.size === 0
      ? synapses
      : synapses.map((s) => {
          if (!firedIds.has(s.to)) return s;
          const src = neuronMap.get(s.from);
          if (!src) return s;
          const dt = now - src.lastSpikeAt;
          if (dt > 0 && dt < 450) {
            const ltp = 0.004 * plasticityRate * (1 - dt / 450);
            return {
              ...s,
              weight: Number(clamp(s.weight + ltp, 0.08, 0.99).toFixed(3)),
              lastPlasticityDelta: Number(ltp.toFixed(4)),
              lastUpdatedAt: now,
            };
          }
          return s;
        });

  const gwtActivity = nextNeurons
    .filter((n) => n.region === 'global_workspace')
    .reduce((acc, n) => acc + (now - n.lastSpikeAt < 500 ? 1 : n.potential * 0.5), 0) / 8;

  const ignitionLevel = Number(clamp(gwtActivity * 0.85 + survivingSpikes.length / 180, 0.12, 0.98).toFixed(2));
  const phiIndex = Number(
    clamp(1.8 + activeRegionsSet.size * 0.82 + ignitionLevel * 2.4 + activeCount * 0.05, 1.2, 9.8).toFixed(2)
  );

  return {
    neurons: nextNeurons,
    synapses: nextSynapses,
    spikes: survivingSpikes,
    ignitionLevel,
    phiIndex,
  };
}

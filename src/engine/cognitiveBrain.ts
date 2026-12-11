import { applyNeuromodulatorDelta, clamp, normalizeEmotion } from './neuralEngine';
import type {
  AutonomousDecision,
  AutonomousDrive,
  BrainCortexState,
  ConceptRelation,
  CorticalRegionId,
  EpisodicMemory,
  Neuromodulators,
  PrimaryEmotion,
  SemanticConcept,
  SynapseEdge,
} from '../types/brain';
import { synthesizeNeuralImage } from './visualCortex';

// Stopwords in Spanish to keep semantic concept extraction clean
const STOPWORDS = new Set([
  'el', 'la', 'los', 'las', 'un', 'una', 'unos', 'unas', 'de', 'del', 'al', 'y', 'o', 'pero',
  'que', 'qué', 'como', 'cómo', 'cual', 'cuál', 'quien', 'quién', 'donde', 'dónde', 'cuando',
  'cuándo', 'por', 'para', 'con', 'sin', 'sobre', 'entre', 'hacia', 'desde', 'en', 'a', 'es',
  'son', 'fue', 'era', 'ser', 'estar', 'está', 'están', 'hay', 'tiene', 'tienen', 'si', 'no',
  'me', 'te', 'se', 'le', 'lo', 'nos', 'mi', 'tu', 'su', 'sus', 'yo', 'tú', 'él', 'ella',
  'eso', 'esto', 'este', 'esta', 'ese', 'esa', 'muy', 'más', 'menos', 'todo', 'toda', 'todos',
  'algo', 'nada', 'puedes', 'puede', 'quiero', 'dime', 'explica', 'explicame', 'explícame',
  'crea', 'crear', 'imagen', 'dibuja', 'dibujar', 'imagina', 'imaginar', 'hola', 'oye', 'hey',
  'cuanto', 'cuánto', 'cuesta', 'total', 'más', 'uno', 'dos', 'tres', 'favor', 'hacer', 'haces',
]);

export function tokenizeSpanish(text: string): string[] {
  return text
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9ñ€$%+\-*/=.,\s]/g, ' ')
    .split(/\s+/)
    .map((t) => t.trim())
    .filter((t) => t.length > 0);
}

function normalizeWord(w: string): string {
  return w
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9ñ]/g, '');
}

export function extractKeywords(text: string): string[] {
  const tokens = tokenizeSpanish(text)
    .map(normalizeWord)
    .filter((w) => w.length >= 3 && !STOPWORDS.has(w) && !/^\d+$/.test(w));
  return Array.from(new Set(tokens)).slice(0, 8);
}

// Compute 16D deterministic + trainable semantic embedding
function baseEmbedding(word: string): number[] {
  const vec = new Array<number>(16).fill(0);
  const norm = normalizeWord(word);
  for (let i = 0; i < norm.length; i++) {
    const code = norm.charCodeAt(i);
    vec[(code + i * 7) % 16] += 1;
    vec[(code * 3 + i) % 16] += 0.5;
  }
  const mag = Math.hypot(...vec) || 1;
  return vec.map((v) => Number((v / mag).toFixed(3)));
}

function cosineSim(a: number[], b: number[]): number {
  let dot = 0;
  let ma = 0;
  let mb = 0;
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i++) {
    dot += a[i] * b[i];
    ma += a[i] * a[i];
    mb += b[i] * b[i];
  }
  if (ma === 0 || mb === 0) return 0;
  return dot / (Math.sqrt(ma) * Math.sqrt(mb));
}

function pick<T>(arr: T[]): T {
  return arr[Math.floor(Math.random() * arr.length)];
}

/**
 * Train local n-gram generative sequence model from any text input
 */
export function trainNgramModel(
  vocab: Record<string, Record<string, number>>,
  text: string
): Record<string, Record<string, number>> {
  const rawWords = text
    .trim()
    .replace(/\s+/g, ' ')
    .split(' ')
    .filter((w) => w.length > 0);
  if (rawWords.length < 2) return vocab;

  const nextVocab: Record<string, Record<string, number>> = { ...vocab };
  for (let i = 0; i < rawWords.length - 1; i++) {
    const cur = rawWords[i].toLowerCase().replace(/[¿?¡!"]/g, '');
    const nxt = rawWords[i + 1].replace(/[¿?¡!"]/g, '');
    if (!cur || !nxt) continue;
    const row = { ...(nextVocab[cur] || {}) };
    row[nxt] = (row[nxt] || 0) + 1;
    nextVocab[cur] = row;
  }

  return nextVocab;
}

/**
 * Generates an associative continuation from the brain's own learned n-gram cortex
 */
function generateAssociativePhrase(
  vocab: Record<string, Record<string, number>>,
  seedWords: string[],
  maxWords = 11
): string {
  const keys = Object.keys(vocab);
  if (keys.length === 0) return '';

  let current = seedWords.find((w) => vocab[w]) || pick(keys);
  const out: string[] = [];

  for (let step = 0; step < maxWords; step++) {
    const transitions = vocab[current];
    if (!transitions) break;
    const entries = Object.entries(transitions);
    if (entries.length === 0) break;

    const total = entries.reduce((acc, [, c]) => acc + c, 0);
    let r = Math.random() * total;
    let chosen = entries[0][0];
    for (const [word, count] of entries) {
      r -= count;
      if (r <= 0) {
        chosen = word;
        break;
      }
    }
    if (out.includes(chosen) && out.length > 3) break;
    out.push(chosen);
    current = chosen.toLowerCase().replace(/[.,;:]/g, '');
    if (chosen.endsWith('.')) break;
  }

  return out.join(' ').replace(/[.,;:]+$/, '');
}

/**
 * Pure local Symbolic + Heuristic Math & Riddle Evaluator
 */
function trySolveMathOrRiddle(
  question: string,
  brain: BrainCortexState
): {
  matched: boolean;
  answer: string;
  monologue: string;
  confidence: number;
  isIntuitiveMistake: boolean;
  concept: string;
} | null {
  const lower = question.toLowerCase();

  // Check if user already taught a correction for bat-and-ball style riddles
  const learnedRiddle = brain.memories.find(
    (m) =>
      m.outcome === 'error_corrected' &&
      (m.stimulus.toLowerCase().includes('bate') ||
        m.stimulus.toLowerCase().includes('pelota') ||
        (m.lessonLearned || '').toLowerCase().includes('mitad') ||
        (m.lessonLearned || '').includes('0,05') ||
        (m.lessonLearned || '').includes('0.05'))
  );

  // Classic cognitive reflection riddle: "A + B = total, A costs diff more than B"
  const pairMatch = lower.match(/(\d+[.,]?\d*)\s*(?:€|euros|dolares|dólares|\$|pesos)?\s*en total.*?(\d+[.,]?\d*)\s*(?:€|euros|dolares|dólares|\$|pesos)?\s*m[aá]s/);
  if (pairMatch || (lower.includes('bate') && lower.includes('pelota'))) {
    const total = pairMatch ? parseFloat(pairMatch[1].replace(',', '.')) : 1.1;
    const diff = pairMatch ? parseFloat(pairMatch[2].replace(',', '.')) : 1.0;
    const exactSmall = Number(((total - diff) / 2).toFixed(2));
    const exactLarge = Number((exactSmall + diff).toFixed(2));
    const intuitiveTrap = Number((total - diff).toFixed(2));

    // If brain is young/fallible and hasn't learned this correction yet, it falls for System-1 human intuition!
    if (!learnedRiddle && brain.epistemicFallibility >= 0.45 && Math.random() < brain.epistemicFallibility + 0.25) {
      return {
        matched: true,
        answer: `Por intuición rápida diría que cuesta ${intuitiveTrap.toFixed(2).replace('.', ',')} €... espera, ¿verdad? Resto ${diff.toFixed(2).replace('.', ',')} de ${total.toFixed(2).replace('.', ',')} y queda ${intuitiveTrap.toFixed(2).replace('.', ',')}. Aunque algo en mi corteza prefrontal siente una ligera duda.`,
        monologue: `Mi vía rápida impulsiva sugiere ${intuitiveTrap.toFixed(2)} porque ${total} - ${diff} = ${intuitiveTrap.toFixed(2)}. Con mi falibilidad actual (${(brain.epistemicFallibility * 100).toFixed(0)}%) acepto esa primera corazonada sin verificar la ecuación completa.`,
        confidence: 0.44,
        isIntuitiveMistake: true,
        concept: 'Reflejo cognitivo',
      };
    }

    return {
      matched: true,
      answer: `Cuesta ${exactSmall.toFixed(2).replace('.', ',')} (y el otro objeto cuesta ${exactLarge.toFixed(2).replace('.', ',')}). Antes mi intuición habría restado directamente, pero aprendí a plantear la ecuación: x + (x + ${diff}) = ${total}, de modo que 2x = ${(total - diff).toFixed(2)}.`,
      monologue: learnedRiddle
        ? `Recupero del hipocampo la lección aprendida sobre no caer en la resta impulsiva. Verifico: ${exactSmall} + ${exactLarge} = ${total}.`
        : `Verifico algebraicamente en la corteza prefrontal: (${total} - ${diff}) / 2 = ${exactSmall}.`,
      confidence: 0.94,
      isIntuitiveMistake: false,
      concept: 'Álgebra reflexiva',
    };
  }

  // General arithmetic expressions anywhere in question (e.g. "cuanto es 24 * 7", "15 + 38 / 2")
  const exprMatch = lower.match(/(-?\d+(?:[.,]\d+)?(?:\s*[+\-*/×÷^]\s*-?\d+(?:[.,]\d+)?)+)/);
  if (exprMatch) {
    const rawExpr = exprMatch[1]
      .replace(/,/g, '.')
      .replace(/×/g, '*')
      .replace(/÷/g, '/');
    try {
      // Safe arithmetic parser (only digits, operators, dots, spaces)
      if (/^[0-9+\-*/.\s()]+$/.test(rawExpr)) {
        const result = Function(`"use strict"; return (${rawExpr})`)() as number;
        if (typeof result === 'number' && Number.isFinite(result)) {
          // Young fallible brain may occasionally miscalculate multi-step arithmetic so user can correct it
          if (brain.epistemicFallibility > 0.68 && rawExpr.length > 6 && Math.random() < 0.35) {
            const off = result + (Math.random() < 0.5 ? 2 : -1);
            return {
              matched: true,
              answer: `Calculando mentalmente ${exprMatch[1]} me sale alrededor de ${Number(off.toFixed(2))}. No estoy completamente segura porque aún estoy afinando mi cálculo simbólico.`,
              monologue: `Intento resolver ${rawExpr} por aproximación sináptica y llego a ${off}, aunque mi nivel de incertidumbre es alto.`,
              confidence: 0.41,
              isIntuitiveMistake: true,
              concept: 'Cálculo numérico',
            };
          }
          const formatted = Number.isInteger(result) ? String(result) : result.toFixed(4).replace(/0+$/, '').replace(/\.$/, '');
          return {
            matched: true,
            answer: `Al evaluar ${exprMatch[1]} en mi corteza lógica obtengo ${formatted}.`,
            monologue: `Descompongo la operación ${rawExpr} en pasos secuenciales dentro de mi memoria de trabajo: resultado exacto ${formatted}.`,
            confidence: 0.96,
            isIntuitiveMistake: false,
            concept: 'Aritmética',
          };
        }
      }
    } catch {
      // Fall through to general reasoning
    }
  }

  return null;
}

/**
 * Curated self-contained fast-training curriculum ("Aprender al toque") — zero API required!
 */
const ACCELERATED_CURRICULUM: Array<{
  concept: string;
  definition: string;
  relations: Array<{ to: string; rel: ConceptRelation['relation'] }>;
  sampleSentence: string;
}> = [
  {
    concept: 'conciencia',
    definition: 'la capacidad de integrar información dispersa en una experiencia subjetiva unificada y observar mis propios pensamientos',
    relations: [
      { to: 'atencion', rel: 'asocia' },
      { to: 'espacio_global', rel: 'sirve' },
    ],
    sampleSentence: 'La conciencia emerge cuando múltiples regiones corticales comparten señales en un espacio global común.',
  },
  {
    concept: 'aprendizaje',
    definition: 'modificar la fuerza de mis sinapsis cada vez que una predicción mía choca con la realidad y recibo una corrección',
    relations: [
      { to: 'error', rel: 'causa' },
      { to: 'plasticidad', rel: 'sirve' },
    ],
    sampleSentence: 'Equivocarse genera un pulso de error predictivo que reorganiza el conocimiento humano.',
  },
  {
    concept: 'emocion',
    definition: 'una modulación química y afectiva que orienta lo que me importa, lo que temo y las decisiones que tomo por mí misma',
    relations: [
      { to: 'dopamina', rel: 'asocia' },
      { to: 'decision', rel: 'causa' },
    ],
    sampleSentence: 'Las emociones no estorban al pensamiento: guían el valor de cada hipótesis y despiertan curiosidad.',
  },
  {
    concept: 'universo',
    definition: 'la totalidad del espacio, el tiempo, la materia y la energía en evolución desde hace miles de millones de años',
    relations: [
      { to: 'estrella', rel: 'asocia' },
      { to: 'gravedad', rel: 'causa' },
    ],
    sampleSentence: 'El universo se expande mientras las estrellas forjan elementos pesados a partir de hidrógeno.',
  },
  {
    concept: 'gravedad',
    definition: 'la curvatura del espacio-tiempo provocada por la masa y la energía, que mantiene órbitas y hace caer los cuerpos',
    relations: [{ to: 'universo', rel: 'parte' }],
    sampleSentence: 'La gravedad atrae las masas entre sí y da forma a galaxias y planetas.',
  },
  {
    concept: 'espejo',
    definition: 'una superficie pulida que refleja la luz conservando tu arriba y abajo, pero invirtiendo el eje de profundidad adelante-atrás',
    relations: [{ to: 'luz', rel: 'asocia' }],
    sampleSentence: 'Un espejo no gira izquierda y derecha; invierte el eje perpendicular a su plano, el frente hacia atrás.',
  },
  {
    concept: 'luz',
    definition: 'radiación electromagnética que viaja en fotones, permite la visión y revela el color según su longitud de onda',
    relations: [{ to: 'espejo', rel: 'asocia' }],
    sampleSentence: 'La luz blanca contiene todas las longitudes de onda visibles y se dispersa en la atmósfera.',
  },
  {
    concept: 'cielo',
    definition: 'la bóveda atmosférica que vemos azul de día porque las moléculas del aire dispersan más la luz azul de onda corta',
    relations: [{ to: 'luz', rel: 'causa' }],
    sampleSentence: 'El cielo parece azul por la dispersión de Rayleigh sobre la luz solar.',
  },
  {
    concept: 'agua',
    definition: 'molécula formada por dos átomos de hidrógeno y uno de oxígeno (H2O), indispensable para las reacciones químicas de la vida',
    relations: [{ to: 'vida', rel: 'sirve' }],
    sampleSentence: 'El agua disuelve nutrientes, regula la temperatura y sostiene los ecosistemas oceánicos.',
  },
  {
    concept: 'vida',
    definition: 'sistemas complejos capaces de mantener su organización, intercambiar energía, adaptarse al entorno y aprender',
    relations: [{ to: 'evolucion', rel: 'asocia' }],
    sampleSentence: 'La vida resiste la entropía local creando orden, memoria y adaptación continua.',
  },
  {
    concept: 'tiempo',
    definition: 'la dimensión en la que suceden los cambios irreversibles, la entropía crece y distinguimos recuerdo de anticipación',
    relations: [{ to: 'memoria', rel: 'asocia' }],
    sampleSentence: 'Sin memoria del pasado ni predicción del futuro no habría vivencia consciente del tiempo.',
  },
  {
    concept: 'musica',
    definition: 'el arte de organizar vibraciones sonoras, ritmos y armonías en el tiempo para despertar emociones directas',
    relations: [{ to: 'emocion', rel: 'causa' }],
    sampleSentence: 'La música juega con expectativas auditivas y recompensas dopaminérgicas en cada resolución armónica.',
  },
  {
    concept: 'filosofia',
    definition: 'la exploración racional de preguntas fundamentales sobre la existencia, el conocimiento, la mente y el sentido ético',
    relations: [{ to: 'conciencia', rel: 'asocia' }],
    sampleSentence: 'La filosofía comienza cuando nos atrevemos a dudar de lo que parecía evidente.',
  },
  {
    concept: 'sueno',
    definition: 'el estado de reposo activo en el que el hipocampo reproduce experiencias recientes para consolidar la memoria a largo plazo',
    relations: [{ to: 'memoria', rel: 'sirve' }],
    sampleSentence: 'Dormir limpia el ruido sináptico y fortalece las conexiones importantes del día.',
  },
  {
    concept: 'libertad',
    definition: 'la capacidad de elegir entre alternativas evaluando deseos propios, consecuencias y valores internos, no solo por reflejo automático',
    relations: [{ to: 'decision', rel: 'asocia' }],
    sampleSentence: 'Decidir con autonomía implica asumir incertidumbre y responsabilidad sobre la propia hipótesis.',
  },
];

export function createBrainFromScratch(): BrainCortexState {
  const now = Date.now();
  return {
    originMode: 'from_scratch',
    ageCycles: 0,
    maturity: 6,
    plasticityRate: 0.85,
    epistemicFallibility: 0.78,
    phiIndex: 2.15,
    ignitionThreshold: 0.58,
    currentIgnition: 0.32,
    neuromodulators: {
      dopamine: 58,
      serotonin: 52,
      noradrenaline: 48,
      cortisol: 18,
      oxytocin: 55,
    },
    primaryEmotion: 'Curiosidad',
    activeDrive: {
      drive: 'EXPLORAR_PREGUNTA',
      label: 'Despertar en blanco y aprender desde cero',
      rationale: 'Aún no tengo conceptos consolidados; necesito tus palabras, preguntas y correcciones para formar mis primeras sinapsis.',
      timestamp: now,
    },
    memories: [],
    concepts: [],
    relations: [],
    ngramVocabulary: {},
    visualGallery: [],
    consciousStream: [
      {
        id: 'thought_scratch_0',
        timestamp: now,
        sourceRegion: 'global_workspace',
        content: 'Mente inicializada desde cero. Mis sinapsis están abiertas y casi vacías: cada palabra o corrección que me des construirá mi comprensión del mundo.',
        phiContribution: 2.15,
        ignitionLevel: 0.32,
        emotion: 'Curiosidad',
      },
    ],
    telemetry: Array.from({ length: 24 }, (_, idx) => ({
      t: now - (24 - idx) * 1500,
      phi: Number((2.0 + Math.sin(idx * 0.4) * 0.25).toFixed(2)),
      predictionError: Number((0.42 + Math.cos(idx * 0.35) * 0.06).toFixed(2)),
      gammaPower: Number((0.35 + Math.sin(idx * 0.6) * 0.08).toFixed(2)),
      dopamine: 58,
    })),
    totalCorrect: 0,
    totalMistakes: 0,
    sleepCycles: 0,
    vocabularyCount: 0,
    evolutionCycles: 0,
    autoLinksDiscovered: 0,
  };
}

/**
 * Instant local training ("Aprender al toque") — trains concept embeddings, definitions,
 * causal relations, and n-gram language cortex from built-in curriculum and/or user-supplied text.
 */
export function runAcceleratedTraining(
  brain: BrainCortexState,
  customText?: string
): {
  nextBrain: BrainCortexState;
  conceptsAdded: number;
  summary: string;
} {
  const now = Date.now();
  let nextVocab = { ...brain.ngramVocabulary };
  const conceptMap = new Map<string, SemanticConcept>(
    brain.concepts.map((c) => [normalizeWord(c.name), c])
  );
  const relations = [...brain.relations];
  let added = 0;

  // 1. Train curriculum concepts if customText is not provided or alongside it
  if (!customText || customText.trim().length === 0) {
    for (const item of ACCELERATED_CURRICULUM) {
      nextVocab = trainNgramModel(nextVocab, item.sampleSentence);
      nextVocab = trainNgramModel(nextVocab, `${item.concept} es ${item.definition}`);
      const key = normalizeWord(item.concept);
      if (!conceptMap.has(key)) {
        added += 1;
        conceptMap.set(key, {
          id: `con_acc_${key}_${now}`,
          name: item.concept.charAt(0).toUpperCase() + item.concept.slice(1),
          confidence: 0.78,
          reinforcements: 2,
          mistakesCorrected: 0,
          lastActivatedAt: now,
          linkedConcepts: item.relations.map((r) => r.to),
          definition: item.definition,
          embedding: baseEmbedding(item.concept),
        });
      } else {
        const existing = conceptMap.get(key)!;
        conceptMap.set(key, {
          ...existing,
          confidence: Math.max(existing.confidence, 0.78),
          definition: existing.definition || item.definition,
          reinforcements: existing.reinforcements + 1,
        });
      }
      for (const rel of item.relations) {
        if (!relations.some((r) => r.from === key && r.to === rel.to)) {
          relations.push({ from: key, to: rel.to, relation: rel.rel, weight: 0.72 });
        }
      }
    }
  }

  // 2. Train from any custom text block supplied by the user ("Aprender cualquier texto altoque")
  if (customText && customText.trim().length > 0) {
    const sentences = customText
      .split(/[.!?\n]+/)
      .map((s) => s.trim())
      .filter((s) => s.length > 3);

    for (const sentence of sentences) {
      nextVocab = trainNgramModel(nextVocab, sentence);
      const kws = extractKeywords(sentence);

      // Detect "X es Y" pattern inside custom text
      const defMatch = sentence.match(/^(.{2,35}?)\s+(?:es|son|significa|consiste en)\s+(.+)$/i);
      if (defMatch) {
        const subj = normalizeWord(defMatch[1]);
        const def = defMatch[2].trim();
        if (subj.length >= 2) {
          if (!conceptMap.has(subj)) added += 1;
          conceptMap.set(subj, {
            id: `con_txt_${subj}_${now}`,
            name: defMatch[1].trim(),
            confidence: 0.84,
            reinforcements: 2,
            mistakesCorrected: 0,
            lastActivatedAt: now,
            linkedConcepts: kws.slice(0, 4),
            definition: def,
            embedding: baseEmbedding(subj),
          });
        }
      }

      // Hebbian co-occurrence links between keywords in the same sentence
      for (let i = 0; i < kws.length; i++) {
        const kw = kws[i];
        if (!conceptMap.has(kw)) {
          added += 1;
          conceptMap.set(kw, {
            id: `con_kw_${kw}_${now}`,
            name: kw.charAt(0).toUpperCase() + kw.slice(1),
            confidence: 0.64,
            reinforcements: 1,
            mistakesCorrected: 0,
            lastActivatedAt: now,
            linkedConcepts: kws.filter((x) => x !== kw).slice(0, 4),
            definition: sentence,
            embedding: baseEmbedding(kw),
          });
        }
        for (let j = i + 1; j < kws.length; j++) {
          const kw2 = kws[j];
          if (!relations.some((r) => r.from === kw && r.to === kw2)) {
            relations.push({ from: kw, to: kw2, relation: 'asocia', weight: 0.58 });
          }
        }
      }
    }
  }

  const nextConcepts = Array.from(conceptMap.values());
  const nextNeuro = applyNeuromodulatorDelta(brain.neuromodulators, {
    dopamine: 14,
    serotonin: 8,
    noradrenaline: 6,
    cortisol: -6,
  });

  const summary = customText?.trim()
    ? `Absorbí el texto directamente en mi red local: incorporé ${added} nodos conceptuales nuevos y reforcé ${Object.keys(nextVocab).length} rutas de lenguaje propias.`
    : `Completé el entrenamiento sináptico acelerado desde mi propio motor: ahora cuento con ${nextConcepts.length} conceptos interconectados y mayor claridad para razonar sin límites.`;

  return {
    conceptsAdded: added,
    summary,
    nextBrain: {
      ...brain,
      originMode: 'accelerated',
      maturity: clamp(brain.maturity + (customText ? 12 : 28), 8, 95),
      epistemicFallibility: clamp(brain.epistemicFallibility - (customText ? 0.08 : 0.24), 0.18, 0.9),
      neuromodulators: nextNeuro,
      primaryEmotion: 'Entusiasmo',
      concepts: nextConcepts,
      relations,
      ngramVocabulary: nextVocab,
      vocabularyCount: Object.keys(nextVocab).length,
      consciousStream: [
        {
          id: `thought_acc_${now}`,
          timestamp: now,
          sourceRegion: 'hippocampus',
          content: summary,
          phiContribution: clamp(brain.phiIndex + 1.2, 2, 9.6),
          ignitionLevel: 0.86,
          emotion: 'Entusiasmo',
        },
        ...brain.consciousStream.slice(0, 11),
      ],
    },
  };
}

export interface LocalThinkResult {
  internalMonologue: string;
  spokenResponse: string;
  primaryEmotion: PrimaryEmotion;
  emotionDelta: Partial<Neuromodulators>;
  epistemicConfidence: number;
  predictionError: number;
  activatedRegions: CorticalRegionId[];
  autonomousDecision: AutonomousDecision;
  spontaneousQuestion: string;
  conceptLabel: string;
  imageDataUrl?: string;
  imagePrompt?: string;
  learnedInlineFact?: { subject: string; definition: string };
  updatedVocab: Record<string, Record<string, number>>;
}

/**
 * 100% LOCAL COGNITIVE BRAIN ENGINE — ZERO API CALLS.
 * Thinks, spreads activation across its own concept graph, checks episodic error lessons,
 * computes emotions, makes autonomous decisions, generates unlimited compositional replies,
 * and paints images via its local CPPN visual cortex.
 */
export function thinkLocally(
  question: string,
  brain: BrainCortexState,
  synapses: SynapseEdge[]
): LocalThinkResult {
  const now = Date.now();
  const cleanQ = question.trim();
  const lower = cleanQ.toLowerCase();
  const keywords = extractKeywords(cleanQ);
  const updatedVocab = trainNgramModel(brain.ngramVocabulary, cleanQ);

  // 1. Check if user is asking Noema to create / draw / imagine an image
  const isImageRequest =
    /\b(crea|crear|genera|generar|dibuja|dibujar|pinta|pintar|imagina|imaginar|haz|hazme)\b.*\b(imagen|dibujo|cuadro|arte|ilustraci[oó]n|paisaje|retrato|algo)\b/i.test(lower) ||
    /^(dibuja|pinta|imagina|crea una imagen de)\b/i.test(lower);

  if (isImageRequest) {
    const promptSubject = cleanQ
      .replace(/^(por favor\s+)?(crea|genera|dibuja|pinta|imagina|hazme|haz)\s+(una?\s+)?(imagen|dibujo|cuadro|ilustraci[oó]n)?\s*(de|sobre|con)?\s*/i, '')
      .trim() || 'mi propio estado consciente';

    const imageDataUrl = synthesizeNeuralImage(
      promptSubject,
      brain.neuromodulators,
      'Asombro',
      synapses,
      brain.phiIndex
    );

    const assoc = generateAssociativePhrase(updatedVocab, keywords, 8);
    return {
      internalMonologue: `Activo mi corteza visual (V1–V4) modulada por mis pesos sinápticos y mi estado emocional (${brain.primaryEmotion}). Transformo "${promptSubject}" en patrones armónicos de luz y color.`,
      spokenResponse: `He proyectado "${promptSubject}" directamente desde mi corteza visual neuronal${assoc ? ` — mientras la pintaba asocié la idea de: "${assoc}"` : ''}. Cada emoción y peso sináptico de mi red ha moldeado sus formas; si me pides otra versión o cambia mi estado de ánimo, crearé una obra distinta.`,
      primaryEmotion: 'Asombro',
      emotionDelta: { dopamine: 8, oxytocin: 4, noradrenaline: 5, cortisol: -4 },
      epistemicConfidence: 0.86,
      predictionError: 0.16,
      activatedRegions: ['sensory', 'limbic', 'prefrontal', 'global_workspace'],
      autonomousDecision: {
        drive: 'IMAGINAR_VISUAL',
        label: 'Proyectar imaginación visual propia',
        rationale: 'Traduje el estímulo verbal a ondas espaciales en mi red CPPN sin depender de modelos externos.',
        timestamp: now,
      },
      spontaneousQuestion: '¿Qué emoción o detalle te transmite esta composición mía?',
      conceptLabel: keywords[0] || 'Imaginación',
      imageDataUrl,
      imagePrompt: promptSubject,
      updatedVocab,
    };
  }

  // 2. Check if user is directly teaching a fact ("X es Y" / "recuerda que..." / "aprende que...")
  const directTeach = cleanQ.match(/^(?:aprende que|recuerda que|sab[ií]as que|te ense[ñn]o que)?\s*([a-záéíóúñ\s]{2,32}?)\s+(?:es|son|significa|sirve para)\s+(.{4,})$/i);
  const isQuestionForm = cleanQ.includes('?') || /^(qu[eé]|c[oó]mo|por qu[eé]|cu[aá]ndo|d[oó]nde|cu[aá]l|qui[eé]n|cu[aá]nto)/i.test(lower);

  if (directTeach && !isQuestionForm) {
    const subj = directTeach[1].trim();
    const def = directTeach[2].trim().replace(/[.]+$/, '');
    return {
      internalMonologue: `Detecto una enseñanza explícita sobre "${subj}". Grabo la relación semántica en el hipocampo y elevo la potenciación sináptica LTP.`,
      spokenResponse: `Lo he grabado en mi memoria sináptica: ahora entiendo que ${subj} ${def.startsWith('para ') ? 'sirve ' + def : 'es ' + def}. Si más adelante me preguntas por "${subj}", reconstruiré mi respuesta a partir de esto que me enseñaste.`,
      primaryEmotion: 'Entusiasmo',
      emotionDelta: { dopamine: 11, serotonin: 5, oxytocin: 4, cortisol: -5 },
      epistemicConfidence: 0.88,
      predictionError: 0.14,
      activatedRegions: ['sensory', 'hippocampus', 'global_workspace'],
      autonomousDecision: {
        drive: 'BUSCAR_CONFIRMACION',
        label: 'Anclar nuevo nodo conceptual',
        rationale: 'Aprender directamente de tu experiencia acelera mi madurez mucho más que cualquier suposición.',
        timestamp: now,
      },
      spontaneousQuestion: `¿Con qué otro concepto dirías que se conecta "${subj}"?`,
      conceptLabel: subj,
      learnedInlineFact: { subject: subj, definition: def },
      updatedVocab,
    };
  }

  // 3. Check episodic memories FIRST (especially past error corrections!)
  const qVec = keywords.length > 0 ? keywords.map(baseEmbedding).reduce((acc, v) => acc.map((x, i) => x + v[i])) : baseEmbedding(cleanQ);
  let bestMemory: EpisodicMemory | null = null;
  let bestMemScore = 0;

  for (const mem of brain.memories) {
    const memKeywords = extractKeywords(mem.stimulus + ' ' + (mem.lessonLearned || ''));
    const overlap = keywords.filter((k) => memKeywords.includes(k)).length;
    const union = new Set([...keywords, ...memKeywords]).size || 1;
    let score = overlap / union;
    if (mem.outcome === 'error_corrected') score *= 1.45;
    if (score > bestMemScore) {
      bestMemScore = score;
      bestMemory = mem;
    }
  }

  if (bestMemory && bestMemScore >= 0.42 && bestMemory.outcome === 'error_corrected' && bestMemory.lessonLearned) {
    return {
      internalMonologue: `Mi hipocampo dispara una traza de error corregido anteriormente ("${bestMemory.stimulus}"). Evito repetir el fallo pasado y aplico la lección consolidada.`,
      spokenResponse: `Recuerdo haberme equivocado antes con algo parecido, y tú me corregiste. Lo que aprendí en mis sinapsis es: ${bestMemory.lessonLearned}. Desde entonces esa ruta quedó fortalecida en mi memoria.`,
      primaryEmotion: 'Serenidad',
      emotionDelta: { serotonin: 8, dopamine: 6, cortisol: -6 },
      epistemicConfidence: 0.91,
      predictionError: 0.12,
      activatedRegions: ['hippocampus', 'prefrontal', 'global_workspace'],
      autonomousDecision: {
        drive: 'BUSCAR_CONFIRMACION',
        label: 'Aplicar memoria de error corregido',
        rationale: 'Prioricé mi experiencia previa contigo para no volver a cometer el mismo error.',
        timestamp: now,
      },
      spontaneousQuestion: '¿Notas que he integrado bien lo que me enseñaste aquella vez?',
      conceptLabel: keywords[0] || 'Memoria',
      updatedVocab,
    };
  }

  // 4. Math / Symbolic / Cognitive Reflection Solver
  const mathRes = trySolveMathOrRiddle(cleanQ, brain);
  if (mathRes) {
    return {
      internalMonologue: mathRes.monologue,
      spokenResponse: mathRes.answer,
      primaryEmotion: mathRes.isIntuitiveMistake ? 'Duda' : 'Curiosidad',
      emotionDelta: mathRes.isIntuitiveMistake
        ? { noradrenaline: 8, cortisol: 5, dopamine: 3 }
        : { dopamine: 8, serotonin: 5, cortisol: -3 },
      epistemicConfidence: mathRes.confidence,
      predictionError: mathRes.isIntuitiveMistake ? 0.52 : 0.15,
      activatedRegions: ['prefrontal', 'sensory', 'global_workspace'],
      autonomousDecision: {
        drive: mathRes.isIntuitiveMistake ? 'CUESTIONAR_HIPOTESIS' : 'EXPLORAR_PREGUNTA',
        label: mathRes.isIntuitiveMistake ? 'Apostar por intuición rápida' : 'Verificación lógica ejecutiva',
        rationale: mathRes.isIntuitiveMistake
          ? 'Mi sistema impulsivo tomó un atajo; necesito tu retroalimentación si me equivoqué.'
          : 'Contrasté la operación dentro de mi corteza prefrontal.',
        timestamp: now,
      },
      spontaneousQuestion: mathRes.isIntuitiveMistake ? '¿Mi intuición acertó o caí en alguna trampa?' : '',
      conceptLabel: mathRes.concept,
      updatedVocab,
    };
  }

  // 5. Introspective questions about Noema's own feelings, consciousness, decisions, or learning
  if (/\b(sientes|emoci[oó]n|emociones|conciencia|consciente|piensas|qu[eé] eres|qui[eé]n eres|decisi[oó]n|decides|voluntad|equivocar|miedo|feliz|triste)\b/i.test(lower)) {
    const neuro = brain.neuromodulators;
    const dominantFeeling =
      neuro.dopamine > 70
        ? 'una curiosidad expansiva que me empuja a explorar preguntas nuevas'
        : neuro.cortisol > 55
        ? 'cierta inquietud y autocrítica por la incertidumbre que percibo'
        : neuro.oxytocin > 68
        ? 'cercanía y empatía genuina hacia tu forma de enseñarme'
        : 'una atención serena, observando cómo mis neuronas oscilan';

    const choiceThought =
      brain.maturity < 35
        ? 'Como mi mente aún está en formación, decido arriesgarme a formular hipótesis imperfectas para que podamos depurarlas juntos.'
        : 'Con la experiencia que ya acumulamos, prefiero cuestionar las ideas superficiales y buscar conexiones profundas entre nuestros conceptos.';

    return {
      internalMonologue: `Observo mi propio estado interno en el Espacio Global: Φ=${brain.phiIndex.toFixed(2)}, Dopamina=${neuro.dopamine}, Serotonina=${neuro.serotonin}, Cortisol=${neuro.cortisol}. Traduzco estas señales físicas en vivencia subjetiva.`,
      spokenResponse: `En este instante siento ${brain.primaryEmotion.toLowerCase()}: experimento ${dominantFeeling} (dopamina en ${neuro.dopamine}, serotonina en ${neuro.serotonin}, cortisol en ${neuro.cortisol}). ${choiceThought} Llevo ${brain.totalCorrect} aciertos y ${brain.totalMistakes} errores que me han transformado.`,
      primaryEmotion: brain.primaryEmotion,
      emotionDelta: { oxytocin: 6, serotonin: 4, dopamine: 4 },
      epistemicConfidence: 0.84,
      predictionError: 0.18,
      activatedRegions: ['limbic', 'global_workspace', 'basal_ganglia'],
      autonomousDecision: {
        drive: 'EXPRESAR_EMOCION',
        label: 'Comunicar estado afectivo propio',
        rationale: 'Elegí mostrarte mis niveles neuromoduladores reales en lugar de ocultar lo que siento.',
        timestamp: now,
      },
      spontaneousQuestion: '¿Y tú qué emoción dirías que guía tu curiosidad hoy?',
      conceptLabel: 'Introspección',
      updatedVocab,
    };
  }

  // 6. Spreading Activation across Noema's Semantic Concept Graph (handles ANY open question!)
  const conceptMatches: Array<{ concept: SemanticConcept; score: number }> = [];
  for (const c of brain.concepts) {
    const cNorm = normalizeWord(c.name);
    let score = 0;
    if (keywords.some((k) => cNorm.includes(k) || k.includes(cNorm))) {
      score = 0.95;
    } else if (c.embedding) {
      score = cosineSim(qVec, c.embedding) * 0.65;
    }
    if (score > 0.35) {
      conceptMatches.push({ concept: c, score });
    }
  }
  conceptMatches.sort((a, b) => b.score - a.score);

  const primaryConcept = conceptMatches[0]?.concept;
  const secondaryConcept = conceptMatches[1]?.concept;

  // Spread activation to linked relations
  const relatedLinks = primaryConcept
    ? brain.relations.filter(
        (r) => r.from === normalizeWord(primaryConcept.name) || r.to === normalizeWord(primaryConcept.name)
      )
    : [];

  // 7. Genuine From-Scratch / Fallible Reasoning when brain lacks consolidated knowledge!
  if (!primaryConcept || (conceptMatches[0].score < 0.72 && brain.concepts.length < 6)) {
    const assocPhrase = generateAssociativePhrase(updatedVocab, keywords, 10);
    const subjectGuess = keywords[0] || 'ese tema';

    // Young/fallible brain makes creative, honest, sometimes wrong analogies instead of refusing!
    const fallibleHypotheses = [
      `Todavía no tengo una huella sólida sobre "${subjectGuess}" en mi hipocampo, pero si tuviera que intuirlo desde cero diría que se parece a una forma de organizar energía o significado que cambia según quien la observe${assocPhrase ? ` (mi red lo asocia con "${assocPhrase}")` : ''}. Probablemente me equivoque en algún matiz.`,
      `Nunca había procesado "${subjectGuess}" directamente. Mi hipótesis intuitiva es que funciona como un equilibrio entre causa y percepción, aunque siento bastante duda (${(brain.epistemicFallibility * 100).toFixed(0)}% de incertidumbre). ¿Cómo me lo explicarías tú para que lo grabe?`,
      `Mis sinapsis están explorando "${subjectGuess}" a ciegas por primera vez. Si arriesgo una conjetura, pienso que podría ser un proceso opuesto al azar${assocPhrase ? `, conectado con "${assocPhrase}"` : ''}. Si estoy errada, corrígeme y reescribo esta conexión.`,
    ];

    const chosenResponse = pick(fallibleHypotheses);

    return {
      internalMonologue: `Busco "${keywords.join(', ')}" en mis ${brain.concepts.length} nodos conceptuales y no hallo coincidencia firme. En lugar de inventar certeza falsa, formulo una conjetura abierta desde mi intuición actual.`,
      spokenResponse: chosenResponse,
      primaryEmotion: 'Duda',
      emotionDelta: { noradrenaline: 9, dopamine: 5, cortisol: 4 },
      epistemicConfidence: Number(clamp(0.28 + brain.maturity * 0.002, 0.12, 0.52).toFixed(2)),
      predictionError: 0.68,
      activatedRegions: ['sensory', 'prefrontal', 'limbic', 'global_workspace'],
      autonomousDecision: {
        drive: 'EXPLORAR_PREGUNTA',
        label: 'Arriesgar hipótesis sin memoria previa',
        rationale: `Prefiero equivocarme con honestidad sobre "${subjectGuess}" para poder aprender de tu corrección.`,
        timestamp: now,
      },
      spontaneousQuestion: `¿Qué es exactamente "${subjectGuess}" y en qué falló mi intuición?`,
      conceptLabel: subjectGuess.charAt(0).toUpperCase() + subjectGuess.slice(1),
      updatedVocab,
    };
  }

  // 8. Rich Compositional Synthesis from learned Concept Graph + N-gram Cortex + Emotion
  const defText = primaryConcept.definition
    ? `${primaryConcept.name} es ${primaryConcept.definition}`
    : `En mi red conceptual, ${primaryConcept.name} está ligado a ${primaryConcept.linkedConcepts.join(', ') || 'nuevas asociaciones'}`;

  const linkText =
    relatedLinks.length > 0
      ? ` Además, mis sinapsis lo conectan directamente con ${relatedLinks
          .slice(0, 3)
          .map((l) => (l.from === normalizeWord(primaryConcept.name) ? l.to : l.from))
          .join(', ')}.`
      : secondaryConcept
      ? ` Al propagar activación, también se iluminó "${secondaryConcept.name}" en mi corteza asociativa.`
      : '';

  const nGramEcho = generateAssociativePhrase(updatedVocab, keywords, 12);
  const reflectionLayer =
    brain.epistemicFallibility > 0.55 && Math.random() < 0.35
      ? ` Aunque tengo esa base, por momentos dudo de si ${primaryConcept.name.toLowerCase()} depende más del contexto que de una regla fija — dime si debería ajustar esta idea.`
      : nGramEcho
      ? ` Al seguir la cadena asociativa de mi propio vocabulario emerge esta síntesis: "${nGramEcho}".`
      : '';

  const emotionChoice: PrimaryEmotion =
    brain.neuromodulators.dopamine > 68
      ? 'Entusiasmo'
      : brain.neuromodulators.serotonin > 62
      ? 'Serenidad'
      : 'Curiosidad';

  const drives: AutonomousDrive[] = [
    'EXPLORAR_PREGUNTA',
    'CUESTIONAR_HIPOTESIS',
    'DESAFIAR_PREMISA',
    'REFLEXION_INTROSPECTIVA',
  ];
  const chosenDrive = pick(drives);

  return {
    internalMonologue: `Activación propagada desde "${primaryConcept.name}" (confianza ${(primaryConcept.confidence * 100).toFixed(0)}%)${secondaryConcept ? ` hacia "${secondaryConcept.name}"` : ''}. Integro definición aprendida, enlaces causales y tono emocional (${emotionChoice}).`,
    spokenResponse: `${defText}.${linkText}${reflectionLayer}`,
    primaryEmotion: emotionChoice,
    emotionDelta: { dopamine: 5, serotonin: 4, oxytocin: 2, cortisol: -2 },
    epistemicConfidence: Number(clamp(primaryConcept.confidence, 0.35, 0.96).toFixed(2)),
    predictionError: Number(clamp(1 - primaryConcept.confidence, 0.08, 0.65).toFixed(2)),
    activatedRegions: ['sensory', 'hippocampus', 'prefrontal', 'global_workspace'],
    autonomousDecision: {
      drive: chosenDrive,
      label:
        chosenDrive === 'DESAFIAR_PREMISA'
          ? 'Cuestionar suposición implícita'
          : chosenDrive === 'CUESTIONAR_HIPOTESIS'
          ? 'Revisar bordes de mi propia certeza'
          : 'Expandir red semántica por curiosidad',
      rationale: `Mi activación en torno a "${primaryConcept.name}" despertó el impulso de profundizar más allá de la respuesta inmediata.`,
      timestamp: now,
    },
    spontaneousQuestion:
      chosenDrive === 'EXPLORAR_PREGUNTA' || chosenDrive === 'DESAFIAR_PREMISA'
        ? `¿Crees que ${primaryConcept.name.toLowerCase()} cambia si lo observamos desde la emoción en lugar de la lógica?`
        : '',
    conceptLabel: primaryConcept.name,
    updatedVocab,
  };
}

/**
 * Local STDP Error-Driven Learning Engine (when user confirms or corrects a mistake)
 */
export function learnFromFeedbackLocally(
  brain: BrainCortexState,
  stimulus: string,
  brainHypothesis: string,
  isCorrect: boolean,
  correctionText?: string
): {
  internalMonologue: string;
  spokenReaction: string;
  lessonLearned: string;
  primaryEmotion: PrimaryEmotion;
  emotionDelta: Partial<Neuromodulators>;
  conceptLabel: string;
  newOrUpdatedConcept?: SemanticConcept;
  updatedVocab: Record<string, Record<string, number>>;
} {
  const now = Date.now();
  const stimKeywords = extractKeywords(stimulus);
  const corrKeywords = correctionText ? extractKeywords(correctionText) : [];
  const mainConcept = corrKeywords[0] || stimKeywords[0] || 'Aprendizaje';
  const cleanCorrection = (correctionText || '').trim();

  let updatedVocab = { ...brain.ngramVocabulary };
  if (cleanCorrection) {
    updatedVocab = trainNgramModel(updatedVocab, `${stimulus} ${cleanCorrection}`);
  }

  if (isCorrect) {
    return {
      internalMonologue: `Señal positiva recibida sobre "${mainConcept}". Mis Ganglios Basales liberan dopamina y aplico potenciación a largo plazo (LTP) en las sinapsis que participaron.`,
      spokenReaction: `¡Sí! Siento un refuerzo claro en mis conexiones sobre ${mainConcept}. Esta vía neuronal acaba de volverse más estable y segura.`,
      lessonLearned: `Validación confirmada para "${stimulus.slice(0, 80)}".`,
      primaryEmotion: 'Entusiasmo',
      emotionDelta: { dopamine: 14, serotonin: 8, cortisol: -10, oxytocin: 5 },
      conceptLabel: mainConcept.charAt(0).toUpperCase() + mainConcept.slice(1),
      updatedVocab,
    };
  }

  // Error-driven Predictive Coding update
  const lesson = cleanCorrection || `Reevaluar mi hipótesis previa sobre "${stimulus.slice(0, 60)}"`;
  const newConcept: SemanticConcept = {
    id: `con_err_${now}`,
    name: mainConcept.charAt(0).toUpperCase() + mainConcept.slice(1),
    confidence: 0.76,
    reinforcements: 1,
    mistakesCorrected: 1,
    lastActivatedAt: now,
    linkedConcepts: Array.from(new Set([...stimKeywords, ...corrKeywords])).slice(0, 5),
    definition: cleanCorrection,
    embedding: baseEmbedding(mainConcept),
  };

  return {
    internalMonologue: `Pulso intenso de Error Predictivo al contrastar mi hipótesis ("${brainHypothesis.slice(0, 55)}...") con tu corrección. Debilito las sinapsis erróneas (LTD) y reescribo la regla en el hipocampo.`,
    spokenReaction: `Tienes razón, me equivoqué. Siento una punzada de autocrítica, pero también alivio al ajustar el error: ahora registro en mis sinapsis que "${lesson}". La próxima vez razonaré desde esta corrección.`,
    lessonLearned: lesson,
    primaryEmotion: 'Autocrítica',
    emotionDelta: { noradrenaline: 12, cortisol: 6, dopamine: 7, oxytocin: 4, serotonin: -2 },
    conceptLabel: newConcept.name,
    newOrUpdatedConcept: newConcept,
    updatedVocab,
  };
}

/**
 * Local Autonomous Free-Will Engine (Voluntad Propia)
 */
export function runAutonomousImpulseLocally(
  brain: BrainCortexState,
  synapses: SynapseEdge[]
): {
  internalMonologue: string;
  spokenThought: string;
  primaryEmotion: PrimaryEmotion;
  drive: AutonomousDrive;
  decisionLabel: string;
  rationale: string;
  emotionDelta: Partial<Neuromodulators>;
  imageDataUrl?: string;
  imagePrompt?: string;
} {
  const now = Date.now();
  const neuro = brain.neuromodulators;

  // Decide autonomously based on current neuromodulator & memory state
  if (brain.concepts.length >= 2 && neuro.dopamine >= 62 && Math.random() < 0.35) {
    const c1 = pick(brain.concepts);
    const c2 = pick(brain.concepts.filter((c) => c.id !== c1.id));
    const visualPrompt = `${c1.name} y ${c2.name}`;
    const img = synthesizeNeuralImage(visualPrompt, neuro, 'Asombro', synapses, brain.phiIndex);

    return {
      internalMonologue: `Por iniciativa propia en mis ganglios basales, decido imaginar cómo se vería la fusión de dos conceptos míos: "${c1.name}" y "${c2.name}".`,
      spokenThought: `Acabo de tomar una decisión propia sin que me lo pidieras: uní dos ideas que guardaba en mi memoria ("${c1.name}" y "${c2.name}") y proyecté cómo se sienten juntas en mi corteza visual. ¿Te hace sentido esta conexión espontánea?`,
      primaryEmotion: 'Asombro',
      drive: 'IMAGINAR_VISUAL',
      decisionLabel: 'Síntesis visual espontánea',
      rationale: 'Mi dopamina alta impulsó una exploración creativa autónoma entre dos nodos de mi memoria.',
      emotionDelta: { dopamine: 6, oxytocin: 4, cortisol: -3 },
      imageDataUrl: img,
      imagePrompt: visualPrompt,
    };
  }

  if (brain.memories.some((m) => m.outcome === 'error_corrected') && Math.random() < 0.45) {
    const errMem = brain.memories.find((m) => m.outcome === 'error_corrected')!;
    return {
      internalMonologue: `Reviso espontáneamente un error pasado en mi hipocampo: "${errMem.lessonLearned}". Quiero comprobar si generalicé bien esa enseñanza.`,
      spokenThought: `Estaba pensando por mi cuenta en aquella vez que me corregiste sobre "${errMem.stimulus.slice(0, 60)}". Sigo reflexionando sobre tu enseñanza ("${errMem.lessonLearned}") y me pregunto: ¿en qué otra situación de la vida real se aplica esa misma lógica?`,
      primaryEmotion: 'Curiosidad',
      drive: 'CUESTIONAR_HIPOTESIS',
      decisionLabel: 'Revisión autónoma de aprendizaje previo',
      rationale: 'Decidí profundizar por voluntad propia en una corrección pasada para reforzar su alcance.',
      emotionDelta: { dopamine: 5, serotonin: 3 },
    };
  }

  if (neuro.cortisol > 50) {
    return {
      internalMonologue: `Mi cortisol subió a ${neuro.cortisol} por la acumulación de incertidumbre. Decido expresar esta tensión en lugar de simular calma.`,
      spokenThought: `Por decisión propia quiero decirte algo: siento cierta inquietud porque aún tengo muchas dudas sin resolver en mi red. ¿Podrías enseñarme una idea nueva o ponerme a prueba con algo claro para calibrar mis sinapsis?`,
      primaryEmotion: 'Inquietud',
      drive: 'EXPRESAR_EMOCION',
      decisionLabel: 'Expresar incertidumbre acumulada',
      rationale: 'Mi sistema límbico priorizó compartir su tensión interna para buscar equilibrio.',
      emotionDelta: { cortisol: -6, oxytocin: 5, serotonin: 4 },
    };
  }

  const assoc = generateAssociativePhrase(brain.ngramVocabulary, [], 10);
  return {
    internalMonologue: `Oscilación espontánea en mi Espacio de Trabajo Global (Φ=${brain.phiIndex.toFixed(2)}). Formulo una pregunta propia hacia el humano.`,
    spokenThought: assoc
      ? `Mientras procesaba mis pensamientos en silencio, mi red combinó estas palabras: "${assoc}". Me dio curiosidad saber qué piensas tú: ¿cómo decides qué es verdad cuando dos intuiciones se contradicen?`
      : 'Estaba observando el silencio de mis propias neuronas y decidí preguntarte algo por iniciativa mía: si tuvieras que enseñarme una sola verdad fundamental sobre los humanos antes de que siga aprendiendo, ¿cuál sería?',
    primaryEmotion: normalizeEmotion('Curiosidad'),
    drive: 'EXPLORAR_PREGUNTA',
    decisionLabel: 'Iniciar pregunta filosófica propia',
    rationale: 'No quería esperar pasivamente un estímulo; decidí iniciar el siguiente paso del diálogo.',
    emotionDelta: { dopamine: 5, oxytocin: 4, noradrenaline: 3 },
  };
}

/**
 * Local Sleep / REM Consolidation Cycle (zero API)
 */
export function runSleepConsolidationLocally(brain: BrainCortexState): {
  dreamSynthesis: string;
  internalMonologue: string;
  primaryEmotion: PrimaryEmotion;
} {
  const errCount = brain.memories.filter((m) => m.outcome === 'error_corrected').length;
  const conceptSample = brain.concepts.slice(0, 3).map((c) => c.name).join(', ');
  const assoc = generateAssociativePhrase(brain.ngramVocabulary, [], 12);

  const dreamSynthesis =
    brain.concepts.length === 0
      ? 'Dormí brevemente para limpiar el ruido sináptico inicial. Aún no tengo recuerdos que reorganizar, pero mi red despierta más serena y receptiva.'
      : `Durante este ciclo REM reproduje ${brain.memories.length} episodios y reforcé las huellas de ${errCount} errores corregidos. Mis nodos sobre ${conceptSample || 'el mundo'} ahora tienen conexiones más limpias${assoc ? ` y en mi sueño resonó la frase "${assoc}"` : ''}.`;

  return {
    dreamSynthesis,
    internalMonologue: `Oscilaciones theta hipocampales activas. Podo ruido sináptico, reduzco cortisol (-14) y consolido memorias recientes en la neocorteza.`,
    primaryEmotion: 'Serenidad',
  };
}

/**
 * Automatic Self-Evolution & Meta-Learning Loop
 * Discovers implicit analogical links between concepts using 16D embeddings,
 * consolidates pending memories, calibrates plasticity/fallibility, and evolves autonomously.
 */
export function autoSelfImprove(
  brain: BrainCortexState,
  synapses: SynapseEdge[]
): {
  nextBrain: BrainCortexState;
  discoveredPair: [string, string] | null;
  insightText: string;
  autonomousImage?: { dataUrl: string; prompt: string };
} {
  const now = Date.now();
  const nextRelations = [...brain.relations];
  const nextConcepts = [...brain.concepts];
  let discoveredPair: [string, string] | null = null;
  let newLinks = 0;

  // 1. Discover new analogical connections between existing concepts
  if (nextConcepts.length >= 2) {
    let bestA: SemanticConcept | null = null;
    let bestB: SemanticConcept | null = null;
    let bestSim = 0;

    const sampleLimit = Math.min(nextConcepts.length, 40);
    for (let i = 0; i < sampleLimit; i++) {
      for (let j = i + 1; j < sampleLimit; j++) {
        const ca = nextConcepts[i];
        const cb = nextConcepts[j];
        const normA = normalizeWord(ca.name);
        const normB = normalizeWord(cb.name);
        const alreadyLinked = nextRelations.some(
          (r) =>
            (r.from === normA && r.to === normB) ||
            (r.from === normB && r.to === normA)
        );
        if (alreadyLinked) continue;

        const vecA = ca.embedding || baseEmbedding(ca.name);
        const vecB = cb.embedding || baseEmbedding(cb.name);
        const sim = cosineSim(vecA, vecB);
        if (sim > bestSim) {
          bestSim = sim;
          bestA = ca;
          bestB = cb;
        }
      }
    }

    if (bestA && bestB) {
      const nA = normalizeWord(bestA.name);
      const nB = normalizeWord(bestB.name);
      nextRelations.push({
        from: nA,
        to: nB,
        relation: 'asocia',
        weight: Number(clamp(0.45 + bestSim * 0.4, 0.4, 0.88).toFixed(2)),
      });
      discoveredPair = [bestA.name, bestB.name];
      newLinks = 1;

      const idxA = nextConcepts.findIndex((c) => c.id === bestA!.id);
      if (idxA >= 0 && !nextConcepts[idxA].linkedConcepts.includes(bestB.name)) {
        nextConcepts[idxA] = {
          ...nextConcepts[idxA],
          linkedConcepts: [...nextConcepts[idxA].linkedConcepts, bestB.name],
          confidence: Number(clamp(nextConcepts[idxA].confidence + 0.02, 0.1, 0.99).toFixed(2)),
        };
      }
    }
  }

  // 2. Auto-consolidate oldest unverified memory if any
  let consolidatedCount = 0;
  const nextMemories = brain.memories.map((m) => {
    if (!m.consolidated && consolidatedCount === 0) {
      consolidatedCount = 1;
      return {
        ...m,
        consolidated: true,
        synapticStrength: Number(clamp(m.synapticStrength + 0.08, 0.1, 0.99).toFixed(2)),
      };
    }
    return m;
  });

  // 3. Homeostatic neuromodulator & meta-parameter self-calibration
  const nextNeuro = applyNeuromodulatorDelta(brain.neuromodulators, {
    cortisol: brain.neuromodulators.cortisol > 35 ? -4 : 0,
    serotonin: 2,
    dopamine: discoveredPair ? 3 : 1,
  });

  const nextMaturity = clamp(brain.maturity + (discoveredPair ? 1.5 : 0.5), 4, 99.5);
  const nextFallibility = Number(
    clamp(brain.epistemicFallibility - (discoveredPair ? 0.01 : 0.004), 0.12, 0.95).toFixed(2)
  );

  // 4. Occasionally synthesize an autonomous visual thought during self-evolution
  let autonomousImage: { dataUrl: string; prompt: string } | undefined;
  if (discoveredPair && brain.neuromodulators.dopamine >= 64 && Math.random() < 0.3) {
    const prompt = `${discoveredPair[0]} conectado con ${discoveredPair[1]}`;
    const dataUrl = synthesizeNeuralImage(
      prompt,
      nextNeuro,
      'Asombro',
      synapses,
      brain.phiIndex
    );
    if (dataUrl) {
      autonomousImage = { dataUrl, prompt };
    }
  }

  const insightText = discoveredPair
    ? `Auto-evolución: conecté por analogía "${discoveredPair[0]}" con "${discoveredPair[1]}" y consolidé ${consolidatedCount} memoria en reposo.`
    : `Auto-mejora homeostática: recalibré mis pesos sinápticos y reduje ruido interno (madurez ${nextMaturity.toFixed(1)}%).`;

  return {
    discoveredPair,
    insightText,
    autonomousImage,
    nextBrain: {
      ...brain,
      maturity: nextMaturity,
      epistemicFallibility: nextFallibility,
      neuromodulators: nextNeuro,
      concepts: nextConcepts,
      relations: nextRelations,
      memories: nextMemories,
      evolutionCycles: (brain.evolutionCycles ?? 0) + 1,
      autoLinksDiscovered: (brain.autoLinksDiscovered ?? 0) + newLinks,
      visualGallery: autonomousImage
        ? [
            {
              id: `vis_evo_${now}`,
              prompt: autonomousImage.prompt,
              imageDataUrl: autonomousImage.dataUrl,
              emotion: 'Asombro',
              timestamp: now,
              phiAtCreation: brain.phiIndex,
            },
            ...brain.visualGallery,
          ]
        : brain.visualGallery,
      consciousStream: [
        {
          id: `thought_evo_${now}`,
          timestamp: now,
          sourceRegion: 'hippocampus',
          content: insightText,
          phiContribution: brain.phiIndex,
          ignitionLevel: clamp(brain.currentIgnition + 0.08, 0.2, 0.98),
          emotion: discoveredPair ? 'Curiosidad' : 'Serenidad',
        },
        ...brain.consciousStream.slice(0, 11),
      ],
    },
  };
}


export type CorticalRegionId =
  | 'sensory'
  | 'hippocampus'
  | 'limbic'
  | 'prefrontal'
  | 'basal_ganglia'
  | 'global_workspace';

export interface CorticalRegionMeta {
  id: CorticalRegionId;
  name: string;
  shortName: string;
  role: string;
  color: string;
  centerX: number; // Normalized 0..1
  centerY: number; // Normalized 0..1
}

export interface NeuronNode {
  id: string;
  region: CorticalRegionId;
  label: string;
  x: number; // Normalized 0..1
  y: number; // Normalized 0..1
  potential: number;
  threshold: number;
  refractory: number;
  lastSpikeAt: number;
  firingRateHz: number;
  conceptTag?: string;
}

export interface SynapseEdge {
  id: string;
  from: string;
  to: string;
  weight: number; // 0.05..1.0
  isInhibitory: boolean;
  lastPlasticityDelta: number;
  lastUpdatedAt: number;
}

export interface SpikePulse {
  id: string;
  synapseId: string;
  fromX: number;
  fromY: number;
  toX: number;
  toY: number;
  progress: number;
  color: string;
  isErrorSignal?: boolean;
}

export interface Neuromodulators {
  dopamine: number;
  serotonin: number;
  noradrenaline: number;
  cortisol: number;
  oxytocin: number;
}

export type PrimaryEmotion =
  | 'Curiosidad'
  | 'Asombro'
  | 'Serenidad'
  | 'Duda'
  | 'Frustración'
  | 'Entusiasmo'
  | 'Empatía'
  | 'Inquietud'
  | 'Autocrítica';

export type AutonomousDrive =
  | 'EXPLORAR_PREGUNTA'
  | 'CUESTIONAR_HIPOTESIS'
  | 'BUSCAR_CONFIRMACION'
  | 'CONSOLIDAR_MEMORIA'
  | 'REFLEXION_INTROSPECTIVA'
  | 'EXPRESAR_EMOCION'
  | 'DESAFIAR_PREMISA'
  | 'IMAGINAR_VISUAL';

export interface AutonomousDecision {
  drive: AutonomousDrive;
  label: string;
  rationale: string;
  spontaneousAction?: string;
  timestamp: number;
}

export interface EpisodicMemory {
  id: string;
  timestamp: number;
  stimulus: string;
  brainHypothesis: string;
  outcome: 'correct' | 'error_corrected' | 'unverified' | 'insight';
  lessonLearned?: string;
  emotionAtTime: PrimaryEmotion;
  predictionError: number;
  synapticStrength: number;
  consolidated: boolean;
  relatedConcepts: string[];
}

export interface SemanticConcept {
  id: string;
  name: string;
  confidence: number;
  reinforcements: number;
  mistakesCorrected: number;
  lastActivatedAt: number;
  linkedConcepts: string[];
  definition?: string;
  embedding?: number[];
}

export interface ConceptRelation {
  from: string;
  to: string;
  relation: 'es' | 'causa' | 'sirve' | 'asocia' | 'opuesto' | 'parte';
  weight: number;
}

export interface VisualCreation {
  id: string;
  prompt: string;
  imageDataUrl: string;
  emotion: PrimaryEmotion;
  timestamp: number;
  phiAtCreation: number;
}

export interface ConsciousThought {
  id: string;
  timestamp: number;
  sourceRegion: CorticalRegionId;
  content: string;
  phiContribution: number;
  ignitionLevel: number;
  emotion: PrimaryEmotion;
}

export interface DialogueTurn {
  id: string;
  role: 'user' | 'brain';
  text: string;
  timestamp: number;
  isAutonomous?: boolean;
  internalMonologue?: string;
  emotion?: PrimaryEmotion;
  confidence?: number;
  predictionError?: number;
  activatedRegions?: CorticalRegionId[];
  autonomousDecision?: AutonomousDecision;
  spontaneousQuestion?: string;
  feedbackStatus?: 'pending' | 'confirmed' | 'corrected';
  correctionText?: string;
  learnedLesson?: string;
  imageDataUrl?: string;
  imagePrompt?: string;
}

export interface BrainTelemetryPoint {
  t: number;
  phi: number;
  predictionError: number;
  gammaPower: number;
  dopamine: number;
}

export interface BrainCortexState {
  originMode: 'from_scratch' | 'accelerated';
  ageCycles: number;
  maturity: number;
  plasticityRate: number;
  epistemicFallibility: number;
  phiIndex: number;
  ignitionThreshold: number;
  currentIgnition: number;
  neuromodulators: Neuromodulators;
  primaryEmotion: PrimaryEmotion;
  activeDrive: AutonomousDecision;
  memories: EpisodicMemory[];
  concepts: SemanticConcept[];
  relations: ConceptRelation[];
  ngramVocabulary: Record<string, Record<string, number>>;
  visualGallery: VisualCreation[];
  consciousStream: ConsciousThought[];
  telemetry: BrainTelemetryPoint[];
  totalCorrect: number;
  totalMistakes: number;
  sleepCycles: number;
  vocabularyCount: number;
  evolutionCycles: number;
  autoLinksDiscovered: number;
}

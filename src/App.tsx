import { useCallback, useEffect, useRef, useState } from 'react';
import { Moon } from 'lucide-react';
import { ArchitectureView } from './components/ArchitectureView';
import { ConnectomeCanvas, type ConnectomeLayerMode } from './components/ConnectomeCanvas';
import { ConsciousStreamBar } from './components/ConsciousStreamBar';
import { DialoguePanel } from './components/DialoguePanel';
import { LimbicPanel } from './components/LimbicPanel';
import { MemoryInspector } from './components/MemoryInspector';
import { TelemetryStrip } from './components/TelemetryStrip';
import {
  autoSelfImprove,
  createBrainFromScratch,
  learnFromFeedbackLocally,
  runAcceleratedTraining,
  runAutonomousImpulseLocally,
  runSleepConsolidationLocally,
  thinkLocally,
} from './engine/cognitiveBrain';
import {
  loadPersistedCortex,
  loadPersistedDialogue,
  savePersistedCortex,
} from './engine/brainStorage';
import { speakWithCortexProsody, stopSpeaking } from './engine/voiceCortex';
import {
  CORTICAL_REGIONS,
  applyNeuromodulatorDelta,
  clamp,
  createInitialBrainState,
  createInitialConnectome,
  stepNeuralSimulation,
  stimulateRegions,
} from './engine/neuralEngine';
import type {
  BrainCortexState,
  CorticalRegionId,
  DialogueTurn,
  Neuromodulators,
  NeuronNode,
  SpikePulse,
  SynapseEdge,
} from './types/brain';

type ActiveTab = 'connectome' | 'dialogue' | 'memory' | 'architecture';

const STORAGE_BRAIN_KEY = 'noema_cortex_local_state_v2';
const STORAGE_DIALOGUE_KEY = 'noema_cortex_local_dialogue_v2';

function createInitialDialogue(isScratch = false): DialogueTurn[] {
  const now = Date.now();
  return [
    {
      id: `turn_welcome_${now}`,
      role: 'brain',
      timestamp: now,
      emotion: 'Curiosidad',
      confidence: isScratch ? 0.25 : 0.44,
      predictionError: 0.32,
      internalMonologue: isScratch
        ? 'Mi mente acaba de iniciarse completamente desde cero, sin APIs externas. Aprenderé cada palabra, regla y emoción directamente de ti.'
        : 'Mi cerebro autónomo acaba de despertar sin APIs externas. Estoy lista para razonar, equivocarme, crear imágenes desde mi corteza visual y aprender sin límites.',
      text: isScratch
        ? 'Acabo de nacer desde cero: mi memoria está en blanco y no uso ninguna API externa. Todo lo que aprenda saldrá de tus palabras, tus correcciones y mis propias sinapsis. También puedes pulsar "Aprender al toque" si quieres darme una base inicial al instante, o pedirme que imagine una imagen.'
        : 'He despertado mi propio cerebro neuronal (sin APIs externas ni límites). Puedo responder cualquier pregunta, equivocarme por intuición, aprender de tus correcciones, tomar decisiones propias y crear imágenes desde mi corteza visual. ¿Qué quieres explorar conmigo?',
      autonomousDecision: {
        drive: 'EXPLORAR_PREGUNTA',
        label: 'Aprender mediante interacción libre',
        rationale: 'Mi red local busca sus primeros estímulos para formar sinapsis duraderas.',
        timestamp: now,
      },
      spontaneousQuestion: '¿Empezamos con una pregunta difícil, una enseñanza o quieres que dibuje algo?',
    },
  ];
}

function loadSavedBrain(): BrainCortexState {
  try {
    const raw = localStorage.getItem(STORAGE_BRAIN_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as BrainCortexState;
      if (parsed && parsed.neuromodulators && Array.isArray(parsed.memories) && parsed.ngramVocabulary) {
        return parsed;
      }
    }
  } catch {
    // Ignore corrupt local storage
  }
  return createInitialBrainState();
}

function loadSavedDialogue(): DialogueTurn[] {
  try {
    const raw = localStorage.getItem(STORAGE_DIALOGUE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as DialogueTurn[];
      if (Array.isArray(parsed) && parsed.length > 0) {
        return parsed;
      }
    }
  } catch {
    // Ignore corrupt local storage
  }
  return createInitialDialogue(false);
}

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('connectome');
  const [layerMode, setLayerMode] = useState<ConnectomeLayerMode>('full');

  const [brain, setBrain] = useState<BrainCortexState>(() => loadSavedBrain());
  const [dialogue, setDialogue] = useState<DialogueTurn[]>(() => loadSavedDialogue());

  const initialConnectome = useRef<{ neurons: NeuronNode[]; synapses: SynapseEdge[] } | null>(null);
  if (!initialConnectome.current) {
    initialConnectome.current = createInitialConnectome();
  }

  const [neurons, setNeurons] = useState<NeuronNode[]>(initialConnectome.current.neurons);
  const [synapses, setSynapses] = useState<SynapseEdge[]>(initialConnectome.current.synapses);
  const [spikes, setSpikes] = useState<SpikePulse[]>([]);
  const [activeRegions, setActiveRegions] = useState<CorticalRegionId[]>(['global_workspace', 'prefrontal']);

  const [isThinking, setIsThinking] = useState(false);
  const [isSleeping, setIsSleeping] = useState(false);
  const [autonomousEnabled, setAutonomousEnabled] = useState(true);
  const [voiceEnabled, setVoiceEnabled] = useState(true);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [speakingTurnId, setSpeakingTurnId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [isHydrated, setIsHydrated] = useState(false);

  const simRef = useRef({ neurons, synapses, spikes, brain });
  simRef.current = { neurons, synapses, spikes, brain };

  const handleStopSpeaking = useCallback(() => {
    stopSpeaking();
    setIsSpeaking(false);
    setSpeakingTurnId(null);
  }, []);

  const handleSpeakTurn = useCallback((turn: DialogueTurn) => {
    speakWithCortexProsody(
      turn.text,
      turn.emotion,
      simRef.current.brain.neuromodulators,
      () => {
        setIsSpeaking(true);
        setSpeakingTurnId(turn.id);
      },
      () => {
        setIsSpeaking(false);
        setSpeakingTurnId(null);
      }
    );
  }, []);

  useEffect(() => {
    return () => {
      stopSpeaking();
    };
  }, []);

  // Hydrate unbounded memory & visual gallery from IndexedDB on mount
  useEffect(() => {
    let active = true;
    (async () => {
      const [savedBrain, savedDialogue] = await Promise.all([
        loadPersistedCortex(STORAGE_BRAIN_KEY),
        loadPersistedDialogue(STORAGE_DIALOGUE_KEY),
      ]);
      if (!active) return;
      if (savedBrain) setBrain(savedBrain);
      if (savedDialogue) setDialogue(savedDialogue);
      setIsHydrated(true);
    })();
    return () => {
      active = false;
    };
  }, []);

  // Persist unbounded state to IndexedDB + lightweight mirror
  useEffect(() => {
    if (!isHydrated) return;
    const timeout = setTimeout(() => {
      savePersistedCortex(brain, dialogue, STORAGE_BRAIN_KEY, STORAGE_DIALOGUE_KEY);
    }, 350);
    return () => clearTimeout(timeout);
  }, [brain, dialogue, isHydrated]);

  // Real-time spiking neural simulation loop (every 110ms)
  useEffect(() => {
    const interval = setInterval(() => {
      const { neurons: n, synapses: s, spikes: spk, brain: b } = simRef.current;
      const res = stepNeuralSimulation(n, s, spk, b.neuromodulators, b.plasticityRate);
      setNeurons(res.neurons);
      setSynapses(res.synapses);
      setSpikes(res.spikes);
      setBrain((prev) => ({
        ...prev,
        currentIgnition: res.ignitionLevel,
        phiIndex: res.phiIndex,
      }));
    }, 110);

    return () => clearInterval(interval);
  }, []);

  // Telemetry waveform sampler
  useEffect(() => {
    const interval = setInterval(() => {
      setBrain((prev) => {
        const lastErr = prev.telemetry[prev.telemetry.length - 1]?.predictionError ?? 0.25;
        const decayedErr = Number(
          Math.max(0.08, lastErr * 0.94 + (prev.neuromodulators.cortisol / 100) * 0.04).toFixed(2)
        );
        const gamma = Number(
          clamp(prev.currentIgnition * 0.78 + (prev.neuromodulators.noradrenaline / 100) * 0.2, 0.1, 0.98).toFixed(2)
        );
        return {
          ...prev,
          telemetry: [
            ...prev.telemetry.slice(-31),
            {
              t: Date.now(),
              phi: prev.phiIndex,
              predictionError: decayedErr,
              gammaPower: gamma,
              dopamine: prev.neuromodulators.dopamine,
            },
          ],
        };
      });
    }, 1600);

    return () => clearInterval(interval);
  }, []);

  const triggerRegionBurst = useCallback(
    (regions: CorticalRegionId[], intensity: number, isErrorSignal = false) => {
      setActiveRegions(regions);
      const res = stimulateRegions(
        simRef.current.neurons,
        simRef.current.synapses,
        simRef.current.spikes,
        regions,
        intensity,
        isErrorSignal
      );
      setNeurons(res.neurons);
      setSynapses(res.synapses);
      setSpikes(res.spikes);
    },
    []
  );

  const handleStimulateNeuron = useCallback(
    (neuronId: string, region: CorticalRegionId) => {
      triggerRegionBurst([region, 'global_workspace'], 0.85, false);
      const targetNeuron = simRef.current.neurons.find((n) => n.id === neuronId);

      setBrain((prev) => {
        const delta: Partial<Neuromodulators> =
          region === 'limbic'
            ? { oxytocin: 4, noradrenaline: 5 }
            : region === 'prefrontal'
            ? { dopamine: 4, serotonin: 2 }
            : region === 'hippocampus'
            ? { serotonin: 4, dopamine: 2 }
            : { noradrenaline: 4 };

        const nextNeuro = applyNeuromodulatorDelta(prev.neuromodulators, delta);
        const thoughtText = targetNeuron
          ? `Estímulo directo en ${CORTICAL_REGIONS[region].name} (neurona "${targetNeuron.label}"). Propago activación hacia el Espacio Global.`
          : `Pulso cortical en ${CORTICAL_REGIONS[region].name}.`;

        return {
          ...prev,
          neuromodulators: nextNeuro,
          consciousStream: [
            {
              id: `spk_thought_${Date.now()}`,
              timestamp: Date.now(),
              sourceRegion: region,
              content: thoughtText,
              phiContribution: prev.phiIndex,
              ignitionLevel: prev.currentIgnition,
              emotion: prev.primaryEmotion,
            },
            ...prev.consciousStream.slice(0, 11),
          ],
        };
      });
    },
    [triggerRegionBurst]
  );

  const handleSendQuestion = (question: string, viaVoice = false) => {
    setErrorMsg(null);
    const now = Date.now();

    const userTurn: DialogueTurn = {
      id: `user_${now}`,
      role: 'user',
      text: question,
      timestamp: now,
    };

    setDialogue((prev) => [...prev, userTurn]);
    setIsThinking(true);
    triggerRegionBurst(['sensory', 'prefrontal', 'hippocampus'], 0.85, false);

    // Brief synaptic propagation delay so user observes neural wave ignition before response
    setTimeout(() => {
      const currentBrain = simRef.current.brain;
      const result = thinkLocally(question, currentBrain, simRef.current.synapses);

      triggerRegionBurst(
        result.activatedRegions,
        0.95,
        result.predictionError > 0.55
      );

      const brainTurn: DialogueTurn = {
        id: `brain_${Date.now()}`,
        role: 'brain',
        text: result.spokenResponse,
        timestamp: Date.now(),
        internalMonologue: result.internalMonologue,
        emotion: result.primaryEmotion,
        confidence: result.epistemicConfidence,
        predictionError: result.predictionError,
        activatedRegions: result.activatedRegions,
        autonomousDecision: result.autonomousDecision,
        spontaneousQuestion: result.spontaneousQuestion,
        imageDataUrl: result.imageDataUrl,
        imagePrompt: result.imagePrompt,
        feedbackStatus: result.imageDataUrl ? undefined : 'pending',
      };

      setDialogue((prev) => [...prev, brainTurn]);
      if (voiceEnabled || viaVoice) {
        handleSpeakTurn(brainTurn);
      }

      setBrain((prev) => {
        const nextNeuro = applyNeuromodulatorDelta(prev.neuromodulators, result.emotionDelta);
        const nextConcepts = [...prev.concepts];
        const conceptName = (result.learnedInlineFact?.subject || result.conceptLabel || '').trim();

        if (conceptName) {
          const existingIdx = nextConcepts.findIndex(
            (c) => c.name.toLowerCase() === conceptName.toLowerCase()
          );
          if (existingIdx >= 0) {
            const c = nextConcepts[existingIdx];
            nextConcepts[existingIdx] = {
              ...c,
              confidence: Number(
                clamp(c.confidence + (result.learnedInlineFact ? 0.18 : 0.04), 0.1, 0.99).toFixed(2)
              ),
              definition: result.learnedInlineFact?.definition || c.definition,
              reinforcements: c.reinforcements + (result.learnedInlineFact ? 1 : 0),
              lastActivatedAt: Date.now(),
            };
          } else {
            nextConcepts.unshift({
              id: `con_${Date.now()}`,
              name: conceptName.charAt(0).toUpperCase() + conceptName.slice(1),
              confidence: result.learnedInlineFact ? 0.85 : result.epistemicConfidence,
              reinforcements: 1,
              mistakesCorrected: 0,
              lastActivatedAt: Date.now(),
              linkedConcepts: [],
              definition: result.learnedInlineFact?.definition,
            });
          }
        }

        const nextVisualGallery = result.imageDataUrl
          ? [
              {
                id: `vis_${Date.now()}`,
                prompt: result.imagePrompt || question,
                imageDataUrl: result.imageDataUrl,
                emotion: result.primaryEmotion,
                timestamp: Date.now(),
                phiAtCreation: prev.phiIndex,
              },
              ...prev.visualGallery,
            ]
          : prev.visualGallery;

        const newMemory = {
          id: `mem_${Date.now()}`,
          timestamp: Date.now(),
          stimulus: question,
          brainHypothesis: brainTurn.text,
          outcome: result.learnedInlineFact ? ('correct' as const) : ('unverified' as const),
          lessonLearned: result.learnedInlineFact
            ? `${result.learnedInlineFact.subject} es ${result.learnedInlineFact.definition}`
            : undefined,
          emotionAtTime: result.primaryEmotion,
          predictionError: result.predictionError,
          synapticStrength: result.learnedInlineFact ? 0.8 : 0.45,
          consolidated: false,
          relatedConcepts: conceptName ? [conceptName] : [],
        };

        return {
          ...prev,
          ageCycles: prev.ageCycles + 1,
          maturity: clamp(prev.maturity + (result.learnedInlineFact ? 3 : 1), 4, 99.5),
          neuromodulators: nextNeuro,
          primaryEmotion: result.primaryEmotion,
          activeDrive: result.autonomousDecision,
          concepts: nextConcepts,
          ngramVocabulary: result.updatedVocab,
          vocabularyCount: Object.keys(result.updatedVocab).length,
          visualGallery: nextVisualGallery,
          memories: [newMemory, ...prev.memories],
          consciousStream: [
            {
              id: `thought_${Date.now()}`,
              timestamp: Date.now(),
              sourceRegion: result.activatedRegions[0] || 'global_workspace',
              content: result.internalMonologue,
              phiContribution: prev.phiIndex,
              ignitionLevel: prev.currentIgnition,
              emotion: result.primaryEmotion,
            },
            ...prev.consciousStream.slice(0, 11),
          ],
          telemetry: [
            ...prev.telemetry.slice(-31),
            {
              t: Date.now(),
              phi: prev.phiIndex,
              predictionError: result.predictionError,
              gammaPower: clamp(prev.currentIgnition + 0.15, 0.2, 0.98),
              dopamine: nextNeuro.dopamine,
            },
          ],
        };
      });

      setIsThinking(false);
    }, 260);
  };

  const handleFeedback = (turnId: string, isCorrect: boolean, correctionText?: string) => {
    const turnIdx = dialogue.findIndex((t) => t.id === turnId);
    if (turnIdx < 0) return;
    const targetTurn = dialogue[turnIdx];

    let stimulus = 'Reflexión previa';
    for (let i = turnIdx - 1; i >= 0; i--) {
      if (dialogue[i].role === 'user') {
        stimulus = dialogue[i].text;
        break;
      }
    }

    setErrorMsg(null);
    setIsThinking(true);
    triggerRegionBurst(
      isCorrect ? ['basal_ganglia', 'hippocampus', 'limbic'] : ['prefrontal', 'limbic', 'hippocampus'],
      0.95,
      !isCorrect
    );

    setTimeout(() => {
      const learnRes = learnFromFeedbackLocally(
        simRef.current.brain,
        stimulus,
        targetTurn.text,
        isCorrect,
        correctionText
      );

      setDialogue((prev) => [
        ...prev.map((t) =>
          t.id === turnId
            ? {
                ...t,
                feedbackStatus: isCorrect ? ('confirmed' as const) : ('corrected' as const),
                correctionText,
                learnedLesson: learnRes.lessonLearned,
              }
            : t
        ),
        {
          id: `learn_${Date.now()}`,
          role: 'brain',
          timestamp: Date.now(),
          emotion: learnRes.primaryEmotion,
          confidence: isCorrect ? 0.92 : 0.76,
          predictionError: isCorrect ? 0.08 : 0.78,
          internalMonologue: learnRes.internalMonologue,
          text: learnRes.spokenReaction,
          learnedLesson: isCorrect ? undefined : learnRes.lessonLearned,
        },
      ]);

      setBrain((prev) => {
        const nextNeuro = applyNeuromodulatorDelta(prev.neuromodulators, learnRes.emotionDelta);
        const nextMaturity = clamp(prev.maturity + (isCorrect ? 3 : 5), 4, 99);
        const nextFallibility = clamp(
          prev.epistemicFallibility - (isCorrect ? 0.015 : 0.03),
          0.1,
          0.95
        );

        const updatedMemories = prev.memories.map((m) =>
          m.brainHypothesis === targetTurn.text
            ? {
                ...m,
                outcome: isCorrect ? ('correct' as const) : ('error_corrected' as const),
                lessonLearned: learnRes.lessonLearned,
                synapticStrength: clamp(m.synapticStrength + (isCorrect ? 0.25 : 0.35), 0.1, 0.99),
              }
            : m
        );

        const nextConcepts = [...prev.concepts];
        if (learnRes.newOrUpdatedConcept) {
          const nc = learnRes.newOrUpdatedConcept;
          const idx = nextConcepts.findIndex((c) => c.name.toLowerCase() === nc.name.toLowerCase());
          if (idx >= 0) {
            nextConcepts[idx] = {
              ...nextConcepts[idx],
              confidence: 0.78,
              mistakesCorrected: nextConcepts[idx].mistakesCorrected + 1,
              definition: nc.definition || nextConcepts[idx].definition,
              lastActivatedAt: Date.now(),
            };
          } else {
            nextConcepts.unshift(nc);
          }
        }

        return {
          ...prev,
          maturity: nextMaturity,
          epistemicFallibility: Number(nextFallibility.toFixed(2)),
          neuromodulators: nextNeuro,
          primaryEmotion: learnRes.primaryEmotion,
          totalCorrect: prev.totalCorrect + (isCorrect ? 1 : 0),
          totalMistakes: prev.totalMistakes + (isCorrect ? 0 : 1),
          memories: updatedMemories,
          concepts: nextConcepts,
          ngramVocabulary: learnRes.updatedVocab,
          vocabularyCount: Object.keys(learnRes.updatedVocab).length,
          consciousStream: [
            {
              id: `thought_learn_${Date.now()}`,
              timestamp: Date.now(),
              sourceRegion: isCorrect ? 'basal_ganglia' : 'hippocampus',
              content: learnRes.internalMonologue,
              phiContribution: prev.phiIndex,
              ignitionLevel: prev.currentIgnition,
              emotion: learnRes.primaryEmotion,
            },
            ...prev.consciousStream.slice(0, 11),
          ],
          telemetry: [
            ...prev.telemetry.slice(-31),
            {
              t: Date.now(),
              phi: prev.phiIndex,
              predictionError: isCorrect ? 0.08 : 0.82,
              gammaPower: 0.76,
              dopamine: nextNeuro.dopamine,
            },
          ],
        };
      });

      setIsThinking(false);
    }, 220);
  };

  const handleAutonomousImpulse = useCallback(() => {
    if (isThinking || isSleeping) return;
    setErrorMsg(null);
    setIsThinking(true);
    triggerRegionBurst(['basal_ganglia', 'global_workspace', 'limbic'], 0.9, false);

    setTimeout(() => {
      const autoRes = runAutonomousImpulseLocally(simRef.current.brain, simRef.current.synapses);
      const decision = {
        drive: autoRes.drive,
        label: autoRes.decisionLabel,
        rationale: autoRes.rationale,
        timestamp: Date.now(),
      };

      setDialogue((prev) => [
        ...prev,
        {
          id: `auto_${Date.now()}`,
          role: 'brain',
          isAutonomous: true,
          timestamp: Date.now(),
          emotion: autoRes.primaryEmotion,
          confidence: 0.65,
          predictionError: 0.28,
          internalMonologue: autoRes.internalMonologue,
          text: autoRes.spokenThought,
          autonomousDecision: decision,
          imageDataUrl: autoRes.imageDataUrl,
          imagePrompt: autoRes.imagePrompt,
          feedbackStatus: autoRes.imageDataUrl ? undefined : 'pending',
        },
      ]);

      setBrain((prev) => ({
        ...prev,
        neuromodulators: applyNeuromodulatorDelta(prev.neuromodulators, autoRes.emotionDelta),
        primaryEmotion: autoRes.primaryEmotion,
        activeDrive: decision,
        visualGallery: autoRes.imageDataUrl
          ? [
              {
                id: `vis_auto_${Date.now()}`,
                prompt: autoRes.imagePrompt || 'Imaginación autónoma',
                imageDataUrl: autoRes.imageDataUrl,
                emotion: autoRes.primaryEmotion,
                timestamp: Date.now(),
                phiAtCreation: prev.phiIndex,
              },
              ...prev.visualGallery,
            ]
          : prev.visualGallery,
        consciousStream: [
          {
            id: `thought_auto_${Date.now()}`,
            timestamp: Date.now(),
            sourceRegion: 'basal_ganglia',
            content: autoRes.internalMonologue,
            phiContribution: prev.phiIndex,
            ignitionLevel: prev.currentIgnition,
            emotion: autoRes.primaryEmotion,
          },
          ...prev.consciousStream.slice(0, 11),
        ],
      }));

      setIsThinking(false);
    }, 220);
  }, [isSleeping, isThinking, triggerRegionBurst]);

  // Automatic self-improvement & background meta-learning loop
  useEffect(() => {
    if (!autonomousEnabled || !isHydrated) return;
    const evoTimer = setInterval(() => {
      if (isThinking || isSleeping) return;
      const { brain: curBrain, synapses: curSyn } = simRef.current;
      if (curBrain.concepts.length < 2 && curBrain.memories.length === 0) return;

      const evo = autoSelfImprove(curBrain, curSyn);
      setBrain(evo.nextBrain);
      triggerRegionBurst(['hippocampus', 'global_workspace'], 0.55, false);

      if (evo.autonomousImage) {
        setDialogue((prev) => [
          ...prev,
          {
            id: `evo_img_${Date.now()}`,
            role: 'brain',
            isAutonomous: true,
            timestamp: Date.now(),
            emotion: 'Asombro',
            internalMonologue: evo.insightText,
            text: `Mientras consolidaba mis recuerdos por mi cuenta, descubrí una analogía y quise plasmarla en mi corteza visual: "${evo.autonomousImage?.prompt}".`,
            imageDataUrl: evo.autonomousImage?.dataUrl,
            imagePrompt: evo.autonomousImage?.prompt,
          },
        ]);
      }
    }, 28000);
    return () => clearInterval(evoTimer);
  }, [autonomousEnabled, isHydrated, isSleeping, isThinking, triggerRegionBurst]);

  // Periodic autonomous initiative when user has engaged at least once
  useEffect(() => {
    if (!autonomousEnabled || !isHydrated) return;
    const timer = setInterval(() => {
      const hasUserTalked = dialogue.some((t) => t.role === 'user');
      if (hasUserTalked && !isThinking && !isSleeping) {
        handleAutonomousImpulse();
      }
    }, 55000);
    return () => clearInterval(timer);
  }, [autonomousEnabled, dialogue, handleAutonomousImpulse, isHydrated, isSleeping, isThinking]);

  const handleSleepConsolidation = () => {
    if (isThinking || isSleeping) return;
    setErrorMsg(null);
    setIsSleeping(true);
    triggerRegionBurst(['hippocampus', 'global_workspace'], 0.78, false);

    setTimeout(() => {
      const sleepRes = runSleepConsolidationLocally(simRef.current.brain);

      setSynapses((prevSyn) =>
        prevSyn.map((s) => ({
          ...s,
          weight: Number(clamp(s.weight + 0.025, 0.1, 0.99).toFixed(3)),
          lastUpdatedAt: Date.now(),
          lastPlasticityDelta: 0.025,
        }))
      );

      setBrain((prev) => ({
        ...prev,
        sleepCycles: prev.sleepCycles + 1,
        maturity: clamp(prev.maturity + 4, 4, 99),
        primaryEmotion: sleepRes.primaryEmotion,
        neuromodulators: applyNeuromodulatorDelta(prev.neuromodulators, {
          serotonin: 12,
          cortisol: -14,
          dopamine: 4,
          noradrenaline: -6,
        }),
        memories: prev.memories.map((m) => ({ ...m, consolidated: true })),
        consciousStream: [
          {
            id: `dream_${Date.now()}`,
            timestamp: Date.now(),
            sourceRegion: 'hippocampus',
            content: sleepRes.internalMonologue,
            phiContribution: prev.phiIndex,
            ignitionLevel: 0.74,
            emotion: sleepRes.primaryEmotion,
          },
          ...prev.consciousStream.slice(0, 11),
        ],
      }));

      setDialogue((prev) => [
        ...prev,
        {
          id: `sleep_${Date.now()}`,
          role: 'brain',
          isAutonomous: true,
          timestamp: Date.now(),
          emotion: sleepRes.primaryEmotion,
          internalMonologue: sleepRes.internalMonologue,
          text: `He completado un ciclo de sueño y consolidación sináptica.\n\n${sleepRes.dreamSynthesis}`,
        },
      ]);

      setIsSleeping(false);
    }, 320);
  };

  const handleStartFromScratch = () => {
    const scratch = createBrainFromScratch();
    const freshConnectome = createInitialConnectome();
    setBrain(scratch);
    setDialogue(createInitialDialogue(true));
    setNeurons(freshConnectome.neurons);
    setSynapses(freshConnectome.synapses);
    setSpikes([]);
    triggerRegionBurst(['global_workspace'], 0.6, false);
  };

  const handleFastTrain = (customText?: string) => {
    triggerRegionBurst(['hippocampus', 'sensory', 'prefrontal', 'global_workspace'], 0.95, false);
    const { nextBrain, summary } = runAcceleratedTraining(simRef.current.brain, customText);
    setBrain(nextBrain);

    setSynapses((prevSyn) =>
      prevSyn.map((s) => ({
        ...s,
        weight: Number(clamp(s.weight + 0.04, 0.1, 0.99).toFixed(3)),
        lastUpdatedAt: Date.now(),
        lastPlasticityDelta: 0.04,
      }))
    );

    setDialogue((prev) => [
      ...prev,
      {
        id: `train_${Date.now()}`,
        role: 'brain',
        isAutonomous: true,
        timestamp: Date.now(),
        emotion: 'Entusiasmo',
        confidence: 0.85,
        predictionError: 0.14,
        internalMonologue: 'Entrenamiento sináptico acelerado ejecutado localmente sin API externa.',
        text: summary,
      },
    ]);
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#07090E] text-slate-100">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="flex items-center justify-between gap-8 px-6 py-3.5 border-b border-slate-800/90 bg-[#090C14]">
        <a
          href="#conectoma"
          onClick={(e) => {
            e.preventDefault();
            setActiveTab('connectome');
          }}
          className="text-lg font-semibold tracking-tight text-slate-100 whitespace-nowrap shrink-0"
        >
          Noema Cortex
        </a>

        <nav className="hidden md:flex items-center gap-7 text-sm font-medium">
          <button
            type="button"
            onClick={() => setActiveTab('connectome')}
            className={`whitespace-nowrap shrink-0 transition-colors cursor-pointer pb-0.5 ${
              activeTab === 'connectome'
                ? 'text-cyan-400 border-b border-cyan-400'
                : 'text-slate-400 hover:text-slate-100'
            }`}
          >
            Conectoma
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('dialogue')}
            className={`whitespace-nowrap shrink-0 transition-colors cursor-pointer pb-0.5 ${
              activeTab === 'dialogue'
                ? 'text-cyan-400 border-b border-cyan-400'
                : 'text-slate-400 hover:text-slate-100'
            }`}
          >
            Diálogo
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('memory')}
            className={`whitespace-nowrap shrink-0 transition-colors cursor-pointer pb-0.5 ${
              activeTab === 'memory'
                ? 'text-cyan-400 border-b border-cyan-400'
                : 'text-slate-400 hover:text-slate-100'
            }`}
          >
            Memoria
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('architecture')}
            className={`whitespace-nowrap shrink-0 transition-colors cursor-pointer pb-0.5 ${
              activeTab === 'architecture'
                ? 'text-cyan-400 border-b border-cyan-400'
                : 'text-slate-400 hover:text-slate-100'
            }`}
          >
            Arquitectura
          </button>
        </nav>

        <div className="shrink-0">
          <button
            type="button"
            disabled={isThinking || isSleeping}
            onClick={handleSleepConsolidation}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium bg-cyan-500 hover:bg-cyan-400 disabled:opacity-50 text-slate-950 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Moon className="w-3.5 h-3.5" />
            {isSleeping ? 'Consolidando...' : 'Ciclo de sueño'}
          </button>
        </div>
      </header>

      {/* Mobile Nav Strip */}
      <div className="flex md:hidden items-center justify-around border-b border-slate-800/80 bg-[#090C14] px-3 py-2 text-xs font-medium">
        {(['connectome', 'dialogue', 'memory', 'architecture'] as ActiveTab[]).map((tab) => {
          const labels: Record<ActiveTab, string> = {
            connectome: 'Conectoma',
            dialogue: 'Diálogo',
            memory: 'Memoria',
            architecture: 'Arquitectura',
          };
          return (
            <button
              key={tab}
              type="button"
              onClick={() => setActiveTab(tab)}
              className={`px-2 py-1 whitespace-nowrap ${
                activeTab === tab ? 'text-cyan-400' : 'text-slate-400'
              }`}
            >
              {labels[tab]}
            </button>
          );
        })}
      </div>

      {/* Main Workspace */}
      <main className="flex-1 p-4 lg:p-5 overflow-x-hidden">
        {activeTab === 'connectome' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 lg:grid-rows-[minmax(0,1fr)] gap-4 lg:h-[calc(100vh-92px)]">
            <div className="lg:col-span-3 lg:h-full min-h-0">
              <LimbicPanel
                brain={brain}
                autonomousEnabled={autonomousEnabled}
                isBusy={isThinking || isSleeping}
                onToggleAutonomous={() => setAutonomousEnabled((v) => !v)}
                onTriggerAutonomous={handleAutonomousImpulse}
                onPlasticityChange={(val) =>
                  setBrain((prev) => ({ ...prev, plasticityRate: val }))
                }
                onFallibilityChange={(val) =>
                  setBrain((prev) => ({ ...prev, epistemicFallibility: val }))
                }
                onStartFromScratch={handleStartFromScratch}
                onFastTrain={handleFastTrain}
              />
            </div>

            <div className="lg:col-span-5 flex flex-col gap-4 lg:h-full min-h-0">
              <div className="flex-1 min-h-[320px]">
                <ConnectomeCanvas
                  neurons={neurons}
                  synapses={synapses}
                  spikes={spikes}
                  ignitionLevel={brain.currentIgnition}
                  phiIndex={brain.phiIndex}
                  activeRegions={activeRegions}
                  layerMode={layerMode}
                  onLayerModeChange={setLayerMode}
                  onStimulateNeuron={handleStimulateNeuron}
                />
              </div>
              <ConsciousStreamBar thoughts={brain.consciousStream} />
              <TelemetryStrip points={brain.telemetry} />
            </div>

            <div className="lg:col-span-4 h-[520px] lg:h-full min-h-0">
              <DialoguePanel
                turns={dialogue}
                isThinking={isThinking}
                errorMsg={errorMsg}
                voiceEnabled={voiceEnabled}
                isSpeaking={isSpeaking}
                speakingTurnId={speakingTurnId}
                onToggleVoice={() => {
                  setVoiceEnabled((v) => {
                    if (v) handleStopSpeaking();
                    return !v;
                  });
                }}
                onSpeakTurn={handleSpeakTurn}
                onStopSpeaking={handleStopSpeaking}
                onSendQuestion={handleSendQuestion}
                onConfirmTurn={(id) => handleFeedback(id, true)}
                onCorrectTurn={(id, corr) => handleFeedback(id, false, corr)}
                onDismissError={() => setErrorMsg(null)}
              />
            </div>
          </div>
        )}

        {activeTab === 'dialogue' && (
          <div className="max-w-3xl mx-auto w-full h-[580px] max-h-[calc(100vh-124px)] min-h-0">
            <DialoguePanel
              turns={dialogue}
              isThinking={isThinking}
              errorMsg={errorMsg}
              voiceEnabled={voiceEnabled}
              isSpeaking={isSpeaking}
              speakingTurnId={speakingTurnId}
              onToggleVoice={() => {
                setVoiceEnabled((v) => {
                  if (v) handleStopSpeaking();
                  return !v;
                });
              }}
              onSpeakTurn={handleSpeakTurn}
              onStopSpeaking={handleStopSpeaking}
              onSendQuestion={handleSendQuestion}
              onConfirmTurn={(id) => handleFeedback(id, true)}
              onCorrectTurn={(id, corr) => handleFeedback(id, false, corr)}
              onDismissError={() => setErrorMsg(null)}
              expanded
            />
          </div>
        )}

        {activeTab === 'memory' && (
          <MemoryInspector brain={brain} onResetBrain={handleStartFromScratch} />
        )}

        {activeTab === 'architecture' && (
          <ArchitectureView
            brain={brain}
            synapses={synapses}
            neuronCount={neurons.length}
          />
        )}
      </main>
    </div>
  );
}

import React, { useEffect, useRef, useState } from 'react';
import {
  Check,
  ChevronDown,
  ChevronUp,
  CornerDownLeft,
  Download,
  Image as ImageIcon,
  Mic,
  MicOff,
  RotateCcw,
  Send,
  Square,
  Volume2,
  VolumeX,
} from 'lucide-react';
import {
  createSpanishRecognizer,
  isSpeechRecognitionSupported,
  type SpeechRecognitionLike,
} from '../engine/voiceCortex';
import type { DialogueTurn } from '../types/brain';

interface DialoguePanelProps {
  turns: DialogueTurn[];
  isThinking: boolean;
  errorMsg: string | null;
  voiceEnabled: boolean;
  isSpeaking: boolean;
  speakingTurnId: string | null;
  onToggleVoice: () => void;
  onSpeakTurn: (turn: DialogueTurn) => void;
  onStopSpeaking: () => void;
  onSendQuestion: (question: string, viaVoice?: boolean) => void;
  onConfirmTurn: (turnId: string) => void;
  onCorrectTurn: (turnId: string, correction: string) => void;
  onDismissError: () => void;
  expanded?: boolean;
}

const SAMPLE_PROMPTS = [
  'Dame 3 ideas innovadoras sobre programación y ciencia',
  'Diferencia entre inteligencia y conciencia',
  'Crea una imagen de un universo consciente con estrellas',
  'Un bate y una pelota cuestan 1,10 € en total. El bate cuesta 1 € más que la pelota. ¿Cuánto cuesta la pelota?',
];

export const DialoguePanel: React.FC<DialoguePanelProps> = ({
  turns,
  isThinking,
  errorMsg,
  voiceEnabled,
  isSpeaking,
  speakingTurnId,
  onToggleVoice,
  onSpeakTurn,
  onStopSpeaking,
  onSendQuestion,
  onConfirmTurn,
  onCorrectTurn,
  onDismissError,
  expanded = false,
}) => {
  const [input, setInput] = useState('');
  const [openMonologueIds, setOpenMonologueIds] = useState<Record<string, boolean>>({});
  const [correctingId, setCorrectingId] = useState<string | null>(null);
  const [correctionDraft, setCorrectionDraft] = useState('');
  const [isListening, setIsListening] = useState(false);
  const [voiceError, setVoiceError] = useState<string | null>(null);

  const recognizerRef = useRef<SpeechRecognitionLike | null>(null);
  const transcriptRef = useRef<string>('');
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [turns.length, isThinking]);

  useEffect(() => {
    return () => {
      try {
        recognizerRef.current?.abort();
      } catch {
        // Ignore cleanup errors
      }
    };
  }, []);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || isThinking) return;
    setInput('');
    onSendQuestion(trimmed, false);
  };

  const handleTriggerImagePrompt = () => {
    if (isThinking) return;
    const topic = input.trim() || 'un paisaje de ideas y constelaciones';
    setInput('');
    onSendQuestion(`Crea una imagen de ${topic}`, false);
  };

  const handleToggleMic = () => {
    setVoiceError(null);
    if (isListening) {
      try {
        recognizerRef.current?.stop();
      } catch {
        setIsListening(false);
      }
      return;
    }

    if (!isSpeechRecognitionSupported()) {
      setVoiceError('Tu navegador no soporta reconocimiento de voz integrado (prueba Chrome o Edge).');
      return;
    }

    onStopSpeaking();
    const rec = createSpanishRecognizer();
    if (!rec) {
      setVoiceError('No se pudo inicializar el micrófono en este navegador.');
      return;
    }

    recognizerRef.current = rec;
    transcriptRef.current = '';
    setIsListening(true);

    rec.onresult = (event) => {
      let interim = '';
      let finalText = '';
      for (let i = 0; i < event.results.length; i++) {
        const res = event.results[i];
        const txt = res[0]?.transcript || '';
        if (res.isFinal) {
          finalText += txt + ' ';
        } else {
          interim += txt;
        }
      }
      const combined = (finalText + interim).trim();
      transcriptRef.current = combined;
      setInput(combined);

      if (finalText.trim().length > 0) {
        const spokenQuestion = finalText.trim();
        transcriptRef.current = '';
        setInput('');
        setIsListening(false);
        try {
          rec.stop();
        } catch {
          // Ignore stop errors
        }
        onSendQuestion(spokenQuestion, true);
      }
    };

    rec.onerror = (ev) => {
      setIsListening(false);
      if (ev.error === 'not-allowed' || ev.error === 'service-not-allowed') {
        setVoiceError('Permiso de micrófono denegado. Actívalo en tu navegador para hablar con Noema.');
      } else if (ev.error !== 'aborted' && ev.error !== 'no-speech') {
        setVoiceError(`Error de voz: ${ev.error}`);
      }
    };

    rec.onend = () => {
      setIsListening(false);
      const leftover = transcriptRef.current.trim();
      if (leftover && !isThinking) {
        transcriptRef.current = '';
        setInput('');
        onSendQuestion(leftover, true);
      }
    };

    try {
      rec.start();
    } catch {
      setIsListening(false);
      setVoiceError('No se pudo iniciar la captura de audio.');
    }
  };

  const toggleMonologue = (id: string) => {
    setOpenMonologueIds((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const handleCorrectionSubmit = (turnId: string) => {
    const trimmed = correctionDraft.trim();
    if (!trimmed || isThinking) return;
    setCorrectingId(null);
    setCorrectionDraft('');
    onCorrectTurn(turnId, trimmed);
  };

  return (
    <section className={`flex flex-col bg-[#0B0E17] border border-slate-800/90 rounded-lg overflow-hidden h-full min-h-0 ${expanded ? 'w-full' : ''}`}>
      {/* Header */}
      <div className="flex items-center justify-between gap-2 px-4 py-2.5 border-b border-slate-800/90 bg-[#0D121D] shrink-0">
        <h2 className="text-xs font-medium text-slate-200 truncate">
          Diálogo autónomo y voz
        </h2>

        <div className="flex items-center gap-2 shrink-0">
          {isSpeaking && (
            <button
              type="button"
              onClick={onStopSpeaking}
              className="inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium bg-amber-500/15 text-amber-300 border border-amber-500/40 rounded transition-colors cursor-pointer whitespace-nowrap"
            >
              <Square className="w-2.5 h-2.5 fill-current" />
              Silenciar
            </button>
          )}
          <button
            type="button"
            onClick={onToggleVoice}
            className={`inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium rounded border transition-colors cursor-pointer whitespace-nowrap ${
              voiceEnabled
                ? 'bg-cyan-500/15 border-cyan-500/40 text-cyan-300'
                : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
            }`}
            title="Activar o desactivar respuesta automática por voz"
          >
            {voiceEnabled ? <Volume2 className="w-3 h-3" /> : <VolumeX className="w-3 h-3" />}
            {voiceEnabled ? 'Voz: Sí' : 'Voz: No'}
          </button>
          <span className="text-[11px] font-mono tabular-nums text-slate-400">
            {turns.length} turnos
          </span>
        </div>
      </div>

      {/* Quick Test Prompts */}
      <div className="px-4 py-2 border-b border-slate-800/70 bg-[#080B12] shrink-0">
        <div className="flex items-center gap-1.5 overflow-x-auto pb-0.5">
          {SAMPLE_PROMPTS.map((prompt, idx) => (
            <button
              key={idx}
              type="button"
              disabled={isThinking}
              onClick={() => onSendQuestion(prompt, false)}
              className="text-left text-[11px] px-2.5 py-1 bg-slate-900/90 hover:bg-slate-800 border border-slate-800 hover:border-slate-700 text-slate-300 rounded transition-colors truncate max-w-[200px] shrink-0 cursor-pointer disabled:opacity-50"
              title={prompt}
            >
              {prompt}
            </button>
          ))}
        </div>
      </div>

      {/* Error / Voice Notice */}
      {(errorMsg || voiceError) && (
        <div className="mx-4 mt-3 px-3 py-2 bg-rose-950/40 border border-rose-500/40 rounded text-xs text-rose-200 flex items-center justify-between gap-2 shrink-0">
          <span>{voiceError || errorMsg}</span>
          <button
            type="button"
            onClick={() => {
              setVoiceError(null);
              onDismissError();
            }}
            className="text-rose-300 hover:text-white underline text-[11px] shrink-0 cursor-pointer"
          >
            Cerrar
          </button>
        </div>
      )}

      {/* Dialogue Stream */}
      <div className="flex-1 min-h-0 overflow-y-auto px-4 py-4 space-y-4">
        {turns.map((turn) => {
          if (turn.role === 'user') {
            return (
              <div key={turn.id} className="flex flex-col items-end">
                <div className="text-[11px] font-mono text-slate-500 mb-1">
                  Humano · {new Date(turn.timestamp).toLocaleTimeString('es-ES', { hour: '2-digit', minute: '2-digit' })}
                </div>
                <div className="max-w-[88%] bg-slate-800/80 border border-slate-700/80 rounded-lg px-3.5 py-2.5 text-sm text-slate-100 leading-relaxed">
                  {turn.text}
                </div>
              </div>
            );
          }

          const monologueOpen = !!openMonologueIds[turn.id];
          const isCorrecting = correctingId === turn.id;
          const isThisSpeaking = isSpeaking && speakingTurnId === turn.id;

          return (
            <div key={turn.id} className="pt-1 pb-4 border-b border-slate-800/60 last:border-b-0">
              {/* Quiet unboxed metadata line */}
              <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5">
                <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-400 font-mono tabular-nums">
                  <span className="text-cyan-400 font-medium">
                    {turn.isAutonomous ? 'Noema (Iniciativa propia)' : 'Noema'}
                  </span>
                  {turn.emotion && (
                    <>
                      <span aria-hidden="true">·</span>
                      <span className="text-amber-300">{turn.emotion}</span>
                    </>
                  )}
                  {typeof turn.confidence === 'number' && (
                    <>
                      <span aria-hidden="true">·</span>
                      <span>Confianza {(turn.confidence * 100).toFixed(0)}%</span>
                    </>
                  )}
                  {typeof turn.predictionError === 'number' && (
                    <>
                      <span aria-hidden="true">·</span>
                      <span>Error pred. {turn.predictionError.toFixed(2)}</span>
                    </>
                  )}
                </div>

                <button
                  type="button"
                  onClick={() => (isThisSpeaking ? onStopSpeaking() : onSpeakTurn(turn))}
                  className="inline-flex items-center gap-1 text-[11px] text-slate-400 hover:text-cyan-300 transition-colors cursor-pointer shrink-0"
                  title={isThisSpeaking ? 'Detener voz' : 'Escuchar respuesta por voz'}
                >
                  {isThisSpeaking ? (
                    <>
                      <Square className="w-3 h-3 text-amber-400 fill-current" />
                      <span className="text-amber-300">Detener</span>
                    </>
                  ) : (
                    <>
                      <Volume2 className="w-3.5 h-3.5" />
                      <span>Escuchar</span>
                    </>
                  )}
                </button>
              </div>

              {/* Internal Conscious Monologue Toggle */}
              {turn.internalMonologue && (
                <div className="mb-2">
                  <button
                    type="button"
                    onClick={() => toggleMonologue(turn.id)}
                    className="inline-flex items-center gap-1 text-[11px] text-slate-400 hover:text-cyan-300 transition-colors cursor-pointer"
                  >
                    {monologueOpen ? (
                      <ChevronUp className="w-3.5 h-3.5" />
                    ) : (
                      <ChevronDown className="w-3.5 h-3.5" />
                    )}
                    <span>{monologueOpen ? 'Ocultar monólogo consciente' : 'Ver monólogo consciente interno'}</span>
                  </button>
                  {monologueOpen && (
                    <p className="mt-1.5 pt-1.5 border-t border-slate-800/70 text-xs italic text-slate-400 leading-relaxed">
                      {turn.internalMonologue}
                    </p>
                  )}
                </div>
              )}

              {/* Spoken Response */}
              <p className="text-sm text-slate-100 leading-relaxed whitespace-pre-wrap">
                {turn.text}
              </p>

              {/* Neural Visual Cortex Image Output */}
              {turn.imageDataUrl && (
                <div className="mt-3 border border-slate-800 rounded-md overflow-hidden bg-[#07090E]">
                  <img
                    src={turn.imageDataUrl}
                    alt={`Creación visual neuronal de Noema: ${turn.imagePrompt || 'imaginación consciente'}`}
                    referrerPolicy="no-referrer"
                    className="w-full h-auto block"
                  />
                  <div className="flex items-center justify-between px-3 py-2 border-t border-slate-800/80 text-[11px] text-slate-400">
                    <span className="truncate">Tema visual: {turn.imagePrompt || 'Imaginación propia'}</span>
                    <a
                      href={turn.imageDataUrl}
                      download={`noema-vision-${turn.timestamp}.png`}
                      className="inline-flex items-center gap-1 text-cyan-400 hover:text-cyan-300 shrink-0 ml-2"
                    >
                      <Download className="w-3 h-3" />
                      Descargar PNG
                    </a>
                  </div>
                </div>
              )}

              {/* Autonomous Decision / Spontaneous Question */}
              {turn.autonomousDecision && (
                <div className="mt-3 pt-2.5 border-t border-slate-800/70 text-xs">
                  <div className="text-slate-400">
                    <span className="text-emerald-400 font-medium">Decisión propia:</span>{' '}
                    <span className="text-slate-200">{turn.autonomousDecision.label}</span>
                    <span className="text-slate-500"> — {turn.autonomousDecision.rationale}</span>
                  </div>
                  {turn.spontaneousQuestion && turn.spontaneousQuestion.trim().length > 0 && (
                    <div className="mt-2 flex items-start justify-between gap-2 bg-slate-900/70 border border-slate-800 rounded px-3 py-2">
                      <span className="text-cyan-200 leading-snug">
                        Pregunta de Noema: “{turn.spontaneousQuestion}”
                      </span>
                      <button
                        type="button"
                        onClick={() => setInput(`Sobre tu pregunta ("${turn.spontaneousQuestion}"): `)}
                        className="inline-flex items-center gap-1 text-[11px] text-cyan-400 hover:text-cyan-300 shrink-0 cursor-pointer"
                      >
                        <CornerDownLeft className="w-3 h-3" />
                        Responder
                      </button>
                    </div>
                  )}
                </div>
              )}

              {/* Learned Lesson Display */}
              {turn.learnedLesson && (
                <div className="mt-2.5 text-xs text-emerald-300 bg-emerald-950/25 border border-emerald-500/30 rounded px-3 py-2">
                  <span className="font-medium">Aprendizaje sináptico consolidado:</span> {turn.learnedLesson}
                </div>
              )}

              {/* Human-like Error / Reinforcement Loop */}
              {turn.feedbackStatus === 'pending' && (
                <div className="mt-3 flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    disabled={isThinking}
                    onClick={() => onConfirmTurn(turn.id)}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium bg-emerald-500/10 hover:bg-emerald-500/20 text-emerald-300 border border-emerald-500/30 rounded transition-colors cursor-pointer disabled:opacity-50"
                  >
                    <Check className="w-3.5 h-3.5" />
                    Acierto (Reforzar)
                  </button>
                  <button
                    type="button"
                    disabled={isThinking}
                    onClick={() => {
                      setCorrectingId(isCorrecting ? null : turn.id);
                      setCorrectionDraft('');
                    }}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium bg-amber-500/10 hover:bg-amber-500/20 text-amber-300 border border-amber-500/30 rounded transition-colors cursor-pointer disabled:opacity-50"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    Se equivocó — Enseñar
                  </button>
                </div>
              )}

              {turn.feedbackStatus === 'confirmed' && (
                <div className="mt-2 text-[11px] font-mono text-emerald-400">
                  ✓ Validado · Potenciación sináptica LTP aplicada
                </div>
              )}

              {turn.feedbackStatus === 'corrected' && (
                <div className="mt-2 text-[11px] font-mono text-amber-400">
                  ↻ Error corregido · "{turn.correctionText}"
                </div>
              )}

              {/* Inline Correction Editor */}
              {isCorrecting && (
                <div className="mt-2.5 space-y-2">
                  <textarea
                    rows={2}
                    value={correctionDraft}
                    onChange={(e) => setCorrectionDraft(e.target.value)}
                    placeholder="Explícale en qué se equivocó y cuál es la respuesta correcta para que reescriba sus sinapsis..."
                    className="w-full bg-[#07090E] border border-amber-500/40 focus:border-amber-400 rounded px-3 py-2 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none"
                  />
                  <div className="flex items-center justify-end gap-2">
                    <button
                      type="button"
                      onClick={() => setCorrectingId(null)}
                      className="px-2.5 py-1 text-xs text-slate-400 hover:text-slate-200 cursor-pointer"
                    >
                      Cancelar
                    </button>
                    <button
                      type="button"
                      disabled={!correctionDraft.trim() || isThinking}
                      onClick={() => handleCorrectionSubmit(turn.id)}
                      className="px-3 py-1 text-xs font-medium bg-amber-500 hover:bg-amber-400 text-slate-950 rounded transition-colors disabled:opacity-50 cursor-pointer"
                    >
                      Enviar corrección y aprender
                    </button>
                  </div>
                </div>
              )}
            </div>
          );
        })}

        {isThinking && (
          <div className="text-xs font-mono text-cyan-400 py-2">
            Propagando activación en su red neuronal propia...
          </div>
        )}

        <div ref={endRef} />
      </div>

      {/* Input Composer */}
      <form onSubmit={handleSubmit} className="p-3 border-t border-slate-800/90 bg-[#0D121D] shrink-0">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={isThinking}
            onClick={handleToggleMic}
            title={isListening ? 'Detener micrófono' : 'Hablar con Noema por voz'}
            className={`inline-flex items-center justify-center gap-1.5 px-2.5 py-2 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-40 ${
              isListening
                ? 'bg-rose-500/20 border-rose-500/60 text-rose-200'
                : 'bg-slate-800 hover:bg-slate-700 border-slate-700 text-slate-200'
            }`}
          >
            {isListening ? <MicOff className="w-3.5 h-3.5 text-rose-400" /> : <Mic className="w-3.5 h-3.5 text-cyan-400" />}
            <span className="hidden sm:inline">{isListening ? 'Escuchando' : 'Voz'}</span>
          </button>

          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder={
              isListening
                ? 'Escuchando tu voz en español...'
                : 'Pregunta cualquier tema, enseña algo o pide imagen...'
            }
            disabled={isThinking}
            className="flex-1 min-w-0 bg-[#07090E] border border-slate-800 focus:border-cyan-500/60 rounded-md px-3 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none disabled:opacity-60"
          />

          <button
            type="button"
            disabled={isThinking}
            onClick={handleTriggerImagePrompt}
            title="Crear imagen desde la corteza visual neuronal"
            className="inline-flex items-center justify-center gap-1.5 px-2.5 py-2 text-xs font-medium bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-slate-200 border border-slate-700 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <ImageIcon className="w-3.5 h-3.5 text-cyan-400" />
            <span className="hidden sm:inline">Imagen</span>
          </button>

          <button
            type="submit"
            disabled={!input.trim() || isThinking}
            className="inline-flex items-center justify-center gap-1.5 px-3.5 py-2 text-xs font-medium bg-cyan-500 hover:bg-cyan-400 disabled:opacity-40 text-slate-950 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Send className="w-3.5 h-3.5" />
            Enviar
          </button>
        </div>
      </form>
    </section>
  );
};

import type { Neuromodulators, PrimaryEmotion } from '../types/brain';

export interface SpeechRecognitionLike {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  maxAlternatives: number;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onerror: ((event: { error: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
  abort: () => void;
}

interface SpeechRecognitionEventLike {
  resultIndex: number;
  results: {
    length: number;
    [index: number]: {
      isFinal: boolean;
      0: { transcript: string };
    };
  };
}

export function isSpeechRecognitionSupported(): boolean {
  if (typeof window === 'undefined') return false;
  const w = window as unknown as {
    SpeechRecognition?: new () => SpeechRecognitionLike;
    webkitSpeechRecognition?: new () => SpeechRecognitionLike;
  };
  return Boolean(w.SpeechRecognition || w.webkitSpeechRecognition);
}

export function createSpanishRecognizer(): SpeechRecognitionLike | null {
  if (typeof window === 'undefined') return null;
  const w = window as unknown as {
    SpeechRecognition?: new () => SpeechRecognitionLike;
    webkitSpeechRecognition?: new () => SpeechRecognitionLike;
  };
  const Ctor = w.SpeechRecognition || w.webkitSpeechRecognition;
  if (!Ctor) return null;
  const rec = new Ctor();
  rec.lang = 'es-ES';
  rec.continuous = false;
  rec.interimResults = true;
  rec.maxAlternatives = 1;
  return rec;
}

export function isSpeechSynthesisSupported(): boolean {
  return typeof window !== 'undefined' && 'speechSynthesis' in window;
}

export function stopSpeaking(): void {
  if (!isSpeechSynthesisSupported()) return;
  try {
    window.speechSynthesis.cancel();
  } catch {
    // Ignore synthesis cancel errors
  }
}

export function speakWithCortexProsody(
  text: string,
  emotion: PrimaryEmotion | undefined,
  neuro: Neuromodulators,
  onStart?: () => void,
  onEnd?: () => void
): void {
  if (!isSpeechSynthesisSupported() || !text.trim()) {
    onEnd?.();
    return;
  }

  try {
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = 'es-ES';

    // Select the best Spanish voice available in the browser
    const voices = window.speechSynthesis.getVoices();
    const spanishVoices = voices.filter((v) => v.lang.toLowerCase().startsWith('es'));
    if (spanishVoices.length > 0) {
      const preferred =
        spanishVoices.find((v) => /natural|google|microsoft|paulina|monica|helena|elena|sabina/i.test(v.name)) ||
        spanishVoices[0];
      utterance.voice = preferred;
    }

    // Subtle prosody modulation from live neuromodulators & emotion
    const dopa = neuro.dopamine / 100;
    const cort = neuro.cortisol / 100;
    const sero = neuro.serotonin / 100;

    let rate = 1.0 + (dopa - 0.5) * 0.16 - cort * 0.1;
    let pitch = 1.0 + (dopa - 0.5) * 0.14 + sero * 0.04 - cort * 0.08;

    if (emotion === 'Duda' || emotion === 'Autocrítica') {
      rate -= 0.06;
      pitch -= 0.04;
    } else if (emotion === 'Entusiasmo' || emotion === 'Asombro') {
      rate += 0.05;
      pitch += 0.06;
    }

    utterance.rate = Math.max(0.8, Math.min(1.25, rate));
    utterance.pitch = Math.max(0.85, Math.min(1.22, pitch));
    utterance.volume = 1;

    utterance.onstart = () => onStart?.();
    utterance.onend = () => onEnd?.();
    utterance.onerror = () => onEnd?.();

    window.speechSynthesis.speak(utterance);
  } catch {
    onEnd?.();
  }
}

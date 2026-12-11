import React, { useState } from 'react';
import { BookOpen, RotateCcw, Sparkles, Zap } from 'lucide-react';
import type { BrainCortexState } from '../types/brain';

interface LimbicPanelProps {
  brain: BrainCortexState;
  autonomousEnabled: boolean;
  isBusy: boolean;
  onToggleAutonomous: () => void;
  onTriggerAutonomous: () => void;
  onPlasticityChange: (value: number) => void;
  onFallibilityChange: (value: number) => void;
  onStartFromScratch: () => void;
  onFastTrain: (customText?: string) => void;
}

const NEURO_META: Array<{
  key: keyof BrainCortexState['neuromodulators'];
  label: string;
  role: string;
  barColor: string;
}> = [
  { key: 'dopamine', label: 'Dopamina', role: 'Recompensa y curiosidad', barColor: 'bg-amber-400' },
  { key: 'serotonin', label: 'Serotonina', role: 'Estabilidad y serenidad', barColor: 'bg-cyan-400' },
  { key: 'noradrenaline', label: 'Noradrenalina', role: 'Alerta y sorpresa', barColor: 'bg-sky-400' },
  { key: 'cortisol', label: 'Cortisol', role: 'Tensión por incertidumbre', barColor: 'bg-rose-400' },
  { key: 'oxytocin', label: 'Oxitocina', role: 'Empatía y vínculo', barColor: 'bg-emerald-400' },
];

export const LimbicPanel: React.FC<LimbicPanelProps> = ({
  brain,
  autonomousEnabled,
  isBusy,
  onToggleAutonomous,
  onTriggerAutonomous,
  onPlasticityChange,
  onFallibilityChange,
  onStartFromScratch,
  onFastTrain,
}) => {
  const [showCustomTrain, setShowCustomTrain] = useState(false);
  const [customCorpus, setCustomCorpus] = useState('');

  const emotionTone =
    brain.primaryEmotion === 'Frustración' || brain.primaryEmotion === 'Inquietud'
      ? 'text-rose-400'
      : brain.primaryEmotion === 'Duda' || brain.primaryEmotion === 'Autocrítica'
      ? 'text-amber-400'
      : 'text-cyan-400';

  return (
    <aside className="flex flex-col gap-5 bg-[#0B0E17] border border-slate-800/90 rounded-lg p-4 h-full overflow-y-auto">
      {/* Emotional & Consciousness Summary */}
      <div>
        <div className="text-xs font-medium text-slate-400">Estado límbico actual</div>
        <div className="mt-1.5 flex items-baseline justify-between gap-2">
          <span className={`text-2xl font-semibold tracking-tight ${emotionTone}`}>
            {brain.primaryEmotion}
          </span>
          <span className="text-xs font-mono tabular-nums text-slate-400">
            Madurez {brain.maturity.toFixed(0)}%
          </span>
        </div>
        <div className="mt-2 flex flex-wrap items-center gap-2 text-xs text-slate-400 font-mono tabular-nums">
          <span>Conceptos {brain.concepts.length}</span>
          <span aria-hidden="true">·</span>
          <span>Analogías {brain.autoLinksDiscovered ?? 0}</span>
          <span aria-hidden="true">·</span>
          <span>Evoluciones {brain.evolutionCycles ?? 0}</span>
          <span aria-hidden="true">·</span>
          <span>Aciertos {brain.totalCorrect}</span>
          <span aria-hidden="true">·</span>
          <span>Errores {brain.totalMistakes}</span>
        </div>
      </div>

      <hr className="border-slate-800/80" />

      {/* Local Training Mode: From Scratch vs Fast Train */}
      <div>
        <div className="flex items-center justify-between mb-2">
          <h2 className="text-xs font-medium text-slate-300">Entrenamiento neuronal propio</h2>
          <span className="text-[11px] font-mono text-emerald-400">Sin API</span>
        </div>
        <div className="grid grid-cols-2 gap-2">
          <button
            type="button"
            disabled={isBusy}
            onClick={onStartFromScratch}
            className="inline-flex items-center justify-center gap-1.5 px-2.5 py-2 text-xs font-medium bg-slate-900 hover:bg-slate-800 border border-slate-700 text-slate-200 rounded-md transition-colors whitespace-nowrap cursor-pointer disabled:opacity-50"
            title="Borra recuerdos y empieza con la mente en blanco"
          >
            <RotateCcw className="w-3.5 h-3.5 text-slate-400" />
            Desde cero
          </button>
          <button
            type="button"
            disabled={isBusy}
            onClick={() => onFastTrain()}
            className="inline-flex items-center justify-center gap-1.5 px-2.5 py-2 text-xs font-medium bg-cyan-500/15 hover:bg-cyan-500/25 border border-cyan-500/40 text-cyan-300 rounded-md transition-colors whitespace-nowrap cursor-pointer disabled:opacity-50"
            title="Entrena instantáneamente su red conceptual local"
          >
            <Zap className="w-3.5 h-3.5 text-cyan-400" />
            Aprender al toque
          </button>
        </div>

        <button
          type="button"
          onClick={() => setShowCustomTrain((v) => !v)}
          className="mt-2 w-full inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 text-[11px] font-medium text-slate-300 hover:text-cyan-300 bg-slate-900/60 border border-slate-800 rounded transition-colors cursor-pointer"
        >
          <BookOpen className="w-3.5 h-3.5" />
          {showCustomTrain ? 'Ocultar inyección de texto' : 'Enseñar texto o apuntes propios'}
        </button>

        {showCustomTrain && (
          <div className="mt-2 space-y-2">
            <textarea
              rows={3}
              value={customCorpus}
              onChange={(e) => setCustomCorpus(e.target.value)}
              placeholder="Pega cualquier texto, definiciones o conocimientos (ej. 'La fotosíntesis es el proceso donde las plantas transforman luz en energía...')."
              className="w-full bg-[#07090E] border border-slate-700 focus:border-cyan-500 rounded px-2.5 py-2 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none"
            />
            <button
              type="button"
              disabled={!customCorpus.trim()}
              onClick={() => {
                onFastTrain(customCorpus);
                setCustomCorpus('');
                setShowCustomTrain(false);
              }}
              className="w-full py-1.5 text-xs font-medium bg-cyan-500 hover:bg-cyan-400 disabled:opacity-40 text-slate-950 rounded transition-colors cursor-pointer"
            >
              Absorber en sinapsis ahora
            </button>
          </div>
        )}
      </div>

      <hr className="border-slate-800/80" />

      {/* Neuromodulators */}
      <div>
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-xs font-medium text-slate-300">Neuromoduladores</h2>
          <span className="text-[11px] font-mono text-slate-500">0–100 nM</span>
        </div>

        <div className="space-y-3">
          {NEURO_META.map((item) => {
            const val = brain.neuromodulators[item.key];
            return (
              <div key={item.key}>
                <div className="flex items-baseline justify-between text-xs mb-1">
                  <span className="text-slate-200 font-medium">{item.label}</span>
                  <span className="font-mono tabular-nums text-slate-300">{val}</span>
                </div>
                <div className="h-1.5 w-full bg-slate-800/90 rounded-sm overflow-hidden">
                  <div
                    className={`h-full ${item.barColor} transition-[width] duration-300`}
                    style={{ width: `${val}%` }}
                  />
                </div>
                <div className="text-[11px] text-slate-500 mt-0.5">{item.role}</div>
              </div>
            );
          })}
        </div>
      </div>

      <hr className="border-slate-800/80" />

      {/* Autonomous Decision / Free Will */}
      <div>
        <div className="flex items-center justify-between mb-1.5">
          <h2 className="text-xs font-medium text-slate-300">Decisión autónoma</h2>
          <span className="text-[11px] font-mono text-emerald-400">Voluntad activa</span>
        </div>
        <div className="text-sm font-medium text-slate-100 leading-snug">
          {brain.activeDrive.label}
        </div>
        <p className="text-xs text-slate-400 mt-1 leading-relaxed">
          {brain.activeDrive.rationale}
        </p>

        <div className="mt-3 flex items-center gap-2">
          <button
            type="button"
            disabled={isBusy}
            onClick={onTriggerAutonomous}
            className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-slate-100 border border-slate-700 rounded-md transition-colors whitespace-nowrap cursor-pointer"
          >
            <Zap className="w-3.5 h-3.5 text-amber-400" />
            Impulso propio
          </button>
          <button
            type="button"
            onClick={onToggleAutonomous}
            className={`px-3 py-2 text-xs font-medium rounded-md border transition-colors whitespace-nowrap cursor-pointer ${
              autonomousEnabled
                ? 'bg-cyan-500/15 border-cyan-500/40 text-cyan-300'
                : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
            }`}
          >
            {autonomousEnabled ? 'Auto: Sí' : 'Auto: No'}
          </button>
        </div>
      </div>

      <hr className="border-slate-800/80" />

      {/* Neurobiological Calibration Parameters */}
      <div className="space-y-4">
        <h2 className="text-xs font-medium text-slate-300">Calibración sináptica</h2>

        <div>
          <div className="flex items-center justify-between text-xs mb-1">
            <label htmlFor="plasticity-slider" className="text-slate-300">
              Plasticidad Hebbiana (STDP)
            </label>
            <span className="font-mono tabular-nums text-cyan-400">
              {brain.plasticityRate.toFixed(2)}
            </span>
          </div>
          <input
            id="plasticity-slider"
            type="range"
            min="0.1"
            max="1"
            step="0.05"
            value={brain.plasticityRate}
            onChange={(e) => onPlasticityChange(parseFloat(e.target.value))}
            className="w-full accent-cyan-400 cursor-pointer"
          />
        </div>

        <div>
          <div className="flex items-center justify-between text-xs mb-1">
            <label htmlFor="fallibility-slider" className="text-slate-300">
              Falibilidad intuitiva
            </label>
            <span className="font-mono tabular-nums text-amber-400">
              {(brain.epistemicFallibility * 100).toFixed(0)}%
            </span>
          </div>
          <input
            id="fallibility-slider"
            type="range"
            min="0.05"
            max="0.95"
            step="0.05"
            value={brain.epistemicFallibility}
            onChange={(e) => onFallibilityChange(parseFloat(e.target.value))}
            className="w-full accent-amber-400 cursor-pointer"
          />
          <div className="text-[11px] text-slate-500 mt-0.5 flex items-start gap-1">
            <Sparkles className="w-3 h-3 text-amber-400 shrink-0 mt-0.5" />
            <span>Alta falibilidad permite que intuya y cometa errores humanos corregibles.</span>
          </div>
        </div>
      </div>
    </aside>
  );
};

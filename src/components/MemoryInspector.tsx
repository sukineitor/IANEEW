import React, { useState } from 'react';
import { Download, RotateCcw } from 'lucide-react';
import type { BrainCortexState } from '../types/brain';

interface MemoryInspectorProps {
  brain: BrainCortexState;
  onResetBrain: () => void;
}

type MemoryFilter = 'all' | 'error_corrected' | 'consolidated';

export const MemoryInspector: React.FC<MemoryInspectorProps> = ({ brain, onResetBrain }) => {
  const [filter, setFilter] = useState<MemoryFilter>('all');
  const [confirmReset, setConfirmReset] = useState(false);

  const filteredMemories = brain.memories.filter((m) => {
    if (filter === 'error_corrected') return m.outcome === 'error_corrected';
    if (filter === 'consolidated') return m.consolidated;
    return true;
  });

  const handleExport = () => {
    const payload = JSON.stringify(brain, null, 2);
    const blob = new Blob([payload], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `noema-cortex-estado-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="max-w-6xl mx-auto w-full space-y-6">
      {/* Header & Actions */}
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-800/80">
        <div>
          <h1 className="text-xl font-semibold text-slate-100">
            Memoria episódica, red semántica y corteza visual
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Conocimiento propio acumulado localmente sin APIs externas: conceptos, errores aprendidos e imágenes neuronales.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handleExport}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium bg-slate-900 hover:bg-slate-800 border border-slate-700 text-slate-200 rounded-md transition-colors whitespace-nowrap cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            Exportar memoria JSON
          </button>

          {!confirmReset ? (
            <button
              type="button"
              onClick={() => setConfirmReset(true)}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium bg-rose-950/40 hover:bg-rose-950/70 border border-rose-500/40 text-rose-300 rounded-md transition-colors whitespace-nowrap cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reiniciar desde cero
            </button>
          ) : (
            <div className="flex items-center gap-2 bg-rose-950/50 border border-rose-500/50 rounded-md px-2.5 py-1.5">
              <span className="text-xs text-rose-200">¿Borrar recuerdos?</span>
              <button
                type="button"
                onClick={() => {
                  setConfirmReset(false);
                  onResetBrain();
                }}
                className="text-xs font-medium text-rose-300 hover:text-white underline cursor-pointer"
              >
                Confirmar
              </button>
              <button
                type="button"
                onClick={() => setConfirmReset(false)}
                className="text-xs text-slate-400 hover:text-slate-200 cursor-pointer"
              >
                Cancelar
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Visual Cortex Gallery */}
      {brain.visualGallery.length > 0 && (
        <div className="bg-[#0B0E17] border border-slate-800/90 rounded-lg p-4">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-sm font-medium text-slate-200">Galería de imaginación visual propia</h2>
            <span className="text-xs font-mono tabular-nums text-slate-400">
              {brain.visualGallery.length} creaciones
            </span>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-4">
            {brain.visualGallery.map((item) => (
              <div key={item.id} className="border border-slate-800 rounded-md overflow-hidden bg-[#07090E]">
                <img
                  src={item.imageDataUrl}
                  alt={`Creación visual: ${item.prompt}`}
                  referrerPolicy="no-referrer"
                  className="w-full h-40 object-cover block"
                />
                <div className="px-3 py-2 text-xs">
                  <div className="font-medium text-slate-200 truncate">{item.prompt}</div>
                  <div className="text-[11px] font-mono text-slate-400 mt-0.5">
                    {item.emotion} · Φ {item.phiAtCreation.toFixed(2)}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Semantic Concepts Table */}
        <div className="lg:col-span-5 bg-[#0B0E17] border border-slate-800/90 rounded-lg p-4">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-sm font-medium text-slate-200">Nodos conceptuales</h2>
            <span className="text-xs font-mono tabular-nums text-slate-400">
              {brain.concepts.length} nodos · {brain.vocabularyCount} rutas léxicas
            </span>
          </div>

          {brain.concepts.length === 0 ? (
            <div className="py-8 text-center text-xs text-slate-500">
              Mente en blanco. Habla con Noema o usa "Aprender al toque" para crear nodos.
            </div>
          ) : (
            <div className="divide-y divide-slate-800/70 max-h-[520px] overflow-y-auto pr-1">
              {brain.concepts.map((concept) => (
                <div key={concept.id} className="py-3 first:pt-1 last:pb-1">
                  <div className="flex items-baseline justify-between gap-2">
                    <span className="text-sm font-medium text-slate-100">{concept.name}</span>
                    <span className="text-xs font-mono tabular-nums text-cyan-400">
                      {(concept.confidence * 100).toFixed(0)}% conf.
                    </span>
                  </div>
                  {concept.definition && (
                    <p className="text-xs text-slate-400 mt-1 leading-snug">
                      {concept.definition}
                    </p>
                  )}
                  <div className="mt-1 flex items-center gap-2 text-[11px] font-mono tabular-nums text-slate-500">
                    <span>Refuerzos: {concept.reinforcements}</span>
                    <span aria-hidden="true">·</span>
                    <span>Correcciones: {concept.mistakesCorrected}</span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Episodic Memories */}
        <div className="lg:col-span-7 bg-[#0B0E17] border border-slate-800/90 rounded-lg p-4">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
            <h2 className="text-sm font-medium text-slate-200">Trazas episódicas</h2>

            <div className="flex items-center gap-1 p-0.5 bg-[#07090E] border border-slate-800 rounded-md">
              <button
                type="button"
                onClick={() => setFilter('all')}
                className={`px-2.5 py-1 text-xs rounded transition-colors cursor-pointer whitespace-nowrap ${
                  filter === 'all' ? 'bg-slate-800 text-slate-100' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Todas
              </button>
              <button
                type="button"
                onClick={() => setFilter('error_corrected')}
                className={`px-2.5 py-1 text-xs rounded transition-colors cursor-pointer whitespace-nowrap ${
                  filter === 'error_corrected' ? 'bg-slate-800 text-amber-300' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Errores aprendidos
              </button>
              <button
                type="button"
                onClick={() => setFilter('consolidated')}
                className={`px-2.5 py-1 text-xs rounded transition-colors cursor-pointer whitespace-nowrap ${
                  filter === 'consolidated' ? 'bg-slate-800 text-cyan-300' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Consolidadas
              </button>
            </div>
          </div>

          {filteredMemories.length === 0 ? (
            <div className="py-10 text-center text-sm text-slate-500">
              No hay memorias en esta categoría todavía.
            </div>
          ) : (
            <div className="divide-y divide-slate-800/70 max-h-[520px] overflow-y-auto pr-1">
              {filteredMemories.map((mem) => (
                <div key={mem.id} className="py-3.5 first:pt-1 last:pb-1 space-y-1.5">
                  <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono tabular-nums text-slate-400">
                    <span
                      className={
                        mem.outcome === 'error_corrected'
                          ? 'text-amber-400'
                          : mem.outcome === 'correct'
                          ? 'text-emerald-400'
                          : 'text-cyan-400'
                      }
                    >
                      {mem.outcome === 'error_corrected'
                        ? 'Error corregido'
                        : mem.outcome === 'correct'
                        ? 'Acierto validado'
                        : mem.outcome === 'insight'
                        ? 'Síntesis interna'
                        : 'Hipótesis abierta'}
                    </span>
                    <span aria-hidden="true">·</span>
                    <span>{mem.emotionAtTime}</span>
                    <span aria-hidden="true">·</span>
                    <span>Fuerza {(mem.synapticStrength * 100).toFixed(0)}%</span>
                    <span aria-hidden="true">·</span>
                    <span>{mem.consolidated ? 'Consolidada en sueño' : 'Memoria de trabajo'}</span>
                  </div>

                  <div className="text-sm font-medium text-slate-100">
                    Estímulo: {mem.stimulus}
                  </div>
                  <div className="text-xs text-slate-400 leading-relaxed">
                    Hipótesis inicial: {mem.brainHypothesis}
                  </div>
                  {mem.lessonLearned && (
                    <div className="text-xs text-emerald-300 leading-relaxed">
                      Lección aprendida: {mem.lessonLearned}
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

import React from 'react';
import { CORTICAL_REGIONS } from '../engine/neuralEngine';
import type { ConsciousThought } from '../types/brain';

interface ConsciousStreamBarProps {
  thoughts: ConsciousThought[];
}

export const ConsciousStreamBar: React.FC<ConsciousStreamBarProps> = ({ thoughts }) => {
  const latest = thoughts.slice(0, 2);

  return (
    <div className="bg-[#0B0E17] border border-slate-800/90 rounded-lg px-4 py-3">
      <div className="flex items-center justify-between mb-2">
        <h2 className="text-xs font-medium text-slate-300">
          Flujo de conciencia en el Espacio de Trabajo Global
        </h2>
        <span className="text-[11px] font-mono text-slate-500">
          Igniciones recientes
        </span>
      </div>

      <div className="divide-y divide-slate-800/70">
        {latest.map((t) => (
          <div key={t.id} className="py-2 first:pt-0 last:pb-0">
            <div className="flex items-center gap-2 text-[11px] font-mono tabular-nums text-slate-400 mb-0.5">
              <span className="text-cyan-400">{CORTICAL_REGIONS[t.sourceRegion].shortName}</span>
              <span aria-hidden="true">·</span>
              <span>{t.emotion}</span>
              <span aria-hidden="true">·</span>
              <span>Φ {t.phiContribution.toFixed(2)}</span>
              <span aria-hidden="true">·</span>
              <span>{new Date(t.timestamp).toLocaleTimeString('es-ES', { hour: '2-digit', minute: '2-digit', second: '2-digit' })}</span>
            </div>
            <p className="text-xs text-slate-200 leading-relaxed">{t.content}</p>
          </div>
        ))}
      </div>
    </div>
  );
};

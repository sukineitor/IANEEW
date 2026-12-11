import React, { useState } from 'react';
import type { BrainTelemetryPoint } from '../types/brain';

interface TelemetryStripProps {
  points: BrainTelemetryPoint[];
}

export const TelemetryStrip: React.FC<TelemetryStripProps> = ({ points }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const width = 640;
  const height = 104;
  const padX = 8;
  const padY = 10;

  const safePoints = points.length >= 2 ? points : [
    { t: 0, phi: 3.5, predictionError: 0.25, gammaPower: 0.45, dopamine: 60 },
    { t: 1, phi: 3.6, predictionError: 0.24, gammaPower: 0.48, dopamine: 62 },
  ];

  const toX = (i: number) =>
    padX + (i / (safePoints.length - 1)) * (width - padX * 2);

  const buildPath = (extractor: (p: BrainTelemetryPoint) => number, maxVal: number) =>
    safePoints
      .map((p, i) => {
        const x = toX(i);
        const norm = Math.max(0, Math.min(1, extractor(p) / maxVal));
        const y = height - padY - norm * (height - padY * 2);
        return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
      })
      .join(' ');

  const phiPath = buildPath((p) => p.phi, 10);
  const gammaPath = buildPath((p) => p.gammaPower, 1);
  const errorPath = buildPath((p) => p.predictionError, 1);

  const activePoint = hoverIdx !== null && safePoints[hoverIdx] ? safePoints[hoverIdx] : safePoints[safePoints.length - 1];

  return (
    <div className="bg-[#0B0E17] border border-slate-800/90 rounded-lg px-4 py-3">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-2">
        <div className="flex items-center gap-3 text-xs">
          <span className="font-medium text-slate-200">Oscilaciones corticales y error predictivo</span>
          <span className="text-slate-600" aria-hidden="true">·</span>
          <span className="font-mono tabular-nums text-cyan-400">
            Φ {activePoint.phi.toFixed(2)}
          </span>
          <span className="font-mono tabular-nums text-emerald-400">
            Gamma {(activePoint.gammaPower * 60 + 25).toFixed(1)} Hz
          </span>
          <span className="font-mono tabular-nums text-amber-400">
            Error {activePoint.predictionError.toFixed(2)}
          </span>
        </div>

        <div className="flex items-center gap-4 text-[11px] font-mono text-slate-400">
          <span className="flex items-center gap-1.5">
            <span className="inline-block w-3 h-0.5 bg-cyan-400" />
            Integración Φ
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block w-3 h-0.5 bg-emerald-400" />
            Ritmo Gamma
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block w-3 h-0.5 border-t border-dashed border-amber-400" />
            Error predictivo
          </span>
        </div>
      </div>

      <div className="relative w-full h-[104px]">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          preserveAspectRatio="none"
          className="w-full h-full overflow-visible"
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
            setHoverIdx(Math.round(ratio * (safePoints.length - 1)));
          }}
          onMouseLeave={() => setHoverIdx(null)}
        >
          {/* Baseline horizontal hairlines */}
          <line x1={padX} y1={height * 0.25} x2={width - padX} y2={height * 0.25} stroke="#1E293B" strokeWidth="1" />
          <line x1={padX} y1={height * 0.5} x2={width - padX} y2={height * 0.5} stroke="#1E293B" strokeWidth="1" />
          <line x1={padX} y1={height * 0.75} x2={width - padX} y2={height * 0.75} stroke="#1E293B" strokeWidth="1" />

          {/* Curves */}
          <path d={phiPath} fill="none" stroke="#06B6D4" strokeWidth="1.75" />
          <path d={gammaPath} fill="none" stroke="#34D399" strokeWidth="1.35" opacity="0.85" />
          <path d={errorPath} fill="none" stroke="#F59E0B" strokeWidth="1.5" strokeDasharray="4 3" />

          {/* Hover hairline */}
          {hoverIdx !== null && (
            <line
              x1={toX(hoverIdx)}
              y1={4}
              x2={toX(hoverIdx)}
              y2={height - 4}
              stroke="#64748B"
              strokeWidth="1"
            />
          )}
        </svg>
      </div>
    </div>
  );
};

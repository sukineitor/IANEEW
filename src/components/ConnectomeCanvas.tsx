import React, { useEffect, useRef, useState } from 'react';
import { CORTICAL_REGIONS } from '../engine/neuralEngine';
import type { CorticalRegionId, NeuronNode, SpikePulse, SynapseEdge } from '../types/brain';

export type ConnectomeLayerMode = 'full' | 'prediction_error' | 'gwt';

interface ConnectomeCanvasProps {
  neurons: NeuronNode[];
  synapses: SynapseEdge[];
  spikes: SpikePulse[];
  ignitionLevel: number;
  phiIndex: number;
  activeRegions: CorticalRegionId[];
  layerMode: ConnectomeLayerMode;
  onLayerModeChange: (mode: ConnectomeLayerMode) => void;
  onStimulateNeuron: (neuronId: string, region: CorticalRegionId) => void;
}

export const ConnectomeCanvas: React.FC<ConnectomeCanvasProps> = ({
  neurons,
  synapses,
  spikes,
  ignitionLevel,
  phiIndex,
  activeRegions,
  layerMode,
  onLayerModeChange,
  onStimulateNeuron,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [hoveredNeuron, setHoveredNeuron] = useState<NeuronNode | null>(null);
  const [cursorNorm, setCursorNorm] = useState<{ x: number; y: number } | null>(null);

  // Keep latest props in refs for smooth 60fps requestAnimationFrame rendering
  const dataRef = useRef({ neurons, synapses, spikes, ignitionLevel, activeRegions, layerMode, hoveredNeuron });
  dataRef.current = { neurons, synapses, spikes, ignitionLevel, activeRegions, layerMode, hoveredNeuron };

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    let animId = 0;

    const render = () => {
      const rect = container.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const width = Math.max(320, Math.floor(rect.width));
      const height = Math.max(320, Math.floor(rect.height));

      if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
        canvas.width = width * dpr;
        canvas.height = height * dpr;
      }

      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, width, height);

      const {
        neurons: nList,
        synapses: sList,
        spikes: spkList,
        ignitionLevel: ign,
        activeRegions: actRegs,
        layerMode: mode,
        hoveredNeuron: hov,
      } = dataRef.current;

      const now = Date.now();
      const activeRegSet = new Set(actRegs);

      // Subtle precision laboratory coordinate grid
      ctx.strokeStyle = 'rgba(30, 41, 59, 0.35)';
      ctx.lineWidth = 1;
      const step = 48;
      for (let gx = step; gx < width; gx += step) {
        ctx.beginPath();
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, height);
        ctx.stroke();
      }
      for (let gy = step; gy < height; gy += step) {
        ctx.beginPath();
        ctx.moveTo(0, gy);
        ctx.lineTo(width, gy);
        ctx.stroke();
      }

      // Central Global Workspace ignition ring
      const gwtMeta = CORTICAL_REGIONS.global_workspace;
      const gx = gwtMeta.centerX * width;
      const gy = gwtMeta.centerY * height;
      const gwtRadius = Math.min(width, height) * (0.145 + ign * 0.035);

      const gwtGrad = ctx.createRadialGradient(gx, gy, gwtRadius * 0.15, gx, gy, gwtRadius * 1.45);
      gwtGrad.addColorStop(0, `rgba(6, 182, 212, ${0.12 + ign * 0.18})`);
      gwtGrad.addColorStop(0.65, `rgba(6, 182, 212, ${0.04 + ign * 0.06})`);
      gwtGrad.addColorStop(1, 'rgba(6, 182, 212, 0)');
      ctx.fillStyle = gwtGrad;
      ctx.beginPath();
      ctx.arc(gx, gy, gwtRadius * 1.45, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = `rgba(6, 182, 212, ${0.22 + ign * 0.38})`;
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.arc(gx, gy, gwtRadius, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);

      // Region boundary halos
      (Object.keys(CORTICAL_REGIONS) as CorticalRegionId[]).forEach((rId) => {
        if (rId === 'global_workspace') return;
        const meta = CORTICAL_REGIONS[rId];
        const rx = meta.centerX * width;
        const ry = meta.centerY * height;
        const isAct = activeRegSet.has(rId);
        const rad = Math.min(width, height) * 0.14;

        ctx.strokeStyle = isAct ? `${meta.color}66` : 'rgba(51, 65, 85, 0.35)';
        ctx.lineWidth = isAct ? 1.5 : 1;
        ctx.beginPath();
        ctx.arc(rx, ry, rad, 0, Math.PI * 2);
        ctx.stroke();
      });

      const neuronById = new Map<string, NeuronNode>();
      nList.forEach((n) => neuronById.set(n.id, n));

      // Draw synapses
      for (const syn of sList) {
        const src = neuronById.get(syn.from);
        const dst = neuronById.get(syn.to);
        if (!src || !dst) continue;

        if (mode === 'gwt' && src.region !== 'global_workspace' && dst.region !== 'global_workspace') {
          continue;
        }
        if (mode === 'prediction_error' && Math.abs(syn.lastPlasticityDelta) < 0.002 && now - syn.lastUpdatedAt > 4000) {
          ctx.strokeStyle = 'rgba(30, 41, 59, 0.25)';
          ctx.lineWidth = 0.6;
        } else {
          const recentlyUpdated = now - syn.lastUpdatedAt < 2500;
          if (recentlyUpdated && syn.lastPlasticityDelta < 0) {
            ctx.strokeStyle = `rgba(245, 158, 11, ${0.4 + syn.weight * 0.45})`;
          } else if (recentlyUpdated && syn.lastPlasticityDelta > 0) {
            ctx.strokeStyle = `rgba(52, 211, 153, ${0.35 + syn.weight * 0.45})`;
          } else if (syn.isInhibitory) {
            ctx.strokeStyle = `rgba(244, 63, 94, ${0.08 + syn.weight * 0.16})`;
          } else {
            ctx.strokeStyle = `rgba(100, 116, 139, ${0.12 + syn.weight * 0.28})`;
          }
          ctx.lineWidth = 0.6 + syn.weight * 1.4;
        }

        ctx.beginPath();
        ctx.moveTo(src.x * width, src.y * height);
        ctx.lineTo(dst.x * width, dst.y * height);
        ctx.stroke();
      }

      // Draw propagating action potentials (spikes)
      for (const spk of spkList) {
        const sx = (spk.fromX + (spk.toX - spk.fromX) * spk.progress) * width;
        const sy = (spk.fromY + (spk.toY - spk.fromY) * spk.progress) * height;

        ctx.fillStyle = spk.color;
        ctx.beginPath();
        ctx.arc(sx, sy, spk.isErrorSignal ? 3.2 : 2.3, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = `${spk.color}33`;
        ctx.beginPath();
        ctx.arc(sx, sy, spk.isErrorSignal ? 7 : 5, 0, Math.PI * 2);
        ctx.fill();
      }

      // Draw neurons
      for (const n of nList) {
        if (mode === 'gwt' && n.region !== 'global_workspace' && now - n.lastSpikeAt > 900) {
          continue;
        }
        const nx = n.x * width;
        const ny = n.y * height;
        const meta = CORTICAL_REGIONS[n.region];
        const justSpiked = now - n.lastSpikeAt < 260;
        const isHovered = hov?.id === n.id;

        const baseR = n.region === 'global_workspace' ? 5.2 : 4.1;
        const r = justSpiked ? baseR + 2.4 : isHovered ? baseR + 1.8 : baseR;

        if (justSpiked || isHovered) {
          ctx.fillStyle = `${meta.color}38`;
          ctx.beginPath();
          ctx.arc(nx, ny, r + 6, 0, Math.PI * 2);
          ctx.fill();
        }

        ctx.fillStyle = justSpiked ? '#FFFFFF' : meta.color;
        ctx.globalAlpha = justSpiked ? 1 : 0.4 + n.potential * 0.6;
        ctx.beginPath();
        ctx.arc(nx, ny, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.globalAlpha = 1;

        if (isHovered) {
          ctx.strokeStyle = '#FFFFFF';
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(nx, ny, r + 3, 0, Math.PI * 2);
          ctx.stroke();
        }
      }

      // Region labels (crisp monospace scientific annotations)
      ctx.font = '500 11px "IBM Plex Mono", monospace';
      ctx.textAlign = 'center';
      (Object.keys(CORTICAL_REGIONS) as CorticalRegionId[]).forEach((rId) => {
        const meta = CORTICAL_REGIONS[rId];
        const rx = meta.centerX * width;
        const ry = meta.centerY * height;
        const labelY = rId === 'prefrontal' ? ry - Math.min(width, height) * 0.165 : ry + Math.min(width, height) * 0.165;
        const clampedY = Math.max(18, Math.min(height - 10, labelY));

        const isAct = activeRegSet.has(rId);
        ctx.fillStyle = isAct ? meta.color : '#94A3B8';
        ctx.fillText(meta.shortName.toUpperCase(), rx, clampedY);
      });

      ctx.restore();
      animId = requestAnimationFrame(render);
    };

    animId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(animId);
  }, []);

  const findNearestNeuron = (clientX: number, clientY: number): { neuron: NeuronNode | null; nx: number; ny: number } => {
    const container = containerRef.current;
    if (!container) return { neuron: null, nx: 0, ny: 0 };
    const rect = container.getBoundingClientRect();
    const nx = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));

    let best: NeuronNode | null = null;
    let bestDist = 0.045;
    for (const n of neurons) {
      const d = Math.hypot(n.x - nx, n.y - ny);
      if (d < bestDist) {
        bestDist = d;
        best = n;
      }
    }
    return { neuron: best, nx, ny };
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const { neuron, nx, ny } = findNearestNeuron(e.clientX, e.clientY);
    setHoveredNeuron(neuron);
    setCursorNorm({ x: nx, y: ny });
  };

  const handleClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const { neuron } = findNearestNeuron(e.clientX, e.clientY);
    if (neuron) {
      onStimulateNeuron(neuron.id, neuron.region);
    } else if (cursorNorm) {
      // Find closest region center
      let closestRegion: CorticalRegionId = 'global_workspace';
      let minDist = Infinity;
      (Object.keys(CORTICAL_REGIONS) as CorticalRegionId[]).forEach((rId) => {
        const meta = CORTICAL_REGIONS[rId];
        const d = Math.hypot(meta.centerX - cursorNorm.x, meta.centerY - cursorNorm.y);
        if (d < minDist) {
          minDist = d;
          closestRegion = rId;
        }
      });
      const regionNeuron = neurons.find((n) => n.region === closestRegion);
      if (regionNeuron) {
        onStimulateNeuron(regionNeuron.id, closestRegion);
      }
    }
  };

  return (
    <div className="flex flex-col h-full bg-[#0B0E17] border border-slate-800/90 rounded-lg overflow-hidden">
      {/* Top Overlay Control Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5 border-b border-slate-800/90 bg-[#0D121D]">
        <div className="flex items-center gap-3 text-xs">
          <span className="font-medium text-slate-200 whitespace-nowrap">Conectoma cortical en vivo</span>
          <span className="text-slate-600" aria-hidden="true">·</span>
          <span className="font-mono tabular-nums text-cyan-400 whitespace-nowrap">
            Φ {phiIndex.toFixed(2)}
          </span>
          <span className="text-slate-600" aria-hidden="true">·</span>
          <span className="font-mono tabular-nums text-slate-400 whitespace-nowrap">
            Ignición {(ignitionLevel * 100).toFixed(0)}%
          </span>
        </div>

        {/* Segmented Filter Control */}
        <div className="flex items-center gap-1 p-0.5 bg-[#07090E] border border-slate-800 rounded-md">
          <button
            type="button"
            onClick={() => onLayerModeChange('full')}
            className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              layerMode === 'full'
                ? 'bg-slate-800 text-cyan-300'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Red completa
          </button>
          <button
            type="button"
            onClick={() => onLayerModeChange('prediction_error')}
            className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              layerMode === 'prediction_error'
                ? 'bg-slate-800 text-amber-300'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Plasticidad STDP
          </button>
          <button
            type="button"
            onClick={() => onLayerModeChange('gwt')}
            className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              layerMode === 'gwt'
                ? 'bg-slate-800 text-cyan-300'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Espacio global
          </button>
        </div>
      </div>

      {/* Interactive Canvas Viewport */}
      <div
        ref={containerRef}
        onMouseMove={handleMouseMove}
        onMouseLeave={() => {
          setHoveredNeuron(null);
          setCursorNorm(null);
        }}
        onClick={handleClick}
        className="relative flex-1 min-h-[340px] cursor-crosshair select-none"
        title="Haz clic en cualquier neurona o región para estimularla eléctricamente"
      >
        <canvas ref={canvasRef} className="block w-full h-full" />

        {/* Coordinate & Crosshair Probe HUD */}
        <div className="pointer-events-none absolute top-3 left-3 flex flex-col gap-1 text-[11px] font-mono tabular-nums text-slate-400 bg-[#07090E]/85 border border-slate-800/90 px-2.5 py-1.5 rounded">
          <div>
            COORD: {cursorNorm ? `${cursorNorm.x.toFixed(2)}, ${cursorNorm.y.toFixed(2)}` : '--, --'}
          </div>
          <div>
            ESPIGAS ACTIVAS: {spikes.length.toString().padStart(3, '0')} · SINAPSIS: {synapses.length}
          </div>
        </div>

        {/* Hovered Neuron Inspector */}
        {hoveredNeuron && (
          <div className="pointer-events-none absolute bottom-3 left-3 bg-[#07090E]/92 border border-slate-700/90 px-3 py-2 rounded text-xs">
            <div className="font-medium text-slate-100">
              Neurona: {hoveredNeuron.label}
            </div>
            <div className="text-[11px] text-slate-400 mt-0.5 font-mono tabular-nums">
              {CORTICAL_REGIONS[hoveredNeuron.region].name} · {hoveredNeuron.firingRateHz.toFixed(1)} Hz · Vm {(-70 + hoveredNeuron.potential * 25).toFixed(1)} mV
            </div>
            <div className="text-[11px] text-cyan-400 mt-0.5">
              Clic para inyectar pulso despolarizante
            </div>
          </div>
        )}

        {/* Legend HUD */}
        <div className="pointer-events-none absolute bottom-3 right-3 flex items-center gap-3 text-[11px] font-mono text-slate-400 bg-[#07090E]/85 border border-slate-800/90 px-2.5 py-1.5 rounded">
          <span className="flex items-center gap-1.5">
            <span className="inline-block w-2 h-2 rounded-full bg-cyan-400" />
            Excitatoria
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block w-2 h-2 rounded-full bg-rose-500" />
            Inhibitoria
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block w-2 h-2 rounded-full bg-amber-400" />
            Error pred.
          </span>
        </div>
      </div>
    </div>
  );
};

import type { Neuromodulators, PrimaryEmotion, SynapseEdge } from '../types/brain';

// Deterministic hash for any word/prompt so neural weights stay consistent yet infinitely varied
function hashString(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function seededRand(seed: number): () => number {
  let s = (seed % 2147483647) || 123456;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

function hslToRgb(h: number, s: number, l: number): [number, number, number] {
  const c = (1 - Math.abs(2 * l - 1)) * s;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  const m = l - c / 2;
  let r = 0;
  let g = 0;
  let b = 0;
  if (h < 60) {
    r = c; g = x; b = 0;
  } else if (h < 120) {
    r = x; g = c; b = 0;
  } else if (h < 180) {
    r = 0; g = c; b = x;
  } else if (h < 240) {
    r = 0; g = x; b = c;
  } else if (h < 300) {
    r = x; g = 0; b = c;
  } else {
    r = c; g = 0; b = x;
  }
  return [
    Math.round((r + m) * 255),
    Math.round((g + m) * 255),
    Math.round((b + m) * 255),
  ];
}

/**
 * Neural Visual Cortex (CPPN + Semantic Morphogenesis)
 * Renders completely unique, high-resolution images purely from Noema's local neural weights,
 * neuromodulators, emotional state, and semantic prompt motifs — zero external API calls, infinite outputs.
 */
export function synthesizeNeuralImage(
  prompt: string,
  neuro: Neuromodulators,
  emotion: PrimaryEmotion,
  synapses: SynapseEdge[],
  phiIndex: number
): string {
  const width = 440;
  const height = 300;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';

  const cleanPrompt = prompt.toLowerCase().trim() || 'conciencia neural';
  const seed = hashString(`${cleanPrompt}_${Date.now() % 100000}`);
  const rand = seededRand(seed);

  // Sample synaptic weights to parameterize the CPPN layers
  const synSample = Array.from({ length: 16 }, (_, idx) => {
    const s = synapses[(idx * 7 + (seed % Math.max(1, synapses.length))) % Math.max(1, synapses.length)];
    return s ? (s.isInhibitory ? -s.weight : s.weight) : rand() * 2 - 1;
  });

  // Emotion-driven hue palette
  const baseHue =
    emotion === 'Curiosidad' || emotion === 'Entusiasmo'
      ? 192 // Cyan / Azure
      : emotion === 'Asombro'
      ? 258 // Deep violet-indigo
      : emotion === 'Serenidad' || emotion === 'Empatía'
      ? 162 // Emerald-teal
      : emotion === 'Duda' || emotion === 'Autocrítica'
      ? 38 // Amber-gold
      : 345; // Rose / Tension

  const dopaFactor = neuro.dopamine / 100;
  const cortFactor = neuro.cortisol / 100;
  const seroFactor = neuro.serotonin / 100;
  const norFactor = neuro.noradrenaline / 100;

  // Phase 1: CPPN Pixel Field Synthesis (neural network evaluation per pixel)
  const imgData = ctx.createImageData(width, height);
  const data = imgData.data;

  const freqA = 2.2 + norFactor * 3.8 + (seed % 7) * 0.35;
  const freqB = 1.8 + dopaFactor * 3.1 + ((seed >> 4) % 5) * 0.4;
  const twist = (synSample[0] + synSample[3]) * 2.4 + cortFactor * 1.8;
  const symmetry = cleanPrompt.includes('mandala') || cleanPrompt.includes('flor') || cleanPrompt.includes('cerebro') || cleanPrompt.includes('ojo') ? 6 : 2 + (seed % 4);

  for (let py = 0; py < height; py++) {
    const ny = (py / height) * 2 - 1;
    for (let px = 0; px < width; px++) {
      const nx = ((px / width) * 2 - 1) * (width / height);
      const r = Math.hypot(nx, ny);
      const theta = Math.atan2(ny, nx);

      // CPPN Hidden Layer 1
      const h1 = Math.sin(nx * freqA + synSample[1] * 3.14);
      const h2 = Math.cos(ny * freqB + synSample[2] * 3.14);
      const h3 = Math.sin(r * (3.5 + seroFactor * 2.5) - twist * Math.cos(theta * symmetry));
      const h4 = Math.tanh((nx * synSample[4] + ny * synSample[5]) * 2.6 + Math.sin(theta * 2));

      // CPPN Hidden Layer 2
      const z1 = Math.sin(h1 * 2.4 + h3 * 1.9 + synSample[6] * 2);
      const z2 = Math.cos(h2 * 2.2 - h4 * 2.1 + synSample[7] * 2);
      const z3 = Math.exp(-r * r * (1.2 - dopaFactor * 0.4)) * (0.6 + 0.4 * Math.sin(theta * symmetry + h1));

      const energy = Math.max(0, Math.min(1, 0.5 + 0.32 * z1 + 0.25 * z2 + 0.35 * z3));
      const hueShift = (baseHue + z1 * 55 + z2 * 35 + 360) % 360;
      const sat = Math.max(0.25, Math.min(0.92, 0.48 + dopaFactor * 0.3 + Math.abs(h4) * 0.18));
      const light = Math.max(0.04, Math.min(0.78, 0.06 + Math.pow(energy, 1.35) * (0.58 + dopaFactor * 0.16)));

      const [red, green, blue] = hslToRgb(hueShift, sat, light);
      const idx = (py * width + px) * 4;
      data[idx] = red;
      data[idx + 1] = green;
      data[idx + 2] = blue;
      data[idx + 3] = 255;
    }
  }
  ctx.putImageData(imgData, 0, 0);

  // Phase 2: Semantic Visual Morphogenesis (interprets recognized visual concepts from prompt)
  const cx = width / 2;
  const cy = height / 2;

  const hasAny = (words: string[]) => words.some((w) => cleanPrompt.includes(w));

  // Luminous celestial / cosmic motifs
  if (hasAny(['sol', 'estrella', 'universo', 'galaxia', 'cosmos', 'luz', 'luna', 'planeta', 'espacio'])) {
    const grad = ctx.createRadialGradient(cx, cy * 0.9, 6, cx, cy * 0.9, 130);
    grad.addColorStop(0, 'rgba(255, 248, 220, 0.95)');
    grad.addColorStop(0.25, 'rgba(245, 158, 11, 0.55)');
    grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(cx, cy * 0.9, 130, 0, Math.PI * 2);
    ctx.fill();

    for (let i = 0; i < 65; i++) {
      const sx = rand() * width;
      const sy = rand() * height;
      const sr = 0.6 + rand() * 2.1;
      ctx.fillStyle = `rgba(255, 255, 255, ${0.4 + rand() * 0.6})`;
      ctx.beginPath();
      ctx.arc(sx, sy, sr, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Organic / botanical / nature motifs
  if (hasAny(['árbol', 'arbol', 'bosque', 'flor', 'naturaleza', 'vida', 'hoja', 'planta', 'jardín', 'jardin'])) {
    const drawBranch = (x: number, y: number, len: number, angle: number, depth: number) => {
      if (depth === 0) return;
      const x2 = x + Math.cos(angle) * len;
      const y2 = y + Math.sin(angle) * len;
      ctx.strokeStyle = depth <= 2 ? 'rgba(52, 211, 153, 0.72)' : 'rgba(226, 232, 240, 0.65)';
      ctx.lineWidth = depth * 0.9;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      drawBranch(x2, y2, len * 0.73, angle - 0.36 + (rand() - 0.5) * 0.2, depth - 1);
      drawBranch(x2, y2, len * 0.73, angle + 0.36 + (rand() - 0.5) * 0.2, depth - 1);
    };
    drawBranch(cx, height - 18, 52, -Math.PI / 2, 7);
  }

  // Ocean / water / wave motifs
  if (hasAny(['mar', 'océano', 'oceano', 'agua', 'ola', 'río', 'rio', 'lluvia', 'onda'])) {
    for (let w = 0; w < 9; w++) {
      ctx.beginPath();
      const baseY = height * 0.45 + w * 18;
      for (let x = 0; x <= width; x += 6) {
        const y = baseY + Math.sin(x * 0.025 + w * 0.7) * (10 + norFactor * 12);
        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = `rgba(56, 189, 248, ${0.25 + w * 0.06})`;
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }
  }

  // Brain / mind / consciousness / eye / face motifs
  if (hasAny(['cerebro', 'mente', 'conciencia', 'neurona', 'ojo', 'pensamiento', 'alma', 'rostro', 'sueño'])) {
    const pts: Array<{ x: number; y: number }> = [];
    for (let i = 0; i < 36; i++) {
      const a = (i / 36) * Math.PI * 2;
      const rad = 42 + rand() * 72;
      pts.push({ x: cx + Math.cos(a) * rad * 1.25, y: cy + Math.sin(a) * rad * 0.88 });
    }
    ctx.strokeStyle = 'rgba(103, 232, 249, 0.45)';
    ctx.lineWidth = 1;
    for (let i = 0; i < pts.length; i++) {
      for (let j = i + 1; j < pts.length; j++) {
        const d = Math.hypot(pts[i].x - pts[j].x, pts[i].y - pts[j].y);
        if (d < 68) {
          ctx.beginPath();
          ctx.moveTo(pts[i].x, pts[i].y);
          ctx.lineTo(pts[j].x, pts[j].y);
          ctx.stroke();
        }
      }
    }
    for (const p of pts) {
      ctx.fillStyle = 'rgba(255, 255, 255, 0.85)';
      ctx.beginPath();
      ctx.arc(p.x, p.y, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Heart / love / emotion / fire motifs
  if (hasAny(['amor', 'corazón', 'corazon', 'emoción', 'emocion', 'fuego', 'pasión', 'alegría', 'tristeza'])) {
    for (let ring = 1; ring <= 4; ring++) {
      ctx.beginPath();
      for (let t = 0; t <= Math.PI * 2 + 0.05; t += 0.06) {
        const scale = 3.2 * ring * 0.55;
        const hx = 16 * Math.pow(Math.sin(t), 3) * scale;
        const hy = -(13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t)) * scale;
        if (t === 0) ctx.moveTo(cx + hx, cy + hy);
        else ctx.lineTo(cx + hx, cy + hy);
      }
      ctx.strokeStyle = `rgba(251, 113, 133, ${0.75 - ring * 0.14})`;
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }
  }

  // Subtle neural harmonic particles always layered for infinite textural uniqueness
  const particleCount = Math.round(28 + phiIndex * 6);
  for (let i = 0; i < particleCount; i++) {
    const px = rand() * width;
    const py = rand() * height;
    const rad = 1 + rand() * 3.5;
    ctx.fillStyle = `rgba(226, 232, 240, ${0.08 + rand() * 0.28})`;
    ctx.beginPath();
    ctx.arc(px, py, rad, 0, Math.PI * 2);
    ctx.fill();
  }

  // Crisp subtle signature bar inside the bottom of the neural canvas
  ctx.fillStyle = 'rgba(7, 9, 14, 0.65)';
  ctx.fillRect(0, height - 22, width, 22);
  ctx.font = '500 10px "IBM Plex Mono", monospace';
  ctx.fillStyle = '#94A3B8';
  ctx.fillText(`CORTEZA VISUAL NOEMA · ${emotion.toUpperCase()} · Φ ${phiIndex.toFixed(2)}`, 10, height - 8);

  return canvas.toDataURL('image/png');
}

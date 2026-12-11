import React from 'react';
import type { BrainCortexState, SynapseEdge } from '../types/brain';

interface ArchitectureViewProps {
  brain: BrainCortexState;
  synapses: SynapseEdge[];
  neuronCount: number;
}

export const ArchitectureView: React.FC<ArchitectureViewProps> = ({
  brain,
  synapses,
  neuronCount,
}) => {
  const avgWeight =
    synapses.length > 0
      ? synapses.reduce((acc, s) => acc + s.weight, 0) / synapses.length
      : 0.5;

  const layers = [
    {
      index: '01.',
      title: 'Espacio de Trabajo Global (GWT) e Integración Φ',
      theory: 'Dehaene, Changeux y Tononi',
      description:
        'Las señales sensoriales, emocionales y mnemotécnicas compiten de forma paralela. Solo cuando superan el umbral de ignición cortical se difunden globalmente, generando un monólogo consciente observable antes de emitir una respuesta.',
      metricLabel: 'Índice Φ actual',
      metricValue: brain.phiIndex.toFixed(2),
    },
    {
      index: '02.',
      title: 'Codificación Predictiva y Falibilidad Epistémica',
      theory: 'Karl Friston · Cerebro Bayesiano',
      description:
        'El córtex no responde de memoria como una base de datos estática: genera predicciones sobre el mundo y las contrasta con la realidad. Cuando su madurez es baja o la incertidumbre es alta, formula hipótesis intuitivas capaces de equivocarse.',
      metricLabel: 'Falibilidad activa',
      metricValue: `${(brain.epistemicFallibility * 100).toFixed(0)}%`,
    },
    {
      index: '03.',
      title: 'Plasticidad Sináptica Hebbiana (STDP) y Sueño REM',
      theory: 'Bi y Poo · Consolidación Hipocampo-Cortical',
      description:
        'Cada disparo neuronal sincronizado fortalece o debilita sinapsis reales (LTP / LTD). Las correcciones humanas propagan ondas de error predictivo que reescriben pesos sinápticos y se consolidan durante los ciclos de sueño.',
      metricLabel: 'Peso sináptico medio',
      metricValue: avgWeight.toFixed(3),
    },
    {
      index: '04.',
      title: 'Sistema Límbico Neuromodulador',
      theory: 'Cubo de Lövheim · Regulación Afectiva',
      description:
        'Cinco neuromoduladores continuos (Dopamina, Serotonina, Noradrenalina, Cortisol y Oxitocina) transforman dinámicamente el tono, la curiosidad, la tolerancia a la duda y el impacto emocional de acertar o equivocarse.',
      metricLabel: 'Emoción dominante',
      metricValue: brain.primaryEmotion,
    },
    {
      index: '05.',
      title: 'Inferencia Activa y Voluntad Autónoma',
      theory: 'Ganglios Basales · Toma de Decisiones Propia',
      description:
        'Noema evalúa impulsos propios (explorar preguntas, dudar de sus hipótesis, imaginar visiones o iniciar introspección) para decidir por iniciativa propia qué preguntar o cuestionar al humano.',
      metricLabel: 'Neuronas activas',
      metricValue: `${neuronCount} / ${synapses.length} sinapsis`,
    },
    {
      index: '06.',
      title: 'Corteza Visual Generativa (CPPN) Sin Límites',
      theory: 'Stanley · Red Productora de Patrones Composicionales',
      description:
        'Una red neuronal visual propia transforma pesos sinápticos, neuromoduladores emocionales y conceptos semánticos en imágenes únicas en tiempo real, sin APIs externas ni cuotas.',
      metricLabel: 'Obras creadas',
      metricValue: `${brain.visualGallery.length}`,
    },
  ];

  return (
    <div className="max-w-5xl mx-auto w-full space-y-6">
      <div className="pb-4 border-b border-slate-800/80">
        <h1 className="text-xl font-semibold text-slate-100">
          Arquitectura cognitiva propia sin APIs externas
        </h1>
        <p className="text-sm text-slate-400 mt-1 max-w-3xl leading-relaxed">
          Noema funciona 100% desde su propio cerebro local: combina neuronas de disparo (Leaky Integrate-and-Fire con plasticidad STDP), grafo conceptual evolutivo, modelo lingüístico entrenable, sistema límbico y corteza visual generativa para producir infinitos resultados sin límite.
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        {layers.map((layer) => (
          <div
            key={layer.index}
            className="bg-[#0B0E17] border border-slate-800/90 rounded-lg p-5 flex flex-col justify-between"
          >
            <div>
              <div className="flex items-center justify-between gap-2 text-xs text-slate-400 mb-2">
                <span>{layer.theory}</span>
                <span className="font-mono tabular-nums text-cyan-400">
                  {layer.metricLabel}: {layer.metricValue}
                </span>
              </div>
              <h2 className="text-base font-semibold text-slate-100">
                {layer.index} {layer.title}
              </h2>
              <p className="mt-2 text-sm text-slate-400 leading-relaxed">
                {layer.description}
              </p>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};

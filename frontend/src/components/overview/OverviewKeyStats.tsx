import { useState } from 'react';
import {
  AlertTriangle,
  Cpu,
  Database,
  Gauge,
  Hand,
  TrendingUp,
} from 'lucide-react';

interface OverviewKeyStatsProps {
  totalValidSamples: number | null;
  staticSamples: number | null;
  dynamicSamples: number | null;
  supportedStaticClasses: number | null;
  trainedDynamicClasses: number | null;
  evaluationAccuracy: number | null;
  accuracyDetail?: string;
  accuracyLimitationNote?: string;
  avgLatencyMs: number | null;
  latencyDetail?: string;
}

export function OverviewKeyStats({
  totalValidSamples,
  staticSamples,
  dynamicSamples,
  supportedStaticClasses,
  trainedDynamicClasses,
  evaluationAccuracy,
  accuracyDetail,
  accuracyLimitationNote,
  avgLatencyMs,
  latencyDetail,
}: OverviewKeyStatsProps) {
  const [showAccuracyNote, setShowAccuracyNote] = useState(false);

  const items = [
    {
      label: 'Valid Dataset Samples',
      value: totalValidSamples !== null ? totalValidSamples.toLocaleString() : '—',
      sub:
        staticSamples !== null && dynamicSamples !== null
          ? `${staticSamples.toLocaleString()} static · ${dynamicSamples} dynamic`
          : 'Awaiting backend counts',
      icon: Database,
      hasLimitationWarning: false,
    },
    {
      label: 'Static Classes (SVM)',
      value: supportedStaticClasses !== null ? String(supportedStaticClasses) : '—',
      sub:
        supportedStaticClasses !== null
          ? 'ASL A–Y alphabet (excl. J, Z)'
          : 'Static metadata unavailable',
      icon: Hand,
      hasLimitationWarning: false,
    },
    {
      label: 'Dynamic Classes (LSTM)',
      value: trainedDynamicClasses !== null ? String(trainedDynamicClasses) : '—',
      sub:
        trainedDynamicClasses !== null && trainedDynamicClasses > 0
          ? 'Trained dynamic classes'
          : 'No trained dynamic model loaded',
      icon: Cpu,
      hasLimitationWarning: false,
    },
    {
      label: 'Recorded Test Accuracy',
      value:
        evaluationAccuracy !== null
          ? `${(evaluationAccuracy * 100).toFixed(1)}%`
          : '—',
      sub: accuracyDetail ?? 'Held-out evaluation report',
      icon: TrendingUp,
      hasLimitationWarning: evaluationAccuracy !== null,
    },
    {
      label: 'Avg. Inference Latency',
      value: avgLatencyMs !== null ? `${avgLatencyMs.toFixed(1)} ms` : '—',
      sub: latencyDetail ?? 'Run Live Recognition to measure',
      icon: Gauge,
      hasLimitationWarning: false,
    },
  ];

  const limitationText =
    accuracyLimitationNote ??
    'Recorded accuracy comes from random frame-level (SVM) or mostly single-session (LSTM) splits. Multi-session evaluation is needed to confirm cross-session generalization.';

  return (
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-5">
      {items.map((stat) => {
        const Icon = stat.icon;
        return (
          <section
            key={stat.label}
            className="relative ss-panel rounded-[16px] px-4 py-3.5 flex flex-col justify-between"
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 min-w-0">
                <span className="truncate text-[12px] font-medium text-[#A7A09A]">
                  {stat.label}
                </span>
                {stat.hasLimitationWarning && (
                  <button
                    type="button"
                    onClick={() => setShowAccuracyNote((prev) => !prev)}
                    onMouseEnter={() => setShowAccuracyNote(true)}
                    onMouseLeave={() => setShowAccuracyNote(false)}
                    aria-label="Session-validation accuracy caveat"
                    title={limitationText}
                    className="inline-flex h-4 w-4 shrink-0 items-center justify-center rounded text-amber-400 hover:bg-amber-950/50 cursor-pointer"
                  >
                    <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                )}
              </div>
              <Icon className="h-4 w-4 shrink-0 text-[#D97736]" aria-hidden="true" />
            </div>

            <div className="mt-2 flex items-baseline gap-2">
              <p className="text-[24px] xl:text-[26px] font-bold tracking-tight text-[#F3F1ED] leading-none tabular-nums">
                {stat.value}
              </p>
              {stat.hasLimitationWarning && (
                <span className="rounded border border-amber-800/50 bg-amber-950/35 px-1.5 py-0.5 text-[10px] font-medium text-amber-300">
                  Within-session
                </span>
              )}
            </div>

            <p className="mt-1.5 truncate text-[11px] text-[#77716B]" title={stat.sub}>
              {stat.sub}
            </p>

            {stat.hasLimitationWarning && showAccuracyNote && (
              <div
                role="tooltip"
                className="absolute left-0 right-0 top-full z-30 mt-1.5 rounded-[12px] border border-amber-700/60 bg-[#272421] p-3 text-[11.5px] leading-relaxed text-[#E3DED7] shadow-lg"
              >
                <p className="font-semibold text-amber-300">
                  Session-Validation Limitation
                </p>
                <p className="mt-1 text-[#A7A09A]">{limitationText}</p>
              </div>
            )}
          </section>
        );
      })}
    </div>
  );
}

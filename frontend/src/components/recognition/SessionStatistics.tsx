import { BarChart2, Database, Gauge, Layers, TrendingUp } from 'lucide-react';

interface SessionStatisticsProps {
  supportedLabels: number | null;
  totalSamples: number | null;
  testAccuracy: number | null;
  avgInferenceMs: number | null;
  accuracyDetail?: string;
}

export function SessionStatistics({
  supportedLabels,
  totalSamples,
  testAccuracy,
  avgInferenceMs,
  accuracyDetail,
}: SessionStatisticsProps) {
  const stats = [
    {
      label: 'Labels',
      value: supportedLabels !== null ? String(supportedLabels) : '—',
      icon: Layers,
      title: 'Total ASL classes across loaded static & dynamic models',
    },
    {
      label: 'Total Samples',
      value: totalSamples !== null ? totalSamples.toLocaleString() : '—',
      icon: Database,
      title: 'Combined static & dynamic training samples on disk',
    },
    {
      label: 'Test Accuracy',
      value:
        testAccuracy !== null ? `${(testAccuracy * 100).toFixed(1)}%` : '—',
      icon: TrendingUp,
      title: accuracyDetail ?? 'Held-out evaluation accuracy from trained model metadata',
    },
    {
      label: 'Avg. Inference',
      value: avgInferenceMs !== null ? `${avgInferenceMs.toFixed(1)} ms` : '—',
      icon: Gauge,
      title: 'Measured average end-to-end inference latency',
    },
  ];

  return (
    <section className="ss-panel rounded-[18px] p-4.5 flex flex-col justify-between">
      <div className="flex items-center gap-2.5">
        <BarChart2 className="h-4.5 w-4.5 text-[#D97736]" aria-hidden="true" />
        <h2 className="text-[17px] xl:text-[18px] font-semibold tracking-tight text-[#F3F1ED]">
          Session Statistics
        </h2>
      </div>

      <div className="mt-3 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
        {stats.map((item) => {
          const Icon = item.icon;
          return (
            <div
              key={item.label}
              title={item.title}
              className="flex items-center gap-3 rounded-[12px] border border-[#38332F]/70 bg-[#191716]/75 px-3 py-2.5"
            >
              <Icon
                className="h-5 w-5 shrink-0 text-[#D97736]"
                aria-hidden="true"
              />
              <div className="min-w-0">
                <p className="truncate text-[16px] font-semibold leading-tight text-[#F3F1ED] tabular-nums">
                  {item.value}
                </p>
                <p className="mt-0.5 truncate text-[11.5px] text-[#A7A09A]">
                  {item.label}
                </p>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}

import { ArrowRight, Database } from 'lucide-react';
import type { PageId } from '../../types/signSense';
import { Button } from '../ui/Button';

interface OverviewDatasetCardProps {
  backendConnected: boolean;
  staticSamples: number | null;
  staticClassesCount: number | null;
  dynamicSamples: number | null;
  dynamicLabelCounts: Record<string, number>;
  dynamicSessionCounts: Record<string, number>;
  onNavigate: (page: PageId) => void;
}

export function OverviewDatasetCard({
  backendConnected,
  staticSamples,
  staticClassesCount,
  dynamicSamples,
  dynamicLabelCounts,
  dynamicSessionCounts,
  onNavigate,
}: OverviewDatasetCardProps) {
  const entries = Object.entries(dynamicLabelCounts).sort((a, b) =>
    a[0].localeCompare(b[0])
  );
  const maxDynamicCount = Math.max(1, ...entries.map(([, count]) => count));
  const totalSamples =
    staticSamples !== null && dynamicSamples !== null
      ? staticSamples + dynamicSamples
      : null;
  const staticSharePct =
    totalSamples && staticSamples !== null
      ? Math.round((staticSamples / totalSamples) * 100)
      : 0;
  const dynamicSharePct =
    totalSamples && dynamicSamples !== null ? 100 - staticSharePct : 0;

  return (
    <section className="ss-panel h-full rounded-[18px] p-4 flex flex-col justify-between">
      <div>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Database className="h-4.5 w-4.5 text-[#D97736]" aria-hidden="true" />
            <div>
              <h2 className="text-[16.5px] font-semibold tracking-tight text-[#F3F1ED]">
                Dataset Overview
              </h2>
              <p className="text-[11.5px] text-[#A7A09A]">
                Real disk sample counts and dynamic per-class distribution
              </p>
            </div>
          </div>

          <Button
            variant="ghost"
            size="sm"
            icon={<ArrowRight className="h-3.5 w-3.5" />}
            onClick={() => onNavigate('dataset')}
          >
            Dataset Collection
          </Button>
        </div>

        <div className="mt-3.5 grid grid-cols-3 gap-2.5">
          <div className="rounded-[10px] border border-[#38332F] bg-[#191716] px-3 py-2">
            <p className="text-[10.5px] font-medium text-[#A7A09A]">
              Static Samples
            </p>
            <p className="mt-0.5 text-[18px] font-bold text-[#F3F1ED] tabular-nums">
              {staticSamples !== null ? staticSamples.toLocaleString() : '—'}
            </p>
            <p className="text-[10.5px] text-[#77716B]">
              {staticClassesCount !== null ? `${staticClassesCount} CSV classes` : 'CSV'}
            </p>
          </div>

          <div className="rounded-[10px] border border-[#38332F] bg-[#191716] px-3 py-2">
            <p className="text-[10.5px] font-medium text-[#A7A09A]">
              Dynamic Samples
            </p>
            <p className="mt-0.5 text-[18px] font-bold text-[#F3F1ED] tabular-nums">
              {dynamicSamples !== null ? dynamicSamples.toLocaleString() : '—'}
            </p>
            <p className="text-[10.5px] text-[#77716B]">
              {entries.length > 0 ? `${entries.length} labels · JSON` : 'JSON'}
            </p>
          </div>

          <div className="rounded-[10px] border border-[#38332F] bg-[#191716] px-3 py-2">
            <p className="text-[10.5px] font-medium text-[#A7A09A]">
              Total Valid
            </p>
            <p className="mt-0.5 text-[18px] font-bold text-[#D97736] tabular-nums">
              {totalSamples !== null ? totalSamples.toLocaleString() : '—'}
            </p>
            <p className="text-[10.5px] text-[#77716B]">Combined corpus</p>
          </div>
        </div>

        {/* Compact Static vs Dynamic corpus distribution bar */}
        {totalSamples !== null && totalSamples > 0 && (
          <div className="mt-3">
            <div className="flex items-center justify-between text-[11px] text-[#A7A09A] mb-1">
              <span>Corpus Split: Static {staticSharePct}% · Dynamic {dynamicSharePct}%</span>
              <span className="tabular-nums text-[#77716B]">
                {totalSamples.toLocaleString()} total
              </span>
            </div>
            <div className="flex h-2 w-full overflow-hidden rounded-full bg-[#171615] border border-[#38332F]/60">
              <div
                style={{ width: `${staticSharePct}%` }}
                className="h-full bg-[#77716B]"
                title={`Static CSV: ${staticSamples?.toLocaleString()} samples`}
              />
              <div
                style={{ width: `${Math.max(dynamicSharePct, dynamicSamples ? 2 : 0)}%` }}
                className="h-full bg-[#D97736]"
                title={`Dynamic JSON: ${dynamicSamples?.toLocaleString()} samples`}
              />
            </div>
          </div>
        )}

        <div className="mt-3">
          <div className="flex items-center justify-between text-[11.5px] text-[#A7A09A] mb-2">
            <span className="font-medium">Dynamic Per-Class Distribution</span>
            <span className="text-[10.5px] text-[#77716B]">data/dynamic/raw/</span>
          </div>

          {!backendConnected ? (
            <div className="rounded-[10px] border border-[#38332F] bg-[#191716] p-3 text-xs text-[#77716B]">
              Backend offline — connect FastAPI to inspect dataset distribution.
            </div>
          ) : entries.length === 0 ? (
            <div className="rounded-[10px] border border-dashed border-[#38332F] bg-[#191716] p-3 text-xs text-[#A7A09A]">
              No dynamic sequence recordings found yet. Use Dataset Collection to capture samples.
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-x-4 gap-y-2 sm:grid-cols-2">
              {entries.map(([label, count]) => {
                const sessions = dynamicSessionCounts[label] ?? 0;
                const pct = Math.min(100, Math.round((count / maxDynamicCount) * 100));
                return (
                  <div key={label} className="space-y-1">
                    <div className="flex items-center justify-between text-[11.5px]">
                      <span className="truncate font-medium text-[#F3F1ED]">{label}</span>
                      <span className="shrink-0 text-[#A7A09A] tabular-nums">
                        {count} · {sessions}s
                      </span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#171615] border border-[#38332F]/50">
                      <div
                        style={{ width: `${pct}%` }}
                        className={`h-full rounded-full transition-all duration-200 ${
                          count < 5 ? 'bg-amber-400' : 'bg-[#D97736]'
                        }`}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}

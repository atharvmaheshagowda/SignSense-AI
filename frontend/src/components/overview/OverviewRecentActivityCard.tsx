import { ArrowRight, Clock } from 'lucide-react';
import type { HistoryEntry, PageId } from '../../types/signSense';
import { Button } from '../ui/Button';

interface OverviewRecentActivityCardProps {
  backendConnected: boolean;
  entries: HistoryEntry[];
  totalEvents: number | null;
  onNavigate: (page: PageId) => void;
}

function formatEventTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return '—';
  return date.toLocaleString([], {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export function OverviewRecentActivityCard({
  backendConnected,
  entries,
  totalEvents,
  onNavigate,
}: OverviewRecentActivityCardProps) {
  const committedEntries = entries.filter(
    (entry) => entry.sign && entry.sign !== 'NO_SIGN'
  );

  return (
    <section className="ss-panel h-full rounded-[18px] p-4 flex flex-col justify-between">
      <div>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Clock className="h-4.5 w-4.5 text-[#D97736]" aria-hidden="true" />
            <div>
              <h2 className="text-[16.5px] font-semibold tracking-tight text-[#F3F1ED]">
                Recent Recognition Activity
              </h2>
              <p className="text-[11.5px] text-[#A7A09A]">
                Latest 5 committed signs ({totalEvents !== null ? totalEvents : '—'} persisted)
              </p>
            </div>
          </div>

          <Button
            variant="ghost"
            size="sm"
            icon={<ArrowRight className="h-3.5 w-3.5" />}
            onClick={() => onNavigate('history')}
          >
            Recognition History
          </Button>
        </div>

        <div className="mt-3">
          {!backendConnected ? (
            <div className="rounded-[12px] border border-[#38332F] bg-[#191716] p-3.5 text-xs text-[#77716B]">
              Unavailable while backend is disconnected.
            </div>
          ) : committedEntries.length === 0 ? (
            <div className="rounded-[12px] border border-dashed border-[#38332F] bg-[#191716] p-3.5 text-xs leading-relaxed text-[#A7A09A]">
              No committed recognition events recorded yet. Open Live Recognition and sign or commit gestures to log history.
            </div>
          ) : (
            <div className="space-y-1.5">
              {committedEntries.slice(0, 5).map((entry) => (
                <div
                  key={entry.id}
                  className="flex items-center justify-between gap-3 rounded-[10px] border border-[#38332F]/80 bg-[#191716] px-3.5 py-2"
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <span className="truncate text-[13.5px] font-semibold text-[#F3F1ED]">
                      {entry.sign}
                    </span>
                    <span className="rounded-md border border-[#38332F] bg-[#22201E] px-2 py-0.5 text-[10.5px] font-medium text-[#A7A09A]">
                      {entry.mode}
                    </span>
                  </div>

                  <div className="flex items-center gap-3 shrink-0">
                    <span className="text-[11px] text-[#77716B] tabular-nums">
                      {formatEventTime(entry.timestamp)}
                    </span>
                    <span className="font-mono text-[12.5px] font-semibold text-[#D97736] tabular-nums min-w-[46px] text-right">
                      {entry.confidence !== null
                        ? `${(entry.confidence * 100).toFixed(1)}%`
                        : '—'}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}

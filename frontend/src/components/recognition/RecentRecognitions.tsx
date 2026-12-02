import { useState } from 'react';
import { ChevronLeft, ChevronRight, Clock } from 'lucide-react';
import type { HistoryEntry } from '../../types/signSense';

interface RecentRecognitionsProps {
  entries: HistoryEntry[];
}

const VISIBLE_COUNT = 5;

export function RecentRecognitions({ entries }: RecentRecognitionsProps) {
  const [offset, setOffset] = useState(0);
  const maxOffset = Math.max(0, entries.length - VISIBLE_COUNT);
  const safeOffset = Math.min(offset, maxOffset);
  const visible = entries.slice(safeOffset, safeOffset + VISIBLE_COUNT);

  return (
    <section className="ss-panel rounded-[18px] p-4.5 flex flex-col justify-between">
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <Clock className="h-4.5 w-4.5 text-[#D97736]" aria-hidden="true" />
          <h2 className="text-[17px] xl:text-[18px] font-semibold tracking-tight text-[#F3F1ED]">
            Recent Recognitions
          </h2>
        </div>
        {entries.length > 0 && (
          <span className="text-[11.5px] text-[#77716B] tabular-nums">
            {entries.length} logged
          </span>
        )}
      </div>

      <div className="mt-3 flex items-center gap-2">
        <button
          type="button"
          onClick={() => setOffset((prev) => Math.max(0, prev - 1))}
          disabled={safeOffset <= 0}
          aria-label="Show newer recognitions"
          className="flex h-12 w-7 shrink-0 items-center justify-center rounded-lg text-[#A7A09A] hover:bg-[#272421] hover:text-[#F3F1ED] disabled:opacity-30 disabled:pointer-events-none cursor-pointer"
        >
          <ChevronLeft className="h-4.5 w-4.5" aria-hidden="true" />
        </button>

        {visible.length === 0 ? (
          <div className="flex-1 rounded-[12px] border border-dashed border-[#38332F] bg-[#191716] px-4 py-3.5 text-center text-[12.5px] text-[#77716B]">
            No committed recognitions yet — stabilized signs appear here automatically.
          </div>
        ) : (
          <div className="grid flex-1 grid-cols-2 gap-2.5 sm:grid-cols-5">
            {visible.map((entry, idx) => {
              const isLatest = safeOffset === 0 && idx === 0;
              return (
                <div
                  key={entry.id}
                  title={`${entry.sign} (${entry.pipeline}) · ${new Date(entry.timestamp).toLocaleTimeString()}`}
                  className={`flex flex-col items-center justify-center rounded-[12px] border px-2.5 py-2.5 text-center transition-colors ${
                    isLatest
                      ? 'border-[#D97736] bg-[#D97736] text-[#F3F1ED]'
                      : 'border-[#38332F] bg-[#272421] text-[#F3F1ED]'
                  }`}
                >
                  <span className="max-w-full truncate text-[14px] font-semibold leading-tight">
                    {entry.sign}
                  </span>
                  <span
                    className={`mt-1 text-[12px] tabular-nums ${
                      isLatest ? 'text-[#F3F1ED]/90' : 'text-[#A7A09A]'
                    }`}
                  >
                    {entry.confidence !== null
                      ? `${(entry.confidence * 100).toFixed(1)}%`
                      : entry.pipeline}
                  </span>
                </div>
              );
            })}
          </div>
        )}

        <button
          type="button"
          onClick={() => setOffset((prev) => Math.min(maxOffset, prev + 1))}
          disabled={safeOffset >= maxOffset}
          aria-label="Show older recognitions"
          className="flex h-12 w-7 shrink-0 items-center justify-center rounded-lg text-[#A7A09A] hover:bg-[#272421] hover:text-[#F3F1ED] disabled:opacity-30 disabled:pointer-events-none cursor-pointer"
        >
          <ChevronRight className="h-4.5 w-4.5" aria-hidden="true" />
        </button>
      </div>
    </section>
  );
}

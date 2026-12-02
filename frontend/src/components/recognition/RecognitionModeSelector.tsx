import { useState } from 'react';
import { Hand, Info, Layers, Sparkles } from 'lucide-react';
import type { RecognitionMode } from '../../types/signSense';

interface RecognitionModeSelectorProps {
  value: RecognitionMode;
  onChange: (mode: RecognitionMode) => void;
}

const MODE_ITEMS: Array<{
  id: RecognitionMode;
  title: string;
  subtitle?: string;
  icon: typeof Sparkles;
}> = [
  {
    id: 'AUTO',
    title: 'Auto',
    icon: Sparkles,
  },
  {
    id: 'STATIC',
    title: 'Static',
    subtitle: '(Letters A–Z)',
    icon: Hand,
  },
  {
    id: 'DYNAMIC',
    title: 'Dynamic',
    subtitle: '(Words & Phrases)',
    icon: Layers,
  },
];

export function RecognitionModeSelector({
  value,
  onChange,
}: RecognitionModeSelectorProps) {
  const [showInfo, setShowInfo] = useState(false);

  return (
    <section className="ss-panel rounded-[18px] p-4.5">
      <div className="flex items-center gap-2">
        <h2 className="text-[17px] xl:text-[18px] font-semibold tracking-tight text-[#F3F1ED]">
          Recognition Mode
        </h2>
        <div className="relative">
          <button
            type="button"
            onClick={() => setShowInfo((prev) => !prev)}
            onMouseEnter={() => setShowInfo(true)}
            onMouseLeave={() => setShowInfo(false)}
            aria-label="Explain recognition modes"
            className="flex h-5 w-5 items-center justify-center rounded-full border border-[#38332F] text-[#A7A09A] hover:text-[#F3F1ED] cursor-pointer"
          >
            <Info className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
          {showInfo && (
            <div
              role="tooltip"
              className="absolute left-0 top-7 z-30 w-68 rounded-[12px] border border-[#38332F] bg-[#272421] p-3 text-[12px] leading-relaxed text-[#E3DED7] shadow-lg"
            >
              <p>
                <strong className="text-[#F3F1ED]">Auto:</strong> Routes steady poses to SVM and motion sequences to LSTM.
              </p>
              <p className="mt-1 text-[#A7A09A]">
                Static locks fingerspelling (A–Y); Dynamic locks gesture sequences.
              </p>
            </div>
          )}
        </div>
      </div>

      <div
        role="tablist"
        aria-label="Recognition Mode"
        className="mt-3 grid grid-cols-1 gap-2.5 sm:grid-cols-3"
      >
        {MODE_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = value === item.id;
          return (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => onChange(item.id)}
              className={`flex items-center justify-center gap-2.5 rounded-[12px] border px-3 py-3 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D97736] cursor-pointer ${
                active
                  ? 'border-[#D97736] bg-[#D97736] text-[#F3F1ED] shadow-sm'
                  : 'border-[#38332F] bg-[#191716] text-[#E3DED7] hover:bg-[#272421]'
              }`}
            >
              <Icon
                className={`h-4.5 w-4.5 shrink-0 ${
                  active ? 'text-[#F3F1ED]' : 'text-[#A7A09A]'
                }`}
                aria-hidden="true"
              />
              <div className="min-w-0 leading-tight">
                <div className="text-[14.5px] font-semibold">{item.title}</div>
                {item.subtitle && (
                  <div
                    className={`mt-0.5 text-[11px] truncate ${
                      active ? 'text-[#F3F1ED]/90' : 'text-[#A7A09A]'
                    }`}
                  >
                    {item.subtitle}
                  </div>
                )}
              </div>
            </button>
          );
        })}
      </div>
    </section>
  );
}

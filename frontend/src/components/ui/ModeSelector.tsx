import { motion } from 'motion/react';
import { Hand, Sparkles, Waves } from 'lucide-react';
import type { RecognitionMode } from '../../types/signSense';

interface ModeSelectorProps {
  value: RecognitionMode;
  onChange: (mode: RecognitionMode) => void;
  layoutId?: string;
}

const MODE_OPTIONS: Array<{
  id: RecognitionMode;
  label: string;
  description: string;
  icon: typeof Sparkles;
}> = [
  { id: 'AUTO', label: 'Auto', description: 'Motion-based routing', icon: Sparkles },
  { id: 'STATIC', label: 'Static', description: 'Locked SVM alphabet', icon: Hand },
  { id: 'DYNAMIC', label: 'Dynamic', description: 'Locked LSTM words', icon: Waves },
];

export function ModeSelector({
  value,
  onChange,
  layoutId = 'mode-selector-pill',
}: ModeSelectorProps) {
  return (
    <div
      role="tablist"
      aria-label="Recognition Mode"
      className="grid grid-cols-3 gap-1.5 rounded-lg bg-[#171615] p-1 border border-[#33302D]"
    >
      {MODE_OPTIONS.map((option) => {
        const Icon = option.icon;
        const active = value === option.id;
        return (
          <button
            key={option.id}
            type="button"
            role="tab"
            aria-selected={active}
            aria-label={`${option.label} mode: ${option.description}`}
            onClick={() => onChange(option.id)}
            className={`relative flex items-center justify-center gap-1.5 rounded-md px-3 py-2 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D97736] cursor-pointer ${
              active ? 'text-[#F3F1ED]' : 'text-[#A39D95] hover:text-[#F3F1ED]'
            }`}
          >
            {active && (
              <motion.span
                layoutId={layoutId}
                transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                className="absolute inset-0 rounded-md bg-[#D97736] shadow-sm"
                aria-hidden="true"
              />
            )}
            <Icon className="relative z-10 h-3.5 w-3.5" aria-hidden="true" />
            <span className="relative z-10">{option.label}</span>
          </button>
        );
      })}
    </div>
  );
}

import type { ReactNode } from 'react';
import type { BadgeTone } from '../../types/signSense';

interface StatusBadgeProps {
  tone?: BadgeTone;
  dot?: boolean;
  pulse?: boolean;
  children: ReactNode;
  className?: string;
}

const TONE_CLASSES: Record<BadgeTone, string> = {
  neutral: 'bg-[#1B1918] text-[#A39D95] border-[#33302D]',
  accent: 'bg-[#D97736]/14 text-[#E89A65] border-[#D97736]/40',
  green: 'bg-emerald-950/50 text-emerald-300 border-emerald-800/60',
  amber: 'bg-amber-950/50 text-amber-300 border-amber-800/60',
  red: 'bg-rose-950/50 text-rose-300 border-rose-800/60',
};

const DOT_CLASSES: Record<BadgeTone, string> = {
  neutral: 'bg-[#857F78]',
  accent: 'bg-[#D97736]',
  green: 'bg-emerald-400',
  amber: 'bg-amber-400',
  red: 'bg-rose-400',
};

export function StatusBadge({
  tone = 'neutral',
  dot = false,
  pulse = false,
  children,
  className = '',
}: StatusBadgeProps) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium ${TONE_CLASSES[tone]} ${className}`}
    >
      {dot && (
        <span className="relative flex h-2 w-2" aria-hidden="true">
          {pulse && (
            <span
              className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-75 ${DOT_CLASSES[tone]}`}
            />
          )}
          <span className={`relative inline-flex h-2 w-2 rounded-full ${DOT_CLASSES[tone]}`} />
        </span>
      )}
      {children}
    </span>
  );
}

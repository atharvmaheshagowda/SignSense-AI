import type { ReactNode } from 'react';

interface StatusIndicatorProps {
  dotColor?: 'green' | 'amber' | 'red' | 'accent' | 'muted';
  pulse?: boolean;
  icon?: ReactNode;
  children: ReactNode;
  className?: string;
}

const DOT_MAP: Record<NonNullable<StatusIndicatorProps['dotColor']>, string> = {
  green: 'bg-emerald-400',
  amber: 'bg-amber-400',
  red: 'bg-rose-400',
  accent: 'bg-[#D97736]',
  muted: 'bg-[#77716B]',
};

export function StatusIndicator({
  dotColor,
  pulse = false,
  icon,
  children,
  className = '',
}: StatusIndicatorProps) {
  return (
    <div
      className={`inline-flex items-center gap-2 rounded-[10px] border border-[#38332F] bg-[#22201E] px-3.5 py-2 text-[13px] font-medium text-[#E5E0DA] ${className}`}
    >
      {dotColor && (
        <span className="relative flex h-2.5 w-2.5 shrink-0" aria-hidden="true">
          {pulse && (
            <span
              className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-65 ${DOT_MAP[dotColor]}`}
            />
          )}
          <span
            className={`relative inline-flex h-2.5 w-2.5 rounded-full ${DOT_MAP[dotColor]}`}
          />
        </span>
      )}
      {icon}
      {children}
    </div>
  );
}

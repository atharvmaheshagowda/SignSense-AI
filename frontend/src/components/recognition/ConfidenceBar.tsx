import { motion } from 'motion/react';

interface ConfidenceBarProps {
  percent: number;
  active: boolean;
  uncertain?: boolean;
  suppressed?: boolean;
}

export function ConfidenceBar({
  percent,
  active,
  uncertain = false,
  suppressed = false,
}: ConfidenceBarProps) {
  const clamped = active ? Math.min(100, Math.max(0, percent)) : 0;
  const barColor = !active || suppressed
    ? 'bg-[#4B4641]'
    : uncertain
      ? 'bg-amber-400'
      : 'bg-[#D97736]';

  return (
    <div
      className="h-3 w-full overflow-hidden rounded-full bg-[#171615] border border-[#38332F]/60"
      role="progressbar"
      aria-valuenow={Math.round(clamped)}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-label="Prediction confidence"
    >
      <motion.div
        initial={false}
        animate={{ width: `${clamped}%` }}
        transition={{ duration: 0.18, ease: 'easeOut' }}
        className={`h-full rounded-full ${barColor}`}
      />
    </div>
  );
}

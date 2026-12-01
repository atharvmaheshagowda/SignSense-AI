import { Loader2 } from 'lucide-react';

interface LoadingStateProps {
  label?: string;
  compact?: boolean;
}

export function LoadingState({
  label = 'Loading module...',
  compact = false,
}: LoadingStateProps) {
  return (
    <div
      role="status"
      aria-live="polite"
      className={`flex flex-col items-center justify-center text-center ${
        compact ? 'py-6' : 'py-12'
      }`}
    >
      <Loader2 className="h-6 w-6 animate-spin text-[#D97736]" aria-hidden="true" />
      <p className="mt-2.5 text-xs font-medium text-[#A39D95]">{label}</p>
    </div>
  );
}

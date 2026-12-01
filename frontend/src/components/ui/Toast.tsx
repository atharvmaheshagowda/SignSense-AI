import { AnimatePresence, motion } from 'motion/react';
import { AlertCircle, CheckCircle2, Info, X } from 'lucide-react';
import type { ToastItem } from '../../hooks/useToast';

interface ToastViewportProps {
  toasts: ToastItem[];
  onDismiss: (id: string) => void;
}

export function ToastViewport({ toasts, onDismiss }: ToastViewportProps) {
  return (
    <div
      aria-live="polite"
      aria-label="Notifications"
      className="pointer-events-none fixed right-5 bottom-5 z-50 flex w-80 max-w-[calc(100vw-2.5rem)] flex-col gap-2"
    >
      <AnimatePresence>
        {toasts.map((toast) => {
          const Icon =
            toast.tone === 'success'
              ? CheckCircle2
              : toast.tone === 'warning'
                ? AlertCircle
                : Info;
          const toneRing =
            toast.tone === 'success'
              ? 'border-emerald-800/70 text-emerald-300'
              : toast.tone === 'warning'
                ? 'border-amber-800/70 text-amber-300'
                : 'border-[#D97736]/50 text-[#D97736]';

          return (
            <motion.div
              key={toast.id}
              initial={{ opacity: 0, y: 12, scale: 0.96 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 8, scale: 0.96 }}
              className={`pointer-events-auto flex items-start gap-3 rounded-lg border bg-[#22201E] p-3.5 shadow-lg ${toneRing}`}
            >
              <Icon className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <div className="min-w-0 flex-1">
                <p className="text-xs font-semibold text-[#F3F1ED]">{toast.title}</p>
                {toast.message && (
                  <p className="mt-0.5 text-xs text-[#A39D95]">{toast.message}</p>
                )}
              </div>
              <button
                type="button"
                onClick={() => onDismiss(toast.id)}
                aria-label="Dismiss notification"
                className="rounded p-0.5 text-[#A39D95] hover:text-[#F3F1ED] cursor-pointer"
              >
                <X className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </motion.div>
          );
        })}
      </AnimatePresence>
    </div>
  );
}

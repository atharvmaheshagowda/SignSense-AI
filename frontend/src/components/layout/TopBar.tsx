import { Menu, ShieldCheck } from 'lucide-react';
import { NAV_ITEMS } from '../../data/navigation';
import type { ActivePipeline, PageId, RecognitionMode } from '../../types/signSense';
import { StatusBadge } from '../ui/StatusBadge';

interface TopBarProps {
  activePage: PageId;
  mode: RecognitionMode;
  activePipeline: ActivePipeline;
  latencyMs: number;
  fps: number;
  onOpenMobileMenu: () => void;
}

export function TopBar({
  activePage,
  mode,
  activePipeline,
  latencyMs,
  fps,
  onOpenMobileMenu,
}: TopBarProps) {
  const currentTitle =
    NAV_ITEMS.find((item) => item.id === activePage)?.label ?? 'SignSense AI';

  return (
    <header className="sticky top-0 z-20 flex h-16 items-center justify-between gap-4 border-b border-[#33302D] bg-[#171615]/95 px-4 sm:px-6">
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation menu"
          className="rounded-lg border border-[#33302D] bg-[#22201E] p-2 text-[#A39D95] hover:text-[#F3F1ED] lg:hidden cursor-pointer"
        >
          <Menu className="h-4 w-4" aria-hidden="true" />
        </button>
        <div>
          <h1 className="text-base font-semibold tracking-tight text-[#F3F1ED] sm:text-lg">
            {currentTitle}
          </h1>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <StatusBadge tone="accent" className="hidden sm:inline-flex">
          Mode: {mode} → {activePipeline}
        </StatusBadge>
        <StatusBadge tone="neutral" className="hidden md:inline-flex font-mono">
          {fps.toFixed(1)} FPS · {latencyMs.toFixed(1)} ms
        </StatusBadge>
        <StatusBadge tone="green">
          <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
          100% Local CPU
        </StatusBadge>
      </div>
    </header>
  );
}

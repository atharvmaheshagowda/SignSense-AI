import { Aperture, Menu, Zap } from 'lucide-react';
import { NAV_ITEMS } from '../../data/navigation';
import type { PageId } from '../../types/signSense';
import { StatusIndicator } from '../ui/StatusIndicator';

interface MainHeaderProps {
  activePage: PageId;
  cameraActive: boolean;
  latencyMs: number;
  fps: number;
  onOpenMobileMenu: () => void;
}

export function MainHeader({
  activePage,
  cameraActive,
  latencyMs,
  fps,
  onOpenMobileMenu,
}: MainHeaderProps) {
  const current =
    NAV_ITEMS.find((item) => item.id === activePage) ?? NAV_ITEMS[1];

  return (
    <header className="flex flex-wrap items-center justify-between gap-3 px-5 pt-3.5 pb-2.5 sm:px-6">
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation menu"
          className="rounded-[10px] border border-[#38332F] bg-[#22201E] p-2 text-[#A7A09A] hover:text-[#F3F1ED] lg:hidden cursor-pointer"
        >
          <Menu className="h-4.5 w-4.5" aria-hidden="true" />
        </button>
        <div className="min-w-0">
          <h1 className="text-[24px] sm:text-[27px] xl:text-[29px] font-semibold tracking-tight text-[#F3F1ED] leading-tight">
            {current.label}
          </h1>
          <p className="mt-0.5 text-[12.5px] text-[#A7A09A] truncate">
            {current.subtitle}
          </p>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2.5">
        <StatusIndicator
          dotColor={cameraActive ? 'green' : 'muted'}
          pulse={cameraActive}
        >
          <span>Camera: {cameraActive ? 'ON' : 'OFF'}</span>
        </StatusIndicator>

        <StatusIndicator
          icon={<Zap className="h-3.5 w-3.5 text-[#D97736]" aria-hidden="true" />}
        >
          <span className="tabular-nums">
            Inference:{' '}
            {cameraActive || latencyMs > 0 ? `${latencyMs.toFixed(1)} ms` : '—'}
          </span>
        </StatusIndicator>

        <StatusIndicator
          icon={
            <Aperture className="h-3.5 w-3.5 text-[#A7A09A]" aria-hidden="true" />
          }
        >
          <span className="tabular-nums">
            FPS: {cameraActive || fps > 0 ? fps.toFixed(1) : '0.0'}
          </span>
        </StatusIndicator>
      </div>
    </header>
  );
}

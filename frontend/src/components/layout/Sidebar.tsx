import { motion } from 'motion/react';
import { Hand, X } from 'lucide-react';
import { NAV_ITEMS } from '../../data/navigation';
import type { PageId } from '../../types/signSense';
import { StatusBadge } from '../ui/StatusBadge';

interface SidebarProps {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  backendConnected: boolean;
  backendChecking: boolean;
}

export function Sidebar({
  activePage,
  onNavigate,
  mobileOpen,
  onCloseMobile,
  backendConnected,
  backendChecking,
}: SidebarProps) {
  const navContent = (
    <div className="flex h-full flex-col justify-between bg-[#141312] border-r border-[#33302D] px-3.5 py-4">
      <div>
        <div className="flex items-center justify-between px-2 pb-5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-[#D97736] text-[#F3F1ED] shadow-sm">
              <Hand className="h-4.5 w-4.5" aria-hidden="true" />
            </div>
            <div>
              <p className="text-sm font-semibold tracking-tight text-[#F3F1ED]">
                SignSense AI
              </p>
              <p className="text-[11px] text-[#A39D95]">Offline ASL Studio</p>
            </div>
          </div>
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close navigation menu"
            className="rounded-lg p-1.5 text-[#A39D95] hover:bg-[#22201E] hover:text-[#F3F1ED] lg:hidden cursor-pointer"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <nav aria-label="Primary navigation" className="space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                aria-current={active ? 'page' : undefined}
                onClick={() => {
                  onNavigate(item.id);
                  onCloseMobile();
                }}
                className={`relative flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D97736] cursor-pointer ${
                  active ? 'text-[#F3F1ED]' : 'text-[#A39D95] hover:bg-[#22201E] hover:text-[#F3F1ED]'
                }`}
              >
                {active && (
                  <motion.span
                    layoutId="sidebar-active-item"
                    transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                    className="absolute inset-0 rounded-lg border border-[#D97736]/45 bg-[#D97736]/15"
                    aria-hidden="true"
                  />
                )}
                <Icon
                  className={`relative z-10 h-4 w-4 ${active ? 'text-[#D97736]' : 'text-[#A39D95]'}`}
                  aria-hidden="true"
                />
                <span className="relative z-10">{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      <div className="rounded-lg border border-[#33302D] bg-[#22201E] p-3">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-[#A39D95]">
            Backend API
          </span>
          <StatusBadge
            tone={backendConnected ? 'green' : backendChecking ? 'neutral' : 'accent'}
            dot
            pulse={backendConnected}
          >
            {backendConnected ? 'Connected' : backendChecking ? 'Checking' : 'Offline UI'}
          </StatusBadge>
        </div>
        <p className="mt-2 text-xs leading-relaxed text-[#A39D95]">
          {backendConnected
            ? 'FastAPI bridge at 127.0.0.1:8000 is healthy.'
            : 'Start FastAPI backend to link live engine; preview controls remain active.'}
        </p>
      </div>
    </div>
  );

  return (
    <>
      <aside className="hidden w-64 shrink-0 lg:block">{navContent}</aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div
            className="fixed inset-0 bg-black/70"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside className="relative z-10 w-68 max-w-[82vw]">{navContent}</aside>
        </div>
      )}
    </>
  );
}

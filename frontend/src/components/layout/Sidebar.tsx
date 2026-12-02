import { motion } from 'motion/react';
import { X } from 'lucide-react';
import { NAV_ITEMS } from '../../data/navigation';
import type { SystemStatusResponse } from '../../services/systemApi';
import type { PageId } from '../../types/signSense';
import { SystemReadiness } from './SystemReadiness';

interface SidebarProps {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  backendConnected: boolean;
  backendChecking: boolean;
  backendVersion?: string | null;
  systemStatus: SystemStatusResponse | null;
  cameraActive?: boolean;
}

function BrandHandMark() {
  return (
    <svg
      viewBox="0 0 32 32"
      className="h-8 w-8 text-[#171615]"
      fill="currentColor"
      aria-hidden="true"
    >
      <path d="M15.6 4.2c.9 0 1.6.7 1.6 1.6v8.4h1.1V5.7c0-.9.7-1.6 1.6-1.6s1.6.7 1.6 1.6v9.1h1.1V8.4c0-.9.7-1.6 1.6-1.6s1.6.7 1.6 1.6v10.2c0 4.9-3.6 8.8-8.7 8.8-3.5 0-6.5-1.9-7.9-5l-2.6-5.5c-.4-.8-.1-1.7.7-2.1.7-.4 1.6-.1 2.1.6l1.9 3.1V7.3c0-.9.7-1.6 1.6-1.6s1.6.7 1.6 1.6v6.9h1.1V5.8c0-.9.7-1.6 1.6-1.6Z" />
    </svg>
  );
}

export function Sidebar({
  activePage,
  onNavigate,
  mobileOpen,
  onCloseMobile,
  backendConnected,
  backendChecking,
  backendVersion,
  systemStatus,
  cameraActive = false,
}: SidebarProps) {
  const navContent = (
    <div className="flex h-full flex-col justify-between bg-[#171615] border-r border-[#2D2926] px-4 py-4.5 xl:px-5 xl:py-5 overflow-y-auto ss-scrollbar">
      <div>
        <div className="flex items-start justify-between gap-2 pb-5">
          <div className="flex items-center gap-3">
            <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-[14px] bg-[#D97736] shadow-sm">
              <BrandHandMark />
            </div>
            <div className="min-w-0">
              <p className="text-[20px] font-semibold tracking-tight leading-tight text-[#F3F1ED]">
                SignSense AI
              </p>
              <p className="mt-0.5 text-[12px] text-[#A7A09A] truncate">
                AI-Powered ASL Recognition
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close navigation menu"
            className="rounded-lg p-1.5 text-[#A7A09A] hover:bg-[#22201E] hover:text-[#F3F1ED] lg:hidden cursor-pointer"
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
                className={`relative flex w-full items-center gap-3.5 rounded-[12px] px-3.5 py-2.5 text-[14.5px] font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D97736] cursor-pointer ${
                  active
                    ? 'text-[#F3F1ED]'
                    : 'text-[#C8C2BC] hover:bg-[#22201E] hover:text-[#F3F1ED]'
                }`}
              >
                {active && (
                  <motion.span
                    layoutId="sidebar-active-item"
                    transition={{ type: 'spring', stiffness: 420, damping: 34 }}
                    className="absolute inset-0 rounded-[12px] bg-[#D97736] shadow-sm"
                    aria-hidden="true"
                  />
                )}
                <Icon
                  className={`relative z-10 h-4.5 w-4.5 shrink-0 ${
                    active ? 'text-[#F3F1ED]' : 'text-[#D6D0C9]'
                  }`}
                  aria-hidden="true"
                />
                <span className="relative z-10 truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      <div className="space-y-2.5 pt-3">
        <SystemReadiness
          backendConnected={backendConnected}
          backendChecking={backendChecking}
          systemStatus={systemStatus}
          cameraActive={cameraActive}
        />
        <div className="px-1 text-[11.5px] text-[#77716B] flex items-center gap-2">
          <span>{backendVersion ? `v${backendVersion}` : 'Offline Build'}</span>
          <span aria-hidden="true">|</span>
          <span>Local AI Engine</span>
        </div>
      </div>
    </div>
  );

  return (
    <>
      <aside className="hidden lg:block lg:w-[258px] xl:w-[288px] 2xl:w-[304px] shrink-0 sticky top-0 h-screen">
        {navContent}
      </aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div
            className="fixed inset-0 bg-black/70"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside className="relative z-10 w-[290px] max-w-[85vw] h-full">
            {navContent}
          </aside>
        </div>
      )}
    </>
  );
}

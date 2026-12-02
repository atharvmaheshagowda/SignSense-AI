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
  handDetectorActive?: boolean;
  handDetectorError?: string | null;
}

function SignSenseBrandMark() {
  return (
    <svg
      viewBox="0 0 56 56"
      className="h-11 w-11 shrink-0 select-none"
      fill="none"
      aria-hidden="true"
    >
      {/* Freestanding rounded orange 5-finger palm silhouette */}
      <path
        d="M8 20.5 C8 18.2 9.8 16.5 11.9 16.5 C14 16.5 15.6 18.2 15.6 20.5 V28.5 H16.8 V12.5 C16.8 10.1 18.6 8.3 20.7 8.3 C22.8 8.3 24.6 10.1 24.6 12.5 V27 H25.8 V10 C25.8 7.6 27.6 5.8 29.7 5.8 C31.8 5.8 33.6 7.6 33.6 10 V27 H34.8 V13.5 C34.8 11.2 36.5 9.5 38.6 9.5 C40.7 9.5 42.4 11.2 42.4 13.5 V31.5 C42.4 32.3 43.1 32.5 43.7 31.6 L46.2 27.5 C47.4 25.5 50 24.9 51.9 26.2 C53.7 27.4 54.1 29.9 52.8 31.9 L44.9 44.1 C41.9 48.7 36.9 51.5 30.8 51.5 H24.5 C15.2 51.5 8 44.2 8 34.8 V20.5 Z"
        fill="#E07D3A"
      />
      {/* Signature palm cutout dot & winged chevron */}
      <circle cx="29.5" cy="31.5" r="1.4" fill="#171615" />
      <path
        d="M21 34.5 C24.5 36.2 29.2 36.4 35.5 33.5 C33 36.6 31.2 38.8 29.8 44.5 C29.5 45.4 28.4 45.4 28 44.5 C26.6 40.5 24.6 38.5 21 34.5 Z"
        fill="#171615"
      />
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
  handDetectorActive = false,
  handDetectorError = null,
}: SidebarProps) {
  const navContent = (
    <div className="flex h-full flex-col justify-between bg-[#171615] border-r border-[#2D2926] px-4 py-4.5 xl:px-5 xl:py-5 overflow-y-auto ss-scrollbar">
      <div>
        <div className="flex items-start justify-between gap-2 pb-5">
          <div className="flex items-center gap-3">
            <SignSenseBrandMark />
            <div className="min-w-0">
              <p className="text-[21px] font-bold tracking-tight leading-tight text-[#F3F1ED]">
                SignSense AI
              </p>
              <p className="mt-0.5 text-[12px] text-[#C4BDB6] truncate">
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
          handDetectorActive={handDetectorActive}
          handDetectorError={handDetectorError}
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

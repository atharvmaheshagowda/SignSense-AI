import { useState, type ReactNode } from 'react';
import type { ActivePipeline, PageId, RecognitionMode } from '../../types/signSense';
import { Sidebar } from './Sidebar';
import { TopBar } from './TopBar';

interface AppShellProps {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  mode: RecognitionMode;
  activePipeline: ActivePipeline;
  latencyMs: number;
  fps: number;
  backendConnected: boolean;
  backendChecking: boolean;
  children: ReactNode;
}

export function AppShell({
  activePage,
  onNavigate,
  mode,
  activePipeline,
  latencyMs,
  fps,
  backendConnected,
  backendChecking,
  children,
}: AppShellProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <div className="flex min-h-screen bg-[#171615] text-[#F3F1ED]">
      <Sidebar
        activePage={activePage}
        onNavigate={onNavigate}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
        backendConnected={backendConnected}
        backendChecking={backendChecking}
      />
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar
          activePage={activePage}
          mode={mode}
          activePipeline={activePipeline}
          latencyMs={latencyMs}
          fps={fps}
          onOpenMobileMenu={() => setMobileOpen(true)}
        />
        <main className="mx-auto w-full max-w-7xl flex-1 p-4 sm:p-6">
          {children}
        </main>
      </div>
    </div>
  );
}

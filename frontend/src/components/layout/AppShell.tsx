import { useState, type ReactNode } from 'react';
import type { SystemStatusResponse } from '../../services/systemApi';
import type { PageId } from '../../types/signSense';
import { MainHeader } from './MainHeader';
import { Sidebar } from './Sidebar';

interface AppShellProps {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  latencyMs: number;
  fps: number;
  cameraActive?: boolean;
  headerCameraActive?: boolean;
  handDetectorActive?: boolean;
  handDetectorError?: string | null;
  backendConnected: boolean;
  backendChecking: boolean;
  backendVersion?: string | null;
  systemStatus?: SystemStatusResponse | null;
  children: ReactNode;
}

export function AppShell({
  activePage,
  onNavigate,
  latencyMs,
  fps,
  cameraActive = false,
  headerCameraActive,
  handDetectorActive = false,
  handDetectorError = null,
  backendConnected,
  backendChecking,
  backendVersion = null,
  systemStatus = null,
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
        backendVersion={backendVersion}
        systemStatus={systemStatus}
        cameraActive={cameraActive}
        handDetectorActive={handDetectorActive}
        handDetectorError={handDetectorError}
      />
      <div className="flex min-w-0 flex-1 flex-col">
        <MainHeader
          activePage={activePage}
          cameraActive={headerCameraActive ?? cameraActive}
          latencyMs={latencyMs}
          fps={fps}
          onOpenMobileMenu={() => setMobileOpen(true)}
        />
        <main className="w-full flex-1 px-5 pb-4 pt-1 sm:px-6">
          {children}
        </main>
      </div>
    </div>
  );
}

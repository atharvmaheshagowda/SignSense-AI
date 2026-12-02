import { useCallback, useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { DEFAULT_SETTINGS } from './data/mockData';
import {
  getSettings,
  runtimeToUiSettings,
  uiToRuntimeSettings,
  updateSettings,
} from './services/systemApi';
import type {
  ActivePipeline,
  PageId,
  RecognitionMode,
  SignSenseSettings,
} from './types/signSense';
import { AppShell } from './components/layout/AppShell';
import { ToastViewport } from './components/ui/Toast';
import { useBackend } from './hooks/useBackend';
import { useToast } from './hooks/useToast';
import { AnalyticsPage } from './pages/AnalyticsPage';
import { DatasetPage } from './pages/DatasetPage';
import { HistoryPage } from './pages/HistoryPage';
import { LiveRecognitionPage } from './pages/LiveRecognitionPage';
import { ModelTrainingPage } from './pages/ModelTrainingPage';
import { OverviewPage } from './pages/OverviewPage';
import { SettingsPage } from './pages/SettingsPage';

export function App() {
  const [activePage, setActivePage] = useState<PageId>('live');
  const [mode, setMode] = useState<RecognitionMode>('AUTO');
  const [activePipeline, setActivePipeline] = useState<ActivePipeline>('STATIC');
  const [fps, setFps] = useState<number>(0);
  const [latencyMs, setLatencyMs] = useState<number>(0);
  const [headerCameraActive, setHeaderCameraActive] = useState<boolean>(false);
  const [liveHardware, setLiveHardware] = useState<{
    cameraRunning: boolean;
    handDetectorReady: boolean;
    detectorError: string | null;
  }>({
    cameraRunning: false,
    handDetectorReady: false,
    detectorError: null,
  });
  const [settings, setSettings] = useState<SignSenseSettings>(DEFAULT_SETTINGS);
  const { toasts, push, dismiss } = useToast();
  const backend = useBackend();
  const { connected: backendConnected, refresh: refreshBackend } = backend;
  const syncedInitialSettingsRef = useRef(false);
  const prevCameraRunningRef = useRef(false);

  const handleHardwareStateChange = useCallback(
    (next: {
      cameraRunning: boolean;
      handDetectorReady: boolean;
      detectorError: string | null;
    }) => {
      setLiveHardware((prev) => {
        if (
          prev.cameraRunning === next.cameraRunning &&
          prev.handDetectorReady === next.handDetectorReady &&
          prev.detectorError === next.detectorError
        ) {
          return prev;
        }
        return next;
      });
    },
    []
  );

  // Refresh backend /api/system/status immediately when camera starts/stops or page switches
  useEffect(() => {
    if (!backendConnected) {
      prevCameraRunningRef.current = false;
      return;
    }
    if (prevCameraRunningRef.current !== liveHardware.cameraRunning) {
      prevCameraRunningRef.current = liveHardware.cameraRunning;
      void refreshBackend();
    }
  }, [backendConnected, refreshBackend, liveHardware.cameraRunning]);

  useEffect(() => {
    if (!backendConnected) return;
    void refreshBackend();
  }, [activePage, backendConnected, refreshBackend]);

  // Restore persisted backend settings once connection comes online
  useEffect(() => {
    if (!backend.connected) {
      syncedInitialSettingsRef.current = false;
      return undefined;
    }
    if (syncedInitialSettingsRef.current) return undefined;

    const timer = globalThis.setTimeout(() => {
      void getSettings()
        .then((remote) => {
          const ui = runtimeToUiSettings(remote);
          setSettings(ui);
          setMode(ui.defaultMode);
          syncedInitialSettingsRef.current = true;
        })
        .catch(() => {
          // Will retry on next health tick
        });
    }, 0);
    return () => globalThis.clearTimeout(timer);
  }, [backend.connected]);

  const handleToggleAutoSpeak = (enabled: boolean) => {
    const nextSettings: SignSenseSettings = { ...settings, autoSpeak: enabled };
    setSettings(nextSettings);
    if (backend.connected) {
      void updateSettings(uiToRuntimeSettings(nextSettings))
        .then((saved) => {
          setSettings(runtimeToUiSettings(saved));
        })
        .catch((err: unknown) => {
          push(
            'Auto-Speak sync failed',
            err instanceof Error ? err.message : 'Unable to save setting.',
            'warning'
          );
        });
    }
  };

  const confidenceThreshold =
    activePipeline === 'DYNAMIC'
      ? settings.dynamicConfidenceThreshold
      : settings.staticConfidenceThreshold;

  const cameraActive =
    headerCameraActive ||
    liveHardware.cameraRunning ||
    Boolean(backend.systemStatus?.camera.ready);
  const sidebarCameraActive =
    liveHardware.cameraRunning || Boolean(backend.systemStatus?.camera.ready);
  const handDetectorActive =
    liveHardware.handDetectorReady ||
    Boolean(backend.systemStatus?.hand_detector.ready);

  return (
    <>
      <AppShell
        activePage={activePage}
        onNavigate={setActivePage}
        latencyMs={latencyMs}
        fps={fps}
        cameraActive={sidebarCameraActive}
        headerCameraActive={cameraActive}
        handDetectorActive={handDetectorActive}
        handDetectorError={liveHardware.detectorError}
        backendConnected={backend.connected}
        backendChecking={backend.checking}
        backendVersion={backend.health?.version ?? null}
        systemStatus={backend.systemStatus}
      >
        <AnimatePresence mode="wait">
          <motion.div
            key={activePage}
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            transition={{ duration: 0.16 }}
          >
            {activePage === 'overview' && (
              <OverviewPage
                onNavigate={setActivePage}
                backendConnected={backend.connected}
                liveSystemStatus={backend.systemStatus}
                cameraActive={sidebarCameraActive}
                handDetectorActive={handDetectorActive}
                handDetectorError={liveHardware.detectorError}
              />
            )}
            {activePage === 'live' && (
              <LiveRecognitionPage
                mode={mode}
                onModeChange={setMode}
                activePipeline={activePipeline}
                onPipelineChange={setActivePipeline}
                confidenceThreshold={confidenceThreshold}
                autoSpeak={settings.autoSpeak}
                onToggleAutoSpeak={handleToggleAutoSpeak}
                onNotify={push}
                onMetricsChange={(nextFps, nextLat) => {
                  setFps(nextFps);
                  setLatencyMs(nextLat);
                }}
                onCameraActiveChange={setHeaderCameraActive}
                onHardwareStateChange={handleHardwareStateChange}
                backendConnected={backend.connected}
              />
            )}
            {activePage === 'dataset' && (
              <DatasetPage
                onNotify={push}
                backendConnected={backend.connected}
              />
            )}
            {activePage === 'training' && (
              <ModelTrainingPage
                onNotify={push}
                backendConnected={backend.connected}
              />
            )}
            {activePage === 'analytics' && (
              <AnalyticsPage backendConnected={backend.connected} />
            )}
            {activePage === 'history' && (
              <HistoryPage
                onNotify={push}
                backendConnected={backend.connected}
              />
            )}
            {activePage === 'settings' && (
              <SettingsPage
                settings={settings}
                onUpdateSettings={(next) => {
                  setSettings(next);
                  syncedInitialSettingsRef.current = true;
                }}
                onNotify={push}
                backendConnected={backend.connected}
              />
            )}
          </motion.div>
        </AnimatePresence>
      </AppShell>
      <ToastViewport toasts={toasts} onDismiss={dismiss} />
    </>
  );
}

export default App;

import { useEffect, useRef, useState } from 'react';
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
  const [liveCameraActive, setLiveCameraActive] = useState<boolean>(false);
  const [settings, setSettings] = useState<SignSenseSettings>(DEFAULT_SETTINGS);
  const { toasts, push, dismiss } = useToast();
  const backend = useBackend();
  const syncedInitialSettingsRef = useRef(false);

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
    liveCameraActive || Boolean(backend.systemStatus?.camera.ready);

  return (
    <>
      <AppShell
        activePage={activePage}
        onNavigate={setActivePage}
        latencyMs={latencyMs}
        fps={fps}
        cameraActive={cameraActive}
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
                onCameraActiveChange={setLiveCameraActive}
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

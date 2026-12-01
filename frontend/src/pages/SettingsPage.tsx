import { useCallback, useEffect, useState } from 'react';
import { RefreshCw, RotateCcw, Save, Server, ShieldCheck } from 'lucide-react';
import { DEFAULT_SETTINGS } from '../data/mockData';
import type { ToastTone } from '../hooks/useToast';
import { ApiError } from '../services/api';
import {
  getSettings,
  getSystemStatus,
  listCameras,
  runtimeToUiSettings,
  uiToRuntimeSettings,
  updateSettings,
  type SystemStatusResponse,
} from '../services/systemApi';
import type { RecognitionMode, SignSenseSettings } from '../types/signSense';
import { Button } from '../components/ui/Button';
import { Card, CardHeader } from '../components/ui/Card';
import { Modal } from '../components/ui/Modal';
import { StatusBadge } from '../components/ui/StatusBadge';

interface SettingsPageProps {
  settings: SignSenseSettings;
  onUpdateSettings: (next: SignSenseSettings) => void;
  onNotify: (title: string, message?: string, tone?: ToastTone) => void;
  backendConnected: boolean;
}

export function SettingsPage({
  settings,
  onUpdateSettings,
  onNotify,
  backendConnected,
}: SettingsPageProps) {
  const [draft, setDraft] = useState<SignSenseSettings>(settings);
  const [cameraIndices, setCameraIndices] = useState<number[]>([0]);
  const [systemStatus, setSystemStatus] = useState<SystemStatusResponse | null>(
    null
  );
  const [saving, setSaving] = useState(false);
  const [probingCameras, setProbingCameras] = useState(false);
  const [resetModalOpen, setResetModalOpen] = useState(false);

  const loadBackendSettings = useCallback(async () => {
    try {
      const [remote, sys, cams] = await Promise.all([
        getSettings(),
        getSystemStatus(),
        listCameras(),
      ]);
      const mapped = runtimeToUiSettings(remote);
      setDraft(mapped);
      onUpdateSettings(mapped);
      setSystemStatus(sys);
      setCameraIndices(cams.available_indices);
    } catch {
      // Keep local draft; status cards reflect offline state cleanly
    }
  }, [onUpdateSettings]);

  useEffect(() => {
    if (!backendConnected) return undefined;
    const t = globalThis.setTimeout(() => {
      void loadBackendSettings();
    }, 0);
    return () => globalThis.clearTimeout(t);
  }, [backendConnected, loadBackendSettings]);

  const validateDraft = (candidate: SignSenseSettings): string | null => {
    if (
      candidate.motionExitThreshold > candidate.motionEnterThreshold
    ) {
      return 'Motion exit threshold must be less than or equal to motion enter threshold.';
    }
    if (
      candidate.staticConfidenceThreshold < 0.1 ||
      candidate.staticConfidenceThreshold > 1.0
    ) {
      return 'Static confidence threshold must be between 10% and 100%.';
    }
    if (
      candidate.dynamicConfidenceThreshold < 0.1 ||
      candidate.dynamicConfidenceThreshold > 1.0
    ) {
      return 'Dynamic confidence threshold must be between 10% and 100%.';
    }
    return null;
  };

  const handleSave = async () => {
    const errText = validateDraft(draft);
    if (errText) {
      onNotify('Invalid settings', errText, 'warning');
      return;
    }

    setSaving(true);
    try {
      const saved = await updateSettings(uiToRuntimeSettings(draft));
      const mapped = runtimeToUiSettings(saved);
      setDraft(mapped);
      onUpdateSettings(mapped);
      onNotify(
        'Settings saved locally',
        'Validated, applied to AI engine, and persisted to data/runtime/settings.json.',
        'success'
      );
    } catch (err) {
      const message =
        err instanceof ApiError
          ? err.message
          : 'Unable to save settings while backend is offline.';
      onNotify('Save failed', message, 'warning');
    } finally {
      setSaving(false);
    }
  };

  const handleConfirmReset = async () => {
    setResetModalOpen(false);
    setSaving(true);
    try {
      const saved = await updateSettings(uiToRuntimeSettings(DEFAULT_SETTINGS));
      const mapped = runtimeToUiSettings(saved);
      setDraft(mapped);
      onUpdateSettings(mapped);
      onNotify('Defaults restored', 'Calibrated settings persisted cleanly.', 'info');
    } catch {
      setDraft(DEFAULT_SETTINGS);
      onUpdateSettings(DEFAULT_SETTINGS);
      onNotify('Defaults applied locally', 'Backend offline; connect to persist.', 'warning');
    } finally {
      setSaving(false);
    }
  };

  const handleProbeCameras = async () => {
    setProbingCameras(true);
    try {
      const res = await listCameras();
      setCameraIndices(res.available_indices);
      onNotify(
        'Camera devices refreshed',
        `Detected device index(es): ${res.available_indices.join(', ')}`,
        'info'
      );
    } catch (err) {
      onNotify(
        'Camera scan failed',
        err instanceof Error ? err.message : 'Backend offline',
        'warning'
      );
    } finally {
      setProbingCameras(false);
    }
  };

  return (
    <div className="space-y-5">
      {/* Startup & Backend Status Strip */}
      <Card className="p-5">
        <CardHeader
          title="Backend Connection & Startup Status"
          subtitle="All settings below map directly to active Python AI engine components"
          action={
            <StatusBadge tone={backendConnected ? 'green' : 'red'} dot>
              <Server className="h-3.5 w-3.5" aria-hidden="true" />
              {backendConnected ? 'Backend Connected' : 'Backend Disconnected'}
            </StatusBadge>
          }
        />
        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4 text-xs">
          <div className="rounded-lg ss-surface-inset p-3">
            <p className="text-[#857F78]">Static SVM Model</p>
            <p className="mt-1 font-medium text-[#F3F1ED]">
              {systemStatus?.static_model.ready ? 'Loaded & Ready' : systemStatus ? systemStatus.static_model.detail : 'Unavailable'}
            </p>
          </div>
          <div className="rounded-lg ss-surface-inset p-3">
            <p className="text-[#857F78]">Dynamic LSTM Model</p>
            <p className="mt-1 font-medium text-[#F3F1ED]">
              {systemStatus?.dynamic_model.ready ? 'Loaded & Ready' : systemStatus ? systemStatus.dynamic_model.detail : 'Unavailable'}
            </p>
          </div>
          <div className="rounded-lg ss-surface-inset p-3">
            <p className="text-[#857F78]">Hand Landmarker</p>
            <p className="mt-1 font-medium text-[#F3F1ED]">
              {systemStatus?.hand_detector.available ? 'Asset Ready' : systemStatus ? 'Asset Missing' : 'Unavailable'}
            </p>
          </div>
          <div className="rounded-lg ss-surface-inset p-3">
            <p className="text-[#857F78]">Offline Speech</p>
            <p className="mt-1 font-medium text-[#F3F1ED]">
              {systemStatus ? systemStatus.speech_engine.detail : 'Unavailable'}
            </p>
          </div>
        </div>
      </Card>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <Card className="p-5 space-y-4">
          <CardHeader
            title="Mode, Camera & Stabilization"
            subtitle="Thresholds applied live to ModeManager, SignRecognizer, and DynamicSignRecognizer"
          />

          <div className="space-y-3.5">
            <div>
              <label
                htmlFor="default-mode-select"
                className="block text-xs text-[#F3F1ED]"
              >
                Default Startup Recognition Mode
              </label>
              <select
                id="default-mode-select"
                value={draft.defaultMode}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    defaultMode: e.target.value as RecognitionMode,
                  })
                }
                className="mt-1.5 w-full rounded-lg border border-[#33302D] bg-[#171615] px-3 py-2 text-xs text-[#F3F1ED] focus:border-[#D97736] focus:outline-none"
              >
                <option value="AUTO">AUTO (Motion-based static/dynamic routing)</option>
                <option value="STATIC">STATIC (Locked to SVM letters)</option>
                <option value="DYNAMIC">DYNAMIC (Locked to LSTM word gestures)</option>
              </select>
            </div>

            <div>
              <div className="flex items-center justify-between text-xs text-[#F3F1ED]">
                <label htmlFor="camera-device-select">Camera Device Index</label>
                <button
                  type="button"
                  disabled={!backendConnected || probingCameras}
                  onClick={() => void handleProbeCameras()}
                  className="inline-flex items-center gap-1 text-[11px] text-[#D97736] hover:underline disabled:opacity-50 cursor-pointer"
                >
                  <RefreshCw className="h-3 w-3" />
                  Scan Devices
                </button>
              </div>
              <select
                id="camera-device-select"
                value={draft.cameraIndex}
                onChange={(e) =>
                  setDraft({ ...draft, cameraIndex: Number(e.target.value) })
                }
                className="mt-1.5 w-full rounded-lg border border-[#33302D] bg-[#171615] px-3 py-2 text-xs text-[#F3F1ED] focus:border-[#D97736] focus:outline-none"
              >
                {Array.from(new Set([0, 1, 2, ...cameraIndices, draft.cameraIndex]))
                  .sort((a, b) => a - b)
                  .map((idx) => (
                    <option key={idx} value={idx}>
                      Camera Index {idx}
                      {cameraIndices.includes(idx) ? ' (Detected)' : ''}
                    </option>
                  ))}
              </select>
            </div>

            <label className="block text-xs text-[#F3F1ED]">
              <div className="flex justify-between">
                <span>Static Confidence Threshold</span>
                <span className="font-mono text-[#D97736]">
                  {Math.round(draft.staticConfidenceThreshold * 100)}%
                </span>
              </div>
              <input
                type="range"
                min={0.3}
                max={0.95}
                step={0.05}
                value={draft.staticConfidenceThreshold}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    staticConfidenceThreshold: Number(e.target.value),
                  })
                }
                className="mt-1.5 w-full accent-[#D97736]"
              />
            </label>

            <label className="block text-xs text-[#F3F1ED]">
              <div className="flex justify-between">
                <span>Dynamic Confidence Threshold</span>
                <span className="font-mono text-[#D97736]">
                  {Math.round(draft.dynamicConfidenceThreshold * 100)}%
                </span>
              </div>
              <input
                type="range"
                min={0.35}
                max={0.95}
                step={0.05}
                value={draft.dynamicConfidenceThreshold}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    dynamicConfidenceThreshold: Number(e.target.value),
                  })
                }
                className="mt-1.5 w-full accent-[#D97736]"
              />
            </label>

            <label className="block text-xs text-[#F3F1ED]">
              <div className="flex justify-between">
                <span>Duplicate Sign Cooldown</span>
                <span className="font-mono text-[#F3F1ED]">
                  {draft.duplicateCooldownSeconds.toFixed(1)}s
                </span>
              </div>
              <input
                type="range"
                min={0.5}
                max={3.5}
                step={0.25}
                value={draft.duplicateCooldownSeconds}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    duplicateCooldownSeconds: Number(e.target.value),
                  })
                }
                className="mt-1.5 w-full accent-[#D97736]"
              />
            </label>
          </div>
        </Card>

        <Card className="p-5 space-y-4">
          <CardHeader
            title="Auto-Mode, Preview & Offline Speech"
            subtitle="Motion hysteresis thresholds, preview mirroring, and Windows System.Speech"
          />

          <div className="space-y-3.5">
            <label className="block text-xs text-[#F3F1ED]">
              <div className="flex justify-between">
                <span>Dynamic Inference Cadence</span>
                <span className="font-mono text-[#D97736]">
                  {draft.dynamicInferenceIntervalMs} ms
                </span>
              </div>
              <input
                type="range"
                min={100}
                max={500}
                step={50}
                value={draft.dynamicInferenceIntervalMs}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    dynamicInferenceIntervalMs: Number(e.target.value),
                  })
                }
                className="mt-1.5 w-full accent-[#D97736]"
              />
            </label>

            <label className="block text-xs text-[#F3F1ED]">
              <div className="flex justify-between">
                <span>Motion Enter Dynamic Threshold</span>
                <span className="font-mono text-[#F3F1ED]">
                  {draft.motionEnterThreshold.toFixed(3)}
                </span>
              </div>
              <input
                type="range"
                min={0.01}
                max={0.06}
                step={0.005}
                value={draft.motionEnterThreshold}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    motionEnterThreshold: Number(e.target.value),
                  })
                }
                className="mt-1.5 w-full accent-[#D97736]"
              />
            </label>

            <label className="block text-xs text-[#F3F1ED]">
              <div className="flex justify-between">
                <span>Motion Exit Dynamic Threshold</span>
                <span className="font-mono text-[#F3F1ED]">
                  {draft.motionExitThreshold.toFixed(3)}
                </span>
              </div>
              <input
                type="range"
                min={0.002}
                max={0.04}
                step={0.002}
                value={draft.motionExitThreshold}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    motionExitThreshold: Number(e.target.value),
                  })
                }
                className="mt-1.5 w-full accent-[#D97736]"
              />
            </label>

            <label className="block text-xs text-[#F3F1ED]">
              <div className="flex justify-between">
                <span>Windows Speech Rate</span>
                <span className="font-mono text-[#D97736]">
                  {draft.speechRate > 0 ? `+${draft.speechRate}` : draft.speechRate}
                </span>
              </div>
              <input
                type="range"
                min={-5}
                max={5}
                step={1}
                value={draft.speechRate}
                onChange={(e) =>
                  setDraft({ ...draft, speechRate: Number(e.target.value) })
                }
                className="mt-1.5 w-full accent-[#D97736]"
              />
            </label>

            <div className="flex flex-col gap-2.5 pt-1 text-xs text-[#F3F1ED]">
              <label className="inline-flex items-center justify-between rounded-lg ss-surface-inset px-3.5 py-2.5 cursor-pointer">
                <span>Auto-speak stabilized dynamic words</span>
                <input
                  type="checkbox"
                  checked={draft.autoSpeak}
                  onChange={(e) =>
                    setDraft({ ...draft, autoSpeak: e.target.checked })
                  }
                  className="h-4 w-4 accent-[#D97736]"
                />
              </label>
              <label className="inline-flex items-center justify-between rounded-lg ss-surface-inset px-3.5 py-2.5 cursor-pointer">
                <span>Horizontally mirror webcam preview</span>
                <input
                  type="checkbox"
                  checked={draft.mirrorCamera}
                  onChange={(e) =>
                    setDraft({ ...draft, mirrorCamera: e.target.checked })
                  }
                  className="h-4 w-4 accent-[#D97736]"
                />
              </label>
            </div>
          </div>
        </Card>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3">
        <span className="inline-flex items-center gap-1.5 text-xs text-[#857F78]">
          <ShieldCheck className="h-4 w-4 text-[#D97736]" aria-hidden="true" />
          Persisted locally to data/runtime/settings.json and restored on restart.
        </span>
        <div className="flex items-center gap-2">
          <Button
            variant="secondary"
            disabled={saving}
            icon={<RotateCcw className="h-4 w-4" />}
            onClick={() => setResetModalOpen(true)}
          >
            Reset Defaults
          </Button>
          <Button
            variant="primary"
            loading={saving}
            disabled={!backendConnected}
            icon={<Save className="h-4 w-4" />}
            onClick={() => void handleSave()}
          >
            Save Settings
          </Button>
        </div>
      </div>

      <Modal
        open={resetModalOpen}
        onClose={() => setResetModalOpen(false)}
        title="Reset settings to defaults?"
        description="Restores calibrated recognition thresholds, AUTO startup mode, and speech defaults."
        footer={
          <>
            <Button variant="secondary" onClick={() => setResetModalOpen(false)}>
              Cancel
            </Button>
            <Button variant="danger" onClick={() => void handleConfirmReset()}>
              Reset
            </Button>
          </>
        }
      >
        <p className="text-xs text-[#A39D95]">
          Thresholds will return to Static 60%, Dynamic 65%, Cooldown 1.5s, Device 0, and Speech Rate 0.
        </p>
      </Modal>
    </div>
  );
}

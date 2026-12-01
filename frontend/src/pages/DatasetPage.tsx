import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  CameraOff,
  CircleDot,
  Database,
  FolderOpen,
  Hand,
  Loader2,
  RefreshCw,
  Square,
} from 'lucide-react';
import { DYNAMIC_PRESET_LABELS } from '../data/mockData';
import type { ToastTone } from '../hooks/useToast';
import { ApiError } from '../services/api';
import {
  getDatasetLabels,
  getDatasetStatus,
  getDatasetStreamUrl,
  startDatasetCamera,
  startDatasetRecording,
  stopDatasetCamera,
  stopDatasetRecording,
  type DatasetLabelsResponse,
  type DatasetLifecycleState,
  type DatasetStatusResponse,
} from '../services/datasetApi';
import { Button } from '../components/ui/Button';
import { Card, CardHeader } from '../components/ui/Card';
import { EmptyState } from '../components/ui/EmptyState';
import { LoadingState } from '../components/ui/LoadingState';
import { StatusBadge } from '../components/ui/StatusBadge';

interface DatasetPageProps {
  onNotify: (title: string, message?: string, tone?: ToastTone) => void;
  backendConnected: boolean;
}

export function DatasetPage({ onNotify, backendConnected }: DatasetPageProps) {
  const [status, setStatus] = useState<DatasetStatusResponse | null>(null);
  const [labelsData, setLabelsData] = useState<DatasetLabelsResponse | null>(null);
  const [selectedLabel, setSelectedLabel] = useState<string>('HELLO');
  const [customLabel, setCustomLabel] = useState<string>('');
  const [loading, setLoading] = useState(true);
  const [clientPhase, setClientPhase] = useState<'NONE' | 'ACQUIRING_CAMERA' | 'SAVING'>('NONE');
  const [streamSession, setStreamSession] = useState(1);
  const [streamReady, setStreamReady] = useState(false);
  const [streamError, setStreamError] = useState<string | null>(null);
  const [pollLostConnection, setPollLostConnection] = useState(false);

  const pollFailuresRef = useRef(0);
  const lastErrorToastRef = useRef<string | null>(null);
  const lastSavedToastRef = useRef<string | null>(null);

  const notifyErrorOnce = useCallback(
    (title: string, message: string) => {
      const key = `${title}:${message}`;
      if (lastErrorToastRef.current === key) return;
      lastErrorToastRef.current = key;
      onNotify(title, message, 'warning');
    },
    [onNotify]
  );

  const loadDataset = useCallback(async (showSpinner = false, forceRefresh = false) => {
    if (showSpinner) setLoading(true);
    try {
      const [nextStatus, nextLabels] = await Promise.all([
        getDatasetStatus(forceRefresh),
        getDatasetLabels(),
      ]);
      setStatus(nextStatus);
      setLabelsData(nextLabels);
      setPollLostConnection(false);
      pollFailuresRef.current = 0;
    } catch {
      setStatus(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const t = globalThis.setTimeout(() => {
      void loadDataset(true);
    }, 0);
    return () => globalThis.clearTimeout(t);
  }, [loadDataset, backendConnected]);

  const effectiveState: DatasetLifecycleState =
    clientPhase === 'ACQUIRING_CAMERA'
      ? 'ACQUIRING_CAMERA'
      : clientPhase === 'SAVING'
        ? 'SAVING'
        : !backendConnected || pollLostConnection
          ? 'IDLE'
          : status?.lifecycle_state ?? 'IDLE';

  const isCameraOpen = Boolean(
    backendConnected &&
      !pollLostConnection &&
      status?.camera_open &&
      status?.camera_owner === 'dataset'
  );
  const isRecording =
    effectiveState === 'RECORDING' && Boolean(status?.recording);
  const isTransitioning =
    effectiveState === 'ACQUIRING_CAMERA' || effectiveState === 'SAVING';

  const pollActive = Boolean(
    backendConnected &&
      (pollLostConnection ||
        status?.camera_owner === 'dataset' ||
        status?.lifecycle_state === 'CAMERA_READY' ||
        status?.lifecycle_state === 'RECORDING' ||
        status?.lifecycle_state === 'ACQUIRING_CAMERA' ||
        status?.lifecycle_state === 'SAVING')
  );

  // Sequential non-overlapping status poll with self-healing recovery
  useEffect(() => {
    if (!pollActive) return undefined;

    let cancelled = false;
    let timerId: ReturnType<typeof globalThis.setTimeout> | null = null;

    const tick = async () => {
      if (cancelled) return;
      let delayMs = 250;
      try {
        const next = await getDatasetStatus();
        if (cancelled) return;
        pollFailuresRef.current = 0;
        setPollLostConnection(false);
        setStatus(next);

        if (
          (next.lifecycle_state === 'CAMERA_READY' ||
            next.lifecycle_state === 'IDLE') &&
          next.last_saved_path &&
          next.last_saved_path !== lastSavedToastRef.current
        ) {
          lastSavedToastRef.current = next.last_saved_path;
          lastErrorToastRef.current = null;
          onNotify(
            'Sequence saved',
            `Saved sample to ${next.last_saved_path}`,
            'success'
          );
          if (next.active_label) {
            setLabelsData((prev) => {
              if (!prev) return prev;
              if (prev.recorded_dynamic_labels.includes(next.active_label)) {
                return prev;
              }
              return {
                ...prev,
                recorded_dynamic_labels: [
                  ...prev.recorded_dynamic_labels,
                  next.active_label,
                ].sort(),
              };
            });
          }
        } else if (!next.recording && next.last_error) {
          notifyErrorOnce('Recording notice', next.last_error);
        }
      } catch {
        if (cancelled) return;
        pollFailuresRef.current += 1;
        delayMs = 1000;
        if (pollFailuresRef.current >= 4) {
          setPollLostConnection(true);
          notifyErrorOnce(
            'Status poll delayed',
            'Retrying FastAPI dataset status automatically...'
          );
        }
      } finally {
        if (!cancelled) {
          timerId = globalThis.setTimeout(() => {
            void tick();
          }, delayMs);
        }
      }
    };

    timerId = globalThis.setTimeout(() => {
      void tick();
    }, 250);

    return () => {
      cancelled = true;
      if (timerId !== null) {
        globalThis.clearTimeout(timerId);
      }
    };
  }, [pollActive, onNotify, notifyErrorOnce]);

  const labelOptions = useMemo(() => {
    const merged = new Set<string>(DYNAMIC_PRESET_LABELS);
    for (const lbl of labelsData?.dynamic_preset_labels ?? []) merged.add(lbl);
    for (const lbl of labelsData?.recorded_dynamic_labels ?? []) merged.add(lbl);
    return Array.from(merged);
  }, [labelsData]);

  const activeLabel = (customLabel.trim() || selectedLabel)
    .toUpperCase()
    .replace(/\s+/g, '_');

  const framesCaptured = status?.frames_captured ?? 0;
  const elapsedSeconds = status?.elapsed_seconds ?? 0;
  const maxDuration = status?.max_duration_seconds ?? 2.5;
  const dynamicCounts = status?.dynamic_counts ?? {};
  const sessionCounts = status?.dynamic_session_counts ?? {};
  const recognitionOwnsCamera =
    !isCameraOpen && status?.camera_owner === 'recognition';

  const handleToggleCamera = async () => {
    if (isTransitioning) return;

    if (isCameraOpen) {
      setClientPhase('SAVING');
      try {
        const stopped = await stopDatasetCamera();
        setStatus(stopped);
        setStreamReady(false);
        setStreamError(null);
        onNotify('Dataset camera stopped', 'Webcam released cleanly.', 'info');
      } catch (err) {
        notifyErrorOnce(
          'Stop camera failed',
          err instanceof Error ? err.message : 'Unable to release camera.'
        );
      } finally {
        setClientPhase('NONE');
      }
      return;
    }

    lastErrorToastRef.current = null;
    setPollLostConnection(false);
    setStreamReady(false);
    setStreamError(null);
    setClientPhase('ACQUIRING_CAMERA');
    try {
      const started = await startDatasetCamera();
      setStatus(started);
      setStreamSession((prev) => prev + 1);
      onNotify(
        'Dataset camera active',
        'Webcam will stay on with 21-point handmarks across multiple recordings.',
        'info'
      );
    } catch (err) {
      const message =
        err instanceof ApiError
          ? err.message
          : 'Unable to acquire camera for Dataset Collection.';
      notifyErrorOnce('Camera unavailable', message);
      await loadDataset(false);
    } finally {
      setClientPhase('NONE');
    }
  };

  const handleStartRecording = async () => {
    if (isTransitioning || isRecording) return;
    if (!activeLabel || !/^[A-Z0-9_]{1,32}$/.test(activeLabel)) {
      notifyErrorOnce(
        'Invalid label',
        'Use 1–32 uppercase letters, digits, or underscores only (e.g. THANK_YOU).'
      );
      return;
    }

    const needOpenCamera = !isCameraOpen;
    lastErrorToastRef.current = null;
    setPollLostConnection(false);
    if (needOpenCamera) {
      setStreamReady(false);
      setStreamError(null);
      setClientPhase('ACQUIRING_CAMERA');
    }

    try {
      const next = await startDatasetRecording(activeLabel, true);
      setStatus(next);
      if (needOpenCamera && next.camera_open) {
        setStreamSession((prev) => prev + 1);
      }
      if (next.lifecycle_state === 'RECORDING' && next.camera_open) {
        lastSavedToastRef.current = null;
      } else {
        notifyErrorOnce(
          'Recording did not start',
          next.last_error ?? 'Camera was not ready after acquisition.'
        );
      }
    } catch (err) {
      const message =
        err instanceof ApiError
          ? err.message
          : err instanceof Error && err.name === 'AbortError'
            ? 'Camera startup timed out (>15s). Check that no other app is locking the webcam.'
            : 'Unable to acquire camera for dataset recording.';
      notifyErrorOnce('Could not start recording', message);
      await loadDataset(false);
    } finally {
      setClientPhase('NONE');
    }
  };

  const handleStopAndSave = async () => {
    if (isTransitioning || !isRecording) return;
    setClientPhase('SAVING');
    try {
      const next = await stopDatasetRecording();
      setStatus(next);
      if (next.last_saved_path) {
        lastSavedToastRef.current = next.last_saved_path;
      }
      const nextLabels = await getDatasetLabels();
      setLabelsData(nextLabels);
      onNotify(
        'Dynamic sample saved',
        next.last_saved_path
          ? `Saved JSON sequence to ${next.last_saved_path}`
          : `Saved sequence for ${activeLabel}.`,
        'success'
      );
    } catch (err) {
      const message =
        err instanceof ApiError
          ? err.message
          : 'Failed to save sequence (ensure at least 12 valid hand frames).';
      notifyErrorOnce('Sample rejected', message);
      await loadDataset(false);
    } finally {
      setClientPhase('NONE');
    }
  };

  if (loading) {
    return (
      <Card className="p-6">
        <LoadingState label="Loading local dataset inventory from FastAPI..." />
      </Card>
    );
  }

  if (!status || !backendConnected) {
    return (
      <EmptyState
        title="Backend Disconnected"
        description="FastAPI backend is offline. Start uvicorn backend.main:app to inspect data/dynamic/raw and record temporal sign samples."
        icon={<Database className="h-5 w-5" aria-hidden="true" />}
        action={
          <Button
            variant="secondary"
            size="sm"
            icon={<RefreshCw className="h-3.5 w-3.5" />}
            onClick={() => void loadDataset(true)}
          >
            Retry Connection
          </Button>
        }
      />
    );
  }

  const labelEntries = Object.entries(dynamicCounts).sort(([a], [b]) =>
    a.localeCompare(b)
  );
  const singleSessionLabels = labelEntries.filter(
    ([lbl]) => (sessionCounts[lbl] ?? 0) < 2
  );

  const cameraBadgeTone = isCameraOpen
    ? 'green'
    : effectiveState === 'ACQUIRING_CAMERA'
      ? 'amber'
      : recognitionOwnsCamera || effectiveState === 'ERROR'
        ? 'red'
        : 'neutral';

  const cameraBadgeText =
    effectiveState === 'ACQUIRING_CAMERA'
      ? 'Camera: Acquiring...'
      : isCameraOpen
        ? 'Camera: On (Persistent)'
        : recognitionOwnsCamera
          ? 'Camera: Locked by Live Recognition'
          : 'Camera: Off';

  const handBadgeTone = !isCameraOpen
    ? 'neutral'
    : status.hand_detected
      ? 'green'
      : 'amber';

  const handBadgeText = !isCameraOpen
    ? 'Hand: Standby'
    : status.hand_detected
      ? 'Hand Detected (21 landmarks)'
      : 'No hand detected';

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge tone={backendConnected && !pollLostConnection ? 'green' : 'red'} dot>
            {backendConnected && !pollLostConnection
              ? 'DynamicDatasetCollector Connected'
              : 'Backend Connection Lost'}
          </StatusBadge>
          <span className="text-xs text-[#A39D95]">
            Camera stays active once started so you can record multiple samples seamlessly with live handmarks.
          </span>
        </div>
        <div className="flex items-center gap-2">
          <Button
            variant="ghost"
            size="sm"
            disabled={isRecording || isTransitioning}
            icon={<RefreshCw className="h-3.5 w-3.5" />}
            onClick={() => void loadDataset(false, true)}
          >
            Refresh Counts
          </Button>
          <StatusBadge tone="neutral">
            <FolderOpen className="h-3.5 w-3.5" aria-hidden="true" />
            data/dynamic/raw/
          </StatusBadge>
        </div>
      </div>

      {recognitionOwnsCamera && (
        <div className="flex items-start gap-3 rounded-xl border border-amber-700/60 bg-amber-950/30 p-4 text-xs text-amber-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-300" aria-hidden="true" />
          <div>
            <p className="font-semibold">Webcam Owned by Live Recognition</p>
            <p className="mt-0.5 text-amber-200/85">
              Only one webcam owner is allowed. Stop Live Recognition first before opening the Dataset Collection camera.
            </p>
          </div>
        </div>
      )}

      {(effectiveState === 'ERROR' || status.last_error) && !isRecording && !isTransitioning && (
        <div className="flex items-start gap-3 rounded-xl border border-rose-700/60 bg-rose-950/30 p-4 text-xs text-rose-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-300" aria-hidden="true" />
          <div>
            <p className="font-semibold">Recording / Acquisition Notice</p>
            <p className="mt-0.5 text-rose-200/90">
              {status.last_error ?? status.status_message}
            </p>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <Card className="lg:col-span-5 p-5">
          <CardHeader
            title="Sequence Recorder"
            subtitle={`State: ${effectiveState} · 21-point handmarks enabled`}
            action={
              <div className="flex flex-col items-end gap-1">
                <StatusBadge tone={cameraBadgeTone} dot pulse={effectiveState === 'ACQUIRING_CAMERA'}>
                  <Camera className="h-3 w-3" aria-hidden="true" />
                  {cameraBadgeText}
                </StatusBadge>
                <StatusBadge tone={handBadgeTone} dot pulse={isCameraOpen && status.hand_detected}>
                  <Hand className="h-3 w-3" aria-hidden="true" />
                  {handBadgeText}
                </StatusBadge>
              </div>
            }
          />

          <div className="mt-4 space-y-4">
            <div className="relative aspect-[4/3] w-full overflow-hidden rounded-lg border border-[#33302D] bg-[#171615] flex items-center justify-center">
              {effectiveState === 'ACQUIRING_CAMERA' ? (
                <div className="flex flex-col items-center px-4 text-center">
                  <Loader2 className="h-7 w-7 animate-spin text-[#D97736]" aria-hidden="true" />
                  <p className="mt-2.5 text-xs font-medium text-[#F3F1ED]">
                    Acquiring webcam & initializing MediaPipe...
                  </p>
                </div>
              ) : isCameraOpen ? (
                <>
                  <img
                    src={getDatasetStreamUrl(streamSession)}
                    alt="Dataset collection webcam preview with handmarks"
                    className={`h-full w-full object-contain ${streamReady ? 'opacity-100' : 'opacity-0'}`}
                    onLoad={() => {
                      setStreamReady(true);
                      setStreamError(null);
                    }}
                    onError={() => {
                      setStreamReady(false);
                      setStreamError(
                        'Dataset preview stream interrupted. Check webcam connection.'
                      );
                    }}
                  />
                  {!streamReady && !streamError && (
                    <div className="absolute inset-0 flex flex-col items-center justify-center px-4 text-center">
                      <Loader2 className="h-6 w-6 animate-spin text-[#D97736]" aria-hidden="true" />
                      <p className="mt-2 text-xs text-[#A39D95]">
                        Waiting for live MJPEG frame...
                      </p>
                    </div>
                  )}
                  {streamError && (
                    <div className="absolute inset-x-4 rounded-md border border-rose-600/60 bg-[#22201E]/95 p-3 text-center text-xs text-rose-200">
                      {streamError}
                    </div>
                  )}
                  {effectiveState === 'SAVING' && (
                    <div className="absolute inset-0 flex flex-col items-center justify-center bg-[#171615]/60 px-4 text-center">
                      <Loader2 className="h-6 w-6 animate-spin text-[#D97736]" aria-hidden="true" />
                      <p className="mt-2 text-xs font-medium text-[#F3F1ED]">
                        Saving sequence JSON...
                      </p>
                    </div>
                  )}
                  <div className="absolute top-2.5 left-2.5 rounded border border-[#33302D] bg-[#22201E]/95 px-2 py-0.5 font-mono text-[11px] text-[#F3F1ED]">
                    {isRecording ? `${framesCaptured} / 45 valid frames` : 'Preview Ready'}
                  </div>
                  <div className="absolute top-2.5 right-2.5 rounded border border-[#33302D] bg-[#22201E]/95 px-2 py-0.5 font-mono text-[11px] text-[#D97736]">
                    {isRecording
                      ? `${elapsedSeconds.toFixed(1)}s / ${maxDuration.toFixed(1)}s`
                      : 'REC Standby'}
                  </div>
                  {!status.hand_detected && streamReady && (
                    <div className="pointer-events-none absolute bottom-2.5 left-1/2 -translate-x-1/2 rounded border border-amber-600/60 bg-[#22201E]/95 px-2.5 py-1 text-[11px] text-amber-300">
                      {isRecording
                        ? 'No hand detected — invalid frames skipped'
                        : 'Place hand in view to verify 21 handmarks'}
                    </div>
                  )}
                </>
              ) : (
                <div className="px-4 text-center">
                  <Hand className="mx-auto h-8 w-8 text-[#857F78]" aria-hidden="true" />
                  <p className="mt-2 text-xs text-[#A39D95]">
                    {status.status_message ||
                      'Click Start Recording or Start Camera. Camera remains on until you click Stop Camera.'}
                  </p>
                </div>
              )}
            </div>

            <div>
              <label
                htmlFor="preset-label-select"
                className="block text-xs font-medium text-[#F3F1ED]"
              >
                Preset or Recorded Label
              </label>
              <select
                id="preset-label-select"
                value={selectedLabel}
                disabled={isRecording || isTransitioning}
                onChange={(e) => {
                  setSelectedLabel(e.target.value);
                  setCustomLabel('');
                }}
                className="mt-1.5 w-full rounded-lg border border-[#33302D] bg-[#171615] px-3 py-2 text-sm text-[#F3F1ED] focus:border-[#D97736] focus:outline-none"
              >
                {labelOptions.map((lbl) => (
                  <option key={lbl} value={lbl}>
                    {lbl} ({dynamicCounts[lbl] ?? 0} samples)
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="custom-label-input"
                className="block text-xs font-medium text-[#F3F1ED]"
              >
                Or Custom Sign Label
              </label>
              <input
                id="custom-label-input"
                type="text"
                value={customLabel}
                disabled={isRecording || isTransitioning}
                onChange={(e) => setCustomLabel(e.target.value)}
                placeholder="e.g. PLEASE or GOODBYE"
                className="mt-1.5 w-full rounded-lg border border-[#33302D] bg-[#171615] px-3 py-2 text-sm text-[#F3F1ED] placeholder:text-[#857F78] focus:border-[#D97736] focus:outline-none"
              />
            </div>

            <div className="grid grid-cols-2 gap-3 rounded-lg ss-surface-inset p-3.5">
              <div>
                <p className="text-[11px] uppercase tracking-wider text-[#857F78]">
                  Active Label
                </p>
                <p className="mt-1 text-base font-semibold text-[#F3F1ED]">
                  {activeLabel || '—'}
                </p>
              </div>
              <div>
                <p className="text-[11px] uppercase tracking-wider text-[#857F78]">
                  Saved Samples
                </p>
                <p className="mt-1 font-mono text-base font-semibold text-[#D97736]">
                  {dynamicCounts[activeLabel] ?? 0}
                </p>
              </div>
              <div>
                <p className="text-[11px] uppercase tracking-wider text-[#857F78]">
                  Duration
                </p>
                <p className="mt-1 font-mono text-sm text-[#F3F1ED]">
                  {elapsedSeconds.toFixed(1)}s / {maxDuration.toFixed(1)}s
                </p>
              </div>
              <div>
                <p className="text-[11px] uppercase tracking-wider text-[#857F78]">
                  Valid Hand Frames
                </p>
                <p className="mt-1 font-mono text-sm text-[#F3F1ED]">
                  {framesCaptured} / 45
                </p>
              </div>
            </div>

            {status.last_saved_path && !isRecording && (
              <p className="truncate rounded-md border border-[#33302D] bg-[#171615] px-3 py-2 font-mono text-[11px] text-emerald-300">
                Last saved: {status.last_saved_path}
              </p>
            )}

            <div className="space-y-2">
              <div className="flex gap-2">
                <Button
                  variant="primary"
                  className="flex-1"
                  disabled={
                    !backendConnected ||
                    pollLostConnection ||
                    isRecording ||
                    isTransitioning ||
                    recognitionOwnsCamera
                  }
                  loading={effectiveState === 'ACQUIRING_CAMERA'}
                  icon={<CircleDot className="h-4 w-4" />}
                  onClick={() => void handleStartRecording()}
                >
                  {effectiveState === 'ACQUIRING_CAMERA'
                    ? 'Starting...'
                    : 'Start Recording'}
                </Button>
                <Button
                  variant="danger"
                  className="flex-1"
                  disabled={!isRecording || isTransitioning}
                  loading={effectiveState === 'SAVING' && isRecording}
                  icon={<Square className="h-4 w-4" />}
                  onClick={() => void handleStopAndSave()}
                >
                  Stop & Save
                </Button>
              </div>

              <Button
                variant={isCameraOpen ? 'secondary' : 'ghost'}
                className="w-full"
                disabled={
                  !backendConnected ||
                  pollLostConnection ||
                  isTransitioning ||
                  (!isCameraOpen && recognitionOwnsCamera)
                }
                icon={
                  isCameraOpen ? (
                    <CameraOff className="h-4 w-4" />
                  ) : (
                    <Camera className="h-4 w-4" />
                  )
                }
                onClick={() => void handleToggleCamera()}
              >
                {isCameraOpen ? 'Stop Camera (Release Webcam)' : 'Start Camera Only'}
              </Button>
            </div>
          </div>
        </Card>

        <Card className="lg:col-span-7 p-5 space-y-5">
          <CardHeader
            title="Real Dataset Distribution"
            subtitle="Live counts inspected from data/dynamic/raw and data/raw/landmarks.csv"
            action={
              <StatusBadge tone="accent">
                <Database className="h-3.5 w-3.5" aria-hidden="true" />
                {status.dynamic_total_samples.toLocaleString()} Dynamic ·{' '}
                {status.static_total_samples.toLocaleString()} Static
              </StatusBadge>
            }
          />

          {singleSessionLabels.length > 0 && (
            <div className="rounded-lg border border-[#33302D] bg-[#171615] p-3 text-xs text-[#A39D95]">
              <strong className="text-[#F3F1ED]">Session recommendation:</strong>{' '}
              {singleSessionLabels.map(([lbl]) => lbl).join(', ')} currently{' '}
              {singleSessionLabels.length === 1 ? 'has' : 'have'} fewer than 2 distinct
              collection sessions. Record extra sessions under varied lighting/distance
              before retraining.
            </div>
          )}

          {labelEntries.length === 0 ? (
            <EmptyState
              title="No dynamic samples recorded yet"
              description="Select a dynamic label on the left and capture 12–45 frames to start building data/dynamic/raw."
              icon={<Database className="h-5 w-5" aria-hidden="true" />}
            />
          ) : (
            <div className="space-y-3">
              {labelEntries.map(([label, count]) => {
                const maxCount = Math.max(
                  1,
                  ...labelEntries.map(([, val]) => val),
                  30
                );
                const pct = Math.min(100, Math.round((count / maxCount) * 100));
                const sessions = sessionCounts[label] ?? 0;
                return (
                  <div key={label} className="rounded-lg ss-surface-inset p-3.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-semibold text-[#F3F1ED]">
                          {label}
                        </span>
                        <StatusBadge tone="accent">dynamic JSON</StatusBadge>
                      </div>
                      <div className="flex items-center gap-3 text-xs text-[#A39D95]">
                        <span>
                          {sessions} {sessions === 1 ? 'session' : 'sessions'}
                        </span>
                        <span className="font-mono font-semibold text-[#F3F1ED]">
                          {count} {count === 1 ? 'sample' : 'samples'}
                        </span>
                      </div>
                    </div>
                    <div className="mt-2.5 h-2 w-full overflow-hidden rounded-full bg-[#171615]">
                      <div
                        className="h-full rounded-full bg-[#D97736] transition-all duration-300"
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>
                );
              })}

              <div className="rounded-lg ss-surface-inset p-3.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="text-sm font-semibold text-[#F3F1ED]">
                      Static Alphabet CSV (A–Y excl. J, Z)
                    </span>
                    <StatusBadge tone="neutral">
                      {status.static_csv_exists ? 'data/raw/landmarks.csv' : 'Missing'}
                    </StatusBadge>
                  </div>
                  <span className="font-mono text-xs font-semibold text-[#F3F1ED]">
                    {status.static_total_samples.toLocaleString()} rows
                  </span>
                </div>
              </div>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}

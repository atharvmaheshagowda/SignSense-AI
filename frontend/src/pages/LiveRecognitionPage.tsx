import { useCallback, useEffect, useRef, useState } from 'react';
import { motion } from 'motion/react';
import {
  Activity,
  Camera,
  CameraOff,
  Delete,
  FlaskConical,
  Gauge,
  Hand,
  Plus,
  RotateCcw,
  Space,
  Sparkles,
  Trash2,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { SAMPLE_LIVE_PREDICTIONS } from '../data/mockData';
import { useRecognitionSocket } from '../hooks/useRecognitionSocket';
import type { ToastTone } from '../hooks/useToast';
import { ApiError } from '../services/api';
import {
  addSentenceSign,
  backspaceSentence,
  clearSentence,
  getRecognitionStreamUrl,
  getSpeechStatus,
  insertSentenceSpace,
  setRecognitionMode,
  speakSentence,
  startRecognition,
  stopRecognition,
  stopSpeech,
  undoSentence,
  type RecognitionStatusResponse,
} from '../services/recognitionApi';
import type {
  ActivePipeline,
  PredictionSample,
  RecognitionMode,
} from '../types/signSense';
import { Button } from '../components/ui/Button';
import { Card, CardHeader } from '../components/ui/Card';
import { ModeSelector } from '../components/ui/ModeSelector';
import { StatusBadge } from '../components/ui/StatusBadge';

interface LiveRecognitionPageProps {
  mode: RecognitionMode;
  onModeChange: (mode: RecognitionMode) => void;
  activePipeline: ActivePipeline;
  onPipelineChange: (pipeline: ActivePipeline) => void;
  confidenceThreshold: number;
  autoSpeak: boolean;
  onToggleAutoSpeak: (enabled: boolean) => void;
  onNotify: (title: string, message?: string, tone?: ToastTone) => void;
  onRecordHistory?: (
    sign: string,
    pipeline: ActivePipeline,
    confidence: number
  ) => void;
  onMetricsChange: (fps: number, latencyMs: number) => void;
  backendConnected: boolean;
}

export function LiveRecognitionPage({
  mode,
  onModeChange,
  activePipeline,
  onPipelineChange,
  confidenceThreshold,
  autoSpeak,
  onToggleAutoSpeak,
  onNotify,
  onRecordHistory,
  onMetricsChange,
  backendConnected,
}: LiveRecognitionPageProps) {
  const [demoMode, setDemoMode] = useState(false);

  // Live backend state
  const [cameraBusy, setCameraBusy] = useState(false);
  const [streamSession, setStreamSession] = useState(1);
  const [streamError, setStreamError] = useState<string | null>(null);
  const [speaking, setSpeaking] = useState(false);

  // Demo mode preview state (never used unless user toggles Demo Mode ON)
  const [demoCameraActive, setDemoCameraActive] = useState(true);
  const [demoHandDetected, setDemoHandDetected] = useState(true);
  const [demoSample, setDemoSample] = useState<PredictionSample>(
    SAMPLE_LIVE_PREDICTIONS[2]
  );
  const [demoTokens, setDemoTokens] = useState<string[]>(['HELLO']);

  const prevCommittedRef = useRef<string | null>(null);

  const handleLiveStatusUpdate = useCallback(
    (next: RecognitionStatusResponse) => {
      if (next.selected_mode !== mode) {
        onModeChange(next.selected_mode);
      }
      if (next.active_pipeline !== activePipeline) {
        onPipelineChange(next.active_pipeline);
      }
      onMetricsChange(
        next.camera_running ? next.fps : 0,
        next.camera_running ? next.inference_ms : 0
      );

      if (
        next.committed_sign &&
        next.committed_sign !== prevCommittedRef.current
      ) {
        prevCommittedRef.current = next.committed_sign;
        onRecordHistory?.(
          next.committed_sign,
          next.active_pipeline,
          next.confidence ?? 0
        );
      } else if (!next.committed_sign) {
        prevCommittedRef.current = null;
      }
    },
    [
      activePipeline,
      mode,
      onMetricsChange,
      onModeChange,
      onPipelineChange,
      onRecordHistory,
    ]
  );

  const handleWsErrorEvent = useCallback(
    (message: string) => {
      onNotify('Camera / Recognition Alert', message, 'warning');
    },
    [onNotify]
  );

  const { wsConnected, wsError, status: liveStatus, applyStatus } =
    useRecognitionSocket({
      enabled: !demoMode,
      onStatusUpdate: handleLiveStatusUpdate,
      onErrorEvent: handleWsErrorEvent,
    });

  // Derived view model for Live vs Demo mode
  const isLiveCameraRunning = Boolean(
    !demoMode &&
      liveStatus?.camera_running &&
      liveStatus?.camera_owner === 'recognition'
  );
  const cameraActive = demoMode ? demoCameraActive : isLiveCameraRunning;
  const handDetected = demoMode
    ? demoHandDetected
    : Boolean(liveStatus?.hand_detected);
  const currentPipeline = demoMode
    ? activePipeline
    : liveStatus?.active_pipeline ?? activePipeline;

  const liveConfidence = liveStatus?.confidence ?? null;
  const rawLabel = demoMode ? demoSample.label : liveStatus?.current_label ?? null;
  const displayRawLabel = demoMode
    ? demoSample.displayLabel
    : liveStatus?.stable_label || liveStatus?.current_label || null;

  const isSuppressed = demoMode
    ? demoSample.isBackground || demoSample.label === 'NO_SIGN'
    : rawLabel === 'NO_SIGN';
  const isCollecting =
    !demoMode && (rawLabel === 'Collecting...' || rawLabel === 'Not Trained');
  const isUncertain = demoMode
    ? demoSample.isUncertain || demoSample.confidence < confidenceThreshold
    : Boolean(
        cameraActive &&
          handDetected &&
          !isSuppressed &&
          !isCollecting &&
          (rawLabel === 'Uncertain' ||
            (liveConfidence !== null && liveConfidence < confidenceThreshold))
      );

  const effectiveLabel = !cameraActive || !handDetected
    ? '—'
    : isSuppressed || isCollecting
      ? '—'
      : isUncertain
        ? 'Uncertain'
        : displayRawLabel ?? '—';

  const confidencePercent = demoMode
    ? Math.round(demoSample.confidence * 100)
    : liveConfidence !== null
      ? Math.round(liveConfidence * 100)
      : 0;

  const fpsValue = demoMode
    ? demoCameraActive
      ? 31.0
      : 0
    : liveStatus?.camera_running
      ? liveStatus.fps
      : 0;

  const latencyValue = demoMode
    ? demoCameraActive
      ? demoSample.latencyMs
      : 0
    : liveStatus?.camera_running
      ? liveStatus.inference_ms
      : 0;

  const sentenceText = demoMode
    ? demoTokens.join('')
    : liveStatus?.sentence_text ?? '';

  const canAddSign = demoMode
    ? cameraActive && handDetected && !isSuppressed && !isUncertain
    : Boolean(
        cameraActive &&
          handDetected &&
          !isSuppressed &&
          !isCollecting &&
          !isUncertain &&
          displayRawLabel
      );

  const toggleDemoMode = async () => {
    if (!demoMode) {
      if (isLiveCameraRunning) {
        try {
          const stopped = await stopRecognition();
          applyStatus(stopped);
        } catch {
          // Ignore failure while entering demo mode
        }
      }
      setDemoMode(true);
      onMetricsChange(31.0, demoSample.latencyMs);
      onNotify(
        'Demo Mode Enabled',
        'Showing sample simulation cards instead of live webcam inference.',
        'info'
      );
    } else {
      setDemoMode(false);
      onMetricsChange(0, 0);
      onNotify(
        'Live Backend Mode Enabled',
        'Connected to real FastAPI AI recognition pipeline.',
        'info'
      );
    }
  };

  const handleToggleCamera = async () => {
    if (demoMode) {
      const next = !demoCameraActive;
      setDemoCameraActive(next);
      onMetricsChange(next ? 31.0 : 0, next ? demoSample.latencyMs : 0);
      onNotify(
        next ? 'Demo preview started' : 'Demo preview stopped',
        undefined,
        'info'
      );
      return;
    }

    setCameraBusy(true);
    setStreamError(null);
    try {
      if (isLiveCameraRunning) {
        const stopped = await stopRecognition();
        applyStatus(stopped);
        onNotify('Camera stopped', 'Webcam released cleanly.', 'info');
      } else {
        const started = await startRecognition();
        applyStatus(started);
        setStreamSession((prev) => prev + 1);
        onNotify(
          'Live recognition started',
          'Streaming MJPEG frames and WebSocket telemetry.',
          'success'
        );
      }
    } catch (err) {
      const message =
        err instanceof ApiError
          ? err.message
          : 'Unable to toggle live webcam. Ensure backend is running.';
      onNotify('Camera error', message, 'warning');
    } finally {
      setCameraBusy(false);
    }
  };

  const handleModeSelect = async (nextMode: RecognitionMode) => {
    if (demoMode) {
      onModeChange(nextMode);
      if (nextMode === 'STATIC' || nextMode === 'DYNAMIC') {
        onPipelineChange(nextMode);
      } else {
        onPipelineChange(demoSample.pipeline);
      }
      onNotify(`Mode set to ${nextMode}`, undefined, 'info');
      return;
    }

    try {
      const updated = await setRecognitionMode(nextMode);
      applyStatus(updated);
      onNotify(
        `Mode set to ${nextMode}`,
        nextMode === 'AUTO'
          ? 'Automatic motion-based routing enabled.'
          : `Locked to ${nextMode} pipeline.`,
        'info'
      );
    } catch (err) {
      onNotify(
        'Mode switch failed',
        err instanceof Error ? err.message : 'Backend unavailable',
        'warning'
      );
    }
  };

  const handleSelectDemoSample = (sample: PredictionSample) => {
    setDemoCameraActive(true);
    setDemoHandDetected(true);
    setDemoSample(sample);
    onMetricsChange(31.0, sample.latencyMs);
    if (mode === 'AUTO') {
      onPipelineChange(sample.pipeline);
    }
    if (
      sample.pipeline === 'DYNAMIC' &&
      !sample.isBackground &&
      !sample.isUncertain &&
      sample.confidence >= confidenceThreshold
    ) {
      appendDemoToken(sample.displayLabel, sample.pipeline, sample.confidence);
    }
  };

  const appendDemoToken = (
    sign: string,
    pipeline: ActivePipeline,
    confidence: number
  ) => {
    if (!sign || sign === 'NO_SIGN' || sign === 'Uncertain') {
      onNotify(
        'Ignored prediction',
        'NO_SIGN and Uncertain states are never added.',
        'warning'
      );
      return;
    }
    setDemoTokens((prev) => {
      const currentText = prev.join('');
      const isWord = sign.length > 1;
      const prevWasWord =
        prev.length > 0 && prev[prev.length - 1].trim().length > 1;
      const needsSpace =
        currentText.length > 0 &&
        !currentText.endsWith(' ') &&
        (isWord || prevWasWord);
      return [...prev, (needsSpace ? ' ' : '') + sign];
    });
    onRecordHistory?.(sign, pipeline, confidence);
  };

  const handleSentenceAdd = async () => {
    if (demoMode) {
      appendDemoToken(
        demoSample.displayLabel,
        demoSample.pipeline,
        demoSample.confidence
      );
      return;
    }
    const candidate = liveStatus?.stable_label || liveStatus?.current_label;
    if (
      !candidate ||
      candidate === 'NO_SIGN' ||
      candidate === 'Uncertain' ||
      candidate === 'Collecting...' ||
      candidate === 'Not Trained'
    ) {
      onNotify(
        'No valid sign to add',
        'Wait for a stabilized static letter or dynamic sign first.',
        'warning'
      );
      return;
    }
    try {
      const updated = await addSentenceSign(candidate);
      applyStatus(updated);
      onRecordHistory?.(
        candidate,
        updated.active_pipeline,
        updated.confidence ?? 0
      );
    } catch (err) {
      onNotify(
        'Sentence update failed',
        err instanceof Error ? err.message : 'Backend error',
        'warning'
      );
    }
  };

  const handleSentenceBackspace = async () => {
    if (demoMode) {
      setDemoTokens((prev) => {
        const nextText = prev.join('').slice(0, -1);
        return nextText ? [nextText] : [];
      });
      return;
    }
    try {
      applyStatus(await backspaceSentence());
    } catch (err) {
      onNotify(
        'Backspace failed',
        err instanceof Error ? err.message : 'Backend error',
        'warning'
      );
    }
  };

  const handleSentenceUndo = async () => {
    if (demoMode) {
      setDemoTokens((prev) => prev.slice(0, -1));
      return;
    }
    try {
      applyStatus(await undoSentence());
    } catch (err) {
      onNotify(
        'Undo failed',
        err instanceof Error ? err.message : 'Backend error',
        'warning'
      );
    }
  };

  const handleSentenceSpace = async () => {
    if (demoMode) {
      setDemoTokens((prev) => {
        const current = prev.join('');
        return current.endsWith(' ') ? prev : [...prev, ' '];
      });
      return;
    }
    try {
      applyStatus(await insertSentenceSpace());
    } catch (err) {
      onNotify(
        'Space failed',
        err instanceof Error ? err.message : 'Backend error',
        'warning'
      );
    }
  };

  const handleSentenceClear = async () => {
    if (demoMode) {
      setDemoTokens([]);
      return;
    }
    try {
      applyStatus(await clearSentence());
    } catch (err) {
      onNotify(
        'Clear failed',
        err instanceof Error ? err.message : 'Backend error',
        'warning'
      );
    }
  };

  const handleSpeakSentence = async () => {
    const clean = sentenceText.trim();
    if (!clean) {
      onNotify(
        'Nothing to speak',
        'Add a sign to the sentence buffer first.',
        'warning'
      );
      return;
    }
    if (demoMode) {
      setSpeaking(true);
      if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        window.speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtterance(clean);
        utterance.onend = () => setSpeaking(false);
        utterance.onerror = () => setSpeaking(false);
        window.speechSynthesis.speak(utterance);
      } else {
        globalThis.setTimeout(() => setSpeaking(false), 1000);
      }
      onNotify('Demo speech preview', `Speaking: "${clean}"`, 'info');
      return;
    }

    setSpeaking(true);
    try {
      const res = await speakSentence(clean, true);
      if (!res.spoken) {
        setSpeaking(false);
        onNotify(
          'Speech skipped',
          res.reason ?? 'Offline speech engine unavailable.',
          'warning'
        );
      } else {
        onNotify('Offline speech started', `Speaking: "${res.text}"`, 'info');
      }
    } catch (err) {
      setSpeaking(false);
      onNotify(
        'Speech failed',
        err instanceof Error ? err.message : 'Backend error',
        'warning'
      );
    }
  };

  // Poll real Python SpeechManager status while utterance plays in live mode
  useEffect(() => {
    if (demoMode || !speaking) return undefined;
    const poll = globalThis.setInterval(() => {
      void getSpeechStatus()
        .then((st) => {
          if (st.last_error) {
            onNotify('Offline speech error', st.last_error, 'warning');
          }
          if (!st.speaking) {
            setSpeaking(false);
          }
        })
        .catch(() => {
          setSpeaking(false);
        });
    }, 250);
    return () => globalThis.clearInterval(poll);
  }, [demoMode, speaking, onNotify]);

  const handleStopSpeech = async () => {
    if (demoMode) {
      if ('speechSynthesis' in window) {
        window.speechSynthesis.cancel();
      }
      setSpeaking(false);
      onNotify('Speech stopped', undefined, 'info');
      return;
    }

    try {
      await stopSpeech();
      setSpeaking(false);
      onNotify('Offline speech stopped', undefined, 'info');
    } catch (err) {
      onNotify(
        'Stop speech failed',
        err instanceof Error ? err.message : 'Backend error',
        'warning'
      );
    }
  };

  const keyActionsRef = useRef({
    add: handleSentenceAdd,
    backspace: handleSentenceBackspace,
    space: handleSentenceSpace,
    clear: handleSentenceClear,
  });

  useEffect(() => {
    keyActionsRef.current = {
      add: handleSentenceAdd,
      backspace: handleSentenceBackspace,
      space: handleSentenceSpace,
      clear: handleSentenceClear,
    };
  });

  // Keyboard shortcuts for sentence builder
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT')
      ) {
        return;
      }

      if (event.code === 'Space') {
        event.preventDefault();
        void keyActionsRef.current.add();
      } else if (event.key === 'Backspace') {
        event.preventDefault();
        void keyActionsRef.current.backspace();
      } else if (event.key === 'Enter') {
        event.preventDefault();
        void keyActionsRef.current.space();
      } else if (event.key.toLowerCase() === 'c' && !event.ctrlKey && !event.metaKey) {
        event.preventDefault();
        void keyActionsRef.current.clear();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const statusTone = !cameraActive
    ? 'neutral'
    : !handDetected
      ? 'amber'
      : isSuppressed || isCollecting
        ? 'neutral'
        : isUncertain
          ? 'amber'
          : 'green';

  const statusLabel = !cameraActive
    ? 'Stopped'
    : !handDetected
      ? 'No Hand'
      : isSuppressed
        ? 'NO_SIGN Suppressed'
        : isCollecting
          ? 'Collecting...'
          : isUncertain
            ? 'Uncertain'
            : liveStatus?.status_message ?? 'Stabilized';

  return (
    <div className="space-y-5">
      {/* Top connection / mode strip */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        {demoMode ? (
          <>
            <div className="flex flex-wrap items-center gap-2">
              <StatusBadge tone="amber" dot>
                Demo Mode Active
              </StatusBadge>
              <span className="text-xs text-[#A39D95]">
                Simulated sample predictions (real webcam & FastAPI paused).
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="mr-1 text-xs text-[#857F78]">Sample:</span>
              {SAMPLE_LIVE_PREDICTIONS.map((sample) => (
                <button
                  key={sample.id}
                  type="button"
                  onClick={() => handleSelectDemoSample(sample)}
                  className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors cursor-pointer ${
                    demoSample.id === sample.id && cameraActive && handDetected
                      ? 'border-[#D97736] bg-[#D97736]/15 text-[#F3F1ED]'
                      : 'border-[#33302D] bg-[#22201E] text-[#A39D95] hover:text-[#F3F1ED]'
                  }`}
                >
                  {sample.label}
                </button>
              ))}
            </div>
          </>
        ) : (
          <div className="flex flex-wrap items-center gap-2">
            <StatusBadge
              tone={backendConnected ? 'green' : 'amber'}
              dot
              pulse={backendConnected}
            >
              {backendConnected ? 'AI Engine Online' : 'Backend Disconnected'}
            </StatusBadge>
            <StatusBadge
              tone={wsConnected ? 'green' : 'neutral'}
              dot
              pulse={wsConnected}
            >
              {wsConnected ? 'WebSocket Live' : 'WebSocket Offline'}
            </StatusBadge>
            <span className="text-xs text-[#A39D95]">
              {wsError
                ? wsError
                : liveStatus?.last_error
                  ? liveStatus.last_error
                  : liveStatus?.status_message ?? 'Ready for local webcam inference.'}
            </span>
          </div>
        )}

        <Button
          variant={demoMode ? 'primary' : 'secondary'}
          size="sm"
          icon={<FlaskConical className="h-3.5 w-3.5" />}
          onClick={() => void toggleDemoMode()}
        >
          {demoMode ? 'Exit Demo Mode' : 'Demo Mode'}
        </Button>
      </div>

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        {/* Left: Live MJPEG + Landmark Canvas */}
        <Card className="xl:col-span-7 flex flex-col p-5">
          <CardHeader
            title="Live Camera Feed"
            subtitle={
              demoMode
                ? 'Simulated preview viewport'
                : 'Local MJPEG preview (480x360) · 21 MediaPipe hand landmarks'
            }
            action={
              <StatusBadge
                tone={cameraActive && handDetected ? 'green' : 'amber'}
                dot
                pulse={cameraActive && handDetected}
              >
                {!cameraActive
                  ? 'Camera Stopped'
                  : handDetected
                    ? `Hand Detected${
                        liveStatus?.handedness && !demoMode
                          ? ` (${liveStatus.handedness})`
                          : ''
                      }`
                    : 'No Hand Detected'}
              </StatusBadge>
            }
          />

          <div className="relative mt-4 aspect-[4/3] w-full max-h-[430px] overflow-hidden rounded-lg border border-[#33302D] bg-[#171615] flex items-center justify-center">
            {demoMode ? (
              cameraActive ? (
                handDetected ? (
                  <div className="flex flex-col items-center text-center px-6">
                    <div className="flex h-16 w-16 items-center justify-center rounded-xl border border-[#D97736]/40 bg-[#D97736]/12 text-[#D97736]">
                      <Hand className="h-8 w-8" aria-hidden="true" />
                    </div>
                    <p className="mt-4 text-sm font-medium text-[#F3F1ED]">
                      Demo Simulation Viewport
                    </p>
                    <p className="mt-1 max-w-md text-xs text-[#A39D95]">
                      Simulating{' '}
                      <span className="font-semibold text-[#D97736]">
                        {demoSample.displayLabel}
                      </span>{' '}
                      via{' '}
                      <span className="font-semibold text-[#F3F1ED]">
                        {currentPipeline}
                      </span>{' '}
                      at {demoSample.latencyMs.toFixed(1)} ms latency.
                    </p>
                  </div>
                ) : (
                  <div className="text-center px-6">
                    <Hand className="mx-auto h-9 w-9 text-amber-400/80" aria-hidden="true" />
                    <p className="mt-3 text-sm font-medium text-amber-300">
                      No hand detected (demo)
                    </p>
                  </div>
                )
              ) : (
                <div className="text-center px-6">
                  <CameraOff className="mx-auto h-10 w-10 text-[#857F78]" aria-hidden="true" />
                  <p className="mt-3 text-sm font-medium text-[#F3F1ED]">
                    Demo camera is stopped
                  </p>
                </div>
              )
            ) : cameraActive ? (
              <>
                <img
                  src={getRecognitionStreamUrl(streamSession)}
                  alt="Live SignSense AI webcam stream"
                  className="h-full w-full object-contain select-none"
                  onLoad={() => setStreamError(null)}
                  onError={() =>
                    setStreamError(
                      'Preview stream interrupted. Check webcam or backend status.'
                    )
                  }
                />
                {!handDetected && (
                  <div className="pointer-events-none absolute bottom-3 left-1/2 -translate-x-1/2 rounded-md border border-[#33302D] bg-[#22201E]/95 px-3 py-1.5 text-xs text-[#A39D95]">
                    Place your hand inside the frame to begin inference
                  </div>
                )}
                {streamError && (
                  <div className="absolute inset-x-4 bottom-12 rounded-md border border-amber-500/40 bg-[#22201E]/95 px-3 py-2 text-center text-xs text-amber-300">
                    {streamError}
                  </div>
                )}
              </>
            ) : (
              <div className="text-center px-6">
                <CameraOff className="mx-auto h-10 w-10 text-[#857F78]" aria-hidden="true" />
                <p className="mt-3 text-sm font-medium text-[#F3F1ED]">
                  {liveStatus?.camera_running &&
                  liveStatus.camera_owner !== 'recognition'
                    ? `Camera in use by ${liveStatus.camera_owner}`
                    : 'Camera preview is stopped'}
                </p>
                <p className="mt-1 max-w-sm text-xs text-[#A39D95]">
                  {!backendConnected
                    ? 'Start the FastAPI backend server on 127.0.0.1:8000, then click Start Camera.'
                    : 'Click Start Camera to run local MediaPipe, SVM, and LSTM recognition.'}
                </p>
              </div>
            )}

            {cameraActive && (
              <>
                <div className="absolute top-3 left-3 flex items-center gap-2 rounded-md border border-[#33302D] bg-[#22201E]/95 px-2.5 py-1 text-xs font-mono text-[#F3F1ED]">
                  <Gauge className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
                  {fpsValue.toFixed(1)} FPS
                </div>
                <div className="absolute top-3 right-3 rounded-md border border-[#33302D] bg-[#22201E]/95 px-2.5 py-1 text-xs font-mono text-[#D97736]">
                  Infer: {latencyValue.toFixed(1)} ms
                </div>
              </>
            )}
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <Button
                variant={cameraActive ? 'secondary' : 'primary'}
                loading={cameraBusy}
                disabled={!demoMode && !backendConnected}
                icon={
                  cameraActive ? (
                    <CameraOff className="h-4 w-4" />
                  ) : (
                    <Camera className="h-4 w-4" />
                  )
                }
                onClick={() => void handleToggleCamera()}
              >
                {cameraActive ? 'Stop Camera' : 'Start Camera'}
              </Button>
              {demoMode && (
                <Button
                  variant="ghost"
                  disabled={!cameraActive}
                  onClick={() => setDemoHandDetected((prev) => !prev)}
                >
                  {handDetected ? 'Simulate No Hand' : 'Simulate Hand'}
                </Button>
              )}
            </div>
            <div className="flex items-center gap-2 text-xs text-[#A39D95]">
              <Activity className="h-3.5 w-3.5 text-[#D97736]" aria-hidden="true" />
              <span>
                Active Pipeline:{' '}
                <strong className="text-[#F3F1ED]">{currentPipeline}</strong>
              </span>
            </div>
          </div>
        </Card>

        {/* Right: Mode, Prediction, Sentence Builder */}
        <div className="xl:col-span-5 flex flex-col gap-5">
          <Card className="p-5">
            <CardHeader
              title="Recognition Mode"
              subtitle={
                mode === 'AUTO'
                  ? 'Motion detector routes static poses to SVM and gestures to LSTM.'
                  : `Locked manually to ${mode} pipeline until changed.`
              }
              action={
                <StatusBadge tone="accent">
                  {mode === 'AUTO' ? 'Auto Routing' : 'Manual Lock'}
                </StatusBadge>
              }
            />
            <div className="mt-4">
              <ModeSelector
                value={mode}
                onChange={(nextMode) => void handleModeSelect(nextMode)}
              />
            </div>
          </Card>

          <Card className="p-5">
            <CardHeader
              title="Current Prediction"
              subtitle={`Confidence threshold: ${Math.round(confidenceThreshold * 100)}%`}
              action={<StatusBadge tone={statusTone}>{statusLabel}</StatusBadge>}
            />

            <div className="mt-4 flex items-center justify-between gap-4 rounded-lg ss-surface-inset p-4">
              <div>
                <p className="text-[11px] font-medium uppercase tracking-wider text-[#857F78]">
                  Output Sign
                </p>
                <p
                  className={`mt-1 text-3xl font-bold tracking-tight ${
                    isUncertain
                      ? 'text-amber-300'
                      : isSuppressed || isCollecting || !cameraActive || !handDetected
                        ? 'text-[#857F78]'
                        : 'text-[#F3F1ED]'
                  }`}
                >
                  {effectiveLabel}
                </p>
              </div>
              <div className="text-right">
                <p className="text-[11px] font-medium uppercase tracking-wider text-[#857F78]">
                  Confidence
                </p>
                <p className="mt-1 font-mono text-2xl font-semibold text-[#D97736]">
                  {cameraActive && handDetected && (demoMode || liveConfidence !== null)
                    ? `${confidencePercent}%`
                    : '—'}
                </p>
              </div>
            </div>

            <div className="mt-3">
              <div className="h-2 w-full overflow-hidden rounded-full bg-[#171615]">
                <motion.div
                  initial={false}
                  animate={{
                    width:
                      cameraActive &&
                      handDetected &&
                      (demoMode || liveConfidence !== null)
                        ? `${Math.min(100, Math.max(0, confidencePercent))}%`
                        : '0%',
                  }}
                  transition={{ duration: 0.2 }}
                  className={`h-full rounded-full ${
                    isUncertain
                      ? 'bg-amber-400'
                      : isSuppressed || isCollecting
                        ? 'bg-[#4B4641]'
                        : 'bg-[#D97736]'
                  }`}
                />
              </div>
            </div>
          </Card>

          <Card className="p-5 flex-1 flex flex-col">
            <CardHeader
              title="Sentence Builder & Speech"
              subtitle="Combines static letters and dynamic words with duplicate protection"
              action={
                <label className="inline-flex items-center gap-2 text-xs text-[#A39D95] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={autoSpeak}
                    onChange={(e) => onToggleAutoSpeak(e.target.checked)}
                    className="h-3.5 w-3.5 rounded border-[#33302D] bg-[#171615] accent-[#D97736]"
                  />
                  Auto-Speak
                </label>
              }
            />

            <div
              aria-label="Recognized sentence output"
              className="mt-3 min-h-[84px] rounded-lg ss-surface-inset p-3.5 font-mono text-base text-[#F3F1ED]"
            >
              {sentenceText || (
                <span className="text-[#857F78]">
                  Sentence buffer is empty. Sign a stabilized gesture or press Space...
                </span>
              )}
            </div>

            <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-5">
              <Button
                variant="primary"
                size="sm"
                icon={<Plus className="h-3.5 w-3.5" />}
                disabled={!canAddSign}
                onClick={() => void handleSentenceAdd()}
              >
                Add
              </Button>
              <Button
                variant="secondary"
                size="sm"
                icon={<Delete className="h-3.5 w-3.5" />}
                onClick={() => void handleSentenceBackspace()}
              >
                Back
              </Button>
              <Button
                variant="secondary"
                size="sm"
                icon={<RotateCcw className="h-3.5 w-3.5" />}
                onClick={() => void handleSentenceUndo()}
              >
                Undo
              </Button>
              <Button
                variant="secondary"
                size="sm"
                icon={<Space className="h-3.5 w-3.5" />}
                onClick={() => void handleSentenceSpace()}
              >
                Space
              </Button>
              <Button
                variant="ghost"
                size="sm"
                icon={<Trash2 className="h-3.5 w-3.5" />}
                onClick={() => void handleSentenceClear()}
              >
                Clear
              </Button>
            </div>

            <div className="mt-2.5 flex items-center gap-2">
              <Button
                variant="primary"
                size="sm"
                className="flex-1"
                loading={speaking}
                icon={<Volume2 className="h-3.5 w-3.5" />}
                onClick={() => void handleSpeakSentence()}
              >
                Speak Sentence
              </Button>
              <Button
                variant="secondary"
                size="sm"
                icon={<VolumeX className="h-3.5 w-3.5" />}
                onClick={() => void handleStopSpeech()}
              >
                Stop
              </Button>
            </div>

            <div className="mt-3 flex items-center gap-1.5 text-[11px] text-[#857F78]">
              <Sparkles className="h-3.5 w-3.5 text-[#D97736]" aria-hidden="true" />
              <span>
                Shortcuts: Space (Add) · Backspace (Del) · Enter (Space) · C (Clear)
              </span>
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { SAMPLE_LIVE_PREDICTIONS } from '../data/mockData';
import { useRecognitionSocket } from '../hooks/useRecognitionSocket';
import type { ToastTone } from '../hooks/useToast';
import { ApiError } from '../services/api';
import { getHistory } from '../services/historyApi';
import {
  addSentenceSign,
  backspaceSentence,
  clearSentence,
  insertSentenceSpace,
  setRecognitionMode,
  speakSentence,
  startRecognition,
  stopRecognition,
  stopSpeech,
  undoSentence,
  getSpeechStatus,
  type RecognitionStatusResponse,
} from '../services/recognitionApi';
import { getAnalytics, type AnalyticsResponse } from '../services/systemApi';
import type {
  ActivePipeline,
  HistoryEntry,
  PredictionSample,
  RecognitionMode,
} from '../types/signSense';
import { CameraFeedCard } from '../components/recognition/CameraFeedCard';
import { DetectionStatusCard } from '../components/recognition/DetectionStatusCard';
import { RecentRecognitions } from '../components/recognition/RecentRecognitions';
import { RecognitionModeSelector } from '../components/recognition/RecognitionModeSelector';
import { RecognitionResultCard } from '../components/recognition/RecognitionResultCard';
import { SentenceBuilderCard } from '../components/recognition/SentenceBuilderCard';
import { SessionStatistics } from '../components/recognition/SessionStatistics';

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
  onCameraActiveChange?: (active: boolean) => void;
  onHardwareStateChange?: (state: {
    cameraRunning: boolean;
    handDetectorReady: boolean;
    detectorError: string | null;
  }) => void;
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
  onCameraActiveChange,
  onHardwareStateChange,
  backendConnected,
}: LiveRecognitionPageProps) {
  const [demoMode, setDemoMode] = useState(false);

  // Live backend state
  const [cameraBusy, setCameraBusy] = useState(false);
  const [streamSession, setStreamSession] = useState(1);
  const [streamError, setStreamError] = useState<string | null>(null);
  const [speaking, setSpeaking] = useState(false);

  // Analytics & history state populated strictly from backend
  const [analytics, setAnalytics] = useState<AnalyticsResponse | null>(null);
  const [historyEntries, setHistoryEntries] = useState<HistoryEntry[]>([]);
  const [sessionLatencies, setSessionLatencies] = useState<number[]>([]);

  // Demo mode preview state (never used unless user toggles Demo Mode ON)
  const [demoCameraActive, setDemoCameraActive] = useState(true);
  const [demoHandDetected, setDemoHandDetected] = useState(true);
  const [demoSample, setDemoSample] = useState<PredictionSample>(
    SAMPLE_LIVE_PREDICTIONS[2]
  );
  const [demoTokens, setDemoTokens] = useState<string[]>(['HELLO']);

  const prevCommittedRef = useRef<string | null>(null);

  const loadMetadataAndHistory = useCallback(async () => {
    if (!backendConnected) return;
    try {
      const [analyticsRes, historyRes] = await Promise.all([
        getAnalytics(),
        getHistory({ limit: 20 }),
      ]);
      setAnalytics(analyticsRes);
      setHistoryEntries(historyRes.entries);
    } catch {
      // Top-level backend monitor handles connectivity notifications
    }
  }, [backendConnected]);

  useEffect(() => {
    if (!backendConnected) return undefined;
    const timer = globalThis.setTimeout(() => {
      void loadMetadataAndHistory();
    }, 0);
    return () => globalThis.clearTimeout(timer);
  }, [backendConnected, loadMetadataAndHistory]);

  const handleLiveStatusUpdate = useCallback(
    (next: RecognitionStatusResponse) => {
      if (next.selected_mode !== mode) {
        onModeChange(next.selected_mode);
      }
      if (next.active_pipeline !== activePipeline) {
        onPipelineChange(next.active_pipeline);
      }

      const running =
        next.camera_running && next.camera_owner === 'recognition';
      onCameraActiveChange?.(running);
      onMetricsChange(
        running ? next.fps : 0,
        running ? next.inference_ms : 0
      );

      if (running && next.inference_ms > 0) {
        setSessionLatencies((prev) => [...prev.slice(-49), next.inference_ms]);
      }

      if (next.committed_sign && next.committed_sign !== prevCommittedRef.current) {
        prevCommittedRef.current = next.committed_sign;
        const entry: HistoryEntry = {
          id: `live-${Date.now()}-${next.committed_sign}`,
          timestamp: new Date().toISOString(),
          sign: next.committed_sign,
          mode: next.selected_mode,
          pipeline: next.active_pipeline,
          confidence: next.confidence,
          spoken: autoSpeak,
        };
        setHistoryEntries((prev) => [entry, ...prev].slice(0, 25));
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
      mode,
      activePipeline,
      autoSpeak,
      onModeChange,
      onPipelineChange,
      onCameraActiveChange,
      onMetricsChange,
      onRecordHistory,
    ]
  );

  const [wsErrorNotice, setWsErrorNotice] = useState<string | null>(null);

  const handleWsErrorEvent = useCallback(
    (message: string) => {
      setWsErrorNotice(message);
      onNotify('Recognition Warning', message, 'warning');
    },
    [onNotify]
  );

  const { status: liveStatus, applyStatus } = useRecognitionSocket({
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

  const rawLiveErr = !demoMode
    ? liveStatus?.last_error ?? (isLiveCameraRunning ? null : wsErrorNotice)
    : null;
  const detectorError =
    rawLiveErr && /hand|detector|landmarker|mediapipe/i.test(rawLiveErr)
      ? rawLiveErr
      : null;
  const liveHasLandmarks = Boolean(
    !demoMode &&
      liveStatus?.hand_detected &&
      (liveStatus.landmarks?.length ?? 0) >= 21
  );
  const handDetectorLiveReady = Boolean(
    !demoMode && ((isLiveCameraRunning && !detectorError) || liveHasLandmarks)
  );

  useEffect(() => {
    onCameraActiveChange?.(cameraActive);
  }, [cameraActive, onCameraActiveChange]);

  useEffect(() => {
    onHardwareStateChange?.({
      cameraRunning: isLiveCameraRunning,
      handDetectorReady: handDetectorLiveReady,
      detectorError,
    });
  }, [
    isLiveCameraRunning,
    handDetectorLiveReady,
    detectorError,
    onHardwareStateChange,
  ]);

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
    ? demoSample.confidence * 100
    : liveConfidence !== null
      ? liveConfidence * 100
      : 0;

  const hasConfidence = Boolean(
    cameraActive &&
      handDetected &&
      !isSuppressed &&
      !isCollecting &&
      (demoMode || liveConfidence !== null)
  );

  const fpsValue = demoMode
    ? demoCameraActive
      ? 31.0
      : 0
    : isLiveCameraRunning
      ? liveStatus?.fps ?? 0
      : 0;

  const latencyValue = demoMode
    ? demoCameraActive
      ? demoSample.latencyMs
      : 0
    : isLiveCameraRunning
      ? liveStatus?.inference_ms ?? 0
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

  const stabilityBars = useMemo(() => {
    if (!cameraActive || !handDetected) return 0;
    if (isSuppressed) return 1;
    if (isCollecting) return 2;
    if (isUncertain) return 3;
    if (demoMode) {
      return confidencePercent >= 85 ? 6 : 5;
    }
    if (liveStatus?.stable_label) {
      return confidencePercent >= 85 ? 6 : 5;
    }
    return 4;
  }, [
    cameraActive,
    handDetected,
    isSuppressed,
    isCollecting,
    isUncertain,
    demoMode,
    confidencePercent,
    liveStatus?.stable_label,
  ]);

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
      onCameraActiveChange?.(demoCameraActive);
      onMetricsChange(
        demoCameraActive ? 31.0 : 0,
        demoCameraActive ? demoSample.latencyMs : 0
      );
      onNotify(
        'Demo Mode Enabled',
        'Simulated prediction samples active; real webcam released.',
        'info'
      );
    } else {
      setDemoMode(false);
      onCameraActiveChange?.(false);
      onMetricsChange(0, 0);
      onNotify(
        'Live Engine Mode Restored',
        'Reconnecting to local FastAPI recognition worker.',
        'info'
      );
    }
  };

  const handleToggleCamera = async () => {
    if (demoMode) {
      const next = !demoCameraActive;
      setDemoCameraActive(next);
      onCameraActiveChange?.(next);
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
        void loadMetadataAndHistory();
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
    const entry: HistoryEntry = {
      id: `demo-${Date.now()}-${sign}`,
      timestamp: new Date().toISOString(),
      sign,
      mode,
      pipeline,
      confidence,
      spoken: autoSpeak,
    };
    setHistoryEntries((prev) => [entry, ...prev].slice(0, 25));
    onRecordHistory?.(sign, pipeline, confidence);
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
      const entry: HistoryEntry = {
        id: `manual-${Date.now()}-${candidate}`,
        timestamp: new Date().toISOString(),
        sign: candidate,
        mode: updated.selected_mode,
        pipeline: updated.active_pipeline,
        confidence: updated.confidence,
        spoken: autoSpeak,
      };
      setHistoryEntries((prev) => [entry, ...prev].slice(0, 25));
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

  const speakTextValue = async (phrase: string) => {
    const clean = phrase.trim();
    if (!clean) {
      onNotify(
        'Nothing to speak',
        'Recognize a sign or build a sentence first.',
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

  // Poll Python SpeechManager status while speaking in live mode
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

  // Preserve sentence-builder keyboard shortcuts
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

  // Derive honest Session Statistics directly from backend analytics & live telemetry
  const sessionStats = useMemo(() => {
    if (!analytics) {
      return {
        supportedLabels: null,
        totalSamples: null,
        testAccuracy: null,
        avgInferenceMs:
          sessionLatencies.length > 0
            ? sessionLatencies.reduce((a, b) => a + b, 0) / sessionLatencies.length
            : null,
        accuracyDetail: undefined,
      };
    }

    const loadedModels = analytics.model_metrics.filter((m) => m.loaded);
    const supportedLabels =
      loadedModels.length > 0
        ? loadedModels.reduce((sum, m) => sum + m.classes_count, 0)
        : analytics.static_class_count > 0
          ? analytics.static_class_count
          : null;
    const totalSamples =
      analytics.static_dataset_samples + analytics.dynamic_dataset_samples;

    const activeModel =
      analytics.model_metrics.find((m) =>
        currentPipeline === 'DYNAMIC' ? m.id === 'dynamic-lstm' : m.id === 'static-svm'
      ) ?? analytics.model_metrics.find((m) => m.test_accuracy !== null);

    const testAccuracy = activeModel?.test_accuracy ?? null;
    const accuracyDetail = activeModel
      ? `${activeModel.name}: ${
          activeModel.test_accuracy !== null
            ? `${(activeModel.test_accuracy * 100).toFixed(2)}%`
            : 'Untrained'
        }`
      : undefined;

    const liveAvg =
      sessionLatencies.length > 0
        ? sessionLatencies.reduce((a, b) => a + b, 0) / sessionLatencies.length
        : null;
    const backendAvg = analytics.runtime_latency.avg_end_to_end_ms;
    const avgInferenceMs = liveAvg ?? backendAvg ?? null;

    return {
      supportedLabels,
      totalSamples,
      testAccuracy,
      avgInferenceMs,
      accuracyDetail,
    };
  }, [analytics, currentPipeline, sessionLatencies]);

  return (
    <div className="space-y-3.5">
      {/* Row 1: Camera Feed (left ~54%) + Result & Mode (right ~46%) */}
      <div className="grid grid-cols-1 gap-3.5 xl:grid-cols-[1.17fr_1fr]">
        <CameraFeedCard
          cameraActive={cameraActive}
          cameraBusy={cameraBusy}
          cameraOwner={liveStatus?.camera_owner ?? null}
          backendConnected={backendConnected}
          handDetected={handDetected}
          landmarksCount={liveStatus?.landmarks?.length ?? 0}
          fpsValue={fpsValue}
          latencyValue={latencyValue}
          currentPipeline={currentPipeline}
          streamSession={streamSession}
          streamError={streamError}
          onStreamLoad={() => setStreamError(null)}
          onStreamError={() =>
            setStreamError(
              'Preview stream interrupted. Check webcam or backend status.'
            )
          }
          onToggleCamera={() => void handleToggleCamera()}
          demoMode={demoMode}
          onToggleDemoMode={() => void toggleDemoMode()}
          demoSample={demoSample}
          onSelectDemoSample={handleSelectDemoSample}
          onToggleDemoHand={() => setDemoHandDetected((prev) => !prev)}
        />

        <div className="flex h-full flex-col gap-3.5">
          <RecognitionResultCard
            effectiveLabel={effectiveLabel}
            confidencePercent={confidencePercent}
            hasConfidence={hasConfidence}
            cameraActive={cameraActive}
            handDetected={handDetected}
            isUncertain={isUncertain}
            isSuppressed={isSuppressed}
            isCollecting={isCollecting}
            landmarks={liveStatus?.landmarks}
            canSpeak={Boolean(canAddSign || (effectiveLabel !== '—' && !isUncertain))}
            onSpeakSign={() => void speakTextValue(effectiveLabel)}
          />

          <RecognitionModeSelector
            value={mode}
            onChange={(nextMode) => void handleModeSelect(nextMode)}
          />
        </div>
      </div>

      {/* Row 2: Sentence Builder (left ~55%) + Detection Status (right ~45%) */}
      <div className="grid grid-cols-1 gap-3.5 xl:grid-cols-[1.22fr_1fr]">
        <SentenceBuilderCard
          sentenceText={sentenceText}
          speaking={speaking}
          canAddSign={canAddSign}
          autoSpeak={autoSpeak}
          onAddSign={() => void handleSentenceAdd()}
          onBackspace={() => void handleSentenceBackspace()}
          onUndo={() => void handleSentenceUndo()}
          onSpace={() => void handleSentenceSpace()}
          onClear={() => void handleSentenceClear()}
          onSpeak={() => void speakTextValue(sentenceText)}
          onStopSpeech={() => void handleStopSpeech()}
          onToggleAutoSpeak={onToggleAutoSpeak}
        />

        <DetectionStatusCard
          cameraActive={cameraActive}
          handDetected={handDetected}
          landmarks={liveStatus?.landmarks}
          mode={mode}
          activePipeline={currentPipeline}
          stabilityBars={stabilityBars}
          latencyMs={latencyValue}
        />
      </div>

      {/* Row 3: Recent Recognitions (left ~52%) + Session Statistics (right ~48%) */}
      <div className="grid grid-cols-1 gap-3.5 xl:grid-cols-[1.06fr_1fr]">
        <RecentRecognitions entries={historyEntries} />

        <SessionStatistics
          supportedLabels={sessionStats.supportedLabels}
          totalSamples={sessionStats.totalSamples}
          testAccuracy={sessionStats.testAccuracy}
          avgInferenceMs={sessionStats.avgInferenceMs}
          accuracyDetail={sessionStats.accuracyDetail}
        />
      </div>
    </div>
  );
}

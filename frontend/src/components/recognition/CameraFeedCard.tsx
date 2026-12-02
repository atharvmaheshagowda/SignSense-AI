import { useRef, useState } from 'react';
import {
  Camera,
  CameraOff,
  Check,
  FlaskConical,
  Hand,
  Loader2,
  Maximize2,
  Minimize2,
  Video,
  VideoOff,
} from 'lucide-react';
import { SAMPLE_LIVE_PREDICTIONS } from '../../data/mockData';
import { getRecognitionStreamUrl } from '../../services/recognitionApi';
import type { ActivePipeline, PredictionSample } from '../../types/signSense';
import { Button } from '../ui/Button';

interface CameraFeedCardProps {
  cameraActive: boolean;
  cameraBusy: boolean;
  cameraOwner: string | null;
  backendConnected: boolean;
  handDetected: boolean;
  landmarksCount: number;
  fpsValue: number;
  latencyValue: number;
  currentPipeline: ActivePipeline;
  streamSession: number;
  streamError: string | null;
  onStreamLoad: () => void;
  onStreamError: () => void;
  onToggleCamera: () => void;
  demoMode: boolean;
  onToggleDemoMode: () => void;
  demoSample: PredictionSample;
  onSelectDemoSample: (sample: PredictionSample) => void;
  onToggleDemoHand: () => void;
}

export function CameraFeedCard({
  cameraActive,
  cameraBusy,
  cameraOwner,
  backendConnected,
  handDetected,
  landmarksCount,
  fpsValue,
  latencyValue,
  currentPipeline,
  streamSession,
  streamError,
  onStreamLoad,
  onStreamError,
  onToggleCamera,
  demoMode,
  onToggleDemoMode,
  demoSample,
  onSelectDemoSample,
  onToggleDemoHand,
}: CameraFeedCardProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [isFullscreen, setIsFullscreen] = useState(false);

  const handleToggleFullscreen = async () => {
    const el = containerRef.current;
    if (!el || typeof document === 'undefined') return;
    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
        setIsFullscreen(false);
      } else if (el.requestFullscreen) {
        await el.requestFullscreen();
        setIsFullscreen(true);
      }
    } catch {
      // Fullscreen unavailable in restricted environments
    }
  };

  return (
    <section
      ref={containerRef}
      aria-label="Live Camera Feed"
      className="relative flex h-full min-h-[320px] xl:max-h-[435px] 2xl:max-h-[480px] flex-col justify-center overflow-hidden rounded-[18px] border border-[#38332F] bg-[#141312] shadow-sm"
    >
      <div className="relative flex aspect-[4/3] max-h-full w-full items-center justify-center overflow-hidden">
        {/* Top-left: Camera live status + section label */}
        <div className="pointer-events-none absolute top-3 left-3 z-20 flex items-center gap-2">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-[#38332F]/90 bg-[#171615]/90 px-2.5 py-1 text-[11.5px] font-semibold tracking-wide text-[#F3F1ED]">
            <span
              className={`h-2 w-2 rounded-full ${
                cameraActive
                  ? demoMode
                    ? 'bg-amber-400'
                    : 'bg-rose-500'
                  : 'bg-[#77716B]'
              }`}
              aria-hidden="true"
            />
            {demoMode ? 'DEMO' : cameraActive ? 'LIVE' : 'CAMERA OFF'}
          </span>
          <span className="hidden sm:inline-flex rounded-full border border-[#38332F]/80 bg-[#171615]/85 px-2.5 py-1 text-[10.5px] font-semibold uppercase tracking-[0.08em] text-[#A7A09A]">
            LIVE CAMERA FEED
          </span>
        </div>

        {/* Top-right: Camera, Demo Mode, Fullscreen controls */}
        <div className="absolute top-3 right-3 z-20 flex items-center gap-1.5">
          <button
            type="button"
            onClick={onToggleCamera}
            disabled={cameraBusy || (!demoMode && !backendConnected && !cameraActive)}
            title={cameraActive ? 'Stop Camera' : 'Start Camera'}
            aria-label={cameraActive ? 'Stop Camera' : 'Start Camera'}
            className={`flex h-8.5 w-8.5 items-center justify-center rounded-[10px] border transition-colors cursor-pointer disabled:opacity-45 disabled:pointer-events-none ${
              cameraActive
                ? 'border-[#D97736]/70 bg-[#D97736]/25 text-[#F3F1ED] hover:bg-[#D97736]/40'
                : 'border-[#38332F] bg-[#171615]/90 text-[#E3DED7] hover:bg-[#272421]'
            }`}
          >
            {cameraBusy ? (
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            ) : cameraActive ? (
              <Camera className="h-4 w-4" aria-hidden="true" />
            ) : (
              <CameraOff className="h-4 w-4" aria-hidden="true" />
            )}
          </button>

          <button
            type="button"
            onClick={onToggleDemoMode}
            title={demoMode ? 'Exit Demo Mode' : 'Switch to Demo Mode'}
            aria-label={demoMode ? 'Exit Demo Mode' : 'Switch to Demo Mode'}
            className={`flex h-8.5 w-8.5 items-center justify-center rounded-[10px] border transition-colors cursor-pointer ${
              demoMode
                ? 'border-[#D97736] bg-[#D97736] text-[#F3F1ED]'
                : 'border-[#38332F] bg-[#171615]/90 text-[#E3DED7] hover:bg-[#272421]'
            }`}
          >
            {demoMode ? (
              <Video className="h-4 w-4" aria-hidden="true" />
            ) : (
              <FlaskConical className="h-4 w-4" aria-hidden="true" />
            )}
          </button>

          <button
            type="button"
            onClick={() => void handleToggleFullscreen()}
            title={isFullscreen ? 'Exit Fullscreen' : 'Fullscreen Preview'}
            aria-label={isFullscreen ? 'Exit Fullscreen' : 'Fullscreen Preview'}
            className="flex h-8.5 w-8.5 items-center justify-center rounded-[10px] border border-[#38332F] bg-[#171615]/90 text-[#E3DED7] hover:bg-[#272421] transition-colors cursor-pointer"
          >
            {isFullscreen ? (
              <Minimize2 className="h-4 w-4" aria-hidden="true" />
            ) : (
              <Maximize2 className="h-4 w-4" aria-hidden="true" />
            )}
          </button>
        </div>

        {/* Center 4:3 Viewport */}
        {demoMode ? (
          cameraActive ? (
            <div className="flex aspect-[4/3] max-h-full w-full flex-col items-center justify-center px-5 py-10 text-center">
              {handDetected ? (
                <>
                  <div className="flex h-14 w-14 items-center justify-center rounded-2xl border border-[#D97736]/45 bg-[#D97736]/15 text-[#D97736]">
                    <Hand className="h-7 w-7" aria-hidden="true" />
                  </div>
                  <p className="mt-3 text-sm font-semibold text-[#F3F1ED]">
                    Demo Simulation Viewport
                  </p>
                  <p className="mt-1 max-w-sm text-xs text-[#A7A09A]">
                    Simulating{' '}
                    <span className="font-semibold text-[#D97736]">
                      {demoSample.displayLabel}
                    </span>{' '}
                    via {currentPipeline} ({demoSample.latencyMs.toFixed(1)} ms).
                  </p>
                </>
              ) : (
                <>
                  <Hand className="h-9 w-9 text-amber-400/80" aria-hidden="true" />
                  <p className="mt-2.5 text-sm font-medium text-amber-300">
                    No hand detected (demo)
                  </p>
                </>
              )}

              <div className="mt-4 flex flex-wrap items-center justify-center gap-1.5">
                {SAMPLE_LIVE_PREDICTIONS.map((sample) => (
                  <button
                    key={sample.id}
                    type="button"
                    onClick={() => onSelectDemoSample(sample)}
                    className={`rounded-md border px-2 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                      demoSample.id === sample.id && handDetected
                        ? 'border-[#D97736] bg-[#D97736] text-[#F3F1ED]'
                        : 'border-[#38332F] bg-[#22201E] text-[#A7A09A] hover:text-[#F3F1ED]'
                    }`}
                  >
                    {sample.label}
                  </button>
                ))}
                <button
                  type="button"
                  onClick={onToggleDemoHand}
                  className="rounded-md border border-[#38332F] bg-[#22201E] px-2 py-1 text-[11px] text-[#A7A09A] hover:text-[#F3F1ED] cursor-pointer"
                >
                  {handDetected ? 'Hide Hand' : 'Show Hand'}
                </button>
              </div>
            </div>
          ) : (
            <div className="flex aspect-[4/3] max-h-full w-full flex-col items-center justify-center px-6 text-center">
              <VideoOff className="h-9 w-9 text-[#77716B]" aria-hidden="true" />
              <p className="mt-3 text-sm font-medium text-[#F3F1ED]">
                Demo preview is stopped
              </p>
              <Button
                variant="primary"
                size="sm"
                className="mt-3.5"
                onClick={onToggleCamera}
              >
                Start Demo Preview
              </Button>
            </div>
          )
        ) : cameraActive ? (
          <div className="relative flex h-full w-full items-center justify-center">
            <img
              src={getRecognitionStreamUrl(streamSession)}
              alt="Live SignSense AI webcam stream with hand landmarks"
              className="h-full w-full object-contain select-none"
              onLoad={onStreamLoad}
              onError={onStreamError}
            />
            {streamError && (
              <div className="absolute inset-x-4 bottom-12 rounded-lg border border-amber-500/40 bg-[#22201E]/95 px-3 py-2 text-center text-xs text-amber-300">
                {streamError}
              </div>
            )}
          </div>
        ) : (
          <div className="flex aspect-[4/3] max-h-full w-full flex-col items-center justify-center px-6 py-10 text-center">
            <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-[#38332F] bg-[#22201E] text-[#77716B]">
              <CameraOff className="h-6 w-6" aria-hidden="true" />
            </div>
            <p className="mt-3 text-[14.5px] font-semibold text-[#F3F1ED]">
              {cameraOwner && cameraOwner !== 'recognition'
                ? `Camera currently owned by ${cameraOwner}`
                : 'Camera preview is stopped'}
            </p>
            <p className="mt-1 max-w-sm text-[12.5px] text-[#A7A09A]">
              {!backendConnected
                ? 'Start the local FastAPI backend on 127.0.0.1:8000, then launch live inference.'
                : 'Start the webcam to stream 480×360 MJPEG video with real-time 21-point landmarks.'}
            </p>
            <Button
              variant="primary"
              size="md"
              className="mt-3.5"
              loading={cameraBusy}
              disabled={!backendConnected}
              icon={<Camera className="h-4 w-4" />}
              onClick={onToggleCamera}
            >
              Start Camera
            </Button>
          </div>
        )}

        {/* Bottom-left: Separate Hand Detection status */}
        <div className="pointer-events-none absolute inset-x-3 bottom-3 z-20 flex flex-wrap items-center justify-between gap-2">
          {cameraActive ? (
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11.5px] font-medium ${
                handDetected
                  ? 'border-emerald-700/60 bg-[#171615]/90 text-emerald-300'
                  : 'border-amber-700/50 bg-[#171615]/90 text-amber-300'
              }`}
            >
              {handDetected ? (
                <span className="flex h-3.5 w-3.5 items-center justify-center rounded-full bg-emerald-500 text-[#171615]">
                  <Check className="h-2.5 w-2.5 stroke-[3]" aria-hidden="true" />
                </span>
              ) : (
                <span className="h-2 w-2 rounded-full bg-amber-400" aria-hidden="true" />
              )}
              {handDetected
                ? `Hand Detected (${landmarksCount || 21} pts)`
                : 'No Hand Detected'}
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-[#38332F] bg-[#171615]/85 px-2.5 py-1 text-[11.5px] font-medium text-[#77716B]">
              <span className="h-2 w-2 rounded-full bg-[#77716B]" aria-hidden="true" />
              Detector Standby
            </span>
          )}

          {/* Bottom-right: Resolution, FPS, and inference latency */}
          <span className="rounded-md border border-[#38332F]/85 bg-[#171615]/90 px-2.5 py-1 font-mono text-[11.5px] tabular-nums text-[#E3DED7]">
            480 × 360 | FPS: {fpsValue.toFixed(1)} | {latencyValue.toFixed(1)} ms
          </span>
        </div>
      </div>
    </section>
  );
}

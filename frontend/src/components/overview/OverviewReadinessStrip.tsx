import {
  Camera,
  Check,
  Cpu,
  Hand,
  Layers,
  Minus,
  Volume2,
  X,
} from 'lucide-react';
import type { ComponentReadiness, SystemStatusResponse } from '../../services/systemApi';

interface OverviewReadinessStripProps {
  backendConnected: boolean;
  systemStatus: SystemStatusResponse | null;
  cameraActive?: boolean;
  handDetectorActive?: boolean;
  handDetectorError?: string | null;
}

type ReadinessState = 'ready' | 'standby' | 'unavailable';

function resolveReadinessState(
  backendConnected: boolean,
  component: ComponentReadiness | undefined,
  options?: { forceReady?: boolean; error?: string | null }
): ReadinessState {
  if (!backendConnected || !component || !component.available || options?.error) {
    return 'unavailable';
  }
  if (options?.forceReady || component.ready) {
    return 'ready';
  }
  return 'standby';
}

export function OverviewReadinessStrip({
  backendConnected,
  systemStatus,
  cameraActive = false,
  handDetectorActive = false,
  handDetectorError = null,
}: OverviewReadinessStripProps) {
  const cards: Array<{
    key: string;
    label: string;
    icon: typeof Camera;
    state: ReadinessState;
    detail: string;
    badge: string;
  }> = [
    {
      key: 'camera',
      label: 'Camera',
      icon: Camera,
      state: resolveReadinessState(backendConnected, systemStatus?.camera, {
        forceReady: cameraActive,
      }),
      detail:
        systemStatus?.camera.detail ??
        (backendConnected ? 'Camera device available' : 'Backend disconnected'),
      badge: !backendConnected
        ? 'Offline'
        : cameraActive || systemStatus?.camera.ready
          ? 'Ready'
          : 'Standby',
    },
    {
      key: 'hand_detector',
      label: 'Hand Detector',
      icon: Hand,
      state: resolveReadinessState(backendConnected, systemStatus?.hand_detector, {
        forceReady: handDetectorActive,
        error: handDetectorError,
      }),
      detail:
        handDetectorError ??
        systemStatus?.hand_detector.detail ??
        (backendConnected ? 'Detector state unknown' : 'Backend disconnected'),
      badge: !backendConnected
        ? 'Offline'
        : handDetectorError
          ? 'Error'
          : handDetectorActive || systemStatus?.hand_detector.ready
            ? 'Ready'
            : systemStatus?.hand_detector.available
              ? 'Standby'
              : 'Unavailable',
    },
    {
      key: 'static_model',
      label: 'Static Model (SVM)',
      icon: Layers,
      state: resolveReadinessState(backendConnected, systemStatus?.static_model),
      detail:
        systemStatus?.static_model.detail ??
        (backendConnected ? 'Static classifier status unknown' : 'Backend disconnected'),
      badge: !backendConnected
        ? 'Offline'
        : systemStatus?.static_model.ready
          ? 'Ready'
          : systemStatus?.static_model.available
            ? 'Standby'
            : 'Missing',
    },
    {
      key: 'dynamic_model',
      label: 'Dynamic Model (LSTM)',
      icon: Cpu,
      state: resolveReadinessState(backendConnected, systemStatus?.dynamic_model),
      detail:
        systemStatus?.dynamic_model.detail ??
        (backendConnected ? 'Dynamic classifier status unknown' : 'Backend disconnected'),
      badge: !backendConnected
        ? 'Offline'
        : systemStatus?.dynamic_model.ready
          ? 'Ready'
          : systemStatus?.dynamic_model.available
            ? 'Standby'
            : 'Untrained',
    },
    {
      key: 'speech_engine',
      label: 'Offline Speech',
      icon: Volume2,
      state: resolveReadinessState(backendConnected, systemStatus?.speech_engine),
      detail:
        systemStatus?.speech_engine.detail ??
        (backendConnected ? 'Speech status unknown' : 'Backend disconnected'),
      badge: !backendConnected
        ? 'Offline'
        : systemStatus?.speech_engine.ready
          ? 'Ready'
          : systemStatus?.speech_engine.available
            ? 'Standby'
            : 'Unavailable',
    },
  ];

  return (
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
      {cards.map((item) => {
        const Icon = item.icon;
        return (
          <div
            key={item.key}
            title={item.detail}
            className="ss-panel rounded-[14px] px-3.5 py-3 flex flex-col justify-between gap-2"
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <Icon
                  className="h-4 w-4 shrink-0 text-[#D97736]"
                  aria-hidden="true"
                />
                <span className="truncate text-[13px] font-semibold text-[#F3F1ED]">
                  {item.label}
                </span>
              </div>

              {item.state === 'ready' ? (
                <span
                  className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-emerald-500 text-[#171615]"
                  aria-hidden="true"
                >
                  <Check className="h-3 w-3 stroke-[3]" />
                </span>
              ) : item.state === 'standby' ? (
                <span
                  className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-[#38332F] text-[#A7A09A]"
                  aria-hidden="true"
                >
                  <Minus className="h-3 w-3 stroke-[2.75]" />
                </span>
              ) : (
                <span
                  className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-rose-500/20 text-rose-400"
                  aria-hidden="true"
                >
                  <X className="h-3 w-3 stroke-[2.5]" />
                </span>
              )}
            </div>

            <div className="flex items-center justify-between gap-2">
              <span className="truncate text-[11.5px] text-[#A7A09A]">
                {item.detail}
              </span>
              <span
                className={`shrink-0 text-[11px] font-semibold ${
                  item.state === 'ready'
                    ? 'text-emerald-400'
                    : item.state === 'standby'
                      ? 'text-[#A7A09A]'
                      : 'text-rose-400'
                }`}
              >
                {item.badge}
              </span>
            </div>
          </div>
        );
      })}
    </div>
  );
}

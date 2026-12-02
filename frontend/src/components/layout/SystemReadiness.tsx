import { AlertCircle, Check, Minus, ShieldCheck, X } from 'lucide-react';
import type { ComponentReadiness, SystemStatusResponse } from '../../services/systemApi';

interface SystemReadinessProps {
  backendConnected: boolean;
  backendChecking: boolean;
  systemStatus: SystemStatusResponse | null;
  cameraActive?: boolean;
}

type ItemState = 'ready' | 'standby' | 'unavailable';

function resolveItemState(
  backendConnected: boolean,
  component: ComponentReadiness | undefined,
  forceReady = false
): ItemState {
  if (!backendConnected || !component || !component.available) {
    return 'unavailable';
  }
  if (forceReady || component.ready) {
    return 'ready';
  }
  return 'standby';
}

function ReadinessIcon({ state }: { state: ItemState }) {
  if (state === 'ready') {
    return (
      <span
        className="flex h-4.5 w-4.5 shrink-0 items-center justify-center rounded-full bg-emerald-500 text-[#171615]"
        aria-hidden="true"
      >
        <Check className="h-3 w-3 stroke-[3]" />
      </span>
    );
  }
  if (state === 'standby') {
    return (
      <span
        className="flex h-4.5 w-4.5 shrink-0 items-center justify-center rounded-full bg-[#38332F] text-[#D97736]"
        aria-hidden="true"
      >
        <Minus className="h-3 w-3 stroke-[2.75]" />
      </span>
    );
  }
  return (
    <span
      className="flex h-4.5 w-4.5 shrink-0 items-center justify-center rounded-full bg-rose-500/20 text-rose-400"
      aria-hidden="true"
    >
      <X className="h-3 w-3 stroke-[2.5]" />
    </span>
  );
}

export function SystemReadiness({
  backendConnected,
  backendChecking,
  systemStatus,
  cameraActive = false,
}: SystemReadinessProps) {
  const items: Array<{
    key: string;
    label: string;
    state: ItemState;
    detail: string;
  }> = [
    {
      key: 'camera',
      label: 'Camera',
      state: resolveItemState(
        backendConnected,
        systemStatus?.camera,
        cameraActive
      ),
      detail:
        systemStatus?.camera.detail ??
        (backendConnected ? 'Camera state unknown' : 'Backend disconnected'),
    },
    {
      key: 'hand_detector',
      label: 'Hand Detector',
      state: resolveItemState(backendConnected, systemStatus?.hand_detector),
      detail:
        systemStatus?.hand_detector.detail ??
        (backendConnected ? 'Detector state unknown' : 'Backend disconnected'),
    },
    {
      key: 'static_model',
      label: 'Static Model (SVM)',
      state: resolveItemState(backendConnected, systemStatus?.static_model),
      detail:
        systemStatus?.static_model.detail ??
        (backendConnected ? 'Static model unavailable' : 'Backend disconnected'),
    },
    {
      key: 'dynamic_model',
      label: 'Dynamic Model (LSTM)',
      state: resolveItemState(backendConnected, systemStatus?.dynamic_model),
      detail:
        systemStatus?.dynamic_model.detail ??
        (backendConnected ? 'Dynamic model unavailable' : 'Backend disconnected'),
    },
    {
      key: 'speech_engine',
      label: 'Speech (Offline)',
      state: resolveItemState(backendConnected, systemStatus?.speech_engine),
      detail:
        systemStatus?.speech_engine.detail ??
        (backendConnected ? 'Speech engine unavailable' : 'Backend disconnected'),
    },
  ];

  const allModelsReady =
    backendConnected &&
    systemStatus?.static_model.available &&
    systemStatus?.static_model.ready &&
    systemStatus?.hand_detector.available &&
    systemStatus?.speech_engine.available;

  const headerTitle = !backendConnected
    ? backendChecking
      ? 'Checking System'
      : 'Backend Offline'
    : allModelsReady
      ? 'System Ready'
      : 'System Partial';

  return (
    <div className="rounded-[16px] border border-[#38332F] bg-[#22201E] p-4">
      <div className="flex items-center gap-2.5 pb-3 border-b border-[#38332F]/70">
        {!backendConnected ? (
          <span
            className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-rose-500/20 text-rose-400"
            aria-hidden="true"
          >
            <AlertCircle className="h-3.5 w-3.5" />
          </span>
        ) : allModelsReady ? (
          <span
            className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-emerald-500 text-[#171615]"
            aria-hidden="true"
          >
            <ShieldCheck className="h-3.5 w-3.5 stroke-[2.4]" />
          </span>
        ) : (
          <span
            className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-amber-500/20 text-amber-400"
            aria-hidden="true"
          >
            <AlertCircle className="h-3.5 w-3.5" />
          </span>
        )}
        <span className="text-[14px] font-semibold text-[#F3F1ED]">
          {headerTitle}
        </span>
      </div>

      <ul className="mt-3 space-y-2.5">
        {items.map((item) => (
          <li
            key={item.key}
            title={item.detail}
            className="flex items-center gap-2.5 text-[13px]"
          >
            <ReadinessIcon state={item.state} />
            <span
              className={
                item.state === 'unavailable'
                  ? 'text-[#77716B]'
                  : item.state === 'standby'
                    ? 'text-[#A7A09A]'
                    : 'text-[#E3DED7]'
              }
            >
              {item.label}
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

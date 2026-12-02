import { Activity, Check } from 'lucide-react';
import type { ActivePipeline, RecognitionMode } from '../../types/signSense';
import { HandLandmarkIllustration } from './HandLandmarkIllustration';

interface DetectionStatusCardProps {
  cameraActive: boolean;
  handDetected: boolean;
  landmarks?: number[][];
  mode: RecognitionMode;
  activePipeline: ActivePipeline;
  stabilityBars: number; // 0 to 6 based on real stabilization/confidence
  latencyMs: number;
}

function StatusRowDot({ active }: { active: boolean }) {
  return (
    <span
      className={`flex h-4.5 w-4.5 shrink-0 items-center justify-center rounded-full ${
        active
          ? 'bg-[#D97736] text-[#171615]'
          : 'bg-[#38332F] text-[#77716B]'
      }`}
      aria-hidden="true"
    >
      <Check className="h-2.5 w-2.5 stroke-[3]" />
    </span>
  );
}

const BAR_HEIGHTS = ['h-1.5', 'h-2', 'h-2.5', 'h-3', 'h-3.5', 'h-4'];

export function DetectionStatusCard({
  cameraActive,
  handDetected,
  landmarks,
  mode,
  activePipeline,
  stabilityBars,
  latencyMs,
}: DetectionStatusCardProps) {
  const landmarkCount = cameraActive && handDetected ? landmarks?.length || 21 : 0;
  const modeLabel =
    mode === 'AUTO'
      ? activePipeline === 'DYNAMIC'
        ? 'Dynamic'
        : 'Static'
      : mode === 'DYNAMIC'
        ? 'Dynamic'
        : 'Static';

  return (
    <section className="ss-panel rounded-[18px] p-4.5 flex flex-col justify-between">
      <div className="flex items-center gap-2.5">
        <Activity className="h-4.5 w-4.5 text-[#D97736]" aria-hidden="true" />
        <h2 className="text-[17px] xl:text-[18px] font-semibold tracking-tight text-[#F3F1ED]">
          Detection Status
        </h2>
      </div>

      <div className="mt-3 flex flex-col gap-4 sm:flex-row sm:items-stretch">
        <div className="flex h-[108px] w-[108px] items-center justify-center rounded-[14px] border border-[#38332F] bg-[#191716] p-2 shrink-0 self-center sm:self-auto">
          <HandLandmarkIllustration
            landmarks={landmarks}
            handDetected={cameraActive && handDetected}
            className="h-full w-full"
          />
        </div>

        <div className="flex flex-1 flex-col justify-between gap-2 text-[13px]">
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2.5 text-[#E3DED7]">
              <StatusRowDot active={cameraActive && handDetected} />
              <span>Hand Landmarks</span>
            </div>
            <span className="font-medium text-[#F3F1ED] tabular-nums">
              {landmarkCount} points
            </span>
          </div>

          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2.5 text-[#E3DED7]">
              <StatusRowDot active={cameraActive} />
              <span>Mode</span>
            </div>
            <span className="font-medium text-[#F3F1ED]">{modeLabel}</span>
          </div>

          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2.5 text-[#E3DED7]">
              <StatusRowDot active={stabilityBars >= 4} />
              <span>Sign Stability</span>
            </div>
            <div
              className="flex items-end gap-1"
              aria-label={`Sign stability ${stabilityBars} out of 6`}
            >
              {BAR_HEIGHTS.map((heightClass, index) => (
                <span
                  key={heightClass}
                  className={`w-1.5 rounded-[2px] transition-colors ${heightClass} ${
                    index < stabilityBars ? 'bg-[#D97736]' : 'bg-[#38332F]'
                  }`}
                />
              ))}
            </div>
          </div>

          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2.5 text-[#E3DED7]">
              <StatusRowDot active={cameraActive && latencyMs > 0} />
              <span>Last Inference</span>
            </div>
            <span className="font-medium text-[#F3F1ED] tabular-nums">
              {cameraActive && latencyMs > 0 ? `${latencyMs.toFixed(1)} ms` : '—'}
            </span>
          </div>
        </div>
      </div>
    </section>
  );
}

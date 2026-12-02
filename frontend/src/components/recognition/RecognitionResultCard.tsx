import { Volume2 } from 'lucide-react';
import { ConfidenceBar } from './ConfidenceBar';
import { HandLandmarkIllustration } from './HandLandmarkIllustration';

interface RecognitionResultCardProps {
  effectiveLabel: string;
  confidencePercent: number;
  hasConfidence: boolean;
  cameraActive: boolean;
  handDetected: boolean;
  isUncertain: boolean;
  isSuppressed: boolean;
  isCollecting: boolean;
  landmarks?: number[][];
  canSpeak: boolean;
  onSpeakSign: () => void;
}

export function RecognitionResultCard({
  effectiveLabel,
  confidencePercent,
  hasConfidence,
  cameraActive,
  handDetected,
  isUncertain,
  isSuppressed,
  isCollecting,
  landmarks,
  canSpeak,
  onSpeakSign,
}: RecognitionResultCardProps) {
  const isWaiting =
    !cameraActive || !handDetected || isSuppressed || isCollecting || effectiveLabel === '—';

  const emptyHeadline = !cameraActive
    ? 'Camera Stopped'
    : !handDetected
      ? 'No Hand'
      : isCollecting
        ? 'Collecting...'
        : isSuppressed
          ? 'No Sign'
          : 'Waiting...';

  return (
    <section className="ss-panel flex-1 flex flex-col justify-between rounded-[18px] p-5 xl:min-h-[250px]">
      <div className="flex items-start justify-between gap-4">
        <div className="min-w-0 flex-1">
          <h2 className="text-[17px] xl:text-[18px] font-semibold tracking-tight text-[#F3F1ED]">
            Recognition Result
          </h2>

          <div className="mt-3 flex items-center gap-4 min-h-[68px]">
            {isWaiting ? (
              <div>
                <p className="text-[30px] xl:text-[34px] font-semibold tracking-tight text-[#77716B] leading-tight">
                  {emptyHeadline}
                </p>
                <p className="mt-1 text-[12.5px] text-[#77716B]">
                  {!cameraActive
                    ? 'Start webcam to classify ASL signs'
                    : !handDetected
                      ? 'Place your hand inside the camera frame'
                      : isSuppressed
                        ? 'Resting pose suppressed (NO_SIGN)'
                        : 'Buffering gesture frames...'}
                </p>
              </div>
            ) : (
              <>
                <p
                  className={`text-[48px] sm:text-[56px] xl:text-[64px] font-bold tracking-tight leading-none truncate ${
                    isUncertain ? 'text-amber-300' : 'text-[#F3F1ED]'
                  }`}
                >
                  {effectiveLabel}
                </p>
                <button
                  type="button"
                  onClick={onSpeakSign}
                  disabled={!canSpeak}
                  aria-label="Speak recognized sign"
                  title={
                    canSpeak
                      ? `Speak "${effectiveLabel}"`
                      : 'No stabilized sign to speak'
                  }
                  className="flex h-11 w-11 shrink-0 items-center justify-center rounded-[12px] border border-[#38332F] bg-[#2B2724] text-[#F3F1ED] hover:bg-[#38332F] transition-colors cursor-pointer disabled:opacity-40 disabled:pointer-events-none"
                >
                  <Volume2 className="h-5 w-5" aria-hidden="true" />
                </button>
              </>
            )}
          </div>
        </div>

        <div className="shrink-0 flex items-center justify-center">
          <HandLandmarkIllustration
            landmarks={landmarks}
            handDetected={cameraActive && handDetected}
            className="h-26 w-26 xl:h-30 xl:w-30"
          />
        </div>
      </div>

      <div className="mt-4 space-y-2">
        <div className="flex items-center justify-between text-[13px]">
          <span className="text-[#A7A09A] font-medium">Confidence</span>
          <span className="text-[16px] font-semibold text-[#F3F1ED] tabular-nums">
            {hasConfidence ? `${confidencePercent.toFixed(1)}%` : '—'}
          </span>
        </div>

        <ConfidenceBar
          percent={confidencePercent}
          active={hasConfidence}
          uncertain={isUncertain}
          suppressed={isSuppressed || isCollecting}
        />
      </div>
    </section>
  );
}

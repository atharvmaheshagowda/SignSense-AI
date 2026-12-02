import { useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  ChevronDown,
  ChevronUp,
  Cpu,
  Hand,
} from 'lucide-react';
import type { ModelSummaryItem } from '../../services/systemApi';
import type { PageId } from '../../types/signSense';
import { Button } from '../ui/Button';
import { StatusBadge } from '../ui/StatusBadge';

interface OverviewModelCardsProps {
  staticModel: ModelSummaryItem | undefined;
  dynamicModel: ModelSummaryItem | undefined;
  onNavigate: (page: PageId) => void;
}

function formatMetricPercent(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return '—';
  }
  return `${(value * 100).toFixed(1)}%`;
}

function formatShortArchitecture(model: ModelSummaryItem): string {
  if (model.architecture_layers && model.architecture_layers.length > 0) {
    const lstmCount = model.architecture_layers.filter((l) =>
      l.type.toLowerCase().includes('lstm')
    ).length;
    const denseCount = model.architecture_layers.filter((l) =>
      l.type.toLowerCase().includes('dense')
    ).length;
    const parts: string[] = [];
    if (lstmCount > 0) parts.push(`${lstmCount}×LSTM`);
    if (denseCount > 0) parts.push(`${denseCount}×Dense`);
    const layerLabel = parts.length > 0 ? parts.join(' · ') : model.model_type;
    return model.total_params
      ? `${layerLabel} (${model.total_params.toLocaleString()} params)`
      : layerLabel;
  }
  const features = model.feature_count ? `${model.feature_count}-dim → ` : '';
  return `${features}${model.model_type}`;
}

function formatFullArchitecture(model: ModelSummaryItem): string {
  if (model.architecture_layers && model.architecture_layers.length > 0) {
    return model.architecture_layers
      .map((l) => (l.name ? `${l.name} (${l.type})` : l.type))
      .join(' → ');
  }
  const features = model.feature_count
    ? `${model.feature_count} normalized XYZ landmark features`
    : 'Normalized hand landmarks';
  return `StandardScaler → ${model.model_type} on ${features}`;
}

function ModelSubPanel({
  model,
  shortTitle,
  fallbackType,
  icon: Icon,
}: {
  model: ModelSummaryItem | undefined;
  shortTitle: string;
  fallbackType: string;
  icon: typeof Hand;
}) {
  const [expanded, setExpanded] = useState(false);

  const accuracy = model ? formatMetricPercent(model.metrics?.test_accuracy) : '—';
  const macroF1 = model ? formatMetricPercent(model.metrics?.macro_f1) : '—';
  const splitParts = model?.split_sizes
    ? ['train', 'validation', 'test']
        .filter((k) => model.split_sizes[k] !== undefined)
        .map((k) => `${model.split_sizes[k]}`)
    : [];

  return (
    <div className="rounded-[14px] border border-[#38332F] bg-[#191716] p-3.5 flex flex-col justify-between gap-2.5 min-w-0">
      <div className="flex items-start justify-between gap-2">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="flex h-8.5 w-8.5 shrink-0 items-center justify-center rounded-[10px] border border-[#38332F] bg-[#22201E] text-[#D97736]">
            <Icon className="h-4 w-4" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <h3 className="truncate text-[14px] font-semibold text-[#F3F1ED]">
              {shortTitle}
            </h3>
            <p className="truncate text-[11px] text-[#A7A09A]">
              {model ? model.model_type : fallbackType}
            </p>
          </div>
        </div>

        <StatusBadge
          tone={model?.loaded ? 'green' : model?.exists ? 'amber' : 'neutral'}
          dot
        >
          {model?.loaded ? 'Loaded' : model?.exists ? 'Unloaded' : 'Missing'}
        </StatusBadge>
      </div>

      <div className="space-y-1.5 text-[12px]">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[#A7A09A] shrink-0">Architecture</span>
          <span
            className="font-mono text-[11.5px] text-[#E3DED7] text-right break-words"
            title={model ? formatFullArchitecture(model) : undefined}
          >
            {model ? formatShortArchitecture(model) : '—'}
          </span>
        </div>
        <div className="flex items-center justify-between gap-2">
          <span className="text-[#A7A09A]">Trained Classes</span>
          <span className="font-semibold text-[#F3F1ED] tabular-nums">
            {model ? `${model.classes.length}` : '—'}
          </span>
        </div>
        <div className="flex items-center justify-between gap-2">
          <span className="text-[#A7A09A]">Dataset Split</span>
          <span className="font-mono text-[11.5px] text-[#E3DED7] tabular-nums">
            {splitParts.length > 0 ? splitParts.join(' / ') : '—'}
          </span>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-2 border-t border-[#38332F]/70 pt-2.5">
        <div className="rounded-[9px] border border-[#38332F]/70 bg-[#22201E] px-2.5 py-1.5">
          <div className="flex items-center justify-between gap-1">
            <p className="text-[10.5px] text-[#A7A09A]">Recorded Test Acc.</p>
            {model?.notes && (
              <span
                title={model.notes}
                className="text-amber-400 shrink-0"
                aria-label="Evaluation limitation note"
              >
                <AlertTriangle className="h-3 w-3" aria-hidden="true" />
              </span>
            )}
          </div>
          <p className="text-[14px] font-semibold text-[#F3F1ED] tabular-nums">
            {accuracy}
          </p>
        </div>
        <div className="rounded-[9px] border border-[#38332F]/70 bg-[#22201E] px-2.5 py-1.5">
          <p className="text-[10.5px] text-[#A7A09A]">Macro F1</p>
          <p className="text-[14px] font-semibold text-[#F3F1ED] tabular-nums">
            {macroF1}
          </p>
        </div>
      </div>

      {model && (
        <div>
          <button
            type="button"
            onClick={() => setExpanded((prev) => !prev)}
            className="inline-flex items-center gap-1 text-[11px] font-medium text-[#A7A09A] hover:text-[#F3F1ED] transition-colors cursor-pointer"
          >
            {expanded ? (
              <>
                <ChevronUp className="h-3 w-3" aria-hidden="true" />
                Hide architecture & evaluation note
              </>
            ) : (
              <>
                <ChevronDown className="h-3 w-3" aria-hidden="true" />
                Full architecture & evaluation note
              </>
            )}
          </button>

          {expanded && (
            <div className="mt-2 space-y-1.5 rounded-[10px] border border-[#38332F] bg-[#22201E] p-2.5 text-[11px] leading-relaxed">
              <p className="font-mono text-[#E3DED7] break-words">
                {formatFullArchitecture(model)}
              </p>
              {model.notes && (
                <p className="text-amber-200/90 break-words">
                  <strong className="text-amber-300">Note:</strong> {model.notes}
                </p>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export function OverviewModelCards({
  staticModel,
  dynamicModel,
  onNavigate,
}: OverviewModelCardsProps) {
  return (
    <section className="ss-panel h-full rounded-[18px] p-4 flex flex-col justify-between gap-3">
      <div>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Cpu className="h-4.5 w-4.5 text-[#D97736]" aria-hidden="true" />
            <div>
              <h2 className="text-[16.5px] font-semibold tracking-tight text-[#F3F1ED]">
                Model Overview
              </h2>
              <p className="text-[11.5px] text-[#A7A09A]">
                Static SVM & Dynamic LSTM artifacts and recorded split evaluations
              </p>
            </div>
          </div>

          <Button
            variant="ghost"
            size="sm"
            icon={<ArrowRight className="h-3.5 w-3.5" />}
            onClick={() => onNavigate('training')}
          >
            Inspect Models
          </Button>
        </div>

        <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2">
          <ModelSubPanel
            model={staticModel}
            shortTitle="Static SVM"
            fallbackType="SVC (RBF)"
            icon={Hand}
          />
          <ModelSubPanel
            model={dynamicModel}
            shortTitle="Dynamic LSTM"
            fallbackType="Keras LSTM"
            icon={Cpu}
          />
        </div>
      </div>

      <div className="flex items-start gap-2 rounded-[10px] border border-amber-800/40 bg-amber-950/20 px-3 py-2 text-[11px] leading-snug text-amber-200/90">
        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" aria-hidden="true" />
        <span>
          Recorded test scores reflect stratified within-session splits (SVM CSV lacks session IDs; Dynamic LSTM includes single-session classes) and do not establish cross-session generalization.
        </span>
      </div>
    </section>
  );
}

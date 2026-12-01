import { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Play,
  RefreshCw,
  Terminal,
  XCircle,
} from 'lucide-react';
import type { ToastTone } from '../hooks/useToast';
import { ApiError } from '../services/api';
import {
  getDatasetStatus,
  type DatasetStatusResponse,
} from '../services/datasetApi';
import {
  getModels,
  getTrainingStatus,
  startDynamicTraining,
  type ModelSummaryItem,
  type TrainingJobStatusResponse,
} from '../services/systemApi';
import { Button } from '../components/ui/Button';
import { Card, CardHeader } from '../components/ui/Card';
import { EmptyState } from '../components/ui/EmptyState';
import { LoadingState } from '../components/ui/LoadingState';
import { StatusBadge } from '../components/ui/StatusBadge';

interface ModelTrainingPageProps {
  onNotify: (title: string, message?: string, tone?: ToastTone) => void;
  backendConnected: boolean;
}

export function ModelTrainingPage({
  onNotify,
  backendConnected,
}: ModelTrainingPageProps) {
  const [models, setModels] = useState<ModelSummaryItem[]>([]);
  const [selectedId, setSelectedId] = useState<'static-svm' | 'dynamic-lstm'>(
    'dynamic-lstm'
  );
  const [jobStatus, setJobStatus] = useState<TrainingJobStatusResponse | null>(
    null
  );
  const [datasetStatus, setDatasetStatus] =
    useState<DatasetStatusResponse | null>(null);
  const [epochs, setEpochs] = useState(80);
  const [batchSize, setBatchSize] = useState(8);
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);

  const loadData = useCallback(async (showSpinner = false) => {
    if (showSpinner) setLoading(true);
    try {
      const [modelsRes, trainRes, dsRes] = await Promise.all([
        getModels(),
        getTrainingStatus(),
        getDatasetStatus(true),
      ]);
      setModels(modelsRes.models);
      setJobStatus(trainRes);
      setDatasetStatus(dsRes);
    } catch {
      setModels([]);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const t = globalThis.setTimeout(() => {
      void loadData(true);
    }, 0);
    return () => globalThis.clearTimeout(t);
  }, [loadData, backendConnected]);

  const isTrainingActive =
    jobStatus?.status === 'running' || jobStatus?.status === 'validating';

  useEffect(() => {
    if (!isTrainingActive) return undefined;
    const interval = globalThis.setInterval(() => {
      void getTrainingStatus()
        .then((next) => {
          setJobStatus(next);
          if (next.status === 'succeeded') {
            onNotify(
              'Dynamic model updated',
              'Staged model passed validation and replaced previous artifact safely.',
              'success'
            );
            void getModels().then((res) => setModels(res.models));
          } else if (next.status === 'failed') {
            onNotify(
              'Training failed safely',
              next.error ?? 'Previous working model was preserved.',
              'warning'
            );
          }
        })
        .catch(() => {
          // Transient poll errors ignored while process runs
        });
    }, 1000);
    return () => globalThis.clearInterval(interval);
  }, [isTrainingActive, onNotify]);

  const handleStartTraining = async () => {
    setSubmitting(true);
    try {
      const started = await startDynamicTraining(epochs, batchSize);
      setJobStatus(started);
      onNotify(
        'Dynamic training started',
        'Running staged scripts/train_dynamic_model.py job in background.',
        'info'
      );
    } catch (err) {
      const message =
        err instanceof ApiError
          ? err.message
          : 'Unable to start dynamic model training.';
      onNotify('Training blocked', message, 'warning');
    } finally {
      setSubmitting(false);
    }
  };

  if (loading) {
    return (
      <Card className="p-6">
        <LoadingState label="Loading real model metadata and evaluation reports..." />
      </Card>
    );
  }

  if (models.length === 0) {
    return (
      <EmptyState
        title="Backend Disconnected"
        description="Start the local FastAPI backend to inspect trained SVM/LSTM artifacts and manage background training."
        icon={<Cpu className="h-5 w-5" aria-hidden="true" />}
        action={
          <Button
            variant="secondary"
            size="sm"
            icon={<RefreshCw className="h-3.5 w-3.5" />}
            onClick={() => void loadData(true)}
          >
            Retry
          </Button>
        }
      />
    );
  }

  const model = models.find((m) => m.id === selectedId) ?? models[0];
  const testAccuracy = model.metrics?.test_accuracy;
  const macroF1 = model.metrics?.macro_f1;
  const bestEpoch = model.metrics?.best_epoch;
  const bestValLoss = model.metrics?.best_val_loss;

  const jobTone =
    jobStatus?.status === 'succeeded'
      ? 'green'
      : jobStatus?.status === 'failed'
        ? 'red'
        : isTrainingActive
          ? 'amber'
          : 'neutral';

  const underSampledClasses = Object.entries(
    datasetStatus?.dynamic_counts ?? {}
  ).filter(([, count]) => count < 5);

  return (
    <div className="space-y-5">
      {underSampledClasses.length > 0 && (
        <div className="flex items-start gap-3 rounded-xl border border-amber-700/60 bg-amber-950/30 p-4 text-xs text-amber-200">
          <AlertTriangle
            className="mt-0.5 h-4 w-4 shrink-0 text-amber-300"
            aria-hidden="true"
          />
          <div>
            <p className="font-semibold">
              Additional Samples Needed Before Training
            </p>
            <p className="mt-0.5 text-amber-200/90">
              Each class in <code className="text-[#F3F1ED]">data/dynamic/raw/</code> requires at least <strong>5 samples</strong> for stratified train/validation/test splitting. Currently under minimum:{' '}
              {underSampledClasses
                .map(([lbl, c]) => `${lbl} (${c}/5 — need ${5 - c} more)`)
                .join(', ')}.
            </p>
          </div>
        </div>
      )}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {models.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() =>
                setSelectedId(item.id as 'static-svm' | 'dynamic-lstm')
              }
              className={`rounded-lg border px-3.5 py-2 text-xs font-semibold transition-colors cursor-pointer ${
                selectedId === item.id
                  ? 'border-[#D97736] bg-[#D97736] text-[#F3F1ED]'
                  : 'border-[#33302D] bg-[#22201E] text-[#A39D95] hover:text-[#F3F1ED]'
              }`}
            >
              {item.name}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="flex items-center gap-1.5 text-xs text-[#A39D95]">
            <span>Epochs</span>
            <input
              type="number"
              min={5}
              max={200}
              value={epochs}
              disabled={isTrainingActive}
              onChange={(e) =>
                setEpochs(Math.max(5, Math.min(200, Number(e.target.value) || 80)))
              }
              className="w-16 rounded border border-[#33302D] bg-[#171615] px-2 py-1 font-mono text-xs text-[#F3F1ED]"
            />
          </label>
          <label className="flex items-center gap-1.5 text-xs text-[#A39D95]">
            <span>Batch</span>
            <input
              type="number"
              min={2}
              max={64}
              value={batchSize}
              disabled={isTrainingActive}
              onChange={(e) =>
                setBatchSize(Math.max(2, Math.min(64, Number(e.target.value) || 8)))
              }
              className="w-14 rounded border border-[#33302D] bg-[#171615] px-2 py-1 font-mono text-xs text-[#F3F1ED]"
            />
          </label>
          <Button
            variant="primary"
            size="sm"
            loading={submitting || isTrainingActive}
            disabled={isTrainingActive}
            icon={<Play className="h-3.5 w-3.5" />}
            onClick={() => void handleStartTraining()}
          >
            {isTrainingActive ? 'Training in Progress' : 'Train Dynamic Model'}
          </Button>
        </div>
      </div>

      {/* Managed background training job panel */}
      <Card className="p-5">
        <CardHeader
          title="Managed Dynamic LSTM Training Job"
          subtitle="Runs scripts/train_dynamic_model.py in a staged folder; previous working model stays untouched until validation passes"
          action={
            <StatusBadge tone={jobTone} dot pulse={isTrainingActive}>
              Status: {jobStatus?.status?.toUpperCase() ?? 'IDLE'}
              {jobStatus && jobStatus.status !== 'idle'
                ? ` (${jobStatus.elapsed_seconds.toFixed(1)}s)`
                : ''}
            </StatusBadge>
          }
        />

        {jobStatus?.status === 'failed' && jobStatus.error && (
          <div className="mt-3 flex items-start gap-2 rounded-lg border border-rose-700/60 bg-rose-950/30 p-3.5 text-xs text-rose-200">
            <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-300" aria-hidden="true" />
            <div className="min-w-0 flex-1">
              <p className="font-semibold">
                {jobStatus.error_stage === 'validation'
                  ? 'Training Completed, Staged Validation Failed — Previous Working Model Preserved'
                  : 'Training Aborted Safely — Previous Working Model Preserved'}
              </p>
              <pre className="mt-1.5 whitespace-pre-wrap break-words rounded border border-rose-800/50 bg-[#171615] p-2 font-mono text-[11px] text-rose-200/90">
                {jobStatus.error}
              </pre>
            </div>
          </div>
        )}

        {jobStatus?.status === 'succeeded' && (
          <div className="mt-3 flex items-start gap-2 rounded-lg border border-emerald-700/60 bg-emerald-950/25 p-3 text-xs text-emerald-200">
            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-300" aria-hidden="true" />
            <div>
              <p className="font-semibold">
                Staged Validation Passed & Model Promoted
                {jobStatus.model_reloaded === false
                  ? ' (Restart / Reload Recommended)'
                  : ' & Loaded into AI Engine'}
              </p>
              <p className="mt-0.5 text-emerald-200/85">
                Job {jobStatus.job_id} finished in {jobStatus.elapsed_seconds.toFixed(1)}s.
              </p>
            </div>
          </div>
        )}

        <div className="mt-3 rounded-lg border border-[#33302D] bg-[#171615] p-3">
          <div className="mb-2 flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-[#857F78]">
            <Terminal className="h-3.5 w-3.5 text-[#D97736]" aria-hidden="true" />
            <span>Process Output</span>
          </div>
          {jobStatus && jobStatus.logs.length > 0 ? (
            <pre className="max-h-40 overflow-y-auto whitespace-pre-wrap font-mono text-[11px] leading-relaxed text-[#A39D95]">
              {jobStatus.logs.join('\n')}
            </pre>
          ) : (
            <p className="text-xs text-[#857F78]">
              No training job run in this session yet. Click Train Dynamic Model to retrain from data/dynamic/raw.
            </p>
          )}
        </div>
      </Card>

      {/* Real Model Metric Summary Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Card className="p-4">
          <p className="text-xs text-[#A39D95]">Held-Out Test Accuracy</p>
          <p className="mt-1.5 font-mono text-lg font-bold text-[#F3F1ED]">
            {typeof testAccuracy === 'number'
              ? `${(testAccuracy * 100).toFixed(2)}%`
              : 'Unavailable'}
          </p>
        </Card>
        <Card className="p-4">
          <p className="text-xs text-[#A39D95]">Macro F1 Score</p>
          <p className="mt-1.5 font-mono text-lg font-bold text-[#D97736]">
            {typeof macroF1 === 'number' ? macroF1.toFixed(3) : 'Unavailable'}
          </p>
        </Card>
        <Card className="p-4">
          <p className="text-xs text-[#A39D95]">Training Dataset Size</p>
          <p className="mt-1.5 font-mono text-lg font-bold text-[#F3F1ED]">
            {model.dataset_size !== null ? model.dataset_size.toLocaleString() : 'Unavailable'}
          </p>
        </Card>
        <Card className="p-4">
          <p className="text-xs text-[#A39D95]">Measured Session Latency</p>
          <p className="mt-1.5 font-mono text-lg font-bold text-emerald-300">
            {model.measured_latency_ms !== null
              ? `${model.measured_latency_ms.toFixed(2)} ms`
              : '—'}
          </p>
          <p className="mt-0.5 text-[11px] text-[#857F78]">
            {model.measured_latency_ms !== null
              ? 'Observed in live session'
              : 'Run Live Recognition to measure'}
          </p>
        </Card>
      </div>

      {model.notes && (
        <div className="flex items-start gap-3 rounded-xl border border-amber-800/60 bg-amber-950/30 p-4 text-xs text-amber-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-300" aria-hidden="true" />
          <div>
            <p className="font-semibold">Recorded Evaluation Note</p>
            <p className="mt-0.5 text-amber-200/85">{model.notes}</p>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <Card className="lg:col-span-5 p-5">
          <CardHeader
            title="Model Artifact Specification"
            subtitle="Loaded directly from models/ metadata JSON"
            action={
              <StatusBadge tone={model.loaded ? 'green' : model.exists ? 'amber' : 'red'}>
                <Cpu className="h-3.5 w-3.5" aria-hidden="true" />
                {model.loaded ? 'Loaded' : model.exists ? 'On Disk' : 'Missing'}
              </StatusBadge>
            }
          />
          <dl className="mt-4 space-y-3 text-xs">
            <div className="rounded-lg ss-surface-inset p-3">
              <dt className="text-[#857F78]">Artifact Path</dt>
              <dd className="mt-1 font-mono text-[#F3F1ED]">{model.artifact_path}</dd>
            </div>
            <div className="rounded-lg ss-surface-inset p-3">
              <dt className="text-[#857F78]">Model Type & Architecture</dt>
              <dd className="mt-1 text-[#F3F1ED]">
                {model.model_type}
                {model.total_params ? ` · ${model.total_params.toLocaleString()} params` : ''}
              </dd>
              {model.architecture_layers.length > 0 && (
                <p className="mt-1 font-mono text-[11px] text-[#A39D95]">
                  {model.architecture_layers.map((l) => `${l.name}(${l.type})`).join(' → ')}
                </p>
              )}
            </div>
            <div className="rounded-lg ss-surface-inset p-3">
              <dt className="text-[#857F78]">Input Features</dt>
              <dd className="mt-1 font-mono text-[#F3F1ED]">
                {model.feature_count !== null ? `${model.feature_count} features` : 'Unavailable'}
              </dd>
            </div>
            <div className="rounded-lg ss-surface-inset p-3">
              <dt className="text-[#857F78]">Classes ({model.classes.length})</dt>
              <dd className="mt-1 text-[#F3F1ED]">
                {model.classes.length > 0 ? model.classes.join(', ') : 'None recorded'}
              </dd>
            </div>
            <div className="rounded-lg ss-surface-inset p-3">
              <dt className="text-[#857F78]">Dataset Splits & Last Trained</dt>
              <dd className="mt-1 text-[#F3F1ED]">
                {Object.keys(model.split_sizes).length > 0
                  ? Object.entries(model.split_sizes)
                      .map(([k, v]) => `${k}: ${v}`)
                      .join(' · ')
                  : 'No split record'}
              </dd>
              <p className="mt-1 font-mono text-[11px] text-[#A39D95]">
                {model.training_date
                  ? `Trained: ${new Date(model.training_date).toLocaleString()}`
                  : 'Training timestamp unavailable'}
                {typeof bestEpoch === 'number'
                  ? ` · best epoch ${bestEpoch}${
                      typeof bestValLoss === 'number'
                        ? ` (val_loss=${bestValLoss.toFixed(4)})`
                        : ''
                    }`
                  : ''}
              </p>
            </div>
          </dl>
        </Card>

        <Card className="lg:col-span-7 p-5 space-y-5">
          <div>
            <CardHeader
              title="Per-Class Held-Out Evaluation Metrics"
              subtitle="Parsed directly from metadata & reports"
            />
            {model.per_class_metrics.length === 0 ? (
              <p className="mt-3 text-xs text-[#857F78]">
                No per-class evaluation report found for this model.
              </p>
            ) : (
              <div className="mt-3 max-h-72 overflow-y-auto overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#33302D] text-[#A39D95]">
                      <th className="py-2 pr-3 font-medium">Class</th>
                      <th className="py-2 pr-3 font-medium">Precision</th>
                      <th className="py-2 pr-3 font-medium">Recall</th>
                      <th className="py-2 pr-3 font-medium">F1 Score</th>
                      <th className="py-2 font-medium">Support</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#33302D]/70 font-mono">
                    {model.per_class_metrics.map((row) => (
                      <tr key={row.label} className="text-[#F3F1ED]">
                        <td className="py-2 pr-3 font-sans font-semibold">{row.label}</td>
                        <td className="py-2 pr-3">{row.precision.toFixed(3)}</td>
                        <td className="py-2 pr-3">{row.recall.toFixed(3)}</td>
                        <td className="py-2 pr-3 text-[#D97736]">{row.f1.toFixed(3)}</td>
                        <td className="py-2 text-[#A39D95]">{row.support}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {model.evaluation_report_text && (
            <div>
              <CardHeader
                title="Saved Evaluation Report"
                subtitle="Raw evaluation summary from reports/"
              />
              <pre className="mt-3 max-h-52 overflow-auto rounded-lg border border-[#33302D] bg-[#171615] p-3 font-mono text-[11px] leading-relaxed text-[#A39D95]">
                {model.evaluation_report_text}
              </pre>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}

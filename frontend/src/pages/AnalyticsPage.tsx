import { useCallback, useEffect, useState } from 'react';
import { Activity, BarChart3, Clock, Database, RefreshCw } from 'lucide-react';
import { getAnalytics, type AnalyticsResponse } from '../services/systemApi';
import { Button } from '../components/ui/Button';
import { Card, CardHeader } from '../components/ui/Card';
import { EmptyState } from '../components/ui/EmptyState';
import { LoadingState } from '../components/ui/LoadingState';
import { StatusBadge } from '../components/ui/StatusBadge';

interface AnalyticsPageProps {
  backendConnected: boolean;
}

export function AnalyticsPage({ backendConnected }: AnalyticsPageProps) {
  const [data, setData] = useState<AnalyticsResponse | null>(null);
  const [loading, setLoading] = useState(true);

  const loadAnalytics = useCallback(async (showSpinner = false) => {
    if (showSpinner) setLoading(true);
    try {
      const next = await getAnalytics();
      setData(next);
    } catch {
      setData(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const t = globalThis.setTimeout(() => {
      void loadAnalytics(true);
    }, 0);
    return () => globalThis.clearTimeout(t);
  }, [loadAnalytics, backendConnected]);

  if (loading) {
    return (
      <Card className="p-6">
        <LoadingState label="Aggregating real dataset, model, and recognition analytics..." />
      </Card>
    );
  }

  if (!data) {
    return (
      <EmptyState
        title="Backend Disconnected"
        description="Start the local FastAPI backend server to compute real project analytics."
        icon={<BarChart3 className="h-5 w-5" aria-hidden="true" />}
        action={
          <Button
            variant="secondary"
            size="sm"
            icon={<RefreshCw className="h-3.5 w-3.5" />}
            onClick={() => void loadAnalytics(true)}
          >
            Retry
          </Button>
        }
      />
    );
  }

  const labelCounts = Object.entries(data.dynamic_label_counts);
  const maxDatasetLabel = Math.max(1, ...labelCounts.map(([, c]) => c));
  const maxPredCount = Math.max(
    1,
    ...data.prediction_distribution.map((p) => p.count)
  );
  const maxConfBucket = Math.max(
    1,
    ...data.confidence_buckets.map((b) => b.count)
  );
  const latencyStages = [
    { label: 'End-to-End Frame Pipeline', ms: data.runtime_latency.avg_end_to_end_ms },
    { label: 'Static SVM Inference', ms: data.runtime_latency.avg_static_ms },
    { label: 'Dynamic LSTM Inference', ms: data.runtime_latency.avg_dynamic_ms },
  ];
  const validLatencies = latencyStages
    .map((s) => s.ms)
    .filter((v): v is number => v !== null);
  const maxLatencyMs = Math.max(1, ...validLatencies);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge tone="green">Genuine Backend Data</StatusBadge>
          <span className="text-xs text-[#A39D95]">{data.history_note}</span>
        </div>
        <Button
          variant="ghost"
          size="sm"
          icon={<RefreshCw className="h-3.5 w-3.5" />}
          onClick={() => void loadAnalytics(false)}
        >
          Refresh
        </Button>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Card className="p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs text-[#A39D95]">Recorded Dataset Samples</span>
            <Database className="h-4 w-4 text-[#D97736]" aria-hidden="true" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-[#F3F1ED]">
            {(
              data.dynamic_dataset_samples + data.static_dataset_samples
            ).toLocaleString()}
          </p>
          <p className="mt-1 text-xs text-[#857F78]">
            {data.dynamic_dataset_samples} dynamic JSON ·{' '}
            {data.static_dataset_samples.toLocaleString()} static CSV
          </p>
        </Card>

        <Card className="p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs text-[#A39D95]">Committed Recognition Events</span>
            <Activity className="h-4 w-4 text-emerald-400" aria-hidden="true" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-[#F3F1ED]">
            {data.total_recognition_events.toLocaleString()}
          </p>
          <p className="mt-1 text-xs text-[#857F78]">
            {data.static_recognition_events} static · {data.dynamic_recognition_events} dynamic
          </p>
        </Card>

        <Card className="p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs text-[#A39D95]">Mode Usage Split</span>
            <BarChart3 className="h-4 w-4 text-[#D97736]" aria-hidden="true" />
          </div>
          <p className="mt-2 font-mono text-sm font-semibold text-[#F3F1ED]">
            AUTO {data.mode_usage.AUTO ?? 0} · STATIC {data.mode_usage.STATIC ?? 0} ·
            DYN {data.mode_usage.DYNAMIC ?? 0}
          </p>
          <p className="mt-1 text-xs text-[#857F78]">Across persisted events</p>
        </Card>

        <Card className="p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs text-[#A39D95]">Live Runtime Frame Latency</span>
            <Clock className="h-4 w-4 text-[#D97736]" aria-hidden="true" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-[#F3F1ED]">
            {data.runtime_latency.avg_end_to_end_ms !== null
              ? `${data.runtime_latency.avg_end_to_end_ms.toFixed(1)} ms`
              : '—'}
          </p>
          <p className="mt-1 text-xs text-[#857F78]">
            {data.runtime_latency.avg_fps !== null
              ? `${data.runtime_latency.avg_fps.toFixed(1)} FPS avg (${data.runtime_latency.sample_count} frames)`
              : 'Run Live Recognition to record latency'}
          </p>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <Card className="p-5">
          <CardHeader
            title="Dynamic Dataset Distribution by Label"
            subtitle={
              data.dynamic_sequence_stats.mean
                ? `Sequence lengths: min ${data.dynamic_sequence_stats.min}, max ${data.dynamic_sequence_stats.max}, mean ${Number(data.dynamic_sequence_stats.mean).toFixed(1)} frames`
                : 'Counts from data/dynamic/raw/'
            }
            action={<StatusBadge tone="accent">{labelCounts.length} Labels</StatusBadge>}
          />
          {labelCounts.length === 0 ? (
            <p className="mt-4 text-xs text-[#857F78]">
              No dynamic dataset samples recorded yet.
            </p>
          ) : (
            <div className="mt-4 space-y-3.5">
              {labelCounts.map(([label, count]) => {
                const widthPct = Math.max(4, Math.round((count / maxDatasetLabel) * 100));
                const sessions = data.dynamic_session_counts[label] ?? 0;
                return (
                  <div key={label} className="space-y-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-[#F3F1ED]">{label}</span>
                      <span className="font-mono text-[#A39D95]">
                        {count} samples · {sessions}{' '}
                        {sessions === 1 ? 'session' : 'sessions'}
                      </span>
                    </div>
                    <div className="h-2.5 w-full overflow-hidden rounded-full bg-[#171615]">
                      <div
                        className="h-full rounded-full bg-[#D97736]"
                        style={{ width: `${widthPct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </Card>

        <Card className="p-5">
          <CardHeader
            title="Committed Prediction Distribution"
            subtitle="Sign counts recorded from committed Live Recognition events"
            action={
              <StatusBadge tone="neutral">
                {data.total_recognition_events} Events
              </StatusBadge>
            }
          />
          {data.prediction_distribution.length === 0 ? (
            <div className="mt-4 rounded-lg ss-surface-inset p-4 text-xs text-[#A39D95]">
              No committed recognition events stored yet. Start Live Recognition and sign or add letters/words to populate prediction frequency and confidence distributions.
            </div>
          ) : (
            <div className="mt-4 space-y-3">
              {data.prediction_distribution.map((item) => {
                const widthPct = Math.max(
                  4,
                  Math.round((item.count / maxPredCount) * 100)
                );
                return (
                  <div key={item.sign} className="space-y-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-[#F3F1ED]">{item.sign}</span>
                      <span className="font-mono text-[#A39D95]">
                        {item.count} events
                        {item.avg_confidence !== null
                          ? ` · ${Math.round(item.avg_confidence * 100)}% avg`
                          : ''}
                      </span>
                    </div>
                    <div className="h-2.5 w-full overflow-hidden rounded-full bg-[#171615]">
                      <div
                        className="h-full rounded-full bg-[#D97736]"
                        style={{ width: `${widthPct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </Card>

        <Card className="p-5">
          <CardHeader
            title="Confidence Distribution & Recognition Frequency"
            subtitle="Histogram across committed signs + daily activity"
          />
          <div className="mt-4 space-y-3">
            {data.confidence_buckets.map((bucket) => {
              const widthPct =
                data.total_recognition_events > 0
                  ? Math.max(bucket.count > 0 ? 6 : 0, Math.round((bucket.count / maxConfBucket) * 100))
                  : 0;
              return (
                <div key={bucket.bucket} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-mono text-[#F3F1ED]">{bucket.bucket}</span>
                    <span className="font-mono text-[#A39D95]">{bucket.count}</span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-full bg-[#171615]">
                    <div
                      className="h-full rounded-full bg-[#D97736]"
                      style={{ width: `${widthPct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
          {data.daily_frequency.length > 0 && (
            <div className="mt-4 border-t border-[#33302D] pt-3">
              <p className="mb-2 text-[11px] uppercase tracking-wider text-[#857F78]">
                Daily Committed Events
              </p>
              <div className="flex flex-wrap gap-2">
                {data.daily_frequency.map((day) => (
                  <span
                    key={day.date}
                    className="rounded border border-[#33302D] bg-[#171615] px-2.5 py-1 font-mono text-xs text-[#F3F1ED]"
                  >
                    {day.date}: <strong className="text-[#D97736]">{day.count}</strong>
                  </span>
                ))}
              </div>
            </div>
          )}
        </Card>

        <Card className="p-5">
          <CardHeader
            title="Runtime Latency & Model Evaluation Summary"
            subtitle={data.runtime_latency.note}
          />
          <div className="mt-4 space-y-3">
            {latencyStages.map((stage) => {
              const widthPct =
                stage.ms !== null
                  ? Math.max(6, Math.round((stage.ms / maxLatencyMs) * 100))
                  : 0;
              return (
                <div key={stage.label} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-[#F3F1ED]">{stage.label}</span>
                    <span className="font-mono text-[#D97736]">
                      {stage.ms !== null ? `${stage.ms.toFixed(2)} ms` : 'Not measured yet'}
                    </span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-full bg-[#171615]">
                    <div
                      className="h-full rounded-full bg-[#D97736]"
                      style={{ width: `${widthPct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          <div className="mt-5 grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            {data.model_metrics.map((m) => (
              <div key={m.id} className="rounded-lg ss-surface-inset p-3 text-xs">
                <p className="font-semibold text-[#F3F1ED]">{m.name}</p>
                <p className="mt-1 font-mono text-[#D97736]">
                  Acc:{' '}
                  {typeof m.test_accuracy === 'number'
                    ? `${(m.test_accuracy * 100).toFixed(1)}%`
                    : '—'}{' '}
                  · F1:{' '}
                  {typeof m.macro_f1 === 'number' ? m.macro_f1.toFixed(3) : '—'}
                </p>
                <p className="mt-0.5 text-[11px] text-[#857F78]">
                  {m.classes_count} classes · {m.dataset_size ?? '—'} samples
                </p>
              </div>
            ))}
          </div>
        </Card>
      </div>
    </div>
  );
}

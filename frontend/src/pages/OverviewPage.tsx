import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  ArrowRight,
  Cpu,
  Database,
  Hand,
  RefreshCw,
  ShieldCheck,
  Video,
  Volume2,
} from 'lucide-react';
import {
  getOverviewSummary,
  type OverviewSummaryResponse,
} from '../services/systemApi';
import type { PageId } from '../types/signSense';
import { Button } from '../components/ui/Button';
import { Card, CardHeader } from '../components/ui/Card';
import { LoadingState } from '../components/ui/LoadingState';
import { StatusBadge } from '../components/ui/StatusBadge';

interface OverviewPageProps {
  onNavigate: (page: PageId) => void;
  backendConnected: boolean;
}

export function OverviewPage({
  onNavigate,
  backendConnected,
}: OverviewPageProps) {
  const [overview, setOverview] = useState<OverviewSummaryResponse | null>(
    null
  );
  const [loading, setLoading] = useState(true);

  const loadOverview = useCallback(async (showSpinner = false) => {
    if (showSpinner) setLoading(true);
    try {
      const next = await getOverviewSummary();
      setOverview(next);
    } catch {
      setOverview(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const t = globalThis.setTimeout(() => {
      void loadOverview(true);
    }, 0);
    return () => globalThis.clearTimeout(t);
  }, [loadOverview, backendConnected]);

  const staticModel = overview?.models.find((m) => m.id === 'static-svm');
  const dynamicModel = overview?.models.find((m) => m.id === 'dynamic-lstm');

  return (
    <div className="space-y-6">
      <Card className="p-6 sm:p-7">
        <div className="flex flex-col justify-between gap-6 lg:flex-row lg:items-center">
          <div className="max-w-2xl">
            <div className="flex flex-wrap items-center gap-2">
              <StatusBadge tone="green">
                <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
                100% Offline Local Inference
              </StatusBadge>
              <StatusBadge tone={backendConnected ? 'accent' : 'amber'} dot>
                {backendConnected ? 'FastAPI Engine Connected' : 'Backend Offline'}
              </StatusBadge>
            </div>
            <h2 className="mt-3 text-2xl font-bold tracking-tight text-[#F3F1ED] sm:text-3xl">
              SignSense AI Control Studio
            </h2>
            <p className="mt-2 text-sm leading-relaxed text-[#A39D95]">
              Offline American Sign Language desktop system powered by MediaPipe
              HandLandmarker, Scikit-learn SVM, TensorFlow Keras LSTM, and
              Windows System.Speech synthesis.
            </p>
          </div>
          <div className="flex flex-wrap gap-3 shrink-0">
            <Button
              variant="primary"
              size="lg"
              icon={<Video className="h-4 w-4" />}
              onClick={() => onNavigate('live')}
            >
              Open Live Recognition
            </Button>
            <Button
              variant="secondary"
              size="lg"
              icon={<Database className="h-4 w-4" />}
              onClick={() => onNavigate('dataset')}
            >
              Collect Dataset
            </Button>
          </div>
        </div>
      </Card>

      {loading && !overview ? (
        <Card className="p-6">
          <LoadingState label="Fetching live overview from local FastAPI backend..." />
        </Card>
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <Card className="p-5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-[#A39D95]">
                  Static Alphabet Model
                </span>
                <Hand className="h-4 w-4 text-[#D97736]" aria-hidden="true" />
              </div>
              <p className="mt-2 text-2xl font-bold text-[#F3F1ED]">
                {overview ? `${overview.supported_static_labels} Classes` : '—'}
              </p>
              <p className="mt-1 text-xs text-[#A39D95]">
                {overview
                  ? `${staticModel?.loaded ? 'Loaded' : 'Not loaded'} · ${overview.static_dataset_samples.toLocaleString()} CSV rows`
                  : 'Unavailable (backend offline)'}
              </p>
            </Card>

            <Card className="p-5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-[#A39D95]">
                  Dynamic Sequence Model
                </span>
                <Cpu className="h-4 w-4 text-[#D97736]" aria-hidden="true" />
              </div>
              <p className="mt-2 text-2xl font-bold text-[#F3F1ED]">
                {overview ? `${overview.supported_dynamic_labels} Classes` : '—'}
              </p>
              <p className="mt-1 text-xs text-[#A39D95]">
                {overview
                  ? `${dynamicModel?.loaded ? 'Loaded' : 'Not loaded'} · ${overview.dynamic_dataset_samples} JSON recordings`
                  : 'Unavailable (backend offline)'}
              </p>
            </Card>

            <Card className="p-5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-[#A39D95]">
                  Camera & Recognition State
                </span>
                <Video className="h-4 w-4 text-emerald-400" aria-hidden="true" />
              </div>
              <p className="mt-2 text-2xl font-bold text-[#F3F1ED]">
                {overview
                  ? overview.recognition.camera_running
                    ? `${overview.recognition.fps.toFixed(1)} FPS`
                    : 'Idle'
                  : '—'}
              </p>
              <p className="mt-1 text-xs text-[#A39D95]">
                {overview
                  ? `Mode ${overview.recognition.selected_mode} · ${overview.system.camera.detail}`
                  : 'Unavailable (backend offline)'}
              </p>
            </Card>

            <Card className="p-5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-[#A39D95]">
                  Speech & Persisted Events
                </span>
                <Volume2 className="h-4 w-4 text-[#D97736]" aria-hidden="true" />
              </div>
              <p className="mt-2 text-2xl font-bold text-[#F3F1ED]">
                {overview ? `${overview.total_history_events} Events` : '—'}
              </p>
              <p className="mt-1 text-xs text-[#A39D95]">
                {overview
                  ? overview.system.speech_engine.detail
                  : 'Unavailable (backend offline)'}
              </p>
            </Card>
          </div>

          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <Card className="p-5">
              <CardHeader
                title="Local System Readiness"
                subtitle="Verified runtime status from backend components"
                action={
                  <Button
                    variant="ghost"
                    size="sm"
                    icon={<RefreshCw className="h-3.5 w-3.5" />}
                    onClick={() => void loadOverview(false)}
                  >
                    Refresh
                  </Button>
                }
              />
              {overview ? (
                <ul className="mt-4 space-y-2.5 text-xs">
                  {[
                    {
                      label: 'HandLandmarker',
                      comp: overview.system.hand_detector,
                    },
                    {
                      label: 'Static SVM Classifier',
                      comp: overview.system.static_model,
                    },
                    {
                      label: 'Dynamic LSTM Classifier',
                      comp: overview.system.dynamic_model,
                    },
                    {
                      label: 'Camera Device',
                      comp: overview.system.camera,
                    },
                    {
                      label: 'Offline Windows Speech',
                      comp: overview.system.speech_engine,
                    },
                  ].map((row) => (
                    <li
                      key={row.label}
                      className="flex items-center justify-between rounded-lg ss-surface-inset p-3"
                    >
                      <div>
                        <p className="font-medium text-[#F3F1ED]">{row.label}</p>
                        <p className="text-[#A39D95]">{row.comp.detail}</p>
                      </div>
                      <StatusBadge
                        tone={
                          row.comp.ready
                            ? 'green'
                            : row.comp.available
                              ? 'amber'
                              : 'red'
                        }
                      >
                        {row.comp.ready
                          ? 'Ready'
                          : row.comp.available
                            ? 'Available'
                            : 'Missing'}
                      </StatusBadge>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="mt-4 text-xs text-[#857F78]">
                  Start the local FastAPI backend server to inspect component readiness.
                </p>
              )}
            </Card>

            <Card className="p-5 flex flex-col justify-between">
              <div>
                <CardHeader
                  title="Recent Committed Recognition Events"
                  subtitle="Latest saved events from local persistent history"
                  action={
                    <StatusBadge tone="neutral">
                      <Activity className="h-3.5 w-3.5" aria-hidden="true" />
                      {overview ? overview.total_history_events : '—'} Total
                    </StatusBadge>
                  }
                />
                {!overview ? (
                  <p className="mt-4 text-xs text-[#857F78]">
                    Unavailable while backend is disconnected.
                  </p>
                ) : overview.recent_history.length === 0 ? (
                  <p className="mt-4 rounded-lg ss-surface-inset p-4 text-xs text-[#A39D95]">
                    0 committed events recorded yet. Open Live Recognition and sign or add letters/words to start building local history.
                  </p>
                ) : (
                  <ul className="mt-4 space-y-2 text-xs">
                    {overview.recent_history.map((entry) => (
                      <li
                        key={entry.id}
                        className="flex items-center justify-between rounded-lg ss-surface-inset px-3.5 py-2.5"
                      >
                        <div>
                          <span className="font-semibold text-[#F3F1ED]">
                            {entry.sign}
                          </span>
                          <span className="ml-2 text-[#A39D95]">
                            {entry.mode} · {entry.pipeline}
                          </span>
                        </div>
                        <span className="font-mono text-[#D97736]">
                          {entry.confidence !== null
                            ? `${Math.round(entry.confidence * 100)}%`
                            : '—'}
                        </span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>

              <div className="mt-5 flex justify-end gap-2">
                <Button
                  variant="ghost"
                  icon={<ArrowRight className="h-4 w-4" />}
                  onClick={() => onNavigate('analytics')}
                >
                  Open Analytics
                </Button>
                <Button
                  variant="ghost"
                  icon={<ArrowRight className="h-4 w-4" />}
                  onClick={() => onNavigate('training')}
                >
                  Inspect Models
                </Button>
              </div>
            </Card>
          </div>
        </>
      )}
    </div>
  );
}

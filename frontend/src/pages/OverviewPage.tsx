import { useCallback, useEffect, useMemo, useState } from 'react';
import { motion } from 'motion/react';
import { RefreshCw, ShieldCheck } from 'lucide-react';
import { getHistory } from '../services/historyApi';
import {
  getAnalytics,
  getOverviewSummary,
  type AnalyticsResponse,
  type OverviewSummaryResponse,
  type SystemStatusResponse,
} from '../services/systemApi';
import type { HistoryEntry, PageId } from '../types/signSense';
import { Button } from '../components/ui/Button';
import { LoadingState } from '../components/ui/LoadingState';
import { StatusBadge } from '../components/ui/StatusBadge';
import { OverviewDatasetCard } from '../components/overview/OverviewDatasetCard';
import { OverviewKeyStats } from '../components/overview/OverviewKeyStats';
import { OverviewModelCards } from '../components/overview/OverviewModelCards';
import { OverviewQuickActionsCard } from '../components/overview/OverviewQuickActionsCard';
import { OverviewReadinessStrip } from '../components/overview/OverviewReadinessStrip';
import { OverviewRecentActivityCard } from '../components/overview/OverviewRecentActivityCard';

interface OverviewPageProps {
  onNavigate: (page: PageId) => void;
  backendConnected: boolean;
  liveSystemStatus?: SystemStatusResponse | null;
  cameraActive?: boolean;
  handDetectorActive?: boolean;
  handDetectorError?: string | null;
}

export function OverviewPage({
  onNavigate,
  backendConnected,
  liveSystemStatus = null,
  cameraActive = false,
  handDetectorActive = false,
  handDetectorError = null,
}: OverviewPageProps) {
  const [overview, setOverview] = useState<OverviewSummaryResponse | null>(null);
  const [analytics, setAnalytics] = useState<AnalyticsResponse | null>(null);
  const [historyEntries, setHistoryEntries] = useState<HistoryEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);

  const loadDashboard = useCallback(async (showSpinner = false) => {
    if (showSpinner) setLoading(true);
    setRefreshing(true);
    try {
      const [overviewRes, analyticsRes, historyRes] = await Promise.all([
        getOverviewSummary(),
        getAnalytics(),
        getHistory({ limit: 8 }),
      ]);
      setOverview(overviewRes);
      setAnalytics(analyticsRes);
      setHistoryEntries(historyRes.entries);
    } catch {
      setOverview(null);
      setAnalytics(null);
      setHistoryEntries([]);
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    const t = globalThis.setTimeout(() => {
      void loadDashboard(true);
    }, 0);
    return () => globalThis.clearTimeout(t);
  }, [loadDashboard, backendConnected]);

  const effectiveSystem = liveSystemStatus ?? overview?.system ?? null;
  const staticModel = overview?.models.find((m) => m.id === 'static-svm');
  const dynamicModel = overview?.models.find((m) => m.id === 'dynamic-lstm');

  const keyStats = useMemo(() => {
    const staticSamples =
      analytics?.static_dataset_samples ?? overview?.static_dataset_samples ?? null;
    const dynamicSamples =
      analytics?.dynamic_dataset_samples ?? overview?.dynamic_dataset_samples ?? null;
    const totalValidSamples =
      staticSamples !== null && dynamicSamples !== null
        ? staticSamples + dynamicSamples
        : null;

    const supportedStaticClasses =
      staticModel && staticModel.classes.length > 0
        ? staticModel.classes.length
        : overview?.supported_static_labels ?? null;

    const trainedDynamicClasses = dynamicModel
      ? dynamicModel.loaded
        ? dynamicModel.classes.length
        : 0
      : null;

    const staticAcc = staticModel?.metrics?.test_accuracy ?? null;
    const dynamicAcc = dynamicModel?.metrics?.test_accuracy ?? null;
    const evaluationAccuracy =
      staticAcc !== null && dynamicAcc !== null
        ? (staticAcc + dynamicAcc) / 2
        : staticAcc ?? dynamicAcc ?? null;

    const accuracyParts: string[] = [];
    if (staticAcc !== null) accuracyParts.push(`SVM ${(staticAcc * 100).toFixed(1)}%`);
    if (dynamicAcc !== null) accuracyParts.push(`LSTM ${(dynamicAcc * 100).toFixed(1)}%`);
    const accuracyDetail =
      accuracyParts.length > 0
        ? `${accuracyParts.join(' · ')} (same-session split)`
        : 'No evaluation report';

    const accuracyLimitationNote = [
      staticModel?.notes ? `Static SVM: ${staticModel.notes}` : null,
      dynamicModel?.notes ? `Dynamic LSTM: ${dynamicModel.notes}` : null,
    ]
      .filter(Boolean)
      .join(' ');

    const avgLatencyMs = analytics?.runtime_latency.avg_end_to_end_ms ?? null;
    const latencyDetail =
      analytics && analytics.runtime_latency.sample_count > 0
        ? `Across ${analytics.runtime_latency.sample_count} live frames`
        : 'Run Live Recognition to measure';

    return {
      totalValidSamples,
      staticSamples,
      dynamicSamples,
      supportedStaticClasses,
      trainedDynamicClasses,
      evaluationAccuracy,
      accuracyDetail,
      accuracyLimitationNote,
      avgLatencyMs,
      latencyDetail,
    };
  }, [analytics, overview, staticModel, dynamicModel]);

  const systemHealthy = Boolean(
    backendConnected &&
      effectiveSystem?.static_model.available &&
      effectiveSystem?.static_model.ready &&
      effectiveSystem?.hand_detector.available &&
      !handDetectorError
  );

  const currentMode = overview?.recognition.selected_mode ?? null;

  return (
    <div className="space-y-3.5">
      {/* Compact Dashboard Status Strip */}
      <section className="ss-panel rounded-[16px] px-4.5 py-2.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5 min-w-0">
          <StatusBadge tone="green">
            <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
            100% Offline Local Engine
          </StatusBadge>
          <StatusBadge
            tone={backendConnected ? 'green' : 'amber'}
            dot
            pulse={backendConnected}
          >
            {backendConnected ? 'FastAPI Connected' : 'Backend Offline'}
          </StatusBadge>
          <StatusBadge tone={systemHealthy ? 'accent' : 'amber'}>
            {!backendConnected
              ? 'System Unavailable'
              : systemHealthy
                ? 'System Ready'
                : 'System Attention'}
          </StatusBadge>
          {backendConnected && currentMode && (
            <StatusBadge tone="neutral">Mode: {currentMode}</StatusBadge>
          )}
        </div>

        <Button
          variant="ghost"
          size="sm"
          loading={refreshing}
          icon={<RefreshCw className="h-3.5 w-3.5" />}
          onClick={() => void loadDashboard(false)}
          title="Refresh overview metrics from backend"
        >
          Refresh
        </Button>
      </section>

      {loading && !overview ? (
        <section className="ss-panel rounded-[18px] p-6">
          <LoadingState label="Loading local backend overview, model evaluations, and dataset stats..." />
        </section>
      ) : (
        <motion.div
          initial={{ opacity: 0, y: 4 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.16 }}
          className="space-y-3.5"
        >
          {/* ROW 1: System Readiness (5 compact cards) */}
          <OverviewReadinessStrip
            backendConnected={backendConnected}
            systemStatus={effectiveSystem}
            cameraActive={
              cameraActive || Boolean(overview?.recognition.camera_running)
            }
            handDetectorActive={
              handDetectorActive ||
              Boolean(
                overview?.recognition.camera_running &&
                  overview.recognition.hand_detected &&
                  (overview.recognition.landmarks?.length ?? 0) >= 21
              )
            }
            handDetectorError={handDetectorError}
          />

          {/* ROW 2: Key Statistics (5 compact KPI cards) */}
          <OverviewKeyStats
            totalValidSamples={keyStats.totalValidSamples}
            staticSamples={keyStats.staticSamples}
            dynamicSamples={keyStats.dynamicSamples}
            supportedStaticClasses={keyStats.supportedStaticClasses}
            trainedDynamicClasses={keyStats.trainedDynamicClasses}
            evaluationAccuracy={keyStats.evaluationAccuracy}
            accuracyDetail={keyStats.accuracyDetail}
            accuracyLimitationNote={keyStats.accuracyLimitationNote}
            avgLatencyMs={keyStats.avgLatencyMs}
            latencyDetail={keyStats.latencyDetail}
          />

          {/* ROW 3: Left Model Overview + Right Dataset Overview */}
          <div className="grid grid-cols-1 gap-3.5 xl:grid-cols-2">
            <OverviewModelCards
              staticModel={staticModel}
              dynamicModel={dynamicModel}
              onNavigate={onNavigate}
            />

            <OverviewDatasetCard
              backendConnected={backendConnected}
              staticSamples={keyStats.staticSamples}
              staticClassesCount={keyStats.supportedStaticClasses}
              dynamicSamples={keyStats.dynamicSamples}
              dynamicLabelCounts={analytics?.dynamic_label_counts ?? {}}
              dynamicSessionCounts={analytics?.dynamic_session_counts ?? {}}
              onNavigate={onNavigate}
            />
          </div>

          {/* ROW 4: Left Recent Recognition Activity + Right Quick Actions */}
          <div className="grid grid-cols-1 gap-3.5 xl:grid-cols-2">
            <OverviewRecentActivityCard
              backendConnected={backendConnected}
              entries={
                historyEntries.length > 0
                  ? historyEntries
                  : overview?.recent_history ?? []
              }
              totalEvents={overview?.total_history_events ?? null}
              onNavigate={onNavigate}
            />

            <OverviewQuickActionsCard onNavigate={onNavigate} />
          </div>
        </motion.div>
      )}
    </div>
  );
}

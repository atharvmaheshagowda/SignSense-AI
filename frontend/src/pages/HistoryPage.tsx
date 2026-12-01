import { useCallback, useEffect, useState } from 'react';
import { Calendar, History, RefreshCw, Search, Trash2, Volume2 } from 'lucide-react';
import type { ToastTone } from '../hooks/useToast';
import {
  clearHistory,
  deleteHistoryEntry,
  getHistory,
} from '../services/historyApi';
import { speakSentence } from '../services/recognitionApi';
import type { ActivePipeline, HistoryEntry } from '../types/signSense';
import { Button } from '../components/ui/Button';
import { Card, CardHeader } from '../components/ui/Card';
import { EmptyState } from '../components/ui/EmptyState';
import { LoadingState } from '../components/ui/LoadingState';
import { Modal } from '../components/ui/Modal';
import { StatusBadge } from '../components/ui/StatusBadge';

interface HistoryPageProps {
  onNotify: (title: string, message?: string, tone?: ToastTone) => void;
  backendConnected: boolean;
}

export function HistoryPage({
  onNotify,
  backendConnected,
}: HistoryPageProps) {
  const [entries, setEntries] = useState<HistoryEntry[]>([]);
  const [totalCount, setTotalCount] = useState(0);
  const [query, setQuery] = useState('');
  const [filterDate, setFilterDate] = useState('');
  const [filterPipeline, setFilterPipeline] = useState<'ALL' | ActivePipeline>(
    'ALL'
  );
  const [loading, setLoading] = useState(true);
  const [offlineError, setOfflineError] = useState(false);
  const [confirmClearOpen, setConfirmClearOpen] = useState(false);

  const loadHistory = useCallback(
    async (showSpinner = false) => {
      if (showSpinner) setLoading(true);
      try {
        const res = await getHistory({
          sign: query || undefined,
          pipeline: filterPipeline === 'ALL' ? undefined : filterPipeline,
          date: filterDate || undefined,
          limit: 500,
        });
        setEntries(res.entries);
        setTotalCount(res.total);
        setOfflineError(false);
      } catch {
        setOfflineError(true);
      } finally {
        setLoading(false);
      }
    },
    [query, filterPipeline, filterDate]
  );

  useEffect(() => {
    const t = globalThis.setTimeout(() => {
      void loadHistory(true);
    }, 0);
    return () => globalThis.clearTimeout(t);
  }, [loadHistory, backendConnected]);

  const speakItem = async (sign: string) => {
    try {
      const res = await speakSentence(sign, true);
      if (res.spoken) {
        onNotify('Offline speech started', `Speaking "${res.text}"`, 'info');
      } else {
        onNotify(
          'Speech unavailable',
          res.reason ?? 'Could not invoke offline speech synthesizer.',
          'warning'
        );
      }
    } catch (err) {
      onNotify(
        'Offline speech failed',
        err instanceof Error ? err.message : 'Backend unavailable',
        'warning'
      );
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await deleteHistoryEntry(id);
      await loadHistory(false);
    } catch (err) {
      onNotify(
        'Delete failed',
        err instanceof Error ? err.message : 'Backend error',
        'warning'
      );
    }
  };

  const handleClearAll = async () => {
    try {
      const res = await clearHistory();
      setConfirmClearOpen(false);
      await loadHistory(false);
      onNotify(
        'History cleared',
        `Removed ${res.cleared} persisted recognition entries.`,
        'info'
      );
    } catch (err) {
      onNotify(
        'Clear failed',
        err instanceof Error ? err.message : 'Backend error',
        'warning'
      );
    }
  };

  const formatTimestamp = (iso: string) => {
    const parsed = new Date(iso);
    if (Number.isNaN(parsed.getTime())) return iso;
    return parsed.toLocaleString();
  };

  if (loading && !offlineError && entries.length === 0) {
    return (
      <Card className="p-6">
        <LoadingState label="Loading persisted recognition history..." />
      </Card>
    );
  }

  if (offlineError) {
    return (
      <EmptyState
        title="Backend Disconnected"
        description="Start the local FastAPI backend server to inspect, filter, and manage locally persisted recognition history."
        icon={<History className="h-5 w-5" aria-hidden="true" />}
        action={
          <Button
            variant="secondary"
            size="sm"
            icon={<RefreshCw className="h-3.5 w-3.5" />}
            onClick={() => void loadHistory(true)}
          >
            Retry
          </Button>
        }
      />
    );
  }

  return (
    <div className="space-y-5">
      <Card className="p-5">
        <CardHeader
          title="Persisted Recognition History"
          subtitle="Stores committed static and dynamic recognition events locally (data/runtime/recognition_history.json)"
          action={
            <div className="flex flex-wrap items-center gap-2">
              <StatusBadge tone="green">
                {totalCount} {totalCount === 1 ? 'Event' : 'Events'} Saved
              </StatusBadge>
              <Button
                variant="ghost"
                size="sm"
                icon={<RefreshCw className="h-3.5 w-3.5" />}
                onClick={() => void loadHistory(false)}
              >
                Refresh
              </Button>
              {totalCount > 0 && (
                <Button
                  variant="ghost"
                  size="sm"
                  icon={<Trash2 className="h-3.5 w-3.5" />}
                  onClick={() => setConfirmClearOpen(true)}
                >
                  Clear All
                </Button>
              )}
            </div>
          }
        />

        <div className="mt-4 flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex flex-1 flex-wrap items-center gap-3">
            <div className="relative flex-1 min-w-[200px] max-w-xs">
              <Search
                className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-[#857F78]"
                aria-hidden="true"
              />
              <input
                type="search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Filter by sign (e.g. HELLO, A)..."
                aria-label="Filter recognition history by sign"
                className="w-full rounded-lg border border-[#33302D] bg-[#171615] py-2 pr-3 pl-9 text-sm text-[#F3F1ED] placeholder:text-[#857F78] focus:border-[#D97736] focus:outline-none"
              />
            </div>

            <div className="relative">
              <Calendar
                className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-[#857F78]"
                aria-hidden="true"
              />
              <input
                type="date"
                value={filterDate}
                onChange={(e) => setFilterDate(e.target.value)}
                aria-label="Filter recognition history by date"
                className="rounded-lg border border-[#33302D] bg-[#171615] py-2 pr-3 pl-9 text-xs text-[#F3F1ED] focus:border-[#D97736] focus:outline-none"
              />
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            {(['ALL', 'STATIC', 'DYNAMIC'] as const).map((option) => (
              <button
                key={option}
                type="button"
                onClick={() => setFilterPipeline(option)}
                className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer ${filterPipeline === option
                    ? 'border-[#D97736] bg-[#D97736] text-[#F3F1ED]'
                    : 'border-[#33302D] bg-[#1B1918] text-[#A39D95] hover:text-[#F3F1ED]'
                  }`}
              >
                {option === 'ALL' ? 'All Pipelines' : option}
              </button>
            ))}
          </div>
        </div>

        <div className="mt-5">
          {entries.length === 0 ? (
            <EmptyState
              title="No recognition history"
              description={
                totalCount === 0
                  ? 'Committed dynamic words and manually added static signs from Live Recognition are stored here automatically.'
                  : 'No saved history items match your active sign, date, or pipeline filter.'
              }
              icon={<History className="h-5 w-5" aria-hidden="true" />}
            />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[#33302D] text-[#A39D95]">
                    <th className="py-2.5 pr-3 font-medium">Timestamp</th>
                    <th className="py-2.5 pr-3 font-medium">Sign</th>
                    <th className="py-2.5 pr-3 font-medium">Mode</th>
                    <th className="py-2.5 pr-3 font-medium">Pipeline</th>
                    <th className="py-2.5 pr-3 font-medium">Confidence</th>
                    <th className="py-2.5 text-right font-medium">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#33302D]/70">
                  {entries.map((item) => (
                    <tr key={item.id} className="text-[#F3F1ED]">
                      <td className="py-3 pr-3 font-mono text-[#A39D95]">
                        {formatTimestamp(item.timestamp)}
                      </td>
                      <td className="py-3 pr-3 font-semibold text-[#F3F1ED]">
                        {item.sign}
                      </td>
                      <td className="py-3 pr-3">
                        <StatusBadge tone="neutral">{item.mode}</StatusBadge>
                      </td>
                      <td className="py-3 pr-3">
                        <StatusBadge
                          tone={item.pipeline === 'DYNAMIC' ? 'accent' : 'neutral'}
                        >
                          {item.pipeline}
                        </StatusBadge>
                      </td>
                      <td className="py-3 pr-3 font-mono text-emerald-300">
                        {item.confidence !== null
                          ? `${Math.round(item.confidence * 100)}%`
                          : '—'}
                      </td>
                      <td className="py-3 text-right">
                        <div className="inline-flex items-center gap-1">
                          <Button
                            variant="ghost"
                            size="sm"
                            aria-label={`Speak ${item.sign}`}
                            icon={<Volume2 className="h-3.5 w-3.5" />}
                            onClick={() => void speakItem(item.sign)}
                          />
                          <Button
                            variant="ghost"
                            size="sm"
                            aria-label={`Delete ${item.sign} entry`}
                            icon={<Trash2 className="h-3.5 w-3.5 text-rose-400" />}
                            onClick={() => void handleDelete(item.id)}
                          />
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </Card>

      <Modal
        open={confirmClearOpen}
        onClose={() => setConfirmClearOpen(false)}
        title="Clear persisted recognition history?"
        description="This permanently deletes all saved committed events from local storage."
        footer={
          <>
            <Button variant="secondary" onClick={() => setConfirmClearOpen(false)}>
              Cancel
            </Button>
            <Button variant="danger" onClick={() => void handleClearAll()}>
              Clear All
            </Button>
          </>
        }
      >
        <p className="text-xs text-[#A39D95]">
          Your training datasets (<code>data/raw/</code> and{' '}
          <code>data/dynamic/raw/</code>) and trained models are never affected.
        </p>
      </Modal>
    </div>
  );
}

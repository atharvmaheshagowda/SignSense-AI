import type { ActivePipeline, HistoryEntry } from '../types/signSense';
import { apiRequest } from './api';

export interface HistoryListResponse {
  total: number;
  filtered_count: number;
  entries: HistoryEntry[];
}

export function getHistory(params?: {
  sign?: string;
  pipeline?: ActivePipeline;
  date?: string;
  limit?: number;
}): Promise<HistoryListResponse> {
  const search = new URLSearchParams();
  if (params?.sign?.trim()) search.set('sign', params.sign.trim());
  if (params?.pipeline) search.set('pipeline', params.pipeline);
  if (params?.date?.trim()) search.set('date', params.date.trim());
  if (params?.limit !== undefined) search.set('limit', String(params.limit));
  const qs = search.toString();
  return apiRequest<HistoryListResponse>(`/api/history${qs ? `?${qs}` : ''}`);
}

export function deleteHistoryEntry(
  entryId: string
): Promise<{ deleted: boolean; id: string }> {
  return apiRequest<{ deleted: boolean; id: string }>(
    `/api/history/${encodeURIComponent(entryId)}`,
    { method: 'DELETE' }
  );
}

export function clearHistory(): Promise<{ cleared: number }> {
  return apiRequest<{ cleared: number }>('/api/history', {
    method: 'DELETE',
  });
}

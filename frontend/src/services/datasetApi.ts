import { API_BASE_URL, apiRequest } from './api';

export type DatasetLifecycleState =
  | 'IDLE'
  | 'ACQUIRING_CAMERA'
  | 'CAMERA_READY'
  | 'RECORDING'
  | 'SAVING'
  | 'ERROR';

export interface DatasetStatusResponse {
  lifecycle_state: DatasetLifecycleState;
  recording: boolean;
  active_label: string;
  frames_captured: number;
  elapsed_seconds: number;
  max_duration_seconds: number;
  dynamic_total_samples: number;
  dynamic_counts: Record<string, number>;
  dynamic_session_counts: Record<string, number>;
  static_csv_exists: boolean;
  static_total_samples: number;
  last_saved_path: string | null;
  last_error: string | null;
  status_message: string;
  camera_owner: string | null;
  camera_open: boolean;
  hand_detected: boolean;
}

export interface DatasetLabelsResponse {
  static_classes: string[];
  dynamic_preset_labels: string[];
  recorded_dynamic_labels: string[];
}

export function getDatasetStreamUrl(sessionId = 0): string {
  return `${API_BASE_URL}/api/dataset/stream?session=${sessionId}`;
}

export function getDatasetStatus(
  refresh = false
): Promise<DatasetStatusResponse> {
  const qs = refresh ? '?refresh=true' : '';
  return apiRequest<DatasetStatusResponse>(
    `/api/dataset/status${qs}`,
    {},
    10000
  );
}

export function getDatasetLabels(): Promise<DatasetLabelsResponse> {
  return apiRequest<DatasetLabelsResponse>('/api/dataset/labels');
}

export function startDatasetCamera(): Promise<DatasetStatusResponse> {
  return apiRequest<DatasetStatusResponse>(
    '/api/dataset/camera/start',
    { method: 'POST' },
    15000
  );
}

export function stopDatasetCamera(): Promise<DatasetStatusResponse> {
  return apiRequest<DatasetStatusResponse>(
    '/api/dataset/camera/stop',
    { method: 'POST' },
    15000
  );
}

export function startDatasetRecording(
  label: string,
  keepCameraOpen = true
): Promise<DatasetStatusResponse> {
  return apiRequest<DatasetStatusResponse>(
    '/api/dataset/start',
    {
      method: 'POST',
      body: JSON.stringify({ label, keep_camera_open: keepCameraOpen }),
    },
    15000
  );
}

export function stopDatasetRecording(): Promise<DatasetStatusResponse> {
  return apiRequest<DatasetStatusResponse>(
    '/api/dataset/stop',
    {
      method: 'POST',
    },
    15000
  );
}

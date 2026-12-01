import type {
  HistoryEntry,
  RecognitionMode,
  SignSenseSettings,
} from '../types/signSense';
import { apiRequest } from './api';
import type { RecognitionStatusResponse } from './recognitionApi';

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  timestamp: string;
}

export interface ComponentReadiness {
  available: boolean;
  ready: boolean;
  detail: string;
}

export interface SystemStatusResponse {
  status: string;
  offline_only: boolean;
  camera: ComponentReadiness;
  hand_detector: ComponentReadiness;
  static_model: ComponentReadiness;
  dynamic_model: ComponentReadiness;
  speech_engine: ComponentReadiness;
  dataset: ComponentReadiness;
  active_websocket_clients: number;
}

export interface ModelPerClassMetric {
  label: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface ModelSummaryItem {
  id: string;
  name: string;
  model_type: string;
  artifact_path: string;
  exists: boolean;
  loaded: boolean;
  feature_count: number | null;
  classes: string[];
  dataset_size: number | null;
  metrics: Record<string, number | null>;
  notes: string | null;
  total_params: number | null;
  architecture_layers: Array<{ name: string; type: string }>;
  split_sizes: Record<string, number>;
  training_date: string | null;
  per_class_metrics: ModelPerClassMetric[];
  confusion_matrix: number[][];
  evaluation_report_text: string | null;
  measured_latency_ms: number | null;
}

export interface ModelsListResponse {
  models: ModelSummaryItem[];
}

export interface TrainingJobStatusResponse {
  status: 'idle' | 'running' | 'validating' | 'succeeded' | 'failed';
  job_id: string | null;
  started_at: string | null;
  finished_at: string | null;
  elapsed_seconds: number;
  epochs: number;
  batch_size: number;
  validation_passed: boolean | null;
  model_reloaded: boolean | null;
  error_stage: 'training' | 'validation' | null;
  error: string | null;
  logs: string[];
}

export interface BackendRuntimeSettings {
  default_mode: RecognitionMode;
  camera_index: number;
  static_confidence_threshold: number;
  dynamic_confidence_threshold: number;
  static_smoothing_window: number;
  dynamic_smoothing_window: number;
  duplicate_cooldown_seconds: number;
  dynamic_inference_interval_seconds: number;
  motion_enter_threshold: number;
  motion_exit_threshold: number;
  auto_speak: boolean;
  speech_rate: number;
  mirror_camera: boolean;
}

export interface CameraListResponse {
  selected_index: number;
  available_indices: number[];
}

export interface AnalyticsResponse {
  generated_at: string;
  static_dataset_samples: number;
  static_class_count: number;
  dynamic_dataset_samples: number;
  dynamic_label_counts: Record<string, number>;
  dynamic_session_counts: Record<string, number>;
  dynamic_sequence_stats: {
    min?: number;
    max?: number;
    mean?: number;
    median?: number;
  };
  total_recognition_events: number;
  static_recognition_events: number;
  dynamic_recognition_events: number;
  mode_usage: Record<string, number>;
  prediction_distribution: Array<{
    sign: string;
    count: number;
    avg_confidence: number | null;
  }>;
  confidence_buckets: Array<{ bucket: string; count: number }>;
  daily_frequency: Array<{ date: string; count: number }>;
  runtime_latency: {
    sample_count: number;
    avg_end_to_end_ms: number | null;
    static_sample_count: number;
    avg_static_ms: number | null;
    dynamic_sample_count: number;
    avg_dynamic_ms: number | null;
    avg_fps: number | null;
    note: string;
  };
  model_metrics: Array<{
    id: string;
    name: string;
    loaded: boolean;
    dataset_size: number | null;
    classes_count: number;
    test_accuracy: number | null;
    macro_f1: number | null;
    training_date: string | null;
  }>;
  history_note: string;
}

export interface OverviewSummaryResponse {
  system: SystemStatusResponse;
  recognition: RecognitionStatusResponse;
  models: ModelSummaryItem[];
  static_dataset_samples: number;
  dynamic_dataset_samples: number;
  supported_static_labels: number;
  supported_dynamic_labels: number;
  recent_history: HistoryEntry[];
  total_history_events: number;
}

export function runtimeToUiSettings(s: BackendRuntimeSettings): SignSenseSettings {
  return {
    defaultMode: s.default_mode,
    cameraIndex: s.camera_index,
    staticConfidenceThreshold: s.static_confidence_threshold,
    dynamicConfidenceThreshold: s.dynamic_confidence_threshold,
    staticSmoothingWindow: s.static_smoothing_window,
    dynamicSmoothingWindow: s.dynamic_smoothing_window,
    duplicateCooldownSeconds: s.duplicate_cooldown_seconds,
    dynamicInferenceIntervalMs: Math.round(
      s.dynamic_inference_interval_seconds * 1000
    ),
    motionEnterThreshold: s.motion_enter_threshold,
    motionExitThreshold: s.motion_exit_threshold,
    autoSpeak: s.auto_speak,
    speechRate: s.speech_rate,
    mirrorCamera: s.mirror_camera,
  };
}

export function uiToRuntimeSettings(s: SignSenseSettings): BackendRuntimeSettings {
  return {
    default_mode: s.defaultMode,
    camera_index: s.cameraIndex,
    static_confidence_threshold: s.staticConfidenceThreshold,
    dynamic_confidence_threshold: s.dynamicConfidenceThreshold,
    static_smoothing_window: s.staticSmoothingWindow,
    dynamic_smoothing_window: s.dynamicSmoothingWindow,
    duplicate_cooldown_seconds: s.duplicateCooldownSeconds,
    dynamic_inference_interval_seconds: Number(
      (s.dynamicInferenceIntervalMs / 1000).toFixed(3)
    ),
    motion_enter_threshold: s.motionEnterThreshold,
    motion_exit_threshold: s.motionExitThreshold,
    auto_speak: s.autoSpeak,
    speech_rate: s.speechRate,
    mirror_camera: s.mirrorCamera,
  };
}

export function getHealth(): Promise<HealthResponse> {
  return apiRequest<HealthResponse>('/api/health');
}

export function getSystemStatus(): Promise<SystemStatusResponse> {
  return apiRequest<SystemStatusResponse>('/api/system/status');
}

export function listCameras(): Promise<CameraListResponse> {
  return apiRequest<CameraListResponse>('/api/system/cameras');
}

export function getOverviewSummary(): Promise<OverviewSummaryResponse> {
  return apiRequest<OverviewSummaryResponse>('/api/overview');
}

export function getAnalytics(): Promise<AnalyticsResponse> {
  return apiRequest<AnalyticsResponse>('/api/analytics');
}

export function getModels(): Promise<ModelsListResponse> {
  return apiRequest<ModelsListResponse>('/api/models');
}

export function getModelsStatus(): Promise<{
  static_ready: boolean;
  dynamic_ready: boolean;
  hand_landmarker_ready: boolean;
}> {
  return apiRequest('/api/models/status');
}

export function getTrainingStatus(): Promise<TrainingJobStatusResponse> {
  return apiRequest<TrainingJobStatusResponse>('/api/models/train/status');
}

export function startDynamicTraining(
  epochs = 80,
  batchSize = 8
): Promise<TrainingJobStatusResponse> {
  return apiRequest<TrainingJobStatusResponse>('/api/models/train/dynamic', {
    method: 'POST',
    body: JSON.stringify({ epochs, batch_size: batchSize }),
  });
}

export function getSettings(): Promise<BackendRuntimeSettings> {
  return apiRequest<BackendRuntimeSettings>('/api/settings');
}

export function updateSettings(
  body: BackendRuntimeSettings
): Promise<BackendRuntimeSettings> {
  return apiRequest<BackendRuntimeSettings>('/api/settings', {
    method: 'PUT',
    body: JSON.stringify(body),
  });
}

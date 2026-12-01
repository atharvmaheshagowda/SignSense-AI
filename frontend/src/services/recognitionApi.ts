import type { RecognitionMode } from '../types/signSense';
import { API_BASE_URL, apiRequest } from './api';

export interface RecognitionStatusResponse {
  camera_running: boolean;
  camera_owner: string | null;
  selected_mode: RecognitionMode;
  active_pipeline: 'STATIC' | 'DYNAMIC';
  hand_detected: boolean;
  handedness: string | null;
  landmarks: number[][];
  fps: number;
  inference_ms: number;
  current_label: string | null;
  stable_label: string | null;
  committed_sign: string | null;
  confidence: number | null;
  score_type: string;
  status_message: string;
  sentence_text: string;
  is_recording_dataset: boolean;
  last_error: string | null;
}

export interface SpeechSpeakResponse {
  spoken: boolean;
  text: string;
  reason?: string;
}

export interface SpeechStatusResponse {
  available: boolean;
  speaking: boolean;
  rate: number;
  engine: string;
  last_error: string | null;
}

export function getRecognitionStreamUrl(sessionId = 0): string {
  return `${API_BASE_URL}/api/recognition/stream?session=${sessionId}`;
}

export function getRecognitionStatus(): Promise<RecognitionStatusResponse> {
  return apiRequest<RecognitionStatusResponse>('/api/recognition/status');
}

export function startRecognition(): Promise<RecognitionStatusResponse> {
  return apiRequest<RecognitionStatusResponse>('/api/recognition/start', {
    method: 'POST',
  });
}

export function stopRecognition(): Promise<RecognitionStatusResponse> {
  return apiRequest<RecognitionStatusResponse>('/api/recognition/stop', {
    method: 'POST',
  });
}

export function setRecognitionMode(
  mode: RecognitionMode
): Promise<RecognitionStatusResponse> {
  return apiRequest<RecognitionStatusResponse>('/api/recognition/mode', {
    method: 'POST',
    body: JSON.stringify({ mode }),
  });
}

export function addSentenceSign(
  sign?: string
): Promise<RecognitionStatusResponse> {
  return apiRequest<RecognitionStatusResponse>('/api/recognition/sentence/add', {
    method: 'POST',
    body: JSON.stringify(sign ? { sign } : {}),
  });
}

export function backspaceSentence(): Promise<RecognitionStatusResponse> {
  return apiRequest<RecognitionStatusResponse>(
    '/api/recognition/sentence/backspace',
    { method: 'POST' }
  );
}

export function undoSentence(): Promise<RecognitionStatusResponse> {
  return apiRequest<RecognitionStatusResponse>(
    '/api/recognition/sentence/undo',
    { method: 'POST' }
  );
}

export function insertSentenceSpace(): Promise<RecognitionStatusResponse> {
  return apiRequest<RecognitionStatusResponse>(
    '/api/recognition/sentence/space',
    { method: 'POST' }
  );
}

export function clearSentence(): Promise<RecognitionStatusResponse> {
  return apiRequest<RecognitionStatusResponse>(
    '/api/recognition/sentence/clear',
    { method: 'POST' }
  );
}

export function speakSentence(
  text?: string,
  interrupt = true
): Promise<SpeechSpeakResponse> {
  return apiRequest<SpeechSpeakResponse>('/api/recognition/speech/speak', {
    method: 'POST',
    body: JSON.stringify({ text: text ?? null, interrupt }),
  });
}

export function stopSpeech(): Promise<{ stopped: boolean }> {
  return apiRequest<{ stopped: boolean }>('/api/recognition/speech/stop', {
    method: 'POST',
  });
}

export function getSpeechStatus(): Promise<SpeechStatusResponse> {
  return apiRequest<SpeechStatusResponse>('/api/recognition/speech/status');
}

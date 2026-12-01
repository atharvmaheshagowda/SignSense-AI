import { useEffect, useRef, useState } from 'react';
import { WS_BASE_URL } from '../services/api';
import {
  getRecognitionStatus,
  type RecognitionStatusResponse,
} from '../services/recognitionApi';

export type WebSocketEventType =
  | 'connection_status'
  | 'camera_status'
  | 'recognition_update'
  | 'recognition_prediction'
  | 'confidence'
  | 'recognition_mode'
  | 'hand_detection'
  | 'inference_latency'
  | 'error';

export interface WebSocketEnvelope {
  type: WebSocketEventType;
  timestamp: string;
  payload: Record<string, unknown>;
}

export interface UseRecognitionSocketOptions {
  enabled: boolean;
  onStatusUpdate?: (status: RecognitionStatusResponse) => void;
  onErrorEvent?: (message: string) => void;
}

export interface RecognitionSocketState {
  wsConnected: boolean;
  wsError: string | null;
  status: RecognitionStatusResponse | null;
  applyStatus: (next: RecognitionStatusResponse) => void;
}

export function useRecognitionSocket({
  enabled,
  onStatusUpdate,
  onErrorEvent,
}: UseRecognitionSocketOptions): RecognitionSocketState {
  const [wsConnected, setWsConnected] = useState(false);
  const [wsError, setWsError] = useState<string | null>(null);
  const [status, setStatus] = useState<RecognitionStatusResponse | null>(null);

  const onStatusUpdateRef = useRef(onStatusUpdate);
  const onErrorEventRef = useRef(onErrorEvent);

  useEffect(() => {
    onStatusUpdateRef.current = onStatusUpdate;
    onErrorEventRef.current = onErrorEvent;
  }, [onStatusUpdate, onErrorEvent]);

  const applyStatus = (next: RecognitionStatusResponse) => {
    setStatus(next);
    onStatusUpdateRef.current?.(next);
  };

  useEffect(() => {
    if (!enabled) {
      return undefined;
    }

    let cancelled = false;
    let socket: WebSocket | null = null;
    let reconnectTimer: ReturnType<typeof globalThis.setTimeout> | null = null;

    const connect = () => {
      if (cancelled) return;
      try {
        socket = new WebSocket(`${WS_BASE_URL}/ws/recognition`);
      } catch (err) {
        setWsConnected(false);
        setWsError(
          err instanceof Error ? err.message : 'Unable to open WebSocket'
        );
        reconnectTimer = globalThis.setTimeout(connect, 2500);
        return;
      }

      socket.onopen = () => {
        if (cancelled) {
          socket?.close();
          return;
        }
        setWsConnected(true);
        setWsError(null);
      };

      socket.onmessage = (event) => {
        if (cancelled) return;
        try {
          const msg = JSON.parse(event.data as string) as WebSocketEnvelope;
          if (msg.type === 'recognition_update') {
            const payload = msg.payload as unknown as RecognitionStatusResponse;
            setStatus(payload);
            onStatusUpdateRef.current?.(payload);
          } else if (msg.type === 'recognition_mode') {
            const selectedMode = msg.payload.selected_mode as
              | RecognitionStatusResponse['selected_mode']
              | undefined;
            const activePipeline = msg.payload.active_pipeline as
              | RecognitionStatusResponse['active_pipeline']
              | undefined;
            setStatus((prev) => {
              if (!prev) return prev;
              const next: RecognitionStatusResponse = {
                ...prev,
                selected_mode: selectedMode ?? prev.selected_mode,
                active_pipeline: activePipeline ?? prev.active_pipeline,
              };
              onStatusUpdateRef.current?.(next);
              return next;
            });
          } else if (msg.type === 'camera_status') {
            const running = Boolean(msg.payload.running);
            const owner = (msg.payload.owner as string | null) ?? null;
            const errMsg = (msg.payload.error as string | null) ?? null;
            setStatus((prev) => {
              if (!prev) return prev;
              const next: RecognitionStatusResponse = {
                ...prev,
                camera_running: running,
                camera_owner: owner,
                last_error: errMsg ?? (running ? null : prev.last_error),
              };
              onStatusUpdateRef.current?.(next);
              return next;
            });
          } else if (msg.type === 'error') {
            const errMessage =
              typeof msg.payload.message === 'string'
                ? msg.payload.message
                : 'Recognition backend reported an error';
            setWsError(errMessage);
            onErrorEventRef.current?.(errMessage);
          }
        } catch {
          // Ignore malformed non-JSON messages
        }
      };

      socket.onerror = () => {
        if (!cancelled) {
          setWsConnected(false);
          setWsError('WebSocket connection lost');
        }
      };

      socket.onclose = () => {
        if (cancelled) return;
        setWsConnected(false);
        reconnectTimer = globalThis.setTimeout(connect, 2000);
      };
    };

    const initTimer = globalThis.setTimeout(() => {
      void getRecognitionStatus()
        .then((initial) => {
          if (!cancelled) {
            setStatus(initial);
            onStatusUpdateRef.current?.(initial);
          }
        })
        .catch(() => {
          // Top-level backend health hook reports offline state
        });
      connect();
    }, 0);

    return () => {
      cancelled = true;
      globalThis.clearTimeout(initTimer);
      if (reconnectTimer !== null) {
        globalThis.clearTimeout(reconnectTimer);
      }
      if (socket && socket.readyState <= WebSocket.OPEN) {
        socket.close();
      }
    };
  }, [enabled]);

  return {
    wsConnected: enabled ? wsConnected : false,
    wsError: enabled ? wsError : null,
    status: enabled ? status : null,
    applyStatus,
  };
}

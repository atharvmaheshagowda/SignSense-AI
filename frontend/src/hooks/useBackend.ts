import { useCallback, useEffect, useState } from 'react';
import {
  getHealth,
  getSystemStatus,
  type HealthResponse,
  type SystemStatusResponse,
} from '../services/systemApi';

export interface BackendConnectionState {
  connected: boolean;
  checking: boolean;
  health: HealthResponse | null;
  systemStatus: SystemStatusResponse | null;
  error: string | null;
  refresh: () => Promise<void>;
}

export function useBackend(pollIntervalMs = 15000): BackendConnectionState {
  const [connected, setConnected] = useState(false);
  const [checking, setChecking] = useState(true);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [systemStatus, setSystemStatus] = useState<SystemStatusResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const fetchBackend = useCallback(async () => {
    try {
      const [healthRes, status] = await Promise.all([
        getHealth(),
        getSystemStatus(),
      ]);
      setConnected(true);
      setHealth(healthRes);
      setSystemStatus(status);
      setError(null);
    } catch (err) {
      setConnected(false);
      setHealth(null);
      setSystemStatus(null);
      setError(err instanceof Error ? err.message : 'Backend unreachable');
    } finally {
      setChecking(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    const poll = async () => {
      try {
        const [healthRes, status] = await Promise.all([
          getHealth(),
          getSystemStatus(),
        ]);
        if (!active) return;
        setConnected(true);
        setHealth(healthRes);
        setSystemStatus(status);
        setError(null);
      } catch (err) {
        if (!active) return;
        setConnected(false);
        setHealth(null);
        setSystemStatus(null);
        setError(err instanceof Error ? err.message : 'Backend unreachable');
      } finally {
        if (active) setChecking(false);
      }
    };

    const initialTimer = globalThis.setTimeout(() => {
      void poll();
    }, 0);
    const timer = globalThis.setInterval(() => {
      void poll();
    }, pollIntervalMs);

    return () => {
      active = false;
      globalThis.clearTimeout(initialTimer);
      globalThis.clearInterval(timer);
    };
  }, [pollIntervalMs]);

  return {
    connected,
    checking,
    health,
    systemStatus,
    error,
    refresh: fetchBackend,
  };
}

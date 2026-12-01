import { useCallback, useEffect, useState } from 'react';
import {
  getHealth,
  getSystemStatus,
  type SystemStatusResponse,
} from '../services/systemApi';

export interface BackendConnectionState {
  connected: boolean;
  checking: boolean;
  systemStatus: SystemStatusResponse | null;
  error: string | null;
  refresh: () => Promise<void>;
}

export function useBackend(pollIntervalMs = 15000): BackendConnectionState {
  const [connected, setConnected] = useState(false);
  const [checking, setChecking] = useState(true);
  const [systemStatus, setSystemStatus] = useState<SystemStatusResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const fetchBackend = useCallback(async () => {
    try {
      await getHealth();
      const status = await getSystemStatus();
      setConnected(true);
      setSystemStatus(status);
      setError(null);
    } catch (err) {
      setConnected(false);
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
        await getHealth();
        const status = await getSystemStatus();
        if (!active) return;
        setConnected(true);
        setSystemStatus(status);
        setError(null);
      } catch (err) {
        if (!active) return;
        setConnected(false);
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

  return { connected, checking, systemStatus, error, refresh: fetchBackend };
}

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000';

export const WS_BASE_URL =
  import.meta.env.VITE_WS_BASE_URL ?? 'ws://127.0.0.1:8000';

export class ApiError extends Error {
  status: number;
  errorCode: string;

  constructor(message: string, status: number, errorCode = 'api_error') {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.errorCode = errorCode;
  }
}

export async function apiRequest<T>(
  path: string,
  options: RequestInit = {},
  timeoutMs = 5000
): Promise<T> {
  const controller = new AbortController();
  const timer = globalThis.setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...options,
      signal: controller.signal,
      headers: {
        'Content-Type': 'application/json',
        ...(options.headers ?? {}),
      },
    });

    if (!response.ok) {
      let detail = `Request failed (${response.status})`;
      let code = 'api_error';
      try {
        const body = (await response.json()) as {
          detail?: string;
          error_code?: string;
        };
        if (body.detail) detail = body.detail;
        if (body.error_code) code = body.error_code;
      } catch {
        // Ignore JSON parse failure on non-JSON error responses
      }
      throw new ApiError(detail, response.status, code);
    }

    return (await response.json()) as T;
  } finally {
    globalThis.clearTimeout(timer);
  }
}

/** Same-origin API client. All requests are relative; nothing leaves the host. */

import type {
  ApiErrorPayload,
  CatalogResponse,
  EvaluationResponse,
  HealthResponse,
  RunPayload,
  RunRequestBody,
} from "./types";

const REQUEST_TIMEOUT_MS = 20_000;
// A real Gemini episode can legitimately take longer than the mock path.
const RUN_TIMEOUT_MS = 45_000;

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(message: string, status: number, code: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

function isApiErrorPayload(value: unknown): value is ApiErrorPayload {
  if (typeof value !== "object" || value === null) return false;
  const candidate = value as Record<string, unknown>;
  const error = candidate.error;
  return (
    candidate.ok === false &&
    typeof error === "object" &&
    error !== null &&
    typeof (error as Record<string, unknown>).code === "string" &&
    typeof (error as Record<string, unknown>).message === "string"
  );
}

async function request<T>(
  path: string,
  init?: RequestInit,
  timeoutMs: number = REQUEST_TIMEOUT_MS,
): Promise<T> {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);

  let response: Response;
  try {
    response = await fetch(path, {
      ...init,
      headers: {
        Accept: "application/json",
        ...(init?.body ? { "Content-Type": "application/json" } : {}),
        ...init?.headers,
      },
      signal: controller.signal,
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new ApiError("The demo API did not respond in time.", 0, "timeout");
    }
    throw new ApiError(
      "The demo API is unreachable. Start the Python server and try again.",
      0,
      "network_error",
    );
  } finally {
    window.clearTimeout(timeout);
  }

  let body: unknown = null;
  const contentType = response.headers.get("Content-Type") ?? "";
  if (contentType.includes("application/json")) {
    try {
      body = await response.json();
    } catch {
      body = null;
    }
  }

  if (!response.ok) {
    if (isApiErrorPayload(body)) {
      throw new ApiError(body.error.message, response.status, body.error.code);
    }
    throw new ApiError(
      `The demo API returned HTTP ${response.status}.`,
      response.status,
      "http_error",
    );
  }

  if (body === null) {
    throw new ApiError("The demo API returned an empty response.", response.status, "empty_body");
  }
  return body as T;
}

export const api = {
  health(): Promise<HealthResponse> {
    return request<HealthResponse>("/api/health");
  },

  catalog(): Promise<CatalogResponse> {
    return request<CatalogResponse>("/api/scenarios");
  },

  run(body: RunRequestBody): Promise<RunPayload> {
    return request<RunPayload>(
      "/api/run",
      {
        method: "POST",
        body: JSON.stringify(body),
      },
      RUN_TIMEOUT_MS,
    );
  },

  evaluation(runId?: string): Promise<EvaluationResponse> {
    const suffix = runId ? `?run=${encodeURIComponent(runId)}` : "";
    return request<EvaluationResponse>(`/api/evaluation${suffix}`);
  },
};

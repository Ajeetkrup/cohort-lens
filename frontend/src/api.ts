import type {
  BsaCutoff,
  CohortResponse,
  EvalRunResponse,
  HealthResponse,
  RecordDetail,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

export class ApiError extends Error {
  readonly status: number | null;
  readonly isNetwork: boolean;

  constructor(message: string, status: number | null, isNetwork = false) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.isNetwork = isNetwork;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${API_BASE}${path}`;
  let response: Response;
  try {
    response = await fetch(url, {
      ...init,
      headers: {
        Accept: "application/json",
        ...init?.headers,
      },
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    const targetLabel = API_BASE || "http://127.0.0.1:8000";
    throw new ApiError(
      `Cannot reach the Cohort Lens API at ${targetLabel}. Start the FastAPI server and try again.`,
      null,
      true,
    );
  }

  if (!response.ok) {
    let detail = "";
    try {
      const contentType = response.headers.get("content-type") ?? "";
      if (contentType.includes("application/json")) {
        const body = (await response.json()) as { detail?: unknown };
        if (typeof body.detail === "string") {
          detail = body.detail;
        } else if (body.detail !== undefined) {
          detail = JSON.stringify(body.detail);
        }
      } else {
        detail = (await response.text()).trim();
      }
    } catch {
      // Ignore body read error and fall back to status text.
    }
    const suffix = detail || response.statusText || "Request failed";
    throw new ApiError(
      `API request to ${path} failed (${response.status}): ${suffix}`,
      response.status,
      false,
    );
  }

  try {
    return (await response.json()) as T;
  } catch {
    throw new ApiError(
      `API returned invalid JSON for ${path}.`,
      response.status,
      false,
    );
  }
}

export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health", { signal });
}

export function fetchCohort(
  bsa: BsaCutoff,
  review: boolean,
  signal?: AbortSignal,
): Promise<CohortResponse> {
  const params = new URLSearchParams({
    bsa: String(bsa),
    review: String(review),
  });
  return requestJson<CohortResponse>(`/cohort?${params.toString()}`, { signal });
}

export function fetchRecord(
  patientId: string,
  bsa: BsaCutoff,
  review: boolean,
  signal?: AbortSignal,
): Promise<RecordDetail> {
  const params = new URLSearchParams({
    bsa: String(bsa),
    review: String(review),
  });
  return requestJson<RecordDetail>(
    `/records/${encodeURIComponent(patientId)}?${params.toString()}`,
    { signal },
  );
}

export function runEvaluation(
  bsa: BsaCutoff,
  signal?: AbortSignal,
): Promise<EvalRunResponse> {
  const params = new URLSearchParams({ bsa: String(bsa) });
  return requestJson<EvalRunResponse>(`/eval/run?${params.toString()}`, {
    method: "POST",
    signal,
  });
}

// The ONE place the browser talks to the network. Every request goes to the
// ThesisGuard backend under /api/v1 (the Vite dev server proxies it to
// FastAPI); the browser never contacts an AI provider or a literature API.
//
// Errors arrive in the backend's envelope {"error": {"code", "message", ...}}
// and are turned into ApiError. The access token lives in sessionStorage only
// (cleared when the tab closes); passwords and thesis content are never stored.

const TOKEN_KEY = "thesisguard.token";
export const API_BASE = `${import.meta.env.VITE_API_BASE_URL ?? ""}/api/v1`;

export class ApiError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
    public details: unknown = null,
    public retryAfter: number | null = null,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export const tokenStore = {
  get(): string | null {
    try {
      return sessionStorage.getItem(TOKEN_KEY);
    } catch {
      return null;
    }
  },
  set(token: string): void {
    try {
      sessionStorage.setItem(TOKEN_KEY, token);
    } catch {
      /* storage unavailable: the session simply ends on reload */
    }
  },
  clear(): void {
    try {
      sessionStorage.removeItem(TOKEN_KEY);
    } catch {
      /* ignore */
    }
  },
};

// Called when the backend says the token is missing, invalid or expired.
let onUnauthorized: (code: string) => void = () => {};
export function setUnauthorizedHandler(handler: (code: string) => void): void {
  onUnauthorized = handler;
}

const AUTH_CODES = new Set(["INVALID_TOKEN", "NOT_AUTHENTICATED"]);

interface RequestOptions {
  method?: string;
  body?: unknown;
  form?: FormData;
  /** A raw binary body (a voice recording), sent with its own content type. */
  blob?: Blob;
  /** Read the response as binary (spoken audio) instead of JSON. */
  binary?: boolean;
  signal?: AbortSignal;
}

export async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const headers: Record<string, string> = { Accept: "application/json" };
  const token = tokenStore.get();
  if (token) headers.Authorization = `Bearer ${token}`;
  let body: BodyInit | undefined;
  if (options.blob) {
    headers["Content-Type"] = options.blob.type || "application/octet-stream";
    body = options.blob;
  } else if (options.form) {
    body = options.form; // the browser sets the multipart boundary
  } else if (options.body !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(options.body);
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      method: options.method ?? "GET",
      headers,
      body,
      signal: options.signal,
      credentials: "omit",
    });
  } catch (error) {
    if ((error as Error)?.name === "AbortError") throw error;
    throw new ApiError(0, "NETWORK_ERROR", "Could not reach the ThesisGuard server. Check your connection and try again.");
  }

  if (response.status === 204) return undefined as T;
  if (options.binary && response.ok) return (await response.blob()) as T;
  let payload: unknown = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    const envelope = (payload as { error?: { code?: string; message?: string; details?: unknown } } | null)?.error;
    const code = envelope?.code ?? `HTTP_${response.status}`;
    const retry = Number(response.headers.get("Retry-After"));
    const error = new ApiError(
      response.status,
      code,
      envelope?.message ?? "Something went wrong. Please try again.",
      envelope?.details ?? null,
      Number.isFinite(retry) && retry > 0 ? retry : null,
    );
    if (response.status === 401 && (AUTH_CODES.has(code) || !envelope)) onUnauthorized(code);
    throw error;
  }
  return payload as T;
}

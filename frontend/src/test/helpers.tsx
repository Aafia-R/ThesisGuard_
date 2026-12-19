// Test helpers: a fetch mock that answers by "METHOD /path" (no network, ever)
// and a renderer for the whole app at a given URL.

import { render } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { vi } from "vitest";
import { App } from "../App";
import { AuthProvider } from "../auth/AuthContext";
import { pollingConfig } from "../lib/usePolling";

type Reply = { status?: number; body?: unknown; headers?: Record<string, string> };
type Handler = Reply | ((call: Call) => Reply);

export interface Call {
  method: string;
  path: string;
  body: unknown;
  headers: Record<string, string>;
}

export function ok(body: unknown, status = 200): Reply {
  return { status, body };
}

export function fail(status: number, code: string, message = "Refused."): Reply {
  return { status, body: { error: { code, message, details: null, request_id: null } } };
}

/** Each route may be a single reply or a list consumed in order (the last one repeats). */
export function mockApi(routes: Record<string, Handler | Handler[]>) {
  const calls: Call[] = [];
  const counters: Record<string, number> = {};
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input), "http://localhost");
    const method = (init?.method ?? "GET").toUpperCase();
    const path = url.pathname.replace(/^\/api\/v1/, "") + url.search;
    let body: unknown = null;
    if (typeof init?.body === "string") body = JSON.parse(init.body);
    else if (init?.body instanceof FormData) body = init.body;
    const call: Call = { method, path, body, headers: (init?.headers ?? {}) as Record<string, string> };
    calls.push(call);
    const key = `${method} ${path}`;
    const route = routes[key];
    if (!route) throw new Error(`Unmocked request: ${key}`);
    let handler: Handler;
    if (Array.isArray(route)) {
      const index = counters[key] ?? 0;
      counters[key] = index + 1;
      handler = route[Math.min(index, route.length - 1)];
    } else {
      handler = route;
    }
    const reply = typeof handler === "function" ? handler(call) : handler;
    const status = reply.status ?? 200;
    return new Response(status === 204 ? null : JSON.stringify(reply.body ?? null), {
      status,
      headers: { "Content-Type": "application/json", ...(reply.headers ?? {}) },
    });
  });
  vi.stubGlobal("fetch", fetchMock);
  return { calls, fetchMock, count: (key: string) => calls.filter((c) => `${c.method} ${c.path}` === key).length };
}

export const USER = { id: 1, email: "student@example.com" };

export function renderApp(path: string, { signedIn = true } = {}) {
  pollingConfig.factor = 0.01; // polls every ~25 ms in tests
  if (signedIn) sessionStorage.setItem("thesisguard.token", "test-token");
  return render(
    <MemoryRouter initialEntries={[path]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <AuthProvider>
        <App />
      </AuthProvider>
    </MemoryRouter>,
  );
}

export const DOCUMENT = {
  id: 7,
  original_filename: "my-thesis.pdf",
  file_size: 2_400_000,
  status: "uploaded",
  processing_status: "completed",
  page_count: 42,
  uploaded_at: "2026-11-20T10:00:00Z",
  processed_at: "2026-11-20T10:01:00Z",
  processing_error: null,
  page_summary: { total_pages: 42, pages_with_text: 41, ocr_pages: 0, blank_pages: 1 },
  structure_summary: { section_count: 18, uncertain_count: 0 },
};

/** Routes every document page needs (who am I, the document itself). */
export function documentRoutes(extra: Record<string, Handler | Handler[]> = {}) {
  return { "GET /auth/me": ok(USER), "GET /documents/7": ok(DOCUMENT), ...extra };
}

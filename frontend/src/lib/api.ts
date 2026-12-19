import type { AgentStep, EvalSummary, Method, SearchResponse, TestItem } from "./types";

const BASE = "/api/v1";

async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(`${BASE}${path}`);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `Request failed (${res.status})`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  search: (q: string, method: Method, k = 10) =>
    getJson<SearchResponse>(`/search?${new URLSearchParams({ q, method, k: String(k) })}`),
  results: () => getJson<EvalSummary>("/eval/results"),
  testset: () => getJson<TestItem[]>("/eval/testset"),
};

export interface StreamHandlers {
  onStep: (step: AgentStep) => void;
  onResult: (res: SearchResponse) => void;
  onError: (message: string) => void;
}

/** Ask a question and receive the agent's steps live (Server-Sent Events).
 *  Returns a function that stops the stream. */
export function askStream(q: string, method: Method, h: StreamHandlers): () => void {
  const source = new EventSource(`${BASE}/ask/stream?${new URLSearchParams({ q, method })}`);
  let done = false;
  source.addEventListener("step", (e) => h.onStep(JSON.parse((e as MessageEvent).data)));
  source.addEventListener("result", (e) => {
    done = true;
    source.close();
    h.onResult(JSON.parse((e as MessageEvent).data));
  });
  source.addEventListener("failure", (e) => {
    done = true;
    source.close();
    h.onError(JSON.parse((e as MessageEvent).data).message);
  });
  source.onerror = () => {
    if (!done) h.onError("Lost the connection to the backend. Is it running on port 8000?");
    source.close();
  };
  return () => source.close();
}

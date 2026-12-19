import { useEffect, useRef, useState } from "react";
import { api, askStream } from "../lib/api";
import { METHODS } from "../lib/methods";
import type { AgentStep, Method, SearchResponse } from "../lib/types";
import AnswerView from "./AnswerView";
import PaperList from "./PaperList";
import StepTimeline from "./StepTimeline";

const EXAMPLES = [
  "Which paper showed you can fine-tune a 65B model on a single 48GB GPU?",
  "How does late interaction make passage retrieval fast?",
  "Compare self-consistency and tree of thoughts for reasoning.",
];

export default function AskPage() {
  const [question, setQuestion] = useState("");
  const [method, setMethod] = useState<Method>("agent");
  const [steps, setSteps] = useState<AgentStep[]>([]);
  const [response, setResponse] = useState<SearchResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const stop = useRef<(() => void) | null>(null);

  useEffect(() => () => stop.current?.(), []);

  function run(q = question) {
    if (q.trim().length < 3) return;
    stop.current?.();
    setQuestion(q);
    setSteps([]);
    setResponse(null);
    setError(null);
    setBusy(true);
    const finish = () => setBusy(false);

    if (method === "agent" || method === "hyde") {
      stop.current = askStream(q, method, {
        onStep: (s) => setSteps((prev) => [...prev, s]),
        onResult: (r) => {
          setResponse(r);
          if (method === "hyde") setSteps(r.result.steps);
          finish();
        },
        onError: (m) => {
          setError(m);
          finish();
        },
      });
    } else {
      api
        .search(q, method)
        .then(setResponse)
        .catch((e: Error) => setError(e.message))
        .finally(finish);
    }
  }

  const result = response?.result;
  return (
    <div className="ask">
      <form
        className="askbox"
        onSubmit={(e) => {
          e.preventDefault();
          run();
        }}
      >
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask about machine learning research..."
          aria-label="Question"
        />
        <button type="submit" disabled={busy || question.trim().length < 3}>
          {busy ? "Searching…" : "Search"}
        </button>
      </form>

      <div className="methods" role="radiogroup" aria-label="Search method">
        {METHODS.map((m) => (
          <label key={m.id} className={method === m.id ? "method on" : "method"} title={m.note}>
            <input
              type="radio"
              name="method"
              value={m.id}
              checked={method === m.id}
              onChange={() => setMethod(m.id)}
            />
            {m.label}
          </label>
        ))}
        <span className="method-note">{METHODS.find((m) => m.id === method)?.note}</span>
      </div>

      {!busy && !response && !error && (
        <div className="examples">
          {EXAMPLES.map((ex) => (
            <button key={ex} className="example" onClick={() => run(ex)}>
              {ex}
            </button>
          ))}
        </div>
      )}

      {error && <div className="error">{error}</div>}

      <div className="panes">
        {(steps.length > 0 || (busy && method === "agent")) && (
          <section className="pane">
            <h2>What the agent did</h2>
            <StepTimeline steps={steps} running={busy} />
          </section>
        )}
        {result && (
          <section className="pane">
            {result.answer != null && (
              <>
                <h2>Answer</h2>
                <AnswerView answer={result.answer} cited={result.cited_ids} />
              </>
            )}
            <div className="meta">
              {result.usage.llm_calls} LLM calls · {result.usage.input_tokens + result.usage.output_tokens}{" "}
              tokens · {result.seconds.toFixed(1)} s
              {result.unsupported_citations.length > 0 && (
                <span className="warn">
                  {" "}
                  · {result.unsupported_citations.length} citation(s) to papers it never saw were
                  dropped
                </span>
              )}
            </div>
            <h2>Papers</h2>
            <PaperList papers={response!.papers} cited={result.cited_ids} />
          </section>
        )}
      </div>
    </div>
  );
}

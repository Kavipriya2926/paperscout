import { useEffect, useState } from "react";
import { api } from "../lib/api";
import type { EvalSummary, TestItem } from "../lib/types";

const fmt = (v: number | null | undefined, digits = 2) => (v == null ? "–" : v.toFixed(digits));

export default function ResultsPage() {
  const [summary, setSummary] = useState<EvalSummary | null>(null);
  const [testset, setTestset] = useState<TestItem[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.results().then(setSummary).catch((e: Error) => setError(e.message));
    api.testset().then(setTestset).catch(() => setTestset([]));
  }, []);

  const best = summary
    ? Math.max(...Object.values(summary.methods).map((m) => m["recall@5"] ?? 0))
    : 0;

  return (
    <div className="results">
      <h1>How the search methods compare</h1>
      <p className="muted">
        Every method answers the same {testset.length || "…"} questions over the same frozen arXiv
        collection. Each question has known correct papers, so the scores are exact.
      </p>

      {error && (
        <div className="error">
          {error}
          <br />
          Run <code>make eval</code> to produce the results.
        </div>
      )}

      {summary && (
        <>
          <p className="muted">
            {summary.meta.questions} questions ({summary.meta.by_type}) ·{" "}
            {summary.meta.corpus_size.toLocaleString()} papers · run on {summary.meta.date}
          </p>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Method</th>
                  <th>LLM</th>
                  <th>Recall@1</th>
                  <th>Recall@5</th>
                  <th>MRR@10</th>
                  <th>Citation precision</th>
                  <th>Key facts in answer</th>
                  <th>LLM calls</th>
                  <th>Cost / question</th>
                  <th>Seconds</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(summary.methods).map(([name, m]) => (
                  <tr key={name}>
                    <td className="method-name">{name}</td>
                    <td>{m.model}</td>
                    <td>{fmt(m["recall@1"])}</td>
                    <td className={m["recall@5"] === best ? "best" : ""}>
                      <Bar value={m["recall@5"]} />
                    </td>
                    <td>{fmt(m["mrr@10"])}</td>
                    <td>{fmt(m.citation_precision)}</td>
                    <td>{fmt(m.answer_mentions)}</td>
                    <td>{fmt(m.llm_calls, 1)}</td>
                    <td>{m.cost_per_question == null ? "–" : `$${m.cost_per_question.toFixed(4)}`}</td>
                    <td>{fmt(m.seconds)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      {testset.length > 0 && (
        <details className="testset">
          <summary>See the {testset.length} test questions</summary>
          <ul>
            {testset.map((t) => (
              <li key={t.id}>
                <span className="badge">{t.type}</span> {t.question}{" "}
                <span className="muted">→ {t.gold.join(", ")}</span>
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}

function Bar({ value }: { value: number }) {
  return (
    <span className="bar">
      <span className="bar-fill" style={{ width: `${Math.round(value * 100)}%` }} />
      <span className="bar-label">{value.toFixed(2)}</span>
    </span>
  );
}

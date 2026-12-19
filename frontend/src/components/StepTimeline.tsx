import type { AgentStep } from "../lib/types";

function describe(step: AgentStep): { icon: string; title: string; body?: string } {
  switch (step.kind) {
    case "tool_call":
      if (step.content === "search_papers")
        return { icon: "🔎", title: `Search: “${String(step.data.query ?? "")}”` };
      if (step.content === "read_paper")
        return { icon: "📄", title: `Read ${String(step.data.arxiv_id ?? "")}` };
      return { icon: "🛠", title: step.content };
    case "tool_result": {
      const lines = step.content.split("\n");
      const status = lines.find((l) => l.startsWith("Status:"));
      const found = lines.filter((l) => l.startsWith("[arXiv:")).length;
      const title = step.data.is_error
        ? "Tool error"
        : step.data.tool === "search_papers"
          ? `${found} papers found`
          : "Abstract read";
      return { icon: step.data.is_error ? "⚠️" : "↳", title, body: status };
    }
    case "thinking":
      return { icon: "💭", title: "Plan", body: step.content };
    case "answer":
      return { icon: "✅", title: "Answered" };
    case "error":
      return { icon: "⛔", title: step.content };
  }
}

export default function StepTimeline({ steps, running }: { steps: AgentStep[]; running: boolean }) {
  return (
    <ol className="timeline">
      {steps.map((s, i) => {
        const d = describe(s);
        return (
          <li key={i} className={`step ${s.kind}`}>
            <span className="icon" aria-hidden>
              {d.icon}
            </span>
            <div>
              <div className="step-title">{d.title}</div>
              {d.body && <div className="step-body">{d.body}</div>}
            </div>
          </li>
        );
      })}
      {running && <li className="step pending">Working…</li>}
    </ol>
  );
}

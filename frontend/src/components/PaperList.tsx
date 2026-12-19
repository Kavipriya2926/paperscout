import type { Paper } from "../lib/types";

export default function PaperList({ papers, cited }: { papers: Paper[]; cited: string[] }) {
  if (papers.length === 0) return <p className="muted">No papers found.</p>;
  return (
    <ol className="papers">
      {papers.map((p) => (
        <li key={p.id} className={cited.includes(p.id) ? "paper cited" : "paper"}>
          <a href={`https://arxiv.org/abs/${p.id}`} target="_blank" rel="noreferrer">
            {p.title}
          </a>
          <div className="paper-meta">
            {p.id} · {p.published.slice(0, 4)} · {p.authors.slice(0, 3).join(", ")}
            {p.authors.length > 3 ? " et al." : ""}
            {cited.includes(p.id) && <span className="badge">cited</span>}
          </div>
          <p className="abstract">{p.abstract.length > 320 ? `${p.abstract.slice(0, 320)}…` : p.abstract}</p>
        </li>
      ))}
    </ol>
  );
}

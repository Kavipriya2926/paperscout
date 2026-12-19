import { Fragment } from "react";

const CITE = /\[?arXiv:\s*([\w./-]+?)\]?(?=[\s.,;)\]]|$)/gi;

/** Shows the answer with each [arXiv:ID] turned into a link to the paper. */
export default function AnswerView({ answer, cited }: { answer: string; cited: string[] }) {
  return (
    <div className="answer">
      {answer.split(/\n{2,}/).map((para, i) => (
        <p key={i}>{linkify(para, new Set(cited))}</p>
      ))}
    </div>
  );
}

function linkify(text: string, valid: Set<string>) {
  const parts: React.ReactNode[] = [];
  let last = 0;
  for (const m of text.matchAll(CITE)) {
    const id = m[1];
    parts.push(<Fragment key={`t${m.index}`}>{text.slice(last, m.index)}</Fragment>);
    parts.push(
      valid.has(id) ? (
        <a key={`c${m.index}`} className="cite" href={`https://arxiv.org/abs/${id}`} target="_blank" rel="noreferrer">
          {id}
        </a>
      ) : (
        <span key={`c${m.index}`} className="cite bad" title="The agent never saw this paper">
          {id}?
        </span>
      ),
    );
    last = (m.index ?? 0) + m[0].length;
  }
  parts.push(<Fragment key="end">{text.slice(last)}</Fragment>);
  return parts;
}

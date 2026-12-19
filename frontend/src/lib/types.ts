// Mirrors backend/app/models.py.

export type Method = "bm25" | "dense" | "hybrid" | "hyde" | "agent";

export interface Paper {
  id: string;
  title: string;
  abstract: string;
  authors: string[];
  published: string;
  categories: string[];
}

export interface AgentStep {
  kind: "thinking" | "tool_call" | "tool_result" | "answer" | "error";
  content: string;
  data: Record<string, unknown>;
}

export interface Usage {
  llm_calls: number;
  input_tokens: number;
  output_tokens: number;
}

export interface SearchResult {
  method: Method;
  question: string;
  ranked_ids: string[];
  answer: string | null;
  cited_ids: string[];
  unsupported_citations: string[];
  steps: AgentStep[];
  usage: Usage;
  seconds: number;
}

export interface SearchResponse {
  result: SearchResult;
  papers: Paper[];
}

export interface MethodSummary {
  model: string;
  "recall@1": number;
  "recall@5": number;
  "recall@10": number;
  "mrr@10": number;
  citation_precision: number | null;
  citation_recall: number | null;
  answer_mentions: number | null;
  llm_calls: number;
  seconds: number;
  cost_per_question: number | null;
  unsupported_citations: number;
  by_type: Record<string, number | null>;
}

export interface EvalSummary {
  meta: {
    questions: number;
    types: string[];
    by_type: string;
    corpus_size: number;
    date: string;
    agent_max_tool_calls: number;
  };
  methods: Record<string, MethodSummary>;
}

export interface TestItem {
  id: string;
  type: string;
  question: string;
  gold: string[];
  must_mention: string[];
}

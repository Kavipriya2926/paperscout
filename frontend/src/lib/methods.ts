import type { Method } from "./types";

export const METHODS: { id: Method; label: string; note: string }[] = [
  { id: "agent", label: "Agent", note: "Plans searches, reads abstracts, answers with citations" },
  { id: "hyde", label: "HyDE", note: "LLM writes a fake abstract, then hybrid search" },
  { id: "hybrid", label: "Hybrid", note: "BM25 + embeddings, fused with RRF. No LLM" },
  { id: "dense", label: "Dense", note: "Embedding similarity. No LLM" },
  { id: "bm25", label: "BM25", note: "Keyword search. No LLM" },
];

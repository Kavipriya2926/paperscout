# PaperScout

**An agent that searches arXiv and answers research questions with citations, and a benchmark that measures whether the agent is actually better than plain search.**

Most agentic search demos show a nice answer and stop there. PaperScout asks the harder question: on a fixed set of questions with known correct papers, does letting an LLM plan its own searches find the right papers more often than BM25, embeddings or a hybrid of the two? And what does each extra point of recall cost in LLM calls, dollars and seconds?

- **Agent:** Claude (or a free local model through Ollama) gets two tools, `search_papers` and `read_paper`, a budget of tool calls, and must cite every paper it relies on as `[arXiv:ID]`.
- **Baselines:** BM25, dense embeddings, a BM25 + dense hybrid (Reciprocal Rank Fusion), and HyDE (the LLM writes a hypothetical abstract, then hybrid search).
- **Benchmark:** 48 hand-written questions with 41 known answer papers, a frozen arXiv corpus so every method searches the same papers, and exact metrics (Recall@k, MRR, citation precision, made-up citations, cost and latency).
- **App:** a FastAPI backend that streams the agent's steps live, and a React frontend that shows the steps, the cited answer and the benchmark table.

## Results

<!-- RESULTS:START -->
_No results yet. Run `make corpus` and then `make eval`; this table fills itself in._
<!-- RESULTS:END -->

### What the numbers show

_Write 3 to 5 sentences here after your run: which method wins on which question type, whether the agent's extra recall is worth its cost, and one failure you found by reading `backend/eval/results/agent.jsonl`._

## How it works

```mermaid
flowchart LR
    UI[React app<br/>frontend/] -- "GET /api/v1/ask/stream (SSE)" --> API[FastAPI<br/>backend/app/api]
    API --> Engine[Engine<br/>picks a method]
    Engine --> BM25[BM25]
    Engine --> Dense[Dense<br/>bge-small, ONNX]
    BM25 & Dense --> Hybrid[Hybrid<br/>Reciprocal Rank Fusion]
    Engine --> HyDE[HyDE<br/>1 LLM call + hybrid]
    Engine --> Agent[Agent loop]
    Agent -- search_papers / read_paper --> Hybrid
    Agent <--> LLM[Claude or Ollama]
    Hybrid --> Corpus[(Frozen arXiv corpus<br/>backend/data/corpus.jsonl)]
```

| Method | What it does | LLM calls per question |
|---|---|---|
| `bm25` | Keyword ranking over title and abstract | 0 |
| `dense` | Cosine similarity of [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) embeddings, run locally with ONNX | 0 |
| `hybrid` | BM25 and dense lists fused with Reciprocal Rank Fusion (k = 60) | 0 |
| `hyde` | The LLM writes the abstract of a paper that would answer the question; that text is added to the query for hybrid search ([Gao et al., 2022](https://arxiv.org/abs/2212.10496)) | 1 |
| `agent` | The LLM decides what to search, reads abstracts, and answers with citations. After every tool result it sees a status line (searches made, papers seen, tool calls left) | 2 to 10 |

### The agent loop

The agent is a plain tool loop, written by hand so every step is visible and testable (`backend/app/agent/agent.py`):

1. The model gets the question, a system prompt and two tools.
2. Each tool call runs against the same hybrid retriever the baselines use, so the comparison isolates the effect of *planning*, not a better index.
3. Tool errors go back to the model as error results instead of crashing the run.
4. When the budget (8 tool calls by default) runs out, the model is told to answer. If it keeps calling tools, the loop stops.
5. Citations are pulled out of the answer with a regex. A citation counts only if the agent actually saw that paper in a tool result; anything else is reported as a made-up citation.

The model sits behind a small interface (`backend/app/llm/base.py`), with three implementations: Anthropic (Claude Opus 5.5 by default, adaptive thinking, strict tool schemas, server-side fallback on refusals), Ollama (any local model with tool calling), and a scripted fake used by the tests.

## The benchmark

**Test set** (`backend/eval/testset.jsonl`): 48 questions, each with the arXiv ids of the paper(s) that answer it and a few key facts the answer should mention.

| Type | Count | Example |
|---|---|---|
| `named` | 7 | "What is the Retrieval-Augmented Generation (RAG) model, and what does it retrieve from?" |
| `described` | 33 | "Which paper proposed a sequence-to-sequence model for machine translation that drops recurrence and convolutions entirely and relies only on attention?" |
| `multi` | 8 | "How does a single-vector dual-encoder retriever differ from a late-interaction retriever? Cite the paper that introduced each." |

`described` questions are the interesting ones: they explain an idea without naming it, which is how people actually search for papers they half remember. Every answer id was checked against its arXiv page.

**Corpus** (`backend/eval/build_corpus.py`): the 41 answer papers plus up to 100 results for each of 32 broad ML topics ("dense retrieval", "efficient attention", and so on), about 3,000 papers in all. The topics were written without looking at the questions, so no method gets the question's wording for free. The corpus is saved to a file so the benchmark can be re-run months later on exactly the same papers.

**Metrics** (`backend/eval/metrics.py`):

| Metric | Meaning |
|---|---|
| Recall@1, @5, @10 | Share of the answer papers in the top 1, 5 or 10 |
| MRR@10 | 1 / rank of the first answer paper |
| Citation precision | Share of the agent's citations that are answer papers |
| Answer mentions key facts | Share of the expected key facts found in the answer text |
| Made-up citations | Cited ids the agent never saw in a tool result |
| LLM calls, cost, seconds | Per question; cost from token counts and the model's list price |

For the agent, the ranking is: papers it cited, then papers it read, then everything else it saw, in order.

**Limitations**, stated up front: 48 questions is small, so differences of a few points are noise. The corpus is a few thousand papers, not all of arXiv. "Key facts" is keyword matching, not a judgment of answer quality. Each method was run once.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Node 20 or later.

```bash
make install       # backend and frontend dependencies
make test          # 36 backend tests, no network or API key needed
make corpus        # download the frozen corpus from the arXiv API (about 5 minutes)
make eval-free     # BM25, dense and hybrid only: free
```

For the LLM methods, choose one:

```bash
ant auth login     # Claude: sign in once with the Anthropic CLI, or put ANTHROPIC_API_KEY in .env
# or, free and local:
ollama pull qwen2.5:7b-instruct && echo "LLM_PROVIDER=ollama" >> .env
```

Then:

```bash
cp .env.example .env
make eval          # all five methods; writes backend/eval/results/ and updates the table above
make dev           # API on :8000, app on http://localhost:5173
```

A full `make eval` with Claude Opus 5.5 at medium effort makes about 300 LLM calls; the results table reports the exact cost per question. Set `--limit 5` on `python -m eval.run_eval` for a cheap trial run.

Command line, without the web app:

```bash
cd backend && uv run paperscout "Which paper fine-tuned a 65B model on one GPU?" --method agent
```

Docker: `docker compose up --build`, then open http://localhost:8080.

## Project layout

```
backend/                    FastAPI app, Python 3.11+, managed with uv
  app/
    api/routes/             search, ask/stream (SSE), papers, eval results
    agent/                  the agent loop, its tools and prompts
    llm/                    Anthropic, Ollama and scripted backends behind one interface
    retrieval/              corpus, BM25, dense, hybrid (RRF)
    sources/arxiv_client.py arXiv API client (Atom feed, 3 s between calls)
    core/config.py          settings from .env (pydantic-settings)
    engine.py               runs any method by name
  eval/
    testset.jsonl           48 questions with known answers
    build_corpus.py         builds the frozen corpus
    run_eval.py             scores every method, writes results and this README's table
    metrics.py
  tests/                    pytest; a made-up mini corpus and fake LLM servers
frontend/                   React + TypeScript + Vite
  src/components/           Ask page, live step timeline, cited answer, benchmark table
docs/design-notes.md        what I studied before building, and why the code looks like this
compose.yml, Makefile
```

## Credits

The structure and some ideas come from studying these open-source projects. No code was copied from them.

| Project | Licence | What I took |
|---|---|---|
| [PaperQA](https://github.com/Future-House/paper-qa) | Apache-2.0 | Small, clearly described tools, a status line after each tool result, and a benchmark of literature questions with known answers |
| [STORM](https://github.com/stanford-oval/storm) | MIT | Keeping the retriever and the language model behind separate interfaces so either can be swapped |
| [GPT Researcher](https://github.com/assafelovic/gpt-researcher) | Apache-2.0 | A backend and frontend monorepo, and streaming the agent's progress to the browser as it works |
| [Open Deep Research](https://github.com/langchain-ai/open_deep_research) | MIT | Keeping the evaluation code and test data next to the app, runnable with one command |
| [Full Stack FastAPI Template](https://github.com/fastapi/full-stack-fastapi-template) | MIT | `backend/app/{api/routes, core/config.py}` layout, pydantic-settings, uv, React + TypeScript + Vite frontend, Docker Compose |

Thank you to arXiv for use of its open access interoperability. Paper metadata comes from the [arXiv API](https://info.arxiv.org/help/api/).

## License

MIT. See [LICENSE](LICENSE).

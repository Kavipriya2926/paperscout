# Design notes

Before writing code I read how five open-source research-agent and full-stack projects are organised. These notes record what I looked at and which choices came from where. No code was copied.

## Projects studied

**PaperQA** (Future House, Apache-2.0). An agent for answering questions from scientific papers.
- Its agent has a few narrow tools (search, gather evidence, answer) with careful descriptions. PaperScout keeps the same idea with two tools: `search_papers` and `read_paper`.
- After each tool call PaperQA tells the model where it stands. PaperScout adds a status line to every tool result: searches made, papers seen, papers read, tool calls left. This lets the model plan against its budget.
- PaperQA is evaluated on LitQA, multiple-choice questions whose answers sit in specific papers. That shaped PaperScout's test set: every question has known answer papers, so retrieval can be scored exactly.

**STORM** (Stanford OVAL, MIT). Writes Wikipedia-style articles by researching a topic.
- STORM separates the retriever and the language model behind small interfaces, so either can be replaced. PaperScout does the same: `Retriever` (`app/retrieval/base.py`) and `LLMBackend` (`app/llm/base.py`). That is what makes the comparison fair: the agent searches with the same hybrid retriever the baselines use.

**GPT Researcher** (Apache-2.0). An autonomous research agent with a web UI.
- A monorepo with a Python backend and a separate frontend.
- The backend streams the agent's progress to the browser while it works. PaperScout uses Server-Sent Events (`GET /api/v1/ask/stream`), which are simpler than WebSockets for one-way updates and work with the browser's built-in `EventSource`.
- One module per retriever, so adding a retriever does not touch the others.

**Open Deep Research** (LangChain, MIT). A configurable deep-research agent.
- Evaluation code and data live in the repository and run with one command. PaperScout's `make eval` scores every method and writes the README table, so the published numbers can always be reproduced.

**Full Stack FastAPI Template** (FastAPI, MIT). The reference layout for FastAPI projects.
- `backend/app/api/routes/`, `backend/app/core/config.py` with pydantic-settings, `api_router` mounted under `/api/v1`, uv for Python dependencies.
- `frontend/` with React, TypeScript and Vite, the dev server proxying `/api` to the backend.
- Docker Compose for the whole stack.

## Choices made for this project

- **Frozen corpus instead of live arXiv search.** arXiv's index and ranking change over time. A saved corpus means every method searches the same papers and the benchmark can be re-run later with the same result.
- **The agent uses the hybrid retriever.** If the agent had a better index than the baselines, a win would say nothing about agents. With the same retriever underneath, any gain comes from planning: rewriting the query, searching more than once, reading before citing.
- **A hand-written tool loop, not an agent framework.** Every step is visible, the loop is about 80 lines, and the tests drive it with a scripted fake model.
- **Citations are checked.** The agent may only cite papers that appeared in its tool results. Anything else is counted as a made-up citation and shown in the UI.
- **Local embeddings.** fastembed runs bge-small-en-v1.5 with ONNX on a CPU, with no GPU or PyTorch, and the corpus embeddings are cached after the first run.
- **Two LLM backends.** Claude for the best results; Ollama so anyone can run the full benchmark for free.

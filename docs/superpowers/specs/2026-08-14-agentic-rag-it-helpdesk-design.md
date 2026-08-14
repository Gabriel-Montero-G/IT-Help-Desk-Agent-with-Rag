# Agentic RAG IT Help Desk Agent — Design

**Date:** 2026-08-14
**Status:** Approved for implementation
**Reference:** [brevdev/workshop-build-an-agent, `code/2-agentic-rag`](https://github.com/brevdev/workshop-build-an-agent/tree/main/code/2-agentic-rag)

## Goal

Reproduce the workshop's Module 2 solution faithfully on this machine: a LangGraph
ReAct agent that answers IT help desk questions from a retrieval-augmented knowledge
base, searches the web through MCP, and loads skills on demand.

Fidelity is the priority. `rag_agent.py` matches the upstream answer key
(`rag_agent.answers.py`) except for the three deviations listed below, each of which
is justified. Module 3 of the workshop imports this agent by path, so the layout keeps
that future step working.

## Environment

Verified on this machine before design:

- Python 3.13, node/npx, git present; `uv` absent — use `venv` + `pip`.
- Every pinned dependency has a Python 3.13 Windows wheel, including
  `faiss_cpu-1.12.0-cp313-cp313-win_amd64.whl`.
- Provider: NVIDIA NIM throughout — chat, embeddings, and reranking. Requires
  `NVIDIA_API_KEY`. Web search requires `TAVILY_API_KEY`.

## Layout

Paths mirror the workshop repo so `rag_agent.py` needs no path edits: the reference
resolves data with `Path(__file__).parent.parent.parent`, which requires the agent to
sit three levels below the root.

```
IT Help Desk Agent with Rag/
├─ secrets.env               NVIDIA_API_KEY, TAVILY_API_KEY  (gitignored)
├─ requirements.txt          module-2 subset
├─ README.md                 setup + run instructions
├─ .gitignore
├─ docs/superpowers/specs/   this document
├─ data/it-knowledge-base/   12 .md docs, verbatim from upstream
├─ skills/
│  ├─ code_review/SKILL.md
│  └─ technical_writing/SKILL.md
└─ code/2-agentic-rag/
   ├─ rag_agent.py           the solution
   ├─ mcp_server.py          local Tavily SSE server (alternative transport)
   ├─ simple_client.py       Streamlit chat UI
   ├─ langgraph.json         graph → ./rag_agent.py:AGENT, env → ../../secrets.env
   └─ tests/
      ├─ test_offline.py
      └─ test_smoke.py
```

The project root becomes a git repository, so the `secrets.env` gitignore entry
protects something real.

## Components

### Ingestion and retrieval

Runs at module import, matching the reference. No on-disk cache; the index is rebuilt
on every server start. At this corpus size (12 documents, roughly 60–90 chunks, one
batch of embedding calls, a few seconds) caching is not worth diverging for.

1. `DirectoryLoader(DATA_DIR, glob="**/*", loader_cls=TextLoader)` over
   `data/it-knowledge-base/`.
2. `RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)`.
3. `NVIDIAEmbeddings("nvidia/llama-nemotron-embed-1b-v2", truncate="END")` into an
   in-memory FAISS store.
4. Two-stage NeMo Retriever pattern: FAISS similarity search with `k=6`, then
   `NVIDIARerank("nvidia/llama-nemotron-rerank-1b-v2")`, combined via
   `ContextualCompressionRetriever`.
5. Exposed with `create_retriever_tool` as `company_llc_it_knowledge_base`.

### Tools

The agent is `create_react_agent` over `ChatNVIDIA("nvidia/nemotron-3-super-120b-a12b",
temperature=0.6, max_tokens=4096)` with the reference system prompt verbatim, including
its `[KB]` / `[Web]` citation rules, and four tools:

| Tool | Implementation |
|---|---|
| `company_llc_it_knowledge_base` | The compression retriever above |
| `web_search` | Async; opens a `MultiServerMCPClient` session to Tavily's hosted MCP server over `npx -y mcp-remote`, calls `tavily_search` |
| `get_skill` | Reads `skills/<name>/SKILL.md` |
| `list_available_skills` | Lists skill directories containing a `SKILL.md` |

### Alternative MCP transport

`mcp_server.py` is reproduced as-is: a Starlette app exposing a `tavily_search` tool
over SSE, run with `uvicorn mcp_server:app --port 8000`. The corresponding client
variant stays commented out in `rag_agent.py` exactly as upstream leaves it — it
documents the local-server option without activating it.

### Streamlit client

`simple_client.py` verbatim: assistant picker, thread management, streaming with
reasoning-tag handling, tool calls rendered in expanders. Reads `LANGGRAPH_API_URL`
(default `http://127.0.0.1:2024`). Needs no API keys — it only talks to the LangGraph
server.

## Deviations from the answer key

This is the complete list.

1. **`loader_kwargs={"encoding": "utf-8"}` on `DirectoryLoader`.** Required.
   `TextLoader` defaults to the system locale, which is cp1252 on Windows; the
   knowledge base markdown contains characters that would raise `UnicodeDecodeError`
   at import. `test_offline.py` guards this.
2. **Trimmed `requirements.txt`.** The upstream root file pins the entire seven-module
   workshop, including `cudf-cu12` (Linux/CUDA only), `unsloth`, and `torch`, which
   would hard-fail installation here. The module-2 subset keeps upstream's exact
   version specifiers where they exist, and adds `langchain-community` explicitly —
   `rag_agent.py` imports `DirectoryLoader`, `TextLoader`, and `FAISS` from it, and
   upstream only receives it transitively.
3. **A `tests/` directory,** which the reference does not have. Additive; it does not
   alter reference behavior.

## Dependencies

`langchain>1,<2`, `langchain-classic>=1.0.0`, `langchain-community`,
`langchain-nvidia-ai-endpoints>1,<2`, `langchain_mcp_adapters~=0.2.1`, `langgraph>1,<2`,
`langgraph-cli[inmem]`, `faiss-cpu~=1.12.0`, `streamlit~=1.49.1`,
`tavily-python~=0.7.19`, `uvicorn`, `pytest`.

## Runtime

| Terminal | Command (from `code/2-agentic-rag/`) | Role |
|---|---|---|
| 1 | `langgraph dev` | Serves `AGENT` at `127.0.0.1:2024`; loads `secrets.env` per `langgraph.json` |
| 2 | `streamlit run simple_client.py` | Chat UI against `LANGGRAPH_API_URL` |
| 3 (optional) | `uvicorn mcp_server:app --port 8000` | Only for the local-SSE MCP variant |

Keys enter through `langgraph dev`, which loads `secrets.env` before importing the
agent — this is what lets the module-level `MCP_CONFIG` read `TAVILY_API_KEY`.

## Failure modes

The reference's own handling is adequate; no error handling is added to the agent.

- **Missing `NVIDIA_API_KEY`** — import-time failure inside `langgraph dev`. Surfaced
  earlier by the preflight test rather than by new code.
- **Missing or invalid `TAVILY_API_KEY`, or node unavailable** — `web_search` already
  wraps its body and returns `"Search failed: …"` as a tool result, so the agent sees
  the failure and can fall back to the knowledge base.
- **Slow first web search** — `npx -y mcp-remote` downloads the package on first
  invocation. Documented in the README.
- **LangGraph server down** — `simple_client.py` already catches `httpx.ConnectError`
  and stops with an explanatory message.

## Testing

`rag_agent.py` performs ingestion at import, so any test importing it makes live
embedding calls. Restructuring the module for testability would break the fidelity
requirement, so the suite is split instead.

**`tests/test_offline.py`** — never imports the agent, needs no keys, runs in
milliseconds:

- All 12 knowledge base documents exist and decode as UTF-8 (guards deviation 1).
- Each skill directory contains a `SKILL.md`.
- `RecursiveCharacterTextSplitter(800, 120)` over the real corpus produces a chunk
  count in the expected range, with no chunk exceeding the limit.
- `langgraph.json` parses, and both its graph path and its env path resolve to real
  files.

**`tests/test_smoke.py`** — marked `integration`, auto-skips when keys are absent, pays
the ingestion cost once per session:

- The reranked retriever ranks `reset-password.md` first for "I forgot my password".
- A full `AGENT` invocation on a knowledge base question calls
  `company_llc_it_knowledge_base` and cites `[KB]`.
- A web search invocation returns a non-error result (requires `TAVILY_API_KEY` and
  node; skips otherwise).

## Build order

1. Scaffold: `git init`, `.gitignore`, directories, `requirements.txt`, README skeleton.
2. `venv` + `pip install -r requirements.txt`; verify `faiss` and the langchain imports
   before proceeding. This is the step most likely to fail on Windows.
3. Copy the 12 knowledge base documents and both skills verbatim from upstream.
4. `tests/test_offline.py` green.
5. `rag_agent.py` and `langgraph.json`.
6. `tests/test_smoke.py` against live keys.
7. `simple_client.py` and `mcp_server.py`.
8. End-to-end run through the UI: one knowledge base question, one web question, one
   skill load.
9. README: setup, key acquisition, run commands, the `npx` cold-start note.

## Out of scope

Module 3 evaluation, persistent vector storage, custom knowledge base documents, and
any provider other than NVIDIA NIM.

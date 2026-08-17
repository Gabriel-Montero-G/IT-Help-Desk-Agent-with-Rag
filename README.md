# IT Help Desk Agent with RAG

A LangGraph ReAct agent that answers IT help desk questions from a retrieval-augmented
knowledge base, searches the web through MCP, and loads skills on demand. Faithful
reproduction of Module 2 of the [brevdev Build-An-Agent workshop](https://github.com/brevdev/workshop-build-an-agent).

## Architecture

`create_react_agent` builds exactly two nodes and one conditional edge. The only decision
point is the exit from `agent`: the model either asks for tools or answers. While it keeps
asking, the `agent → tools → agent` cycle repeats, appending each `ToolMessage` to state.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/graph-dark.svg">
  <img src="docs/diagrams/graph-light.svg" width="100%" alt="LangGraph structure: __start__ feeds the agent node; a conditional edge sends it to the tools node while tool_calls are present and returns ToolMessages, or exits to __end__ with the final answer.">
</picture>

The `tools` node is a single box in the graph, but its four tools land in three very
different places, and two of them leave the Python process. `web_search` is declared like
any other function yet spawns a Node subprocess and opens an HTTPS connection — three hops,
not one.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/tools-dark.svg">
  <img src="docs/diagrams/tools-light.svg" width="100%" alt="The four tools: the knowledge base retriever queries in-memory FAISS and the NVIDIA API for embedding and reranking; web_search reaches mcp.tavily.com through an npx mcp-remote subprocess over stdio; get_skill and list_available_skills read SKILL.md files from disk.">
</picture>

Retrieval is two-stage: FAISS returns `k=6` candidates by vector similarity, then
`NVIDIARerank` reorders them through a `ContextualCompressionRetriever` before the model
sees anything. The reranker is the point of the module, not a flourish. Everything left of
the dashed boundary is paid once at import; everything right of it is paid per question.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/retrieval-dark.svg">
  <img src="docs/diagrams/retrieval-light.svg" width="100%" alt="Two-stage retrieval: 12 markdown documents are split into 800/120 chunks, embedded and indexed in FAISS once at module import; on every query FAISS returns six candidates and NVIDIARerank reorders them into the LLM context.">
</picture>

Three processes and two ports. `langgraph dev` loads `secrets.env` *before* importing the
agent, which is what lets the module-level `MCP_CONFIG` read `TAVILY_API_KEY`. The Streamlit
client holds no keys of its own — it only talks to the agent server.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/topology-dark.svg">
  <img src="docs/diagrams/topology-light.svg" width="100%" alt="Runtime topology: the browser opens Streamlit on localhost:8501, which calls langgraph dev on 127.0.0.1:2024 over the langgraph SDK; that server loads secrets.env before importing rag_agent.py.">
</picture>

Diagrams are generated, not hand-edited — regenerate them with
`python docs/diagrams/generate.py` after changing the architecture.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## API keys

Create `secrets.env` in the project root (gitignored):

```
NVIDIA_API_KEY=nvapi-...
TAVILY_API_KEY=tvly-...
```

- `NVIDIA_API_KEY` — free at <https://build.nvidia.com>. Required: the chat model,
  embeddings, and reranker all run on NVIDIA-hosted NIM endpoints. Real keys are about
  70 characters; a placeholder surfaces as `[403] Forbidden Authorization failed` at
  startup, not as a clear "missing key" message.
- `TAVILY_API_KEY` — free tier at <https://tavily.com>. Optional: without it the
  `web_search` tool returns an error string and the agent falls back to the knowledge
  base.

## Running

Two terminals, both from `code/2-agentic-rag/` with the venv activated:

```powershell
langgraph dev --allow-blocking   # terminal 1 — agent server on 127.0.0.1:2024
streamlit run simple_client.py   # terminal 2 — chat UI on 8501
```

`--allow-blocking` is required for web search. The dev server wraps the event loop in
blocking-call detection, and the MCP stdio transport that launches `npx mcp-remote`
trips it — without the flag, `web_search` fails with a blocking-call error while the
knowledge base and skills tools work normally.

The first web search takes 10–30 seconds while `npx -y mcp-remote` downloads the MCP
bridge. Subsequent searches are fast.

The knowledge base is re-embedded on every server start; there is no on-disk index.
With 12 documents this costs a few seconds — the server reports readiness in about 16s.

## Tests

```powershell
pytest code/2-agentic-rag/tests/ -v                      # everything
pytest code/2-agentic-rag/tests/test_offline.py -v       # no keys needed
pytest code/2-agentic-rag/tests/ -m "not integration"    # skip live API calls
```

Note that `tests/test_smoke.py` imports the agent, which triggers ingestion and live
API calls; it skips automatically when keys are absent.

`test_agent_answers_from_knowledge_base_with_citation` is occasionally flaky: it
asserts the model emits the `[KB]` marker its system prompt asks for, and the model
sometimes answers correctly from the knowledge base without it. The deterministic half
of that test — that the KB tool was actually called — is stable. Re-run once and read
the answer before treating a failure as a regression.

## Optional: local MCP server

`mcp_server.py` implements the same `tavily_search` tool over SSE instead of the hosted
remote MCP endpoint. Run it with:

```powershell
uvicorn mcp_server:app --port 8000
```

The agent does not use it by default — the PART 2B client block in `rag_agent.py` stays
commented out, exactly as upstream leaves it.

## Module 3: Agent Evaluation

Scores the Module 2 IT help-desk agent with RAGAS metrics (context precision/recall,
faithfulness, answer relevancy) and LLM-as-a-judge metrics (faithfulness, relevancy,
helpfulness, plus a custom actionability check) against a fixed 12-question test set.
Reproduction of upstream's `code/3-agent-evaluation` — converted from notebooks into a
plain script to match this repo's style, and scoped to RAG-agent evaluation only (see
"Relationship to upstream" below for what was intentionally left out).

New dependencies: `ragas`, `datasets`, `langsmith` (already added to
`requirements.txt`). `pandas` is deliberately not used — results analysis is plain
Python.

Add four more keys to `secrets.env`, alongside `NVIDIA_API_KEY`/`TAVILY_API_KEY`:

```
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_PROJECT=it-help-desk-agent-eval
LANGSMITH_API_KEY=ls__...
```

- `LANGSMITH_API_KEY` — free tier at <https://smith.langchain.com>. Optional: without
  a valid key, the agent and evaluation still run correctly, but you'll see a
  `LangSmithAuthError`/401 warning in the console because traces can't upload.

Run it:

```powershell
cd code/3-agent-evaluation
python evaluate_rag_agent.py
```

This re-imports `code/2-agentic-rag/rag_agent.py` (same ingestion cost as starting
`langgraph dev`), so it needs a valid `NVIDIA_API_KEY` just to start. Output: a console
summary (per-question scores, judge calibration sample, category breakdown,
low-scoring flags, citation rate, improvement recommendations) plus two files under
`data/evaluation/`: `rag_agent_results.csv` (per-question detail) and
`rag_agent_summary.json` (aggregate stats). Both are gitignored — generated, not
source.

Intentionally out of scope: evaluating a "report agent" (upstream's Module 1, never
built in this repo) and synthetic test-case generation via NeMo Data Designer (the
fixed `data/evaluation/rag_agent_test_cases.json` is used instead).

Tests: `pytest code/3-agent-evaluation/tests/ -v` (the one `integration`-marked test
calls the live judge model and skips without `NVIDIA_API_KEY`).

## Relationship to upstream

Faithful reproduction of
[`code/2-agentic-rag`](https://github.com/brevdev/workshop-build-an-agent/tree/main/code/2-agentic-rag)
from the brevdev Build-An-Agent workshop. `rag_agent.py` differs from the upstream
answer key by exactly one line — `loader_kwargs={"encoding": "utf-8"}` on the
`DirectoryLoader`, required because Windows defaults `TextLoader` to cp1252, which
silently corrupts the non-ASCII characters in 10 of the 12 knowledge base documents.

`code/3-agent-evaluation/evaluation_framework.py` is a verbatim, 0-hunk download of
upstream's `evaluation_framework.answers.py`. `code/3-agent-evaluation/evaluate_rag_agent.py`
is an original conversion of upstream's `evaluate_rag_agent.answers.ipynb` notebook
into a plain script — it is **not** a verbatim port, and isn't held to the one-hunk
rule (see `CLAUDE.md`).

See `docs/superpowers/specs/` for Module 2's design and the full deviation list.

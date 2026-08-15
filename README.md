# IT Help Desk Agent with RAG

A LangGraph ReAct agent that answers IT help desk questions from a retrieval-augmented
knowledge base, searches the web through MCP, and loads skills on demand. Faithful
reproduction of Module 2 of the [brevdev Build-An-Agent workshop](https://github.com/brevdev/workshop-build-an-agent).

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

## Relationship to upstream

Faithful reproduction of
[`code/2-agentic-rag`](https://github.com/brevdev/workshop-build-an-agent/tree/main/code/2-agentic-rag)
from the brevdev Build-An-Agent workshop. `rag_agent.py` differs from the upstream
answer key by exactly one line — `loader_kwargs={"encoding": "utf-8"}` on the
`DirectoryLoader`, required because Windows defaults `TextLoader` to cp1252, which
silently corrupts the non-ASCII characters in 10 of the 12 knowledge base documents.
See `docs/superpowers/specs/` for the design and the full deviation list.

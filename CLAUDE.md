# CLAUDE.md

## What this project is

A faithful reproduction of Module 2 of the [brevdev Build-An-Agent workshop](https://github.com/brevdev/workshop-build-an-agent/tree/main/code/2-agentic-rag): a LangGraph ReAct agent for IT help desk questions, combining knowledge base RAG, web search over MCP, and on-demand skill loading.

**Fidelity to upstream is the governing constraint, not a preference.** `code/2-agentic-rag/rag_agent.py` must differ from upstream's `rag_agent.answers.py` by exactly one hunk. Verify before and after touching it:

```bash
curl -fsS https://raw.githubusercontent.com/brevdev/workshop-build-an-agent/main/code/2-agentic-rag/rag_agent.answers.py \
  | diff - code/2-agentic-rag/rag_agent.py
```

Expected output, and nothing else:

```
53a54
>     loader_kwargs={"encoding": "utf-8"},
```

Four deviations from upstream are approved: the UTF-8 `loader_kwargs`, the trimmed `requirements.txt`, the added `tests/` directory, and the restyled `simple_client.py` (see below). **A fifth deviation is a spec change requiring the user's approval — never a judgment call.** When something doesn't work, prefer fixing the environment (add a dependency, pin a version) over editing a reference file. Source files are downloaded verbatim rather than retyped; if an upstream URL 404s, stop and report rather than reconstructing from memory.

**`simple_client.py` is intentionally no longer verbatim.** The user requested a custom editorial look, so the presentation layer (CSS, agent-trace rendering, Spanish copy, view switch) diverges from the workshop's default chat UI. The transport layer is unchanged — same `langgraph_sdk` client, thread handling, and `runs.stream` loop — so the divergence is cosmetic and does not affect agent behavior. `rag_agent.py` remains under the strict one-hunk rule above; that constraint is unaffected.

Design rationale and the full deviation list live in `docs/superpowers/specs/`; the task-by-task build sits in `docs/superpowers/plans/`.

## Commands

```powershell
# Tests
.\.venv\Scripts\python.exe -m pytest code/2-agentic-rag/tests/ -v              # all
.\.venv\Scripts\python.exe -m pytest code/2-agentic-rag/tests/ -m "not integration"  # no keys/network
.\.venv\Scripts\python.exe -m pytest code/2-agentic-rag/tests/test_smoke.py::test_retriever_ranks_password_doc_first -v  # single test

# Run (two terminals, both from code/2-agentic-rag/)
langgraph dev --allow-blocking   # agent server on 127.0.0.1:2024
streamlit run simple_client.py   # chat UI on 8501
uvicorn mcp_server:app --port 8000   # optional: local SSE MCP variant

# Module 3: agent evaluation (from code/3-agent-evaluation/)
python evaluate_rag_agent.py
.\.venv\Scripts\python.exe -m pytest code/3-agent-evaluation/tests/ -v
```

## Architecture

**Layout is load-bearing.** `rag_agent.py` resolves its data with `Path(__file__).parent.parent.parent`, so the agent must sit exactly three levels below the project root, with `data/it-knowledge-base/` and `skills/` at that root. Moving files breaks the reference code silently. `langgraph.json` likewise points at `../../secrets.env`.

**Ingestion runs at import time, not on first request.** Importing `rag_agent` loads 12 markdown docs, splits them (800/120), embeds them via NVIDIA, and builds an in-memory FAISS index. There is no on-disk cache — every `langgraph dev` start re-embeds. Two consequences: any test that imports `rag_agent` makes live API calls and needs a key, and the module cannot be imported for cheap unit testing. This is why the suite is split into `test_offline.py` (never imports the agent) and `test_smoke.py` (imports once, marked `integration`).

**Retrieval is two-stage:** FAISS similarity `k=6`, then `NVIDIARerank` via a `ContextualCompressionRetriever`. The reranker is the point of the module — don't simplify it away.

**Four tools** feed `create_react_agent`: the KB retriever, an async `web_search` that opens a `MultiServerMCPClient` session against Tavily's hosted MCP through `npx -y mcp-remote`, plus `get_skill` and `list_available_skills` reading `skills/*/SKILL.md`. The system prompt requires `[KB]` and `[Web]` citations, and tests assert on them.

**Keys flow through `langgraph dev`,** which loads `secrets.env` (per `langgraph.json`) before importing the agent — that ordering is what lets the module-level `MCP_CONFIG` read `TAVILY_API_KEY`. Tests don't go through that path, so `tests/conftest.py` parses `secrets.env` itself. The Streamlit client needs no keys; it only talks to the LangGraph server.

Module 3 (agent evaluation) has its own fidelity rules and traps — see `code/3-agent-evaluation/CLAUDE.md`.

## Environment traps

These cost real debugging time; all are already handled in `requirements.txt`:

- **`mcp` must stay below 2.0.** `langchain_mcp_adapters` declares an unbounded `mcp>=1.9.2`, but mcp 2.0.0 removed `RequestContext` from `mcp.shared.context` and breaks the import. No adapter release supports mcp 2.x.
- **`tqdm` is required** because the reference sets `show_progress=True` on `DirectoryLoader`. Without it, ingestion raises `ImportError` at import.
- **UTF-8 must be forced on the loader.** The system locale here is cp1252, which does *not* raise on these files — it silently mojibakes the `→`, `–`, and box-drawing characters in 10 of the 12 docs, corrupting the text that reaches the embeddings. That is the single approved edit to `rag_agent.py`, and `test_directory_loader_preserves_unicode` guards it.
- **`get_available_models()` does not authenticate.** It reads the public catalog and returns results even with an invalid key, so it cannot verify credentials. A real credential check requires an actual embed/chat call; a bad key surfaces as `[403] Forbidden Authorization failed`.
- **`langgraph dev` needs `--allow-blocking` for web search.** The dev server runs blocking-call detection over the event loop, and the MCP stdio transport that spawns `npx mcp-remote` trips it. Without the flag the KB and skills tools work while `web_search` alone fails with a blocking-call error — which reads like a Tavily problem and isn't one. The same tool passes in pytest, where no such detection is active.
- **The `[KB]` citation smoke test is genuinely flaky.** `test_agent_answers_from_knowledge_base_with_citation` asserts the model emits the `[KB]` marker its system prompt asks for; the model sometimes answers correctly from the retrieved context without including it. The deterministic half — that `company_llc_it_knowledge_base` was actually called — is stable across runs. A single failure here is not a regression signal; re-run once before investigating.

## Windows shell notes

- In PowerShell, `curl` is an alias for `Invoke-WebRequest` — use the Bash tool for downloads, or `curl.exe`.
- PowerShell 5.1 has no `&&`; use `;` or `if ($?) { }`.
- Passing multi-line code to `python -c` through PowerShell strips quotes and corrupts the source. Write a script file and run it instead.
- **`Start-Job` does not survive the tool call that launched it.** Its child process is tied to that PowerShell session; when the invocation returns, the job dies with it — `langgraph dev` or `streamlit` started this way vanishes before the next command can reach it. To run either server in the background for real (e.g. to drive it from a second command, or leave it up for the user), use `Start-Process` with `-RedirectStandardOutput`/`-RedirectStandardError` to log files instead; it detaches properly and keeps running after the tool call ends.

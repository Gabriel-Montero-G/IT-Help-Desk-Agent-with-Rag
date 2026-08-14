# Agentic RAG IT Help Desk Agent — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reproduce the brevdev workshop's Module 2 solution on this machine — a LangGraph ReAct agent that answers IT help desk questions from a NeMo Retriever RAG pipeline, searches the web through MCP, and loads skills on demand.

**Architecture:** Mirror the upstream repo layout exactly so `rag_agent.py` needs no path edits (it resolves data via `Path(__file__).parent.parent.parent`). Source files are downloaded verbatim from upstream rather than retyped, then a single justified edit is applied. A LangGraph dev server hosts the agent; a Streamlit client talks to it over HTTP.

**Tech Stack:** Python 3.13, LangGraph, LangChain, FAISS, NVIDIA NIM (chat + embeddings + rerank), Tavily over MCP, Streamlit, pytest.

**Spec:** `docs/superpowers/specs/2026-08-14-agentic-rag-it-helpdesk-design.md`

## Context

The project directory is empty apart from the committed spec and `.gitignore`. This plan builds the whole thing from nothing. Fidelity to the upstream answer key is the priority — Module 3 of the workshop imports this agent by path, so both layout and file contents need to match.

## Global Constraints

- **Provider is NVIDIA NIM only.** No OpenRouter, no OpenAI. Requires `NVIDIA_API_KEY`; web search requires `TAVILY_API_KEY`.
- **Model IDs, exact:** `nvidia/nemotron-3-super-120b-a12b`, `nvidia/llama-nemotron-embed-1b-v2`, `nvidia/llama-nemotron-rerank-1b-v2`.
- **Retrieval parameters, exact:** `chunk_size=800`, `chunk_overlap=120`, FAISS `k=6`, `temperature=0.6`, `max_tokens=4096`.
- **Exactly three deviations from the answer key are permitted:** the UTF-8 `loader_kwargs`, the trimmed `requirements.txt`, and the added `tests/` directory. Any other diff against upstream is a defect.
- **Shell:** PowerShell 5.1 for Python/venv work — no `&&`, use `;` or `if ($?)`. Use the Bash tool for `curl` downloads; in PowerShell `curl` is an alias for `Invoke-WebRequest`, so a bare `curl -o` there will silently misbehave.
- **`secrets.env` is never committed.** It is already in `.gitignore`.
- Upstream base URL used throughout: `https://raw.githubusercontent.com/brevdev/workshop-build-an-agent/main`

## Model Selection

**Execute tasks on Sonnet 5 (`model: sonnet`); orchestrate and review between tasks on Opus 5.**

Every step here is prescriptive — download this URL to that path, write this exact
test file, run this command, expect this output. The design judgment was spent writing
the spec, so execution needs precision rather than invention, and Sonnet 5 delivers
that faster and cheaper than Opus. The plan being this specific is what makes the
cheaper executor safe.

Escalate the task to Opus 5 if any of these three gates trips, rather than reasoning
around it:

| Gate | Location | Stop condition |
|---|---|---|
| Upstream diff | Task 3, Step 6 | Any hunk beyond the single `loader_kwargs` line |
| Model availability | Task 3, Step 7 | Rerank (or any) model ID reports `False` |
| Citation assertion | Task 3, Step 2 | `[KB]` missing after one clean re-run |

Each of these is a spec-level question wearing an implementation-level disguise; the
correct response is to report, not to substitute a model, loosen an assertion, or
accept an unexplained diff.

Do not use Haiku 4.5 for these tasks. The work involves multi-file edits, PowerShell
versus bash shell differences, and byte-exact fidelity checks — more precision than
its cost advantage justifies across five tasks.

## File Structure

| File | Responsibility |
|---|---|
| `requirements.txt` | Module-2 dependency subset |
| `README.md` | Key acquisition, install, run instructions |
| `code/2-agentic-rag/rag_agent.py` | The agent: ingestion, retriever, 4 tools, ReAct assembly |
| `code/2-agentic-rag/langgraph.json` | Graph registration + env file location |
| `code/2-agentic-rag/simple_client.py` | Streamlit chat UI |
| `code/2-agentic-rag/mcp_server.py` | Local Tavily SSE server (alternative transport) |
| `code/2-agentic-rag/tests/conftest.py` | Loads `secrets.env`, registers `integration` marker, fixes `sys.path` |
| `code/2-agentic-rag/tests/test_offline.py` | No keys, no network: imports, corpus, skills, chunking, config |
| `code/2-agentic-rag/tests/test_smoke.py` | Live-key integration: retriever ranking, agent tool use, web search |
| `data/it-knowledge-base/*.md` | 12 knowledge base documents, verbatim |
| `skills/*/SKILL.md` | 2 skills, verbatim |

---

### Task 1: Environment scaffold and dependencies

**Files:**
- Create: `requirements.txt`
- Create: `code/2-agentic-rag/tests/conftest.py`
- Test: `code/2-agentic-rag/tests/test_offline.py`

**Interfaces:**
- Consumes: nothing (first task)
- Produces: an activated `.venv` with all dependencies; `conftest.py` exporting `ROOT` (the project root `Path`) and loading `secrets.env` into `os.environ`; `test_offline.py` as the file later tasks append to.

- [ ] **Step 1: Create the directory skeleton**

```bash
mkdir -p code/2-agentic-rag/tests data/it-knowledge-base skills
```

- [ ] **Step 2: Write `requirements.txt`**

Upstream pins are preserved where they exist. `langchain-community` is added explicitly because `rag_agent.py` imports `DirectoryLoader`, `TextLoader`, and `FAISS` from it while upstream only receives it transitively.

```
langchain>1,<2
langchain-classic>=1.0.0
langchain-community
langchain-nvidia-ai-endpoints>1,<2
langchain_mcp_adapters~=0.2.1
langgraph>1,<2
langgraph-cli[inmem]
faiss-cpu~=1.12.0
streamlit~=1.49.1
tavily-python~=0.7.19
uvicorn
pytest
```

- [ ] **Step 3: Create and populate the virtualenv**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Expected: completes without building anything from source. Every pin was verified to have a `cp313` Windows wheel, including `faiss_cpu-1.12.0-cp313-cp313-win_amd64.whl`. If pip starts compiling C code, stop and investigate rather than waiting it out.

- [ ] **Step 4: Write `code/2-agentic-rag/tests/conftest.py`**

```python
"""Shared test setup: secrets loading, import path, markers."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = Path(__file__).resolve().parents[1]

# Let tests do `import rag_agent` without installing the module.
sys.path.insert(0, str(MODULE_DIR))


def _load_secrets() -> None:
    """Load secrets.env the way `langgraph dev` would, without a new dependency."""
    env_file = ROOT / "secrets.env"
    if not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_secrets()


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "integration: requires live API keys and network access"
    )
```

- [ ] **Step 5: Write the failing test — `code/2-agentic-rag/tests/test_offline.py`**

```python
"""Offline checks. No API keys, no network, no import of rag_agent."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "it-knowledge-base"
SKILLS_DIR = ROOT / "skills"
MODULE_DIR = Path(__file__).resolve().parents[1]


def test_retrieval_stack_imports():
    import faiss  # noqa: F401
    from langchain_community.document_loaders import DirectoryLoader, TextLoader  # noqa: F401
    from langchain_community.vectorstores import FAISS  # noqa: F401
    from langchain_classic.retrievers import ContextualCompressionRetriever  # noqa: F401
    from langchain_classic.text_splitter import RecursiveCharacterTextSplitter  # noqa: F401
    from langchain_classic.tools.retriever import create_retriever_tool  # noqa: F401


def test_nvidia_and_agent_stack_imports():
    from langchain_nvidia_ai_endpoints import (  # noqa: F401
        ChatNVIDIA,
        NVIDIAEmbeddings,
        NVIDIARerank,
    )
    from langchain_core.tools import tool  # noqa: F401
    from langgraph.prebuilt import create_react_agent  # noqa: F401


def test_mcp_and_client_stack_imports():
    from langchain_mcp_adapters.client import MultiServerMCPClient  # noqa: F401
    import streamlit  # noqa: F401
    from langgraph_sdk import get_sync_client  # noqa: F401
```

- [ ] **Step 6: Run the tests**

```powershell
pytest code/2-agentic-rag/tests/test_offline.py -v
```

Expected: 3 passed. These pass immediately if step 3 succeeded — they exist to make a broken install fail loudly and specifically, at the exact import line, rather than inside a LangGraph server stack trace later.

- [ ] **Step 7: Write the README skeleton**

Create `README.md` with a title, one-paragraph description, and a `## Setup` section containing the venv and pip commands from step 3. The rest is filled in by Task 5.

```markdown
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
```

- [ ] **Step 8: Commit**

```bash
git add requirements.txt README.md code/2-agentic-rag/tests/
git commit -m "chore: scaffold project and pin module-2 dependencies"
```

---

### Task 2: Knowledge base and skills corpus

**Files:**
- Create: `data/it-knowledge-base/*.md` (12 files)
- Create: `skills/code_review/SKILL.md`, `skills/technical_writing/SKILL.md`
- Modify: `code/2-agentic-rag/tests/test_offline.py` (append)

**Interfaces:**
- Consumes: `DATA_DIR`, `SKILLS_DIR` from `test_offline.py` (Task 1)
- Produces: the corpus that Task 3's ingestion reads; `EXPECTED_DOCS` (list of 12 filenames) in `test_offline.py`

- [ ] **Step 1: Write the failing tests — append to `code/2-agentic-rag/tests/test_offline.py`**

The encoding test is the guard on deviation #1. It matters because cp1252 does **not** raise on these files — it silently decodes `→` into mojibake, which would flow into the embeddings unnoticed. So the assertion is that arrows survive loading through the real `DirectoryLoader`, not merely that decoding doesn't crash.

```python
import pytest

EXPECTED_DOCS = [
    "email-distribution-lists.md",
    "hardware-refresh.md",
    "help-and-support.md",
    "hpc-cluster-access.md",
    "reset-password.md",
    "security-incident-reporting.md",
    "software-installation.md",
    "source-control-management.md",
    "update-pii.md",
    "virtual-desktop-request.md",
    "vpn.md",
    "wifi-access.md",
]

# Documents verified to contain non-ASCII characters upstream (arrows, en dashes,
# box-drawing). These are what a cp1252 default would corrupt.
DOCS_WITH_NON_ASCII = [
    "email-distribution-lists.md",
    "hardware-refresh.md",
    "help-and-support.md",
    "security-incident-reporting.md",
    "software-installation.md",
    "source-control-management.md",
    "update-pii.md",
    "virtual-desktop-request.md",
    "vpn.md",
    "wifi-access.md",
]


def test_all_knowledge_base_docs_present():
    actual = sorted(p.name for p in DATA_DIR.glob("*.md"))
    assert actual == sorted(EXPECTED_DOCS)


@pytest.mark.parametrize("name", DOCS_WITH_NON_ASCII)
def test_non_ascii_characters_survive_utf8_read(name):
    text = (DATA_DIR / name).read_text(encoding="utf-8")
    assert any(ord(c) > 127 for c in text)
    assert "â" not in text, "mojibake: file was written through a cp1252 round-trip"


def test_directory_loader_preserves_unicode():
    """Guards deviation #1: without loader_kwargs, TextLoader uses the cp1252 locale."""
    from langchain_community.document_loaders import DirectoryLoader, TextLoader

    loader = DirectoryLoader(
        DATA_DIR,
        glob="**/*",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=False,
    )
    docs = loader.load()
    assert len(docs) == len(EXPECTED_DOCS)
    corpus = "\n".join(d.page_content for d in docs)
    assert "→" in corpus, "arrow characters lost — encoding kwarg missing?"
    assert "â†" not in corpus, "mojibake — TextLoader fell back to the system locale"


def test_skills_are_well_formed():
    skill_dirs = sorted(d.name for d in SKILLS_DIR.iterdir() if d.is_dir())
    assert skill_dirs == ["code_review", "technical_writing"]
    for name in skill_dirs:
        skill_md = SKILLS_DIR / name / "SKILL.md"
        assert skill_md.is_file()
        assert skill_md.read_text(encoding="utf-8").strip()


def test_corpus_chunks_within_configured_size():
    from langchain_classic.text_splitter import RecursiveCharacterTextSplitter

    texts = [p.read_text(encoding="utf-8") for p in sorted(DATA_DIR.glob("*.md"))]
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.create_documents(texts)
    assert len(chunks) >= len(EXPECTED_DOCS)
    oversized = [c for c in chunks if len(c.page_content) > 800]
    assert not oversized, f"{len(oversized)} chunks exceed chunk_size=800"
```

- [ ] **Step 2: Run the tests to verify they fail**

```powershell
pytest code/2-agentic-rag/tests/test_offline.py -v
```

Expected: FAIL — `test_all_knowledge_base_docs_present` gets `[]`, and the loader/skills tests error on missing directories.

- [ ] **Step 3: Download the corpus verbatim (Bash tool, not PowerShell)**

```bash
BASE=https://raw.githubusercontent.com/brevdev/workshop-build-an-agent/main
mkdir -p data/it-knowledge-base skills/code_review skills/technical_writing
for f in email-distribution-lists hardware-refresh help-and-support hpc-cluster-access \
         reset-password security-incident-reporting software-installation \
         source-control-management update-pii virtual-desktop-request vpn wifi-access; do
  curl -fsS -o "data/it-knowledge-base/$f.md" "$BASE/data/it-knowledge-base/$f.md"
done
curl -fsS -o skills/code_review/SKILL.md "$BASE/skills/code_review/SKILL.md"
curl -fsS -o skills/technical_writing/SKILL.md "$BASE/skills/technical_writing/SKILL.md"
ls data/it-knowledge-base | wc -l   # expect 12
```

- [ ] **Step 4: Run the tests to verify they pass**

```powershell
pytest code/2-agentic-rag/tests/test_offline.py -v
```

Expected: all pass, including 10 parametrized encoding cases.

- [ ] **Step 5: Commit**

```bash
git add data/ skills/ code/2-agentic-rag/tests/test_offline.py
git commit -m "feat: add IT knowledge base corpus and skills with encoding guards"
```

---

### Task 3: The agent

**Files:**
- Create: `code/2-agentic-rag/rag_agent.py`
- Create: `code/2-agentic-rag/langgraph.json`
- Create: `code/2-agentic-rag/tests/test_smoke.py`
- Modify: `code/2-agentic-rag/tests/test_offline.py` (append config test)

**Interfaces:**
- Consumes: the corpus from Task 2; `conftest.py`'s `sys.path` insertion and secrets loading from Task 1
- Produces: module `rag_agent` exposing `RETRIEVER` (a `ContextualCompressionRetriever`), `RETRIEVER_TOOL`, `web_search` (async tool), `get_skill`, `list_available_skills`, and `AGENT` (the compiled ReAct graph); `langgraph.json` registering `rag_agent` → `./rag_agent.py:AGENT`

**Prerequisite:** `secrets.env` must exist at the project root before step 5:

```
NVIDIA_API_KEY=nvapi-...
TAVILY_API_KEY=tvly-...
```

- [ ] **Step 1: Write the failing config test — append to `code/2-agentic-rag/tests/test_offline.py`**

```python
def test_langgraph_config_paths_resolve():
    import json

    config = json.loads((MODULE_DIR / "langgraph.json").read_text(encoding="utf-8"))
    assert config["graphs"] == {"rag_agent": "./rag_agent.py:AGENT"}

    graph_file, _, attribute = config["graphs"]["rag_agent"].partition(":")
    assert (MODULE_DIR / graph_file).resolve().is_file()
    assert attribute == "AGENT"
    assert (MODULE_DIR / config["env"]).resolve() == (ROOT / "secrets.env")
```

`ROOT` and `MODULE_DIR` are already defined at the top of `test_offline.py` from Task 1 — do not redefine them.

- [ ] **Step 2: Write the failing smoke tests — `code/2-agentic-rag/tests/test_smoke.py`**

```python
"""Integration checks against live NVIDIA and Tavily endpoints.

Importing rag_agent triggers ingestion (one batch of embedding calls), so these
tests are slow on first use and skip entirely without keys.
"""

import asyncio
import os
import shutil

import pytest

pytestmark = pytest.mark.integration

requires_nvidia = pytest.mark.skipif(
    not os.environ.get("NVIDIA_API_KEY"), reason="NVIDIA_API_KEY not set"
)
requires_tavily = pytest.mark.skipif(
    not os.environ.get("TAVILY_API_KEY") or shutil.which("npx") is None,
    reason="TAVILY_API_KEY not set or npx unavailable",
)


@requires_nvidia
def test_retriever_ranks_password_doc_first():
    import rag_agent

    docs = rag_agent.RETRIEVER.invoke("I forgot my password")
    assert docs, "retriever returned nothing"
    assert "reset-password" in docs[0].metadata["source"]


@requires_nvidia
def test_agent_answers_from_knowledge_base_with_citation():
    import rag_agent

    result = rag_agent.AGENT.invoke(
        {"messages": [{"role": "user", "content": "How do I reset my Company LLC password?"}]}
    )
    messages = result["messages"]

    tool_names = [
        m.name for m in messages if m.__class__.__name__ == "ToolMessage"
    ]
    assert "company_llc_it_knowledge_base" in tool_names

    assert "[KB]" in messages[-1].content


@requires_nvidia
def test_skill_tools_expose_workshop_skills():
    import rag_agent

    names = rag_agent.list_available_skills.invoke({})
    assert sorted(names) == ["code_review", "technical_writing"]

    body = rag_agent.get_skill.invoke({"skill_name": "code_review"})
    assert "not found" not in body.lower()
    assert body.strip()


@requires_tavily
def test_web_search_returns_results():
    import rag_agent

    result = asyncio.run(rag_agent.web_search.ainvoke({"query": "NVIDIA NIM latest release"}))
    assert not result.startswith("Search failed"), result
    assert result != "No results found."
```

Note on `test_agent_answers_from_knowledge_base_with_citation`: the `[KB]` assertion depends on the model following its prompt, so it is not fully deterministic. If it fails, re-run once and inspect the actual answer before concluding anything is broken — a correct answer that skipped the citation marker is a prompt-adherence observation, not a reason to weaken the test.

- [ ] **Step 3: Run both test files to verify failure**

```powershell
pytest code/2-agentic-rag/tests/ -v
```

Expected: `test_langgraph_config_paths_resolve` fails on the missing `langgraph.json`; every smoke test errors on `import rag_agent` (module does not exist yet), or skips if keys are absent.

- [ ] **Step 4: Download the agent and config verbatim (Bash tool)**

The answer key becomes `rag_agent.py` — that is the filename `langgraph.json` points at.

```bash
BASE=https://raw.githubusercontent.com/brevdev/workshop-build-an-agent/main/code/2-agentic-rag
curl -fsS -o code/2-agentic-rag/rag_agent.py   "$BASE/rag_agent.answers.py"
curl -fsS -o code/2-agentic-rag/langgraph.json "$BASE/langgraph.json"
```

- [ ] **Step 5: Apply deviation #1 — the only edit to `rag_agent.py`**

Replace exactly this block:

```python
data_loader = DirectoryLoader(
    DATA_DIR,
    glob="**/*",
    loader_cls=TextLoader,
    show_progress=True,
)
```

with:

```python
data_loader = DirectoryLoader(
    DATA_DIR,
    glob="**/*",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},
    show_progress=True,
)
```

Nothing else in the file changes — not the `COMPLETE SOLUTION` docstring, not the commented-out PART 2B block.

- [ ] **Step 6: Confirm the diff against upstream is exactly one hunk**

```bash
curl -fsS https://raw.githubusercontent.com/brevdev/workshop-build-an-agent/main/code/2-agentic-rag/rag_agent.answers.py \
  | diff - code/2-agentic-rag/rag_agent.py
```

Expected: a single added line, `>     loader_kwargs={"encoding": "utf-8"},`. Any other hunk violates a global constraint — revert and redo.

- [ ] **Step 7: Verify the three model IDs are live before spending time on failures**

```powershell
python -c "from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings, NVIDIARerank; print('chat:', 'nvidia/nemotron-3-super-120b-a12b' in [m.id for m in ChatNVIDIA().get_available_models()]); print('embed:', 'nvidia/llama-nemotron-embed-1b-v2' in [m.id for m in NVIDIAEmbeddings().get_available_models()]); print('rerank:', 'nvidia/llama-nemotron-rerank-1b-v2' in [m.id for m in NVIDIARerank().get_available_models()])"
```

Expected: three `True`. The chat and embedding IDs were confirmed against the public catalog during planning; the rerank ID was confirmed only by its model page returning 200, so this is the real check. If rerank reports `False`, stop and report the available rerank IDs rather than silently substituting one — swapping the model is a spec change.

- [ ] **Step 8: Run the tests to verify they pass**

```powershell
pytest code/2-agentic-rag/tests/ -v
```

Expected: offline tests pass fast; smoke tests pass after a pause of a few seconds for ingestion on the first import.

- [ ] **Step 9: Commit**

```bash
git add code/2-agentic-rag/rag_agent.py code/2-agentic-rag/langgraph.json code/2-agentic-rag/tests/
git commit -m "feat: add agentic RAG help desk agent with NeMo Retriever and MCP search"
```

---

### Task 4: Streamlit client and local MCP server

**Files:**
- Create: `code/2-agentic-rag/simple_client.py`
- Create: `code/2-agentic-rag/mcp_server.py`

**Interfaces:**
- Consumes: `langgraph.json` and `AGENT` from Task 3; the LangGraph server's HTTP API at `127.0.0.1:2024`
- Produces: a Streamlit app on `8501`; a Starlette SSE app exposing `tavily_search` on `8000` as an alternative transport

- [ ] **Step 1: Download both files verbatim (Bash tool)**

```bash
BASE=https://raw.githubusercontent.com/brevdev/workshop-build-an-agent/main/code/2-agentic-rag
curl -fsS -o code/2-agentic-rag/simple_client.py "$BASE/simple_client.py"
curl -fsS -o code/2-agentic-rag/mcp_server.py    "$BASE/mcp_server.py"
```

- [ ] **Step 2: Start the LangGraph server**

In terminal 1, from `code/2-agentic-rag/`:

```powershell
.\..\..\.venv\Scripts\Activate.ps1
langgraph dev
```

Expected: server listening on `http://127.0.0.1:2024`, with the ingestion progress bar appearing once during startup. If it exits on a missing key, `secrets.env` is not being found — check the `env` path in `langgraph.json` resolves to the project root.

- [ ] **Step 3: Start the Streamlit client**

In terminal 2, from `code/2-agentic-rag/`:

```powershell
.\..\..\.venv\Scripts\Activate.ps1
streamlit run simple_client.py
```

Expected: browser opens on `8501`; the sidebar assistant dropdown lists `rag_agent`. If it shows "the LangGraph API server is not reachable", terminal 1 is not up.

- [ ] **Step 4: Exercise all three capabilities through the UI**

Send these three messages and confirm each behaves as described:

1. `How do I reset my password?` — a `company_llc_it_knowledge_base` tool expander appears; the answer cites `[KB]`.
2. `What is the latest NVIDIA NIM announcement?` — a `web_search` expander appears; the answer cites `[Web]`. Allow 10–30 seconds on the first call while `npx -y mcp-remote` downloads the package.
3. `What skills do you have available?` — a `list_available_skills` expander appears listing `code_review` and `technical_writing`.

- [ ] **Step 5: Verify the alternative MCP transport starts**

In terminal 3, from `code/2-agentic-rag/`:

```powershell
.\..\..\.venv\Scripts\Activate.ps1
uvicorn mcp_server:app --port 8000
```

Expected: uvicorn reports listening on `8000`. This confirms the file runs; the agent stays on the remote transport, since the PART 2B client block remains commented out per the spec. Stop it afterward.

- [ ] **Step 6: Commit**

```bash
git add code/2-agentic-rag/simple_client.py code/2-agentic-rag/mcp_server.py
git commit -m "feat: add Streamlit client and local MCP SSE server"
```

---

### Task 5: Documentation and final verification

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: everything above
- Produces: the finished repository

- [ ] **Step 1: Complete `README.md`**

Extend the Task 1 skeleton with these sections, keeping the existing title and Setup section:

```markdown
## API keys

Create `secrets.env` in the project root (gitignored):

```
NVIDIA_API_KEY=nvapi-...
TAVILY_API_KEY=tvly-...
```

- `NVIDIA_API_KEY` — free at <https://build.nvidia.com>. Required: the chat model,
  embeddings, and reranker all run on NVIDIA-hosted NIM endpoints.
- `TAVILY_API_KEY` — free tier at <https://tavily.com>. Optional: without it the
  `web_search` tool returns an error string and the agent falls back to the knowledge base.

## Running

Two terminals, both from `code/2-agentic-rag/` with the venv activated:

```powershell
langgraph dev                  # terminal 1 — agent server on 127.0.0.1:2024
streamlit run simple_client.py # terminal 2 — chat UI on 8501
```

The first web search takes 10–30 seconds while `npx -y mcp-remote` downloads the MCP
bridge. Subsequent searches are fast.

The knowledge base is re-embedded on every server start; there is no on-disk index.
With 12 documents this costs a few seconds.

## Tests

```powershell
pytest code/2-agentic-rag/tests/ -v                      # everything
pytest code/2-agentic-rag/tests/test_offline.py -v       # no keys needed
pytest code/2-agentic-rag/tests/ -m "not integration"    # skip live API calls
```

## Relationship to upstream

Faithful reproduction of
[`code/2-agentic-rag`](https://github.com/brevdev/workshop-build-an-agent/tree/main/code/2-agentic-rag)
from the brevdev Build-An-Agent workshop. `rag_agent.py` differs from the upstream
answer key by exactly one line — `loader_kwargs={"encoding": "utf-8"}` on the
`DirectoryLoader`, required because Windows defaults `TextLoader` to cp1252, which
silently corrupts the non-ASCII characters in 10 of the 12 knowledge base documents.
See `docs/superpowers/specs/` for the design and the full deviation list.
```

- [ ] **Step 2: Run the full suite one final time**

```powershell
pytest code/2-agentic-rag/tests/ -v
```

Expected: all pass, no skips (both keys present).

- [ ] **Step 3: Confirm no secrets are tracked**

```bash
git status --short
git ls-files | grep -i secret || echo "clean: no secrets tracked"
```

Expected: `clean: no secrets tracked`, and `secrets.env` absent from `git status` output.

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "docs: document setup, running, and upstream deviations"
```

---

## Verification

End-to-end, from a clean checkout:

1. `pytest code/2-agentic-rag/tests/ -m "not integration" -v` — passes with no keys and no network.
2. With `secrets.env` populated: `pytest code/2-agentic-rag/tests/ -v` — all pass, including retriever ranking and live agent tool use.
3. `langgraph dev` plus `streamlit run simple_client.py`, then the three UI probes from Task 4 step 4 — knowledge base answer with `[KB]`, web answer with `[Web]`, skills listing.
4. `diff` of `rag_agent.py` against the upstream answer key shows exactly one added line.

## Notes for the executor

- Downloading source verbatim rather than retyping it is deliberate — fidelity to upstream is the point of this project, and a hand-copied 235-line file will drift.
- If any upstream URL 404s, upstream has restructured. Stop and report; do not reconstruct the file from memory.
- The spec's deviation list is exhaustive. If implementation seems to need a fourth deviation, that is a spec change and needs approval, not a judgment call.

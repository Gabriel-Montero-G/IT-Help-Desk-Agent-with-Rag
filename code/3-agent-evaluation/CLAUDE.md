# Module 3: Agent Evaluation

`code/3-agent-evaluation/` reproduces upstream's `code/3-agent-evaluation` module,
which scores the Module 2 agent with RAGAS metrics and LLM-as-a-judge techniques.
Upstream is notebook-driven and evaluates two agents (a RAG agent from Module 2 and a
"report agent" from Module 1); this repo only has Module 2, so only RAG-agent
evaluation was ported, as a plain script instead of notebooks. Synthetic dataset
generation (NeMo Data Designer) was also left out — evaluation runs against the fixed
`data/evaluation/rag_agent_test_cases.json`. These were explicit user scope decisions,
not omissions.

**This module has a different fidelity model than Module 2 — do not apply the
one-hunk rule here.** `evaluation_framework.py` is a verbatim, **0**-hunk download of
upstream's `evaluation_framework.answers.py` (stricter than `rag_agent.py`'s 1-hunk
allowance — this file does no file I/O of its own, so nothing forces an edit).
`evaluate_rag_agent.py` is an **original conversion** of upstream's
`evaluate_rag_agent.answers.ipynb` notebook into a script — there is no upstream `.py`
counterpart to diff it against, and it is not subject to any hunk-count rule.

`evaluate_rag_agent.py` is layout-coupled to Module 2 the same way Module 2 is
coupled to the repo root (see "Layout is load-bearing" in the root `CLAUDE.md`): it does
`sys.path.append(str(ROOT / "code" / "2-agentic-rag"))` then `import rag_agent`,
reusing `rag_agent.llm` and `rag_agent.RETRIEVER_TOOL` to build a retrieval-only eval
agent. Running it re-triggers Module 2's full ingestion, so it needs the same
`NVIDIA_API_KEY` Module 2 does.

`data/evaluation/rag_agent_test_cases.json` is tracked input (downloaded verbatim from
upstream). `rag_agent_results.csv` and `rag_agent_summary.json` in the same directory
are generated run output, gitignored, not source.

## Environment trap

- **`import ragas` fails without a stub, even though ragas is installed.** RAGAS ≤0.4.x hard-imports `langchain_community.chat_models.vertexai`, a path removed once `langchain-community` was split into standalone packages. `evaluate_rag_agent.py` registers a lightweight stub module in `sys.modules` for that path before importing ragas — remove it and `import ragas` raises `ModuleNotFoundError` for a package that's actually present.

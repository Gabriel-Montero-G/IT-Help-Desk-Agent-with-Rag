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

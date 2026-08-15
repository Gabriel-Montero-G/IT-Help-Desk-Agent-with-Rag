"""Offline checks. No API keys, no network, no import of rag_agent."""

from pathlib import Path

import pytest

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


def test_langgraph_config_paths_resolve():
    import json

    config = json.loads((MODULE_DIR / "langgraph.json").read_text(encoding="utf-8"))
    assert config["graphs"] == {"rag_agent": "./rag_agent.py:AGENT"}

    graph_file, _, attribute = config["graphs"]["rag_agent"].partition(":")
    assert (MODULE_DIR / graph_file).resolve().is_file()
    assert attribute == "AGENT"
    assert (MODULE_DIR / config["env"]).resolve() == (ROOT / "secrets.env")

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

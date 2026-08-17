"""Shared test setup: secrets loading, import path, markers."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = Path(__file__).resolve().parents[1]

# Let tests do `import evaluation_framework` / `import evaluate_rag_agent`
# without installing the module.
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

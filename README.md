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

# Agentic RAG

Environment setup for a production-grade agentic RAG system using LangChain, LangGraph, and LangSmith.

Application code is not included yet.

## Requirements

- Python 3.12 (3.11 is supported; 3.14 is not the default for this stack)
- [uv](https://docs.astral.sh/uv/)

## Setup

```powershell
cd c:\Users\BIT\agentic_rag
uv python install 3.12
uv sync
copy .env.example .env
```

Then edit `.env` and add your API keys.

Activate the virtual environment if you want a shell session:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or run commands through uv without activating:

```powershell
uv run python -c "import langchain, langgraph, langsmith; print('environment ok')"
```

## What this environment includes

- LangChain, LangGraph, LangSmith
- OpenAI integration
- Text splitters and Chroma
- MCP adapters for live sources
- FastAPI and Uvicorn
- pytest and Ruff for later development

## Next

Add application code after the environment is confirmed working.

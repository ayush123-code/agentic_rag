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

Create the LangSmith agent once in the AWS US workspace before sending traces:

1. Open [https://aws.smith.langchain.com](https://aws.smith.langchain.com)
2. Create or connect an agent with Agent ID `agentic-rag`
3. Use the `local` environment

LangGraph tracing is enabled by the environment variables in `.env`. Do not set `LANGSMITH_PROJECT` while `LANGSMITH_AGENT_ID` and `LANGSMITH_AGENT_ENVIRONMENT` are set.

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

## LangSmith tracing

Tracing destination:

- `LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com`
- `LANGSMITH_AGENT_ID=agentic-rag`
- `LANGSMITH_AGENT_ENVIRONMENT=local`

After the graph exists, run it with tracing enabled and inspect traces in LangSmith under agent `agentic-rag`, environment Local.

## Invoke the graph

After `.env` has `OPENAI_API_KEY`, run one question:

```powershell
uv run python -m agentic_rag "Summarize Project X" --user-id user-1 --thread-id thread-1
```

Reuse the same `--thread-id` to keep short-term memory for that conversation.

## Ingest documents into Chroma

The stable job-hunt corpus lives in `data/docs`. After `.env` has `OPENAI_API_KEY`, chunk, embed, and upsert those files:

```powershell
uv run python -m agentic_rag.ingest
```

This writes a cosine collection to `CHROMA_PERSIST_DIR` (default `./data/chroma`). Re-running ingest replaces chunks for each `doc_id`.

Workers that choose `vector_index` search this collection with the sub-question, then pass the matching chunks into the draft as evidence.

## MCP connections

Set the live source URLs and Google OAuth client in `.env`:

```powershell
GMAIL_MCP_URL=https://gmailmcp.googleapis.com/mcp/v1
CALENDAR_MCP_URL=https://calendarmcp.googleapis.com/mcp/v1
GOOGLE_CLIENT_ID=
GOOGLE_CLIENT_SECRET=
GOOGLE_OAUTH_REDIRECT_URI=http://localhost:8765/
```

In Google Cloud, add `http://localhost:8765/` as an authorized redirect URI on the OAuth client, enable the Gmail and Calendar MCP APIs, then sign in once:

```powershell
uv run python -m agentic_rag.google_oauth
```

When a worker chooses `gmail` or `calendar`, `retrieval_node` opens that MCP connection with the Google access token, calls the source search tool with the query and filters, and maps the returned messages or events to evidence. Live MCP results are not written into Chroma.

## Next

Add a durable checkpointer.

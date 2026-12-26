# Agentic RAG

A job-hunt assistant built with LangChain, LangGraph, and LangSmith. It answers questions from two kinds of evidence:

- **Stable profile documents** in Chroma: resume, skills, preferences, experience, and interview stories
- **Live Gmail and Calendar data** over MCP: recruiter email, sent applications, and scheduled events

The graph plans a question, routes each sub-question to one source, retrieves evidence, drafts an answer, and judges the result before accepting it.

## Architecture

```text
user question
    -> planner
    -> parallel workers
         -> choose source
         -> query planner (Gmail / Calendar only)
         -> retrieve evidence
         -> draft
    -> summarize
    -> judge
         -> accept, or retry by replan / refetch / regenerate
```

| Source | Used for | Storage |
| --- | --- | --- |
| `vector_index` | Skills, resume, preferences, experience | Chroma |
| `gmail` | Recruiter email and sent applications | Live MCP |
| `calendar` | Interviews, deadlines, and events | Live MCP |
| `general_knowledge` | Questions that need no retrieval | None |

Live Gmail and Calendar results are mapped to evidence for the current turn. They are not written into Chroma.

Workers that choose Gmail or Calendar go through `query_planner_llm`. That step reads the live MCP tool schemas and returns a structured tool name plus arguments, such as a Gmail search query or a Calendar time window.

## Requirements

- Python 3.12. Python 3.11 also works. Python 3.14 is outside the supported range for this stack.
- [uv](https://docs.astral.sh/uv/)
- An OpenAI API key
- A LangSmith API key, if tracing is enabled
- A Google Cloud OAuth client, if Gmail or Calendar should be queried

## Setup

```powershell
cd c:\Users\BIT\agentic_rag
uv python install 3.12
uv sync
copy .env.example .env
```

Fill in `.env`. Do not commit that file.

This project is not installed as a Python package (`package = false`). Set `PYTHONPATH` before running module commands:

```powershell
$env:PYTHONPATH = "src"
```

Activate the virtual environment only if you want a persistent shell session:

```powershell
.\.venv\Scripts\Activate.ps1
```

## Configuration

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | Chat model and embeddings |
| `LANGSMITH_TRACING` | Enable LangSmith tracing |
| `LANGSMITH_API_KEY` | LangSmith authentication |
| `LANGSMITH_ENDPOINT` | `https://aws.api.smith.langchain.com` |
| `LANGSMITH_AGENT_ID` | `agentic-rag` |
| `LANGSMITH_AGENT_ENVIRONMENT` | `local` |
| `GMAIL_MCP_URL` | `https://gmailmcp.googleapis.com/mcp/v1` |
| `CALENDAR_MCP_URL` | `https://calendarmcp.googleapis.com/mcp/v1` |
| `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` | Google OAuth client |
| `GOOGLE_OAUTH_REDIRECT_URI` | `http://localhost:8765/` |
| `GOOGLE_TOKEN_PATH` | `./data/google_token.json` |
| `CHROMA_PERSIST_DIR` | `./data/chroma` |
| `CHROMA_COLLECTION` | `job_hunt_docs` |
| `DOCS_DIR` | `./data/docs` |
| `EMBEDDING_MODEL` | `text-embedding-3-small` |

Do not set `LANGSMITH_PROJECT` while `LANGSMITH_AGENT_ID` and `LANGSMITH_AGENT_ENVIRONMENT` are set.

Create the LangSmith agent once in the AWS US workspace:

1. Open [https://aws.smith.langchain.com](https://aws.smith.langchain.com)
2. Create or connect an agent with Agent ID `agentic-rag`
3. Use the `local` environment

## Ingest the profile corpus

`data/docs` contains a fictional candidate profile for local demos. Ingest chunks those files, embeds them, and upserts them into Chroma:

```powershell
$env:PYTHONPATH = "src"
uv run python -m agentic_rag.ingest
```

The default collection is `job_hunt_docs` at `./data/chroma`. Re-running ingest replaces chunks for each `doc_id`.

The corpus README is skipped during ingest. Live email and calendar data do not belong in this directory.

## Connect Gmail and Calendar

1. In Google Cloud, enable the Gmail API, Gmail MCP API, Calendar API, and Calendar MCP API.
2. Create an OAuth client for user data, and select **Use this client for an AI-powered agent**.
3. Add `http://localhost:8765/` as an authorized redirect URI.
4. Put the client ID and secret in `.env`.
5. Sign in once:

```powershell
$env:PYTHONPATH = "src"
uv run python -m agentic_rag.google_oauth
```

The access token is cached at `GOOGLE_TOKEN_PATH`. Later MCP calls refresh that token when needed.

## Ask a question

```powershell
$env:PYTHONPATH = "src"
uv run python -m agentic_rag "What job applications did I send in the last two weeks?" --user-id user-1 --thread-id thread-1
```

The CLI prints JSON with `accepted`, `attempts`, `final_answer`, and `judge_result`. The process exits `0` when the judge accepts the answer.

Reuse the same `--thread-id` to keep short-term memory for that conversation. `--user-id` keys long-term memory facts. `--max-attempts` defaults to `2`.

Example questions:

```powershell
uv run python -m agentic_rag "What events do I have tomorrow?" --user-id user-1 --thread-id thread-1
uv run python -m agentic_rag "What backend skills are on the resume?" --user-id user-1 --thread-id thread-1
```

## Project layout

```text
src/agentic_rag/
  graph.py          Parent and worker LangGraph
  nodes.py          Planning, routing, retrieval, drafting, judging
  models.py         Structured Luna model calls
  ingest.py         Markdown ingest into Chroma
  retrieve.py       Vector search
  mcp.py            Gmail and Calendar MCP fetch
  google_oauth.py   Local Google sign-in
  memory.py         In-process long-term memory
  run.py            CLI
  eval.py           LangSmith evaluation runner
data/docs/          Stable profile corpus
evals/job_hunt.jsonl
tests/              Graph, ingest, retrieval, MCP, and eval tests
```

## Evaluation

The labeled set lives in `evals/job_hunt.jsonl`. It includes single-source questions and mixed questions that need more than one source.

Upload the dataset, then run the experiment when you are ready:

```powershell
$env:PYTHONPATH = "src"
uv run python -m agentic_rag.eval --upload
uv run python -m agentic_rag.eval --run
```

Code evaluators score source choice, tool choice, retrieval, fact recall, hallucinations, and citations. A separate structured LLM judge scores answer quality. Do not treat the in-graph judge as the evaluation score.

### Baseline results

Experiment `job-hunt-baseline-f13e56d9` ran all 12 examples with no runtime errors.

| Metric | Score |
| --- | --- |
| Source accuracy | 1.00 |
| Tool accuracy | 1.00 |
| Retrieval hit | 1.00 |
| No hallucination | 1.00 |
| Fact recall | 0.89 |
| Citation validity | 0.83 |
| LLM answer quality | 0.83 |
| Latency | p50 22s, p99 51s |

10 of 12 examples produced an accepted answer. Routing, tool choice, and retrieval passed on every example, including the mixed-source questions.

Two examples retrieved evidence but ended with no final answer after the 2-attempt judge cap:

- `multi-apps-and-skills`
- `gmail-recruiter-mail`

`gmail-sent-apps-14d` scored 0.67 on fact recall because the gold label expected `2026-12-21` and the answer used `Dec. 21, 2026`. The LLM judge still scored that answer 1.0.

The current baseline is strong on retrieval and weaker on rejected-answer handling. When the judge rejects the last attempt, the CLI and eval target currently have no `final_answer` to score.

## Development

```powershell
uv run pytest
uv run ruff check src tests
```

## Current limits

- The checkpointer and long-term memory are in-process. Restarting the CLI clears thread history and saved facts.
- FastAPI and Uvicorn are installed, but there is no HTTP API yet.
- Gmail and Calendar access is read-only.

## Next

Add a durable checkpointer.

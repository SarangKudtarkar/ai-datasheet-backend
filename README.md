# AI Datasheet: backend

An interactive datasheet for a two-stage op-amp. CatBoost models predict 17 performance parameters
from process corner, Vdd, temperature and `wd`, in place of running a simulation for each point.
A LangGraph agent answers plain-English questions by calling those models.

This is a prototype. Confirm a chosen design point in HSPICE before relying on it.

## Features
- REST API for single-point predictions and sweeps, with range validation
- Chat agent with three tools: `predict`, `sweep`, `search_notes`
- Human approval before predicting outside the trained ranges
- Search over notes in `knowledge/`: BM25, vector (Qdrant), hybrid or reranked, chosen by `RETRIEVER`
- Pattern-based input guard, demo roles and a JSON request log
- Docker, Compose and GitHub Actions
- Evaluation sets for note search and the agent, and a script that loads the request log into SQLite

## Setup
Requires Python 3.10 to 3.12.

1. Put the model files (`.pkl` and `.txt`) directly in `models/`. They are not stored in Git.
2. Create a `.env` file (never commit it):

       GROQ_API_KEY=your_key

3. Install and run:

       python3 -m venv ~/venvs/datasheet
       source ~/venvs/datasheet/bin/activate
       pip install -r requirements.txt
       uvicorn app.main:app --port 5000

API documentation: http://127.0.0.1:5000/docs

## Run with Docker
Runs the backend and the UI. Needs `.env`, `models/` and a copy of the frontend repo.

    UI_DIR=$HOME/ai-datasheet-ui docker compose up --build

Open http://localhost:4200.

## Settings
| Variable | Purpose | Default |
|---|---|---|
| `GROQ_API_KEY` | LLM access | none |
| `LLM_MODEL` | Any LiteLLM model name (set that provider's key too) | `groq/openai/gpt-oss-120b` |
| `RETRIEVER` | `bm25`, `vector`, `hybrid` or `rerank` (the last three download models on first use) | `bm25` |
| `MODEL_DIR` | Location of the model files | `models/` |
| `CORS_ORIGINS` | Allowed browser origins | `http://localhost:4200` |
| `API_KEYS` | `key:designer,key:viewer` | none |
| `DEFAULT_ROLE` | Role when no key is sent | `designer` |
| `REQUEST_LOG` | Request log file | `logs/requests.jsonl` |

## API
| Method and path | Purpose |
|---|---|
| `GET /health` | Status and model count |
| `GET /v1/metadata` | Input ranges and output units |
| `POST /v1/predict` | All outputs at one point |
| `POST /v1/sweep` | Vary Vdd, temperature or wd |
| `POST /v1/chat` | Ask a question |
| `POST /v1/chat/approve` | Approve or cancel an out-of-range run |
| `POST /predict` | Old response format (deprecated) |

Trained ranges: Vdd 1.62 to 1.98 V, temperature -40 to 125 °C, wd 2 to 14, corners tt, ss, ff, sf, fs.

## Layout
    app/main.py        app setup and prediction routes
    app/predictor.py   loads the scaler and models
    app/agent.py       LangGraph agent and tools
    app/chat.py        chat and approval routes
    app/rag.py         BM25 search over knowledge/
    app/retrieval.py   vector, hybrid and rerank search
    app/guard.py       input checks
    app/auth.py        demo roles
    app/tracing.py     request log
    eval/              note-search and agent evaluations
    analytics/         request log to SQLite and queries

## Tests
    python -m pytest -q

The agent tests use a scripted stand-in for the LLM. Without real model files, small stand-in
models are built and the two value checks are skipped.

## Measured results
Measured on my machine unless stated. Nothing here is checked against HSPICE.

**Note search** (20 questions; run `python -m eval.retrieval_eval`)

| Mode | hit@1 | hit@3 | MRR |
|---|---|---|---|
| BM25 | 0.60 | 0.70 | 0.65 |
| Vector | 0.60 | 0.85 | 0.69 |
| Hybrid (RRF) | 0.60 | 0.85 | 0.69 |
| Hybrid + rerank | 0.85 | 0.90 | 0.88 |

**Agent evaluation** (30 cases; run `python -m eval.agent_eval`): baseline 26 of 29 scored cases fully passed, 1 errored, 41,918 tokens. 

**Request log** (`python analytics/logs_to_sql.py`): only 6 requests so far, so this is a smoke test, not a result. 3 of 6 were blocked before any model call.

**Prediction speed**: about 13 ms per prediction (measured in a development sandbox).

## Limitations
- One circuit only. Accuracy against HSPICE is not documented here.
- The guard matches word patterns and can be bypassed.
- Roles are a demo, not authentication: requests without a key get the default role.
- Chat history is held in memory and lost on restart.
- Chat questions and model results are sent to the LLM provider.
- The note set is small and the search tests use only 20 questions.
- The check that chat numbers come from the models is a heuristic.

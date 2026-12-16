# SmartTriage AI — AI copilot for customer support

A full-stack AI engineering reference implementation demonstrating how to combine **Pydantic Structured Outputs**, **LLM Tool Calling**, **Direct ChromaDB RAG**, a **Multi-Agent Ensemble**, **FastAPI (REST + SSE streaming)**, an **Angular Signals UI**, and **Modal Serverless GPU hosting with Ollama (`llama3.2:latest`)** into a single deployable application.

---

## 1. System Architecture & Data Flow

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                     Modal Serverless T4 GPU Container                        │
│                     (Single URL: https://<workspace>--smart-triage.modal.run) │
│                                                                              │
│  ┌─────────────────────────┐       POST /api/triage/stream (SSE)             │
│  │  Angular 19+ Static UI  │ ───────────────────────────────────────┐        │
│  │  (/frontend_dist at /)  │ ◄────────────────────────────────────┐ │        │
│  └─────────────────────────┘       Live Logs + TriageResult JSON  │ │        │
│                                                                   │ ▼        │
│  ┌────────────────────────────────────────────────────────────────────────┐  │
│  │                        FastAPI Backend (backend/main.py)               │  │
│  └────────────────────────────────────────────────────────────────────────┘  │
│                                       │                                      │
│                                       ▼                                      │
│  ┌────────────────────────────────────────────────────────────────────────┐  │
│  │                  Multi-Agent Orchestrator (backend/agents.py)          │  │
│  │                                                                        │  │
│  │  [1. Intake Parser] ──► TicketIntake (Pydantic Structured Output)      │  │
│  │          │                                                             │  │
│  │          ├──► [2. Tool Agent] ──► get_order_status + get_customer_tier │  │
│  │          │                                                             │  │
│  │          └──► [3. RAG Specialist] ──► ChromaDB (/vol/chroma_db)        │  │
│  │                       │                                                │  │
│  │                       ▼                                                │  │
│  │  [4. Ensemble Decision Engine]                                         │  │
│  │       ├── Judge A (Urgency & Churn)  ──► SentimentAssessment           │  │
│  │       ├── Judge B (Policy Compliance) ──► PolicyAssessment             │  │
│  │       └── Aggregator: 0.4 * urgency + 0.6 * compliance ──► Routing     │  │
│  │                       │                                                │  │
│  │                       ▼                                                │  │
│  │  [5. Response Drafter] ──► Grounded Customer Email Reply               │  │
│  └────────────────────────────────────────────────────────────────────────┘  │
│                                       │                                      │
│                                       ▼ OpenAI-Compatible API (:11434/v1)    │
│  ┌────────────────────────────────────────────────────────────────────────┐  │
│  │          Local Ollama Daemon + llama3.2:latest (/vol/ollama)           │  │
│  └────────────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Core Engineering Pillars

1. **Structured Outputs (`backend/schemas.py`)**: Enforces strict JSON schemas (`TicketIntake`, `ToolResults`, `SentimentAssessment`, `PolicyAssessment`, `TriageResult`) via Pydantic `BaseModel` and `client.beta.chat.completions.parse(...)`.
2. **Autonomous Tool Calling (`backend/tools.py`)**: Exposes Python functions via OpenAI JSON `TOOLS_SCHEMA` so the LLM dynamically chains `get_order_status(order_id)` into `get_customer_tier(customer_id)`.
3. **Direct Vector RAG (`backend/rag.py`)**: Uses `chromadb.PersistentClient` directly (no wrapper frameworks) to embed and query company return/SLA rules (`data/policies.json`) via cosine similarity.
4. **Multi-Agent Collaboration & Ensemble (`backend/agents.py`)**: Separates extraction, tool lookup, retrieval, dual-judge scoring, deterministic routing, and response drafting into modular stages with live `on_log` callbacks.
5. **FastAPI + SSE Streaming (`backend/main.py`)**: Streams step-by-step agent execution logs in real time over Server-Sent Events (`text/event-stream`) and mounts the compiled Angular bundle at `/`.
6. **Modal Serverless GPU + Ollama (`backend/modal_app.py`)**: Packages Ollama, FastAPI, and the static Angular build inside one container backed by two persistent `modal.Volume` mounts (`/vol/ollama` and `/vol/chroma_db`).

---

## 2. Repository Structure

```text
smart-triage/
├── .env                        # Local environment variables (Ollama base URL & model names)
├── .gitignore                  # Excludes .venv, .env, chroma_db, node_modules, dist
├── requirements.txt            # Python dependencies
├── README.md                   # Developer guide & architecture reference
├── data/
│   └── policies.json           # Knowledge base of e-commerce refund, VIP & SLA policies
├── backend/
│   ├── __init__.py
│   ├── schemas.py              # Pydantic models for all structured LLM outputs & API responses
│   ├── tools.py                # Mock order/customer DB & OpenAI tool-calling definitions
│   ├── rag.py                  # ChromaDB client, policy ingestion & cosine similarity search
│   ├── agents.py               # Multi-agent pipeline, dual-judge ensemble & reply generator
│   ├── main.py                 # FastAPI app, CORS, REST/SSE endpoints & static UI mount
│   └── modal_app.py            # Modal GPU image, volumes, Ollama daemon bootstrap & ASGI app
└── frontend/                   # Angular 19+ standalone application
    └── src/
        ├── environments/
        │   └── environment.ts  # Relative API base URL ('') for single-origin hosting
        └── app/
            ├── models/
            │   └── triage.model.ts       # TypeScript interfaces mirroring backend/schemas.py
            ├── services/
            │   └── triage.service.ts     # Fetch + ReadableStream SSE consumer
            ├── app.ts                    # Angular Signals state management
            ├── app.html                  # Preset selector, live SSE terminal & 4-card grid
            └── app.css                   # Responsive dashboard styling
```

---

## 3. Prerequisites & Local Setup (Windows / Linux / macOS)

### Prerequisites

- **Python 3.12** (recommended for pre-built `chromadb` and `onnxruntime` wheels)
- **Node.js 20+** & npm (for Angular CLI build)
- **[Ollama](https://ollama.com/)** installed locally with `llama3.2:latest`:
  ```bash
  ollama pull llama3.2:latest
  ```

### Step 1: Python Environment Setup

```powershell
# Clone and enter repository
git clone <your-repo-url>
cd smart-triage

# Create and activate virtual environment (Windows PowerShell)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install backend dependencies
pip install -r requirements.txt
```

**`requirements.txt`:**

```text
fastapi
uvicorn
pydantic
openai
chromadb
python-dotenv
modal
```

### Step 2: Configure `.env`

Create a `.env` file in the repository root:

```env
OPENAI_API_KEY=ollama
OLLAMA_BASE_URL=http://localhost:11434/v1
FAST_MODEL=llama3.2:latest
REASONING_MODEL=llama3.2:latest
```

_(To switch to OpenAI cloud models later, set `OPENAI_API_KEY=sk-...`, remove `OLLAMA_BASE_URL`, and set `FAST_MODEL=gpt-4o-mini` and `REASONING_MODEL=gpt-4o`.)_

---

## 4. Implementation Reference by Layer

### A. Pydantic Contracts (`backend/schemas.py`)

Defines strict input/output types across every agent boundary:

- `TicketIntake`: `order_id`, `customer_email`, `issue_category` (`Literal`), `sentiment_score` (`1..10`), `requested_resolution`, `summary`.
- `ToolResults`: `order_found` (`bool`), `order_details` (`dict`), `customer_details` (`dict`).
- `SentimentAssessment`: `urgency_score` (`1..10`), `churn_risk` (`low|medium|high`), `reasoning`.
- `PolicyAssessment`: `compliance_score` (`1..10`), `eligible_for_auto_approval` (`bool`), `applicable_policy_id`, `reasoning`.
- `TriageResult`: Combined payload returned by `/api/triage` and `/api/triage/stream`.

### B. Mock Database & LLM Tool Calling (`backend/tools.py`)

Contains two callable tools registered in `TOOLS_SCHEMA`:

- `get_order_status(order_id: str) -> str`: Queries `MOCK_ORDERS` (`ORD-9821`, `ORD-7740`, `ORD-5512`) and returns item, price, delivery status, and `customer_id`.
- `get_customer_tier(customer_id: str) -> str`: Queries `MOCK_CUSTOMERS` (`CUST-101`, `CUST-102`, `CUST-103`) and returns loyalty tier (`VIP` or `Standard`) and `lifetime_orders`.

### C. ChromaDB RAG Pipeline (`backend/rag.py`)

- Reads `CHROMA_DB_PATH` (defaults to `./chroma_db` locally; overridden to `/vol/chroma_db` on Modal) and `POLICIES_PATH` (`data/policies.json`).
- Uses `chromadb.PersistentClient` with `DefaultEmbeddingFunction()` (`all-MiniLM-L6-v2` ONNX) and cosine distance (`{"hnsw:space": "cosine"}`).
- `ingest_policies(force_reload=False)` performs idempotent `.upsert()` on startup.
- `retrieve_relevant_policies(query, top_k=2)` returns matching policies with normalized `similarity_score = round(max(0.0, 1.0 - distance), 3)`.

### D. Multi-Agent Orchestrator & Ensemble (`backend/agents.py`)

`run_triage_pipeline(raw_text, on_log=None)` executes 6 sequential steps:

1. **Intake Parser**: `client.beta.chat.completions.parse(..., response_format=TicketIntake)`
2. **Tool Loop**: Iterates up to 4 turns with `tools=TOOLS_SCHEMA`, executing tool calls and appending `{"role": "tool", ...}` messages until the model completes its lookup.
3. **RAG Retrieval**: Queries ChromaDB using `f"{intake.issue_category}: {intake.summary}"`.
4. **Ensemble Judge A**: Evaluates emotional urgency & churn risk (`SentimentAssessment`).
5. **Ensemble Judge B**: Audits return windows, dollar thresholds, and VIP exceptions against retrieved policies (`PolicyAssessment`).
6. **Deterministic Aggregator & Drafter**:

   ```python
   final_priority = round((0.4 * sentiment_eval.urgency_score) + (0.6 * policy_eval.compliance_score), 2)

   if not tool_results.order_found:
       routing_decision = "Standard Support Queue"
   elif policy_eval.eligible_for_auto_approval and sentiment_eval.churn_risk != "high":
       routing_decision = "Auto-Refund / Replace"
   elif final_priority >= 7.0 or sentiment_eval.churn_risk == "high" or tool_results.customer_details.get("tier") == "VIP":
       routing_decision = "Escalate to Tier-2"
   else:
       routing_decision = "Standard Support Queue"
   ```

### E. FastAPI Endpoints & Static Mount (`backend/main.py`)

| Method | Endpoint             | Description                                                             |
| :----- | :------------------- | :---------------------------------------------------------------------- |
| `GET`  | `/api/health`        | Health check returning `{"status": "ok", ...}`                          |
| `GET`  | `/api/samples`       | Returns 4 preset test tickets for the Angular UI                        |
| `POST` | `/api/triage`        | Synchronous execution returning full `TriageResult` JSON                |
| `POST` | `/api/triage/stream` | Streams SSE events (`{"type": "log"}` followed by `{"type": "result"}`) |
| `GET`  | `/`                  | Serves compiled Angular static files (`StaticFiles(..., html=True)`)    |

---

## 5. Running Locally

### Start Backend (Terminal 1)

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn backend.main:app --reload --port 8000
```

- Swagger API Docs: `http://127.0.0.1:8000/docs`

### Build or Run Angular Frontend (Terminal 2)

```powershell
cd frontend
npm install

# Option 1: Build static bundle so FastAPI serves both UI & API at http://127.0.0.1:8000
npm run build

# Option 2: Run Angular dev server on http://localhost:4200
# (Set apiBaseUrl: 'http://127.0.0.1:8000' in src/environments/environment.ts when using ng serve)
npm start
```

---

## 6. Deploying to Modal (Single URL: UI + API + Ollama GPU)

`backend/modal_app.py` builds a Debian Linux image with Ollama installed, attaches a `T4` GPU, mounts persistent volumes (`smart-triage-chroma-vol` and `smart-triage-ollama-vol`), starts `ollama serve` in a background process, pulls `llama3.2:latest` on first boot, and serves both FastAPI and Angular under `@modal.asgi_app(label="smart-triage")`.

```powershell
# 1. Build production Angular static assets
cd frontend
npm run build
cd ..

# 2. Authenticate Modal CLI (one-time)
modal setup

# 3. Deploy to Modal
modal deploy backend/modal_app.py
```

- **Live App URL:** `https://<your-workspace>--smart-triage.modal.run`
- **Swagger Docs:** `https://<your-workspace>--smart-triage.modal.run/docs`
- **Tail Live Logs:** `modal app logs smart-triage-backend`

---

## 7. Built-In Test Scenarios

| Order ID       | Customer & Item                                                                | Ticket Scenario                                                  | Expected Policy & Routing                                                                                   |
| :------------- | :----------------------------------------------------------------------------- | :--------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------- |
| **`ORD-9821`** | Aarav Sharma (`VIP`, 18 orders)<br>Headphones ($249.99, delivered 2d ago)      | Cracked earcup reported within 14 days; needs urgent replacement | Matches `POL-001` & `POL-003` → **Auto-Refund / Replace** (or **Escalate to Tier-2** if churn risk is high) |
| **`ORD-7740`** | Priya Nair (`Standard`, 3 orders)<br>Keyboard ($120.00, delayed 6d in transit) | Demands refund/fix for package delayed 6 business days           | Matches `POL-004` → **Escalate to Tier-2**                                                                  |
| **`ORD-5512`** | Rohan Verma (`Standard`, 1 order)<br>Smart Watch ($199.00, delivered 42d ago)  | Requests refund outside the 30-day return window                 | Matches `POL-002` → **Standard Support Queue** (`eligible_for_auto_approval: false`)                        |
| _(None)_       | Unknown customer                                                               | Mentions broken package without providing an order ID            | Matches `POL-006` → **Standard Support Queue** (asks for order number)                                      |

---

## 8. Troubleshooting Notes

- **Windows `cargo` / `maturin` wheel build failure during `pip install`:** Use Python 3.12 (`py -3.12 -m venv .venv`) with unpinned package names in `requirements.txt` so `pip` installs pre-compiled Windows wheels.
- **Modal `AttributeError: 'tokenizers.Tokenizer' object has no attribute 'enable_truncation'`:** Pin `"tokenizers==0.20.3"` inside `.pip_install(...)` in `backend/modal_app.py` so ChromaDB's default ONNX MiniLM embedder initializes cleanly on Linux.
- **First Cold Start Latency on Modal:** The very first request after initial deployment downloads `llama3.2:latest` (~2 GB) into `/vol/ollama` (typically 30–60 seconds). Subsequent requests reuse the cached volume and stay warm for 5 minutes (`scaledown_window=300`) before scaling to zero.

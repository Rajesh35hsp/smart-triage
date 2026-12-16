import asyncio
import json
import queue
import threading
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.agents import run_triage_pipeline
from backend.rag import ingest_policies
from backend.schemas import TriageResult

import os
from pathlib import Path
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse


# Seed ChromaDB automatically when the FastAPI app boots up
@asynccontextmanager
async def lifespan(app: FastAPI):
    count = ingest_policies(force_reload=False)
    print(f"[Startup] ChromaDB ready with {count} policy documents.")
    yield


app = FastAPI(
    title="SmartTriage AI API",
    description="Multi-Agent Customer Support Triage & Ensemble Routing API",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS so Angular (localhost:4200 or hosted domains) can call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Tighten to specific Angular URL in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TicketRequest(BaseModel):
    raw_text: str = Field(..., min_length=5, description="Raw customer email or support ticket text.")


SAMPLE_TICKETS = [
    {
        "label": "VIP Damaged Headphones (Auto-Approve)",
        "raw_text": "Hi team, my order ORD-9821 headphones arrived today with a cracked earcup! I travel tomorrow and really need a replacement sent out ASAP.",
    },
    {
        "label": "Delayed Keyboard In Transit (Escalation / Credit)",
        "raw_text": "Where is my mechanical keyboard from order ORD-7740? It has been stuck in transit for 6 days past the delivery date. Please refund me or fix this immediately!",
    },
    {
        "label": "Expired 42-Day Return Window (Policy Decline)",
        "raw_text": "Hello, I bought a Smart Fitness Watch under order ORD-5512 over a month ago and decided I don't use it much. Can I get a full refund?",
    },
    {
        "label": "Missing Order ID (General Inquiry)",
        "raw_text": "Hi, my package arrived broken yesterday and I want my money back right away!",
    },
]


@app.get("/api/health")
def health_check():
    return {"status": "ok", "service": "SmartTriage Multi-Agent Backend"}


@app.get("/api/samples")
def get_sample_tickets():
    """Returns preset dummy tickets for quick one-click testing in Angular."""
    return {"samples": SAMPLE_TICKETS}


@app.post("/api/triage", response_model=TriageResult)
def triage_ticket(request: TicketRequest):
    """Runs the full multi-agent triage pipeline and returns the final structured JSON result."""
    try:
        return run_triage_pipeline(request.raw_text)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/triage/stream")
async def triage_ticket_stream(request: TicketRequest):
    """
    Streams live execution logs via Server-Sent Events (SSE) as each agent runs,
    followed by the final TriageResult JSON payload.
    """
    log_queue: queue.Queue = queue.Queue()

    def on_log(msg: str) -> None:
        log_queue.put({"type": "log", "message": msg})

    def worker() -> None:
        try:
            result = run_triage_pipeline(request.raw_text, on_log=on_log)
            log_queue.put({"type": "result", "data": result.model_dump()})
        except Exception as exc:
            log_queue.put({"type": "error", "message": str(exc)})
        finally:
            log_queue.put(None)  # Sentinel indicating completion

    # Run the synchronous OpenAI pipeline in a background thread so FastAPI stays non-blocking
    threading.Thread(target=worker, daemon=True).start()

    async def event_generator():
        while True:
            try:
                item = log_queue.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.1)
                continue

            if item is None:
                break

            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

# Serve compiled Angular static files if present
FRONTEND_DIR = Path(
    os.getenv(
        "FRONTEND_DIR",
        str(Path(__file__).resolve().parent.parent / "frontend" / "dist" / "frontend" / "browser"),
    )
)

if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
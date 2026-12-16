import subprocess
import time
import urllib.request
from pathlib import Path
import modal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "llama3.2:latest"

# 1. Define the Modal App
app = modal.App("smart-triage-backend")

# 2. Persistent Volumes for ChromaDB and Ollama Model Weights
chroma_volume = modal.Volume.from_name("smart-triage-chroma-vol", create_if_missing=True)
ollama_volume = modal.Volume.from_name("smart-triage-ollama-vol", create_if_missing=True)

# 3. Container Image with Ollama + Python dependencies + local source code
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "zstd", "ca-certificates")
    .run_commands("curl -fsSL https://ollama.com/install.sh | sh")
    .pip_install(
        "fastapi",
        "uvicorn",
        "pydantic",
        "openai",
        "chromadb",
        "tokenizers==0.20.3",
        "python-dotenv",
    )
    .env({
        "CHROMA_DB_PATH": "/vol/chroma_db",
        "POLICIES_PATH": "/root/data/policies.json",
        "FRONTEND_DIR": "/root/frontend_dist",
        "OLLAMA_MODELS": "/vol/ollama",
        "OLLAMA_BASE_URL": "http://127.0.0.1:11434/v1",
        "OPENAI_API_KEY": "ollama",
        "FAST_MODEL": MODEL_NAME,
        "REASONING_MODEL": MODEL_NAME,
    })
    .add_local_dir(str(PROJECT_ROOT / "backend"), remote_path="/root/backend")
    .add_local_dir(str(PROJECT_ROOT / "data"), remote_path="/root/data")
    .add_local_dir(
        str(PROJECT_ROOT / "frontend" / "dist" / "frontend" / "browser"),
        remote_path="/root/frontend_dist",
    )
)


def _start_ollama_and_pull_model() -> None:
    """Starts the Ollama daemon in the background and ensures llama3.2:latest is cached."""
    subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Wait for Ollama server to accept connections (up to 30 seconds)
    for _ in range(30):
        try:
            urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1)
            break
        except Exception:
            time.sleep(1)

    # Pull llama3.2:latest into /vol/ollama if not already present
    subprocess.run(["ollama", "pull", MODEL_NAME], check=True)
    ollama_volume.commit()


# 4. Expose FastAPI + Ollama together on a serverless T4 GPU
@app.function(
    image=image,
    gpu="T4",
    volumes={
        "/vol/chroma_db": chroma_volume,
        "/vol/ollama": ollama_volume,
    },
    scaledown_window=300,
    timeout=300,
)
@modal.asgi_app(label="ai")
def fastapi_app():
    from backend.main import app as web_app
    from backend.rag import ingest_policies

    _start_ollama_and_pull_model()
    ingest_policies(force_reload=False)
    chroma_volume.commit()
    return web_app
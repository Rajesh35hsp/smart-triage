import json
import os
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions

# Resolve paths dynamically so this works both locally (Windows) and in Modal (Linux)
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = str(BASE_DIR / "chroma_db")
DEFAULT_POLICIES_PATH = str(BASE_DIR / "data" / "policies.json")

CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", DEFAULT_DB_PATH)
POLICIES_PATH = os.getenv("POLICIES_PATH", DEFAULT_POLICIES_PATH)
COLLECTION_NAME = "company_policies"


def get_chroma_collection():
    """Initializes persistent ChromaDB client and returns the policy collection."""
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    
    # Uses lightweight local ONNX MiniLM embeddings (no external API calls needed)
    embed_fn = embedding_functions.DefaultEmbeddingFunction()
    
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def ingest_policies(force_reload: bool = False) -> int:
    """Loads policies from data/policies.json into ChromaDB if not already indexed."""
    collection = get_chroma_collection()

    if collection.count() > 0 and not force_reload:
        return collection.count()

    with open(POLICIES_PATH, "r", encoding="utf-8") as f:
        policies = json.load(f)

    ids = [p["id"] for p in policies]
    # Combine title and content so embeddings capture both the heading and rule details
    documents = [f"{p['title']}: {p['content']}" for p in policies]
    metadatas = [{"policy_id": p["id"], "title": p["title"], "category": p["category"]} for p in policies]

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
    )
    return collection.count()


def retrieve_relevant_policies(query: str, top_k: int = 2) -> list[dict]:
    """Queries ChromaDB for the top_k most relevant policies matching the ticket issue."""
    # Ensure collection is populated before querying
    ingest_policies(force_reload=False)
    collection = get_chroma_collection()

    results = collection.query(
        query_texts=[query],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []
    if not results["ids"] or not results["ids"][0]:
        return retrieved

    for i in range(len(results["ids"][0])):
        meta = results["metadatas"][0][i]
        doc = results["documents"][0][i]
        distance = results["distances"][0][i]
        # Convert cosine distance (0 = identical, 2 = opposite) into a readable similarity score
        similarity = round(max(0.0, 1.0 - distance), 3)

        retrieved.append({
            "policy_id": meta["policy_id"],
            "title": meta["title"],
            "category": meta["category"],
            "content": doc,
            "similarity_score": similarity,
        })

    return retrieved

if __name__ == "__main__":
    count = ingest_policies(force_reload=True)
    print(f"Indexed {count} policies into ChromaDB at '{CHROMA_DB_PATH}'.")
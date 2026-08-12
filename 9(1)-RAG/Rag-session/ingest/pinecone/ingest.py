"""Ingest embeddings into Pinecone vector index.

Batch upsert: 100 vectors per call.
Metadata: text truncated to 1000 chars (40KB limit).
"""

import json
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from pinecone import Pinecone
from tqdm import tqdm

load_dotenv()

RAW_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"

BATCH_SIZE = 100
TEXT_LIMIT = 1000  # metadata text truncation


def ingest(progress_callback=None):
    """Batch upsert embeddings into Pinecone vector index.

    Args:
        progress_callback: Optional callback(current, total) for progress updates.

    Returns:
        int: Number of vectors upserted.

    Hints:
        - Load embeddings from PROCESSED_DIR / "embeddings.npy"
        - Load IDs from PROCESSED_DIR / "embedding_ids.json"
        - Load texts from RAW_DIR / "corpus.jsonl" for metadata
        - Connect: Pinecone(api_key=...) → pc.Index(index_name)
        - Upsert format: {"id": ..., "values": [...], "metadata": {"text": ...}}
        - Batch size: BATCH_SIZE (100), truncate text to TEXT_LIMIT (1000) chars
    """
    embeddings = np.load(PROCESSED_DIR / "embeddings.npy")
    ids = json.loads((PROCESSED_DIR / "embedding_ids.json").read_text())

    id_to_text = {}
    with open(RAW_DIR / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            id_to_text[doc["id"]] = doc["text"]

    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = pc.Index(os.getenv("PINECONE_INDEX"))

    total = len(ids)
    for start in tqdm(range(0, total, BATCH_SIZE), desc="Upserting to Pinecone"):
        batch_ids = ids[start : start + BATCH_SIZE]
        batch_vectors = embeddings[start : start + BATCH_SIZE]
        vectors = [
            {
                "id": doc_id,
                "values": vector.tolist(),
                "metadata": {"text": id_to_text.get(doc_id, "")[:TEXT_LIMIT]},
            }
            for doc_id, vector in zip(batch_ids, batch_vectors)
        ]
        index.upsert(vectors=vectors)
        if progress_callback:
            progress_callback(start + len(batch_ids), total)

    return total


if __name__ == "__main__":
    ingest()

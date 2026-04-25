"""
index.py — FAISS Vector Index Management
-----------------------------------------
Builds, saves, loads, and queries the FAISS vector index over frame embeddings.

Design Decisions:
- Index type: IndexFlatIP (exact inner-product search on L2-normalized vectors == cosine sim).
  For archives >100K frames, we fall back to IndexIVFFlat (approximate) automatically.
- Why FAISS over alternatives?
  * Runs entirely in-process — no server to spin up (vs Qdrant, Weaviate, Milvus).
  * Sub-millisecond query latency for typical video archives.
  * Excellent CPU and GPU support.
  * Battle-tested at scale (Meta).
- Metadata sidecar: FAISS stores only raw float vectors — we persist frame metadata
  (path, timestamp) in a companion JSON file keyed by FAISS integer ID.
- IVF threshold: switched at 10,000 vectors; nlist = sqrt(N) heuristic per FAISS docs.
"""

import os
import json
import time
import logging
import numpy as np
import faiss
from pathlib import Path
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

# Default file names inside the index directory
INDEX_FILE = "video_search.index"
META_FILE = "video_search_meta.json"

# Switch to approximate (IVF) index above this many frames
IVF_THRESHOLD = 10_000


def build_index(
    embeddings: np.ndarray,
    metadata: List[Dict],
    index_dir: str = "index",
) -> faiss.Index:
    """
    Build a FAISS index from embeddings and persist it alongside metadata.

    Args:
        embeddings: Float32 array of shape (N, D), L2-normalized.
        metadata:   List of N dicts — one per frame (frame_path, timestamp, etc.).
        index_dir:  Directory where index + metadata files are saved.

    Returns:
        The constructed faiss.Index object.
    """
    os.makedirs(index_dir, exist_ok=True)

    n, d = embeddings.shape
    logger.info(f"Building FAISS index: {n} vectors, dim={d}")

    start = time.time()

    if n >= IVF_THRESHOLD:
        # Approximate search for large archives — ~10× faster queries
        nlist = int(np.sqrt(n))
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
        logger.info(f"Training IVFFlat index (nlist={nlist}) on {n} vectors...")
        index.train(embeddings)
        index.add(embeddings)
        index.nprobe = min(64, nlist)  # search this many clusters per query
    else:
        # Exact search for smaller collections — always finds the true top-K
        index = faiss.IndexFlatIP(d)
        index.add(embeddings)

    elapsed = time.time() - start
    logger.info(f"Index built in {elapsed:.2f}s | Total vectors: {index.ntotal}")

    # Persist index
    index_path = os.path.join(index_dir, INDEX_FILE)
    faiss.write_index(index, index_path)
    logger.info(f"Index saved → {index_path}")

    # Persist metadata sidecar (list, indexed by FAISS ID = list position)
    meta_path = os.path.join(index_dir, META_FILE)
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Metadata saved → {meta_path}")

    return index


def load_index(index_dir: str = "index") -> tuple:
    """
    Load a previously built FAISS index and its metadata.

    Returns:
        (faiss.Index, List[Dict])  — index and metadata list.
    """
    index_path = os.path.join(index_dir, INDEX_FILE)
    meta_path = os.path.join(index_dir, META_FILE)

    if not os.path.exists(index_path):
        raise FileNotFoundError(f"Index file not found: {index_path}. Run indexing first.")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata file not found: {meta_path}. Run indexing first.")

    index = faiss.read_index(index_path)
    with open(meta_path) as f:
        metadata = json.load(f)

    logger.info(f"Loaded index ({index.ntotal} vectors) and {len(metadata)} metadata records.")
    return index, metadata


def search_index(
    index: faiss.Index,
    metadata: List[Dict],
    query_embedding: np.ndarray,
    top_k: int = 10,
) -> List[Dict]:
    """
    Retrieve the top-K most similar frames to a query embedding.

    Args:
        index:           Loaded FAISS index.
        metadata:        Corresponding metadata list.
        query_embedding: 1D float32 array (embedding_dim,), L2-normalized.
        top_k:           Number of results to return.

    Returns:
        List of result dicts, sorted by descending score:
        [{frame_path, timestamp_str, timestamp_sec, score, video_path}]
    """
    # FAISS expects a 2D array (1, D)
    query_vec = query_embedding.reshape(1, -1).astype(np.float32)

    start = time.time()
    scores, indices = index.search(query_vec, top_k)
    latency_ms = (time.time() - start) * 1000

    logger.info(f"FAISS search completed in {latency_ms:.2f}ms")

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue  # FAISS returns -1 when fewer results than top_k exist
        meta = metadata[idx].copy()
        meta["score"] = float(score)
        results.append(meta)

    # Already sorted descending by FAISS for IP index
    return results


def get_index_stats(index_dir: str = "index") -> Dict:
    """Return basic stats about the persisted index."""
    index_path = os.path.join(index_dir, INDEX_FILE)
    meta_path = os.path.join(index_dir, META_FILE)

    stats = {
        "index_exists": os.path.exists(index_path),
        "meta_exists": os.path.exists(meta_path),
        "index_size_mb": None,
        "num_vectors": None,
        "num_videos": None,
    }

    if stats["index_exists"]:
        stats["index_size_mb"] = round(os.path.getsize(index_path) / 1_048_576, 2)
        try:
            idx = faiss.read_index(index_path)
            stats["num_vectors"] = idx.ntotal
        except Exception:
            pass

    if stats["meta_exists"]:
        with open(meta_path) as f:
            meta = json.load(f)
        stats["num_vectors"] = len(meta)
        stats["num_videos"] = len(set(m.get("video_path", "") for m in meta))

    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    stats = get_index_stats()
    print("Index stats:", json.dumps(stats, indent=2))

"""
query.py — Natural Language Search & Result Post-Processing
------------------------------------------------------------
Combines text embedding, FAISS retrieval, optional re-ranking, and
temporal filtering into a single end-to-end query pipeline.

Design Decisions:
- Two-stage retrieval: FAISS (fast ANN) → optional CLIP re-ranking.
  Re-ranking fetches 3×top_k candidates from FAISS, then re-scores them by
  reloading the full-resolution image and computing more precise similarity.
- Temporal filter: applied as a pre-filter on metadata before retrieval —
  avoids scoring irrelevant frames entirely.
- Deduplication: consecutive results from the same video within 2s are merged
  to avoid returning 5 near-identical frames when they represent one moment.
- Query decomposition: long queries are split on " AND " / " OR " for
  multi-concept retrieval and result fusion (simple but effective).
"""

import os
import json
import time
import logging
import numpy as np
import faiss
from pathlib import Path
from typing import List, Dict, Optional, Tuple

from embed import embed_single_query, embed_text, get_model, l2_normalize
from index import load_index, search_index
from ingestion import parse_timestamp, format_timestamp

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Temporal filtering helpers
# ---------------------------------------------------------------------------

def _parse_time_filter(time_str: Optional[str]) -> Optional[float]:
    """Parse 'HH:MM', 'HH:MM:SS', or numeric seconds. Returns float seconds."""
    if time_str is None:
        return None
    time_str = time_str.strip()
    try:
        return float(time_str)
    except ValueError:
        pass
    try:
        return parse_timestamp(time_str if time_str.count(":") == 2 else time_str + ":00")
    except Exception:
        logger.warning(f"Could not parse time filter: '{time_str}'")
        return None


def apply_temporal_filter(
    metadata: List[Dict],
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
) -> Tuple[List[Dict], List[int]]:
    """
    Return only frames within the [start_time, end_time] window.

    Returns:
        (filtered_metadata, original_indices) — indices into the full metadata list,
        needed so FAISS search can be remapped correctly.
    """
    start_sec = _parse_time_filter(start_time)
    end_sec = _parse_time_filter(end_time)

    filtered_meta = []
    original_indices = []

    for i, meta in enumerate(metadata):
        ts = meta.get("timestamp_sec", 0)
        if start_sec is not None and ts < start_sec:
            continue
        if end_sec is not None and ts > end_sec:
            continue
        filtered_meta.append(meta)
        original_indices.append(i)

    logger.info(
        f"Temporal filter [{start_time or '0'} → {end_time or 'end'}]: "
        f"{len(filtered_meta)}/{len(metadata)} frames in window"
    )
    return filtered_meta, original_indices


# ---------------------------------------------------------------------------
# Re-ranking
# ---------------------------------------------------------------------------

def rerank_results(
    candidates: List[Dict],
    query: str,
    top_k: int,
) -> List[Dict]:
    """
    Re-rank FAISS candidates by recomputing CLIP similarity on full-res images.

    Steps:
    1. Load candidate images at their original resolution.
    2. Embed them freshly (full-precision, no thumbnail compression artefacts).
    3. Re-score against query embedding and return top_k.

    This catches cases where JPEG compression in thumbnails degraded embeddings.
    """
    from PIL import Image
    import torch

    model, processor, device = get_model()

    # Embed query
    query_vec = embed_single_query(query)

    re_scored = []
    for candidate in candidates:
        frame_path = candidate.get("frame_path", "")
        if not os.path.exists(frame_path):
            re_scored.append(candidate)
            continue

        try:
            img = Image.open(frame_path).convert("RGB")
            with torch.no_grad():
                inputs = processor(images=[img], return_tensors="pt")
                inputs = {k: v.to(device) for k, v in inputs.items()}
                feat = model.get_image_features(**inputs).cpu().float().numpy()
            feat = l2_normalize(feat)[0]
            score = float(np.dot(query_vec, feat))
        except Exception as e:
            logger.warning(f"Re-rank failed for {frame_path}: {e}")
            score = candidate.get("score", 0)

        candidate = candidate.copy()
        candidate["score"] = score
        candidate["reranked"] = True
        re_scored.append(candidate)

    re_scored.sort(key=lambda x: x["score"], reverse=True)
    return re_scored[:top_k]


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

def deduplicate_results(results: List[Dict], window_sec: float = 2.0) -> List[Dict]:
    """
    Remove near-duplicate results: if multiple frames from the same video
    fall within `window_sec` of each other, keep only the highest-scoring one.
    """
    seen: Dict[str, float] = {}  # video_path → last kept timestamp
    deduped = []

    for r in results:
        key = r.get("video_path", "")
        ts = r.get("timestamp_sec", 0)
        last_ts = seen.get(key, -999)

        if abs(ts - last_ts) > window_sec:
            deduped.append(r)
            seen[key] = ts

    return deduped


# ---------------------------------------------------------------------------
# Core query function
# ---------------------------------------------------------------------------

def search(
    query: str,
    index_dir: str = "index",
    top_k: int = 10,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    rerank: bool = False,
    deduplicate: bool = True,
) -> List[Dict]:
    """
    End-to-end natural language search over the video index.

    Args:
        query:      Free-form natural language query string.
        index_dir:  Directory containing the FAISS index and metadata.
        top_k:      Number of results to return.
        start_time: Optional time window start (HH:MM:SS or seconds).
        end_time:   Optional time window end (HH:MM:SS or seconds).
        rerank:     If True, re-rank top FAISS candidates with full-res CLIP.
        deduplicate:Remove near-duplicate consecutive results.

    Returns:
        List of top-K result dicts, sorted by descending relevance score.
    """
    t0 = time.time()

    # --- 1. Load index and metadata ---
    full_index, full_metadata = load_index(index_dir)

    # --- 2. Apply temporal filter (creates a sub-index if needed) ---
    if start_time or end_time:
        filtered_meta, original_ids = apply_temporal_filter(
            full_metadata, start_time, end_time
        )
        if not filtered_meta:
            logger.warning("No frames match the time filter. Returning empty results.")
            return []

        # Reconstruct a FAISS sub-index for the filtered subset
        d = full_index.d
        sub_index = faiss.IndexFlatIP(d)

        # Extract vectors from the full index for the filtered IDs
        all_vectors = np.zeros((full_index.ntotal, d), dtype=np.float32)
        full_index.reconstruct_n(0, full_index.ntotal, all_vectors)
        sub_vectors = all_vectors[original_ids]
        sub_index.add(sub_vectors)

        active_index = sub_index
        active_meta = filtered_meta
    else:
        active_index = full_index
        active_meta = full_metadata

    # --- 3. Query decomposition (AND/OR splitting) ---
    sub_queries = _decompose_query(query)
    all_results: List[Dict] = []

    for sub_q in sub_queries:
        # --- 4. Embed query ---
        query_vec = embed_single_query(sub_q)

        # Fetch extra candidates for re-ranking
        fetch_k = min(top_k * 3 if rerank else top_k, active_index.ntotal)

        # --- 5. FAISS search ---
        raw_results = search_index(active_index, active_meta, query_vec, top_k=fetch_k)
        all_results.extend(raw_results)

    # Merge and sort combined results
    all_results.sort(key=lambda x: x["score"], reverse=True)

    # --- 6. Re-ranking (optional) ---
    if rerank and all_results:
        logger.info(f"Re-ranking top {len(all_results)} candidates...")
        all_results = rerank_results(all_results, query, top_k)
    else:
        all_results = all_results[:top_k]

    # --- 7. Deduplication ---
    if deduplicate:
        all_results = deduplicate_results(all_results)

    # --- 8. Attach query metadata ---
    for r in all_results:
        r["query"] = query

    elapsed_ms = (time.time() - t0) * 1000
    logger.info(
        f"Query '{query}' → {len(all_results)} results | "
        f"Total latency: {elapsed_ms:.1f}ms"
    )

    return all_results


def _decompose_query(query: str) -> List[str]:
    """
    Split a compound query into sub-queries.
    Supports ' AND ' and ' OR ' connectors.
    Example: "person in corridor AND after 6pm" → ["person in corridor", "after 6pm"]
    """
    for sep in [" AND ", " OR "]:
        if sep in query:
            parts = [p.strip() for p in query.split(sep) if p.strip()]
            if len(parts) > 1:
                logger.info(f"Query decomposed into {len(parts)} sub-queries: {parts}")
                return parts
    return [query]


# ---------------------------------------------------------------------------
# Result serialization
# ---------------------------------------------------------------------------

def save_results(
    results: List[Dict],
    output_path: str = "results/results.json",
    query: Optional[str] = None,
) -> str:
    """
    Persist search results to a structured JSON file.

    Returns: Absolute path of saved file.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    output = {
        "query": query or (results[0].get("query", "") if results else ""),
        "total_results": len(results),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "results": results,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    logger.info(f"Results saved → {output_path}")
    return os.path.abspath(output_path)


def print_results(results: List[Dict], query: str = "") -> None:
    """Pretty-print search results to stdout."""
    print(f"\n{'='*60}")
    print(f"  Query: \"{query}\"")
    print(f"  Results: {len(results)}")
    print(f"{'='*60}")

    for i, r in enumerate(results, 1):
        video = Path(r.get("video_path", "unknown")).name
        ts = r.get("timestamp_str", "??:??:??")
        score = r.get("score", 0)
        frame = Path(r.get("frame_path", "")).name
        print(f"  [{i:2d}] {ts}  score={score:.4f}  video={video}")
        print(f"        frame: {frame}")

    print(f"{'='*60}\n")


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)

    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "person walking"
    results = search(query, top_k=5)
    print_results(results, query)
    save_results(results, "results/results.json", query)

"""
pipeline.py — End-to-End Indexing Pipeline Orchestrator
---------------------------------------------------------
Ties together ingestion → embedding → indexing into a single reusable function.

Usage:
    python pipeline.py <video_path_or_dir> [--fps 1.0] [--scene-detection]
"""

import os
import sys
import json
import time
import logging
import argparse
import tracemalloc
from pathlib import Path
from typing import Optional

from ingestion import ingest_videos
from embed import embed_frames
from index import build_index

# Configure logging to file + stdout
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/pipeline.log", mode="a"),
    ],
)
logger = logging.getLogger(__name__)


def run_indexing_pipeline(
    input_path: str,
    frames_dir: str = "frames",
    index_dir: str = "index",
    fps: float = 1.0,
    batch_size: int = 32,
    use_scene_detection: bool = False,
    scene_threshold: float = 30.0,
    model_name: str = "openai/clip-vit-base-patch32",
) -> dict:
    """
    Full offline indexing pipeline: ingest → embed → index.

    Args:
        input_path:          Path to video file or directory.
        frames_dir:          Output directory for extracted frame thumbnails.
        index_dir:           Output directory for FAISS index + metadata.
        fps:                 Frame sampling rate (frames per second).
        batch_size:          CLIP inference batch size.
        use_scene_detection: Use adaptive scene-change-based sampling.
        scene_threshold:     Pixel diff threshold for scene detection.
        model_name:          HuggingFace CLIP model identifier.

    Returns:
        Benchmark report dict.
    """
    os.makedirs("logs", exist_ok=True)
    overall_start = time.time()

    # Track peak memory usage
    tracemalloc.start()

    # -----------------------------------------------------------------------
    # STEP 1: Video ingestion & frame extraction
    # -----------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 1/3: Video ingestion & frame extraction")
    logger.info("=" * 60)

    ingest_start = time.time()
    frames_metadata = ingest_videos(
        input_path=input_path,
        output_dir=frames_dir,
        fps=fps,
        use_scene_detection=use_scene_detection,
        scene_threshold=scene_threshold,
    )
    ingest_elapsed = time.time() - ingest_start

    if not frames_metadata:
        raise RuntimeError("No frames extracted. Check your video file.")

    logger.info(f"Extracted {len(frames_metadata)} frames in {ingest_elapsed:.2f}s")

    # -----------------------------------------------------------------------
    # STEP 2: CLIP embedding generation
    # -----------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 2/3: Generating CLIP embeddings")
    logger.info("=" * 60)

    frame_paths = [m["frame_path"] for m in frames_metadata]

    embed_start = time.time()
    embeddings = embed_frames(
        frame_paths=frame_paths,
        batch_size=batch_size,
        model_name=model_name,
    )
    embed_elapsed = time.time() - embed_start

    throughput = len(frame_paths) / embed_elapsed if embed_elapsed > 0 else 0
    logger.info(
        f"Embedded {len(frame_paths)} frames in {embed_elapsed:.2f}s "
        f"({throughput:.1f} frames/sec)"
    )

    # -----------------------------------------------------------------------
    # STEP 3: Build FAISS index
    # -----------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 3/3: Building FAISS index")
    logger.info("=" * 60)

    index_start = time.time()
    build_index(
        embeddings=embeddings,
        metadata=frames_metadata,
        index_dir=index_dir,
    )
    index_elapsed = time.time() - index_start

    # -----------------------------------------------------------------------
    # Benchmark summary
    # -----------------------------------------------------------------------
    total_elapsed = time.time() - overall_start
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    benchmark = {
        "input_path": str(input_path),
        "total_frames_extracted": len(frames_metadata),
        "embedding_dim": int(embeddings.shape[1]),
        "ingestion_time_sec": round(ingest_elapsed, 2),
        "embedding_time_sec": round(embed_elapsed, 2),
        "indexing_time_sec": round(index_elapsed, 2),
        "total_pipeline_time_sec": round(total_elapsed, 2),
        "embedding_throughput_fps": round(throughput, 1),
        "peak_memory_mb": round(peak_mem / 1_048_576, 1),
        "fps_setting": fps,
        "batch_size": batch_size,
        "scene_detection": use_scene_detection,
        "model": model_name,
    }

    # Save benchmark report
    os.makedirs("results", exist_ok=True)
    bench_path = "results/benchmark.json"
    with open(bench_path, "w") as f:
        json.dump(benchmark, f, indent=2)

    logger.info("\n" + "=" * 60)
    logger.info("INDEXING PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info(f"  Frames indexed   : {benchmark['total_frames_extracted']}")
    logger.info(f"  Embedding dim    : {benchmark['embedding_dim']}")
    logger.info(f"  Total time       : {benchmark['total_pipeline_time_sec']}s")
    logger.info(f"  Throughput       : {benchmark['embedding_throughput_fps']} frames/sec")
    logger.info(f"  Peak memory      : {benchmark['peak_memory_mb']} MB")
    logger.info(f"  Benchmark saved  : {bench_path}")
    logger.info("=" * 60)

    return benchmark


def main():
    parser = argparse.ArgumentParser(
        description="Index a video archive for natural language search."
    )
    parser.add_argument("input", help="Path to a video file or directory of videos.")
    parser.add_argument("--fps", type=float, default=1.0, help="Frame sampling rate (default: 1.0)")
    parser.add_argument("--batch-size", type=int, default=32, help="CLIP batch size (default: 32)")
    parser.add_argument("--scene-detection", action="store_true", help="Use adaptive scene-change sampling")
    parser.add_argument("--scene-threshold", type=float, default=30.0, help="Scene detection sensitivity (default: 30)")
    parser.add_argument("--frames-dir", default="frames", help="Directory to store extracted frames")
    parser.add_argument("--index-dir", default="index", help="Directory to store FAISS index")
    parser.add_argument("--model", default="openai/clip-vit-base-patch32", help="CLIP model to use")

    args = parser.parse_args()

    benchmark = run_indexing_pipeline(
        input_path=args.input,
        frames_dir=args.frames_dir,
        index_dir=args.index_dir,
        fps=args.fps,
        batch_size=args.batch_size,
        use_scene_detection=args.scene_detection,
        scene_threshold=args.scene_threshold,
        model_name=args.model,
    )

    print("\nBenchmark summary:")
    print(json.dumps(benchmark, indent=2))


if __name__ == "__main__":
    main()

"""
ingestion.py — Video Ingestion & Frame Sampling
------------------------------------------------
Handles reading video files and extracting frames at configurable rates.

Design Decisions:
- Default: 1 frame/second (FPS=1). Balances recall vs index size.
- Scene-change detection: optional, uses frame diff threshold to skip redundant frames.
- Memory-safe: processes frames in a generator, never loads entire video into RAM.
- Thumbnails: saved as JPEG (quality=85) to minimize disk use while preserving readability.
"""

import cv2
import os
import json
import time
import logging
import numpy as np
from pathlib import Path
from typing import Generator, List, Dict, Optional, Tuple

logger = logging.getLogger(__name__)


def format_timestamp(seconds: float) -> str:
    """Convert float seconds to HH:MM:SS string."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def parse_timestamp(ts: str) -> float:
    """Convert HH:MM:SS string to seconds."""
    parts = ts.split(":")
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])


def scene_changed(prev_frame: np.ndarray, curr_frame: np.ndarray, threshold: float = 30.0) -> bool:
    """
    Detect scene change by computing mean absolute pixel difference (grayscale).
    Threshold of 30.0 is empirically chosen — increase to be less sensitive.
    """
    if prev_frame is None:
        return True
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    diff = np.mean(np.abs(curr_gray - prev_gray))
    return diff > threshold


def extract_frames(
    video_path: str,
    output_dir: str,
    fps: float = 1.0,
    use_scene_detection: bool = False,
    scene_threshold: float = 30.0,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    thumbnail_size: Tuple[int, int] = (320, 180),
) -> List[Dict]:
    """
    Extract frames from a video file and save as JPEG thumbnails.

    Args:
        video_path:         Path to the input video file.
        output_dir:         Directory to save extracted frames.
        fps:                Frames to extract per second (default 1.0).
        use_scene_detection:If True, skip frames without significant scene change.
        scene_threshold:    Pixel diff threshold for scene change detection.
        start_time:         Start time in seconds (for temporal filtering).
        end_time:           End time in seconds (for temporal filtering).
        thumbnail_size:     (width, height) for saved thumbnails.

    Returns:
        List of dicts: [{frame_path, timestamp_sec, timestamp_str, video_path}]
    """
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / video_fps if video_fps > 0 else 0

    logger.info(f"Video: {video_path} | FPS: {video_fps:.2f} | Duration: {format_timestamp(duration)} | Frames: {total_frames}")

    # Calculate frame interval (skip this many native frames per sampled frame)
    frame_interval = max(1, int(video_fps / fps))

    # Time window constraints
    start_frame = int(start_time * video_fps) if start_time else 0
    end_frame = int(end_time * video_fps) if end_time else total_frames

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    video_name = Path(video_path).stem
    extracted = []
    frame_idx = start_frame
    prev_frame = None
    sampled_count = 0

    start_wall = time.time()

    while frame_idx < end_frame:
        ret, frame = cap.read()
        if not ret:
            break

        # Only process at the desired sampling interval
        if (frame_idx - start_frame) % frame_interval == 0:
            # Optionally skip if no scene change
            if use_scene_detection and not scene_changed(prev_frame, frame, scene_threshold):
                frame_idx += 1
                continue

            timestamp_sec = frame_idx / video_fps
            timestamp_str = format_timestamp(timestamp_sec)

            # Save thumbnail
            thumb = cv2.resize(frame, thumbnail_size, interpolation=cv2.INTER_AREA)
            frame_filename = f"{video_name}__{timestamp_str.replace(':', '-')}.jpg"
            frame_path = os.path.join(output_dir, frame_filename)
            cv2.imwrite(frame_path, thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])

            extracted.append({
                "frame_path": frame_path,
                "timestamp_sec": timestamp_sec,
                "timestamp_str": timestamp_str,
                "video_path": video_path,
            })

            prev_frame = frame
            sampled_count += 1

        frame_idx += 1

    cap.release()
    elapsed = time.time() - start_wall

    throughput = sampled_count / elapsed if elapsed > 0 else 0
    logger.info(
        f"Extracted {sampled_count} frames in {elapsed:.2f}s "
        f"({throughput:.1f} frames/sec) from '{video_path}'"
    )

    return extracted


def ingest_videos(
    input_path: str,
    output_dir: str,
    fps: float = 1.0,
    use_scene_detection: bool = False,
    scene_threshold: float = 30.0,
) -> List[Dict]:
    """
    Accept a single video file or directory of videos and extract all frames.

    Args:
        input_path:  Path to a single video file or a directory.
        output_dir:  Root directory to save extracted frames.
        fps:         Sampling rate in frames/second.
        use_scene_detection: Enable scene-change-based adaptive sampling.
        scene_threshold:     Scene detection sensitivity.

    Returns:
        Combined list of all extracted frame metadata dicts.
    """
    supported_extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".m4v"}
    all_frames = []

    input_path = Path(input_path)

    if input_path.is_file():
        video_files = [input_path]
    elif input_path.is_dir():
        video_files = [
            f for f in input_path.iterdir()
            if f.suffix.lower() in supported_extensions
        ]
        logger.info(f"Found {len(video_files)} video files in '{input_path}'")
    else:
        raise ValueError(f"Input path does not exist: {input_path}")

    if not video_files:
        raise ValueError(f"No supported video files found at: {input_path}")

    for video_file in sorted(video_files):
        video_thumb_dir = os.path.join(output_dir, Path(video_file).stem)
        frames = extract_frames(
            video_path=str(video_file),
            output_dir=video_thumb_dir,
            fps=fps,
            use_scene_detection=use_scene_detection,
            scene_threshold=scene_threshold,
        )
        all_frames.extend(frames)

    logger.info(f"Total frames extracted: {len(all_frames)}")
    return all_frames


if __name__ == "__main__":
    # Quick sanity-check: print extracted frame list for a sample video
    logging.basicConfig(level=logging.INFO)
    import sys

    if len(sys.argv) < 2:
        print("Usage: python ingestion.py <video_path_or_dir>")
        sys.exit(1)

    frames = ingest_videos(sys.argv[1], output_dir="frames", fps=1.0)
    print(f"\nExtracted {len(frames)} frames.")
    for f in frames[:5]:
        print(f)

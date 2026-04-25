import os
import logging
import time
import numpy as np
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

_model: Optional[CLIPModel] = None
_processor: Optional[CLIPProcessor] = None
_device: Optional[str] = None


def get_model(model_name: str = "openai/clip-vit-base-patch32") -> Tuple[CLIPModel, CLIPProcessor, str]:
    global _model, _processor, _device

    if _model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading CLIP model on {device}...")

        _processor = CLIPProcessor.from_pretrained(model_name)
        _model = CLIPModel.from_pretrained(model_name)

        if device == "cuda":
            _model = _model.half()

        _model = _model.to(device)
        _model.eval()
        _device = device

    return _model, _processor, _device


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vectors / norms


def embed_frames(
    frame_paths: List[str],
    batch_size: int = 32,
    model_name: str = "openai/clip-vit-base-patch32"
) -> np.ndarray:

    model, processor, device = get_model(model_name)

    all_embeddings = []
    total = len(frame_paths)
    start_wall = time.time()

    for batch_start in range(0, total, batch_size):
        batch_paths = frame_paths[batch_start: batch_start + batch_size]

        images = []
        for path in batch_paths:
            try:
                img = Image.open(path).convert("RGB")
                images.append(img)
            except:
                continue

        if not images:
            continue

        with torch.no_grad():
            inputs = processor(images=images, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            if device == "cuda":
                inputs = {k: v.half() if v.dtype == torch.float32 else v for k, v in inputs.items()}

            # ✅ FIXED CLIP HANDLING
            image_features = model.get_image_features(**inputs)

            # handle different return types safely
            if hasattr(image_features, "pooler_output"):
                image_features = image_features.pooler_output

            embeddings = image_features.detach().cpu().numpy()

        all_embeddings.append(embeddings)

        if (batch_start // batch_size + 1) % 10 == 0 or batch_start + batch_size >= total:
            elapsed = time.time() - start_wall
            rate = (batch_start + len(images)) / elapsed
            logger.info(f"Processed {batch_start + len(images)}/{total} frames | {rate:.1f} fps")

    if not all_embeddings:
        raise ValueError("No embeddings generated")

    embeddings_matrix = np.vstack(all_embeddings).astype(np.float32)
    return l2_normalize(embeddings_matrix)


def embed_text(
    queries: List[str],
    model_name: str = "openai/clip-vit-base-patch32"
) -> np.ndarray:

    model, processor, device = get_model(model_name)

    with torch.no_grad():
        inputs = processor(text=queries, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        if device == "cuda":
            inputs = {k: v.half() if v.dtype == torch.float32 else v for k, v in inputs.items()}

        text_features = model.get_text_features(**inputs)

        if hasattr(text_features, "pooler_output"):
            text_features = text_features.pooler_output

        embeddings = text_features.detach().cpu().numpy()

    return l2_normalize(embeddings)


def embed_single_query(query: str) -> np.ndarray:
    return embed_text([query])[0]
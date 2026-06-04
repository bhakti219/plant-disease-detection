"""
utils/preprocess.py — Shared image pre-processing utilities.
"""

import numpy as np
from PIL import Image


IMG_SIZE = (224, 224)


def preprocess_image(pil_image: Image.Image, img_size: tuple = IMG_SIZE) -> np.ndarray:
    """
    Convert a PIL image into a model-ready numpy array.

    Steps:
      1. Resize to img_size
      2. Convert to RGB (handles RGBA / grayscale uploads)
      3. Normalise pixel values to [0, 1]
      4. Add batch dimension → shape (1, H, W, 3)

    Parameters
    ----------
    pil_image : PIL.Image
    img_size  : (width, height) tuple — must match training config

    Returns
    -------
    numpy array of shape (1, H, W, 3), dtype float32
    """
    image = pil_image.resize(img_size).convert("RGB")
    img_array = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(img_array, axis=0)


def postprocess_predictions(probs: np.ndarray, class_names: list, top_k: int = 5):
    """
    Convert raw softmax probabilities into a human-readable list.

    Parameters
    ----------
    probs       : 1D numpy array of probabilities (length = num_classes)
    class_names : list of class name strings
    top_k       : how many top results to return

    Returns
    -------
    list of dicts: [{"label": str, "confidence": float, "rank": int}, …]
    """
    top_idx = np.argsort(probs)[::-1][:top_k]
    return [
        {
            "rank":       i + 1,
            "label":      class_names[idx].replace("_", " ").title(),
            "raw_label":  class_names[idx],
            "confidence": float(probs[idx]),
        }
        for i, idx in enumerate(top_idx)
    ]

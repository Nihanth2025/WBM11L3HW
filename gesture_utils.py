from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import tensorflow as tf

TM_IMAGE_SIZE = (224, 224)


def load_labels(labels_file: str | Path) -> list[str]:
    labels: list[str] = []
    for line in Path(labels_file).read_text(encoding="utf-8").splitlines():
        clean = line.strip()
        if not clean:
            continue
        parts = clean.split(maxsplit=1)
        labels.append(parts[1].strip() if len(parts) == 2 and parts[0].isdigit() else clean)
    if not labels:
        raise ValueError("labels.txt is empty.")
    return labels


def load_local_teachable_machine_model(model_file: str | Path, labels_file: str | Path):
    model_path, labels_path = Path(model_file), Path(labels_file)
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model file: {model_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"Missing labels file: {labels_path}")
    return tf.keras.models.load_model(model_path, compile=False), load_labels(labels_path)


def preprocess_image_for_model(image: Image.Image) -> np.ndarray:
    arr = np.asarray(image.convert("RGB").resize(TM_IMAGE_SIZE), dtype=np.float32)
    return np.expand_dims((arr / 127.5) - 1.0, axis=0)


def normalise_label(label: str, label_map: dict[str, str] | None = None) -> str:
    clean = label.strip()
    return label_map.get(clean, clean) if label_map else clean


def get_top_predictions(probabilities: np.ndarray, labels: list[str], top_k: int = 3) -> list[dict[str, Any]]:
    ranked = sorted(enumerate(probabilities.tolist()), key=lambda pair: pair[1], reverse=True)
    return [{"label": labels[i], "confidence": float(score)} for i, score in ranked[: min(top_k, len(labels))]]


def predict_gesture_from_image(model, labels: list[str], image: Image.Image, label_map: dict[str, str] | None = None):
    raw = model.predict(preprocess_image_for_model(image), verbose=0)[0]
    best_idx = int(np.argmax(raw))
    best_label = normalise_label(labels[best_idx], label_map)
    top_predictions = [
        {"label": normalise_label(item["label"], label_map), "confidence": item["confidence"]}
        for item in get_top_predictions(raw, labels)
    ]
    return {"label": best_label, "confidence": float(raw[best_idx]), "top_predictions": top_predictions}
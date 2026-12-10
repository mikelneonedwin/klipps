from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np


@dataclass
class DetectedFace:
    embedding: np.ndarray
    score: float
    bbox: tuple[float, float, float, float]


class FaceEngine(Protocol):
    def extract_embedding(self, image_bgr: np.ndarray) -> np.ndarray:
        """Return a normalized embedding for the single clearest face in the image."""

    def detect_faces(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        """Return detected faces with normalized embeddings."""


def normalize_embedding(vector: np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        raise ValueError("Face embedding has zero norm.")
    return arr / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    left = normalize_embedding(a)
    right = normalize_embedding(b)
    return float(np.dot(left, right))


class InsightFaceEngine:
    """Thin wrapper around InsightFace's FaceAnalysis app.

    The model is loaded lazily so importing this module does not trigger model
    downloads. Tests inject a fake engine instead.
    """

    def __init__(self, model_name: str = "buffalo_l", det_size: tuple[int, int] = (640, 640)):
        self.model_name = model_name
        self.det_size = det_size
        self._app = None

    def _ensure_app(self):
        if self._app is not None:
            return self._app
        try:
            from insightface.app import FaceAnalysis
        except Exception as exc:  # pragma: no cover - real env dependency
            raise RuntimeError("InsightFace is not installed. Install project dependencies to use the real engine.") from exc

        app = FaceAnalysis(name=self.model_name)
        # Try GPU first, then fall back to CPU for portable local runs.
        try:
            app.prepare(ctx_id=0, det_size=self.det_size)
        except Exception:
            app.prepare(ctx_id=-1, det_size=self.det_size)
        self._app = app
        return self._app

    def detect_faces(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        app = self._ensure_app()
        faces = app.get(image_bgr)
        results: list[DetectedFace] = []
        for face in faces:
            if face.normed_embedding is None:
                continue
            bbox = tuple(float(x) for x in face.bbox.astype(float).tolist())
            score = float(face.det_score) if face.det_score is not None else 0.0
            results.append(DetectedFace(embedding=normalize_embedding(face.normed_embedding), score=score, bbox=bbox))
        return results

    def extract_embedding(self, image_bgr: np.ndarray) -> np.ndarray:
        faces = self.detect_faces(image_bgr)
        if not faces:
            raise ValueError("No face detected in the image.")
        # Pick the highest detection score as the registration face.
        best = max(faces, key=lambda item: item.score)
        return best.embedding


def read_image_bytes(data: bytes) -> np.ndarray:
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image bytes.")
    return image

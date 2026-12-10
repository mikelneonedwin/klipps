"""Shared deterministic test doubles and media builders."""

from __future__ import annotations

import cv2
import numpy as np

from src.face_engine import DetectedFace, normalize_embedding


class FakeFaceEngine:
    """Deterministic engine: registration images encode an embedding in pixel 0.

    Video frames are selected by mean brightness: <15 is Alice, <25 is Bobby,
    <40 is an unknown face, and anything brighter is treated as no face.
    """

    def __init__(self):
        self.embeddings_by_name: dict[str, np.ndarray] = {
            "alice": normalize_embedding(np.array([1.0, 0.0, 0.0])),
            "bobby": normalize_embedding(np.array([0.0, 1.0, 0.0])),
        }

    def detect_faces(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        marker = float(image_bgr.mean())
        if marker < 15:
            embedding = self.embeddings_by_name["alice"]
        elif marker < 25:
            embedding = self.embeddings_by_name["bobby"]
        elif marker < 40:
            embedding = normalize_embedding(np.array([0.0, 0.0, 1.0]))
        else:
            vec = image_bgr[0, 0, :].astype(np.float32) / 255.0
            if float(np.linalg.norm(vec)) == 0.0:
                return []
            if vec[2] > 0.5:
                embedding = self.embeddings_by_name["alice"]
            elif vec[1] > 0.5:
                embedding = self.embeddings_by_name["bobby"]
            else:
                embedding = normalize_embedding(vec)
        return [DetectedFace(embedding=embedding, score=0.99, bbox=(1.0, 2.0, 3.0, 4.0))]


def make_face_image(color_bgr: tuple[int, int, int]) -> bytes:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :] = color_bgr
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def make_video(frames: list[int], tmp_path) -> bytes:
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
    assert writer.isOpened()
    for marker in frames:
        writer.write(np.full((64, 64, 3), marker, dtype=np.uint8))
    writer.release()
    return path.read_bytes()

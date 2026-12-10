import sys
import types

import numpy as np
import pytest

from src.face_engine import InsightFaceEngine, cosine_similarity, normalize_embedding


def test_normalize_embedding_returns_unit_vector():
    vec = np.array([3.0, 4.0], dtype=np.float32)
    normed = normalize_embedding(vec)
    assert np.isclose(np.linalg.norm(normed), 1.0)
    assert np.allclose(normed, np.array([0.6, 0.8], dtype=np.float32))


def test_normalize_embedding_rejects_zero_vector():
    with pytest.raises(ValueError):
        normalize_embedding(np.array([0.0, 0.0, 0.0], dtype=np.float32))


def test_cosine_similarity_matches_expected_value():
    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([0.5, 0.5], dtype=np.float32)
    assert cosine_similarity(a, a) == pytest.approx(1.0)
    assert cosine_similarity(a, b) == pytest.approx(0.70710677, rel=1e-5)


class _FakeAnalysis:
    def __init__(self, detection):
        self.detection = detection
        self.prepare_calls = []
        self.get_calls = 0

    def prepare(self, ctx_id, det_size):
        self.prepare_calls.append((ctx_id, det_size))
        if ctx_id == 0:
            raise RuntimeError("GPU unavailable")

    def get(self, image_bgr):
        self.get_calls += 1
        return [self.detection] if self.detection is not None else []


def _install_fake_insightface(monkeypatch, app):
    module = types.ModuleType("insightface")
    app_module = types.ModuleType("insightface.app")
    app_module.FaceAnalysis = lambda name: app
    module.app = app_module
    monkeypatch.setitem(sys.modules, "insightface", module)
    monkeypatch.setitem(sys.modules, "insightface.app", app_module)


def test_insightface_engine_lazy_init_cpu_fallback_and_detection(monkeypatch):
    class Detection:
        normed_embedding = np.array([3.0, 4.0], dtype=np.float32)
        det_score = 0.87
        bbox = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

    app = _FakeAnalysis(Detection())
    _install_fake_insightface(monkeypatch, app)
    engine = InsightFaceEngine()

    assert engine._app is None
    faces = engine.detect_faces(np.zeros((8, 8, 3), dtype=np.uint8))
    assert len(faces) == 1
    assert faces[0].score == pytest.approx(0.87)
    assert faces[0].bbox == (1.0, 2.0, 3.0, 4.0)
    assert np.allclose(faces[0].embedding, np.array([0.6, 0.8], dtype=np.float32))
    assert app.prepare_calls == [(0, (640, 640)), (-1, (640, 640))]
    assert app.get_calls == 1
    engine.detect_faces(np.zeros((8, 8, 3), dtype=np.uint8))
    assert app.get_calls == 2
    assert len(app.prepare_calls) == 2


def test_insightface_engine_extract_embedding_uses_best_detection(monkeypatch):
    app = _FakeAnalysis(None)
    _install_fake_insightface(monkeypatch, app)
    engine = InsightFaceEngine()
    with pytest.raises(ValueError, match="No face detected"):
        engine.extract_embedding(np.zeros((8, 8, 3), dtype=np.uint8))

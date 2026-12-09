import numpy as np
import pytest

from attendance_face.face_engine import cosine_similarity, normalize_embedding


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

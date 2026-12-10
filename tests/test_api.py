from __future__ import annotations

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.api import create_app
from src.face_engine import DetectedFace, normalize_embedding


class FakeFaceEngine:
    def __init__(self):
        self.embeddings_by_name = {
            "alice": normalize_embedding(np.array([1.0, 0.0, 0.0])),
            "bobby": normalize_embedding(np.array([0.0, 1.0, 0.0])),
        }

    def extract_embedding(self, image_bgr: np.ndarray) -> np.ndarray:
        vec = image_bgr[0, 0, :].astype(np.float32) / 255.0
        if vec[2] > 0.5:
            return self.embeddings_by_name["alice"]
        if vec[1] > 0.5:
            return self.embeddings_by_name["bobby"]
        return normalize_embedding(np.array([1.0, 0.0, 0.0]))

    def detect_faces(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        marker = float(image_bgr.mean())
        if marker < 15:
            emb = self.embeddings_by_name["alice"]
        elif marker < 40:
            emb = normalize_embedding(np.array([0.0, 0.0, 1.0]))
        else:
            vec = image_bgr[0, 0, :].astype(np.float32) / 255.0
            if float(np.linalg.norm(vec)) == 0.0:
                return []
            if vec[2] > 0.5:
                emb = self.embeddings_by_name["alice"]
            elif vec[1] > 0.5:
                emb = self.embeddings_by_name["bobby"]
            else:
                emb = normalize_embedding(vec)
        return [DetectedFace(embedding=emb, score=0.99, bbox=(1, 2, 3, 4))]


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


def test_api_end_to_end_flow(tmp_path):
    app = create_app(db_path=tmp_path / "attendance.db", face_engine=FakeFaceEngine())
    client = TestClient(app)

    lecturer = client.post("/users", json={"name": "Lecturer", "email": "lec@example.com", "reg_number": "LEC1", "role": "lecturer"}).json()
    alice = client.post("/users", json={"name": "Alice", "email": "alice@example.com", "reg_number": "STU1", "role": "student"}).json()
    bobby = client.post("/users", json={"name": "Bobby", "email": "bobby@example.com", "reg_number": "STU2", "role": "student"}).json()

    r = client.post(f"/users/{alice['id']}/face", data={"actor_user_id": str(alice['id'])}, files={"photo": ("alice.jpg", make_face_image((0, 0, 255)), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["has_face"] is True
    assert body["has_face_photo"] is True

    r = client.post(f"/users/{bobby['id']}/face", data={"actor_user_id": str(bobby['id'])}, files={"photo": ("bobby.jpg", make_face_image((0, 255, 0)), "image/jpeg")})
    assert r.status_code == 200

    course = client.post("/courses", json={"lecturer_id": lecturer["id"], "actor_user_id": lecturer["id"], "code": "CSC101", "title": "Intro"}).json()
    r = client.post(f"/courses/{course['id']}/enrollments", json={"lecturer_id": lecturer["id"], "student_id": alice["id"]})
    assert r.status_code == 200
    r = client.post(f"/courses/{course['id']}/enrollments", json={"lecturer_id": lecturer["id"], "student_id": bobby["id"]})
    assert r.status_code == 200

    r = client.post(f"/lecturers/{lecturer['id']}/course-reps/{alice['id']}", json={"course_id": course["id"]})
    assert r.status_code == 200
    assert r.json()["is_course_rep"] is True

    session = client.post(
        "/sessions",
        json={"course_id": course["id"], "created_by": alice["id"], "metadata": {"venue": "Lab", "topic": "Week 1"}},
    ).json()

    video = make_video([10, 30], tmp_path)
    r = client.post(
        f"/sessions/{session['id']}/video",
        files={"video": ("class.mp4", video, "video/mp4")},
        data={"frame_stride": "1", "actor_user_id": str(alice["id"])},
    )
    assert r.status_code == 200
    body = r.json()
    assert any(rec["status"] == "present" and rec["student_id"] == alice["id"] for rec in body["records"])
    bobby_rows = [rec for rec in body["records"] if rec["student_id"] == bobby["id"]]
    assert len(bobby_rows) == 1
    assert bobby_rows[0]["status"] == "review"

    unknown_reviews = [rec for rec in body["records"] if rec["status"] == "review" and rec["student_id"] is None]
    assert len(unknown_reviews) == 1
    unknown_review = unknown_reviews[0]
    r = client.post(f"/sessions/{session['id']}/records/{unknown_review['id']}/resolve", json={"actor_user_id": alice["id"], "mark_present": False})
    assert r.status_code == 200
    # dismissed unknown detection is removed so it does not inflate attendance counts
    resolved_body = r.json()
    dismissed = [rec for rec in resolved_body["records"] if rec["id"] == unknown_review["id"]]
    assert dismissed == []

    bobby_review = [rec for rec in resolved_body["records"] if rec["student_id"] == bobby["id"] and rec["status"] == "review"][0]
    r = client.post(f"/sessions/{session['id']}/records/{bobby_review['id']}/resolve", json={"actor_user_id": alice["id"], "mark_present": False})
    assert r.status_code == 200

    r = client.post(f"/sessions/{session['id']}/submit", json={"actor_user_id": alice["id"]})
    assert r.status_code == 200
    assert r.json()["status"] == "submitted"

    r = client.get(f"/lecturers/{lecturer['id']}/sessions", params={"status": "submitted"})
    assert r.status_code == 200
    sessions = r.json()
    assert len(sessions) == 1
    assert sessions[0]["id"] == session["id"]

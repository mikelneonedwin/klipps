from __future__ import annotations

import cv2
import numpy as np

from attendance_face.db import connect, init_db
from attendance_face.face_engine import DetectedFace, normalize_embedding
from attendance_face.service import AttendanceError, AttendanceService


class FakeFaceEngine:
    """Deterministic face engine for unit tests.

    Registration images encode the desired embedding in the first three pixels.
    Video frames are mapped by frame mean value: 10 -> student A, 20 -> student B,
    30 -> unknown face.
    """

    def __init__(self):
        self.embeddings_by_name: dict[str, np.ndarray] = {
            "alice": normalize_embedding(np.array([1.0, 0.0, 0.0])),
            "bobby": normalize_embedding(np.array([0.0, 1.0, 0.0])),
        }

    def extract_embedding(self, image_bgr: np.ndarray) -> np.ndarray:
        # The test encodes the vector in the first pixel as floats scaled to 0-255.
        vec = image_bgr[0, 0, :].astype(np.float32) / 255.0
        if float(np.linalg.norm(vec)) == 0.0:
            raise ValueError("No face detected in the image.")
        # Map near-axis colors to stable embeddings.
        if vec[2] > 0.5:
            return self.embeddings_by_name["alice"]
        if vec[1] > 0.5:
            return self.embeddings_by_name["bobby"]
        return normalize_embedding(vec)

    def detect_faces(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        marker = float(image_bgr.mean())
        if marker < 15:
            emb = self.embeddings_by_name["alice"]
            score = 0.99
        elif marker < 25:
            emb = self.embeddings_by_name["bobby"]
            score = 0.98
        elif marker < 40:
            emb = normalize_embedding(np.array([0.0, 0.0, 1.0]))
            score = 0.95
        else:
            return []
        return [DetectedFace(embedding=emb, score=score, bbox=(1.0, 2.0, 3.0, 4.0))]


def make_service(tmp_path):
    conn = connect(tmp_path / "attendance.db")
    init_db(conn)
    svc = AttendanceService(conn=conn, face_engine=FakeFaceEngine(), data_dir=tmp_path / "data")
    return svc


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
        frame = np.full((64, 64, 3), marker, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path.read_bytes()


def seed_basic(svc: AttendanceService):
    lecturer = svc.create_user(name="Lecturer One", email="lecturer@example.com", reg_number="LEC001", role="lecturer")
    alice = svc.create_user(name="Alice", email="alice@example.com", reg_number="STU001", role="student")
    bobby = svc.create_user(name="Bobby", email="bobby@example.com", reg_number="STU002", role="student")
    svc.register_face(user_id=alice["id"], image_bytes=make_face_image((0, 0, 255)), filename="alice.jpg")
    svc.register_face(user_id=bobby["id"], image_bytes=make_face_image((0, 255, 0)), filename="bobby.jpg")
    svc.assign_course_rep(lecturer_id=lecturer["id"], student_id=alice["id"], is_course_rep=True)
    course = svc.create_course(lecturer_id=lecturer["id"], code="CSC101", title="Intro to CS")
    session = svc.create_attendance_session(course_id=course["id"], created_by=alice["id"], metadata={"week": 1})
    return lecturer, alice, bobby, course, session


def test_register_user_and_face(tmp_path):
    svc = make_service(tmp_path)
    student = svc.create_user(name="Alice", email="alice@example.com", reg_number="STU001", role="student")
    assert student["has_face"] is False

    updated = svc.register_face(user_id=student["id"], image_bytes=make_face_image((0, 0, 255)), filename="alice.jpg")
    assert updated["has_face"] is True
    assert updated["face_photo_path"].endswith("user_1.jpg")


def test_only_lecturer_can_assign_course_rep(tmp_path):
    svc = make_service(tmp_path)
    lecturer = svc.create_user(name="Lecturer", email="lecturer@example.com", reg_number="LEC001", role="lecturer")
    alice = svc.create_user(name="Alice", email="alice@example.com", reg_number="STU001", role="student")
    bobby = svc.create_user(name="Bobby", email="bobby@example.com", reg_number="STU002", role="student")

    updated = svc.assign_course_rep(lecturer_id=lecturer["id"], student_id=alice["id"], is_course_rep=True)
    assert updated["is_course_rep"] is True

    try:
        svc.assign_course_rep(lecturer_id=bobby["id"], student_id=alice["id"], is_course_rep=False)
        assert False, "expected permission error"
    except Exception as exc:
        assert "Only a lecturer" in str(exc)


def test_process_video_marks_present_and_flags_unknown_for_review(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, bobby, course, session = seed_basic(svc)

    # 10 -> alice, 30 -> unknown/review, no bobby frame.
    video = make_video([10, 30, 10], tmp_path)
    result = svc.process_session_video(session_id=session["id"], video_bytes=video, frame_stride=1)

    records = {(r["student_id"], r["status"]): r for r in result["records"] if r["student_id"] is not None}
    assert (alice["id"], "present") in records
    assert (bobby["id"], "absent") not in records
    review = [r for r in result["records"] if r["status"] == "review"]
    assert len(review) == 1
    assert review[0]["student_id"] is None


def test_resolve_review_and_submit(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, bobby, course, session = seed_basic(svc)
    video = make_video([10, 30], tmp_path)
    result = svc.process_session_video(session_id=session["id"], video_bytes=video, frame_stride=1)

    review = [r for r in result["records"] if r["status"] == "review"][0]
    # Dismiss the unknown face.
    svc.resolve_review_record(
        session_id=session["id"],
        record_id=review["id"],
        actor_user_id=alice["id"],
        student_id=None,
        mark_present=False,
    )
    submitted = svc.submit_session(session_id=session["id"], actor_user_id=alice["id"])
    assert submitted["status"] == "submitted"
    summary = svc.session_summary(session["id"])
    assert summary["counts"]["review"] == 0
    assert summary["counts"]["present"] == 1
    assert summary["counts"]["absent"] == 0

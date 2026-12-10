from __future__ import annotations

import cv2
import numpy as np

from src.db import connect, init_db
from src.face_engine import DetectedFace, normalize_embedding
from src.service import AttendanceError, AttendanceService


class FakeFaceEngine:
    """Deterministic face engine for unit tests.

    Registration images encode the desired embedding in the first three pixels.
    Video frames are mapped by frame mean value: <15 -> alice, <25 -> bobby, <40 -> unknown.
    """

    def __init__(self):
        self.embeddings_by_name: dict[str, np.ndarray] = {
            "alice": normalize_embedding(np.array([1.0, 0.0, 0.0])),
            "bobby": normalize_embedding(np.array([0.0, 1.0, 0.0])),
        }

    def extract_embedding(self, image_bgr: np.ndarray) -> np.ndarray:
        vec = image_bgr[0, 0, :].astype(np.float32) / 255.0
        if float(np.linalg.norm(vec)) == 0.0:
            raise ValueError("No face detected in the image.")
        if vec[2] > 0.5:
            return self.embeddings_by_name["alice"]
        if vec[1] > 0.5:
            return self.embeddings_by_name["bobby"]
        return normalize_embedding(vec)

    def detect_faces(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        marker = float(image_bgr.mean())
        # Registration images are solid colors; video frames use low marker values.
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
            vec = image_bgr[0, 0, :].astype(np.float32) / 255.0
            if float(np.linalg.norm(vec)) == 0.0:
                return []
            if vec[2] > 0.5:
                emb = self.embeddings_by_name["alice"]
                score = 0.99
            elif vec[1] > 0.5:
                emb = self.embeddings_by_name["bobby"]
                score = 0.98
            else:
                emb = normalize_embedding(vec)
                score = 0.95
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
    svc.register_face(user_id=alice["id"], actor_user_id=alice["id"], image_bytes=make_face_image((0, 0, 255)), filename="alice.jpg")
    svc.register_face(user_id=bobby["id"], actor_user_id=bobby["id"], image_bytes=make_face_image((0, 255, 0)), filename="bobby.jpg")
    course = svc.create_course(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], code="CSC101", title="Intro to CS")
    svc.enroll_student(lecturer_id=lecturer["id"], course_id=course["id"], student_id=alice["id"])
    svc.enroll_student(lecturer_id=lecturer["id"], course_id=course["id"], student_id=bobby["id"])
    svc.assign_course_rep(lecturer_id=lecturer["id"], student_id=alice["id"], course_id=course["id"], is_course_rep=True)
    session = svc.create_attendance_session(
        course_id=course["id"],
        created_by=alice["id"],
        metadata={"week": 1, "venue": "Lab"},
    )
    return lecturer, alice, bobby, course, session


def test_register_user_and_face(tmp_path):
    svc = make_service(tmp_path)
    student = svc.create_user(name="Alice", email="alice@example.com", reg_number="STU001", role="student")
    assert student["has_face"] is False

    updated = svc.register_face(user_id=student["id"], actor_user_id=student["id"], image_bytes=make_face_image((0, 0, 255)), filename="alice.jpg")
    assert updated["has_face"] is True
    assert updated["has_face_photo"] is True
    assert updated["face_photo_path"].endswith("user_1.jpg")


def test_only_lecturer_can_assign_course_rep(tmp_path):
    svc = make_service(tmp_path)
    lecturer = svc.create_user(name="Lecturer", email="lecturer@example.com", reg_number="LEC001", role="lecturer")
    alice = svc.create_user(name="Alice", email="alice@example.com", reg_number="STU001", role="student")
    bobby = svc.create_user(name="Bobby", email="bobby@example.com", reg_number="STU002", role="student")
    course = svc.create_course(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], code="CSC101", title="Intro to CS")

    updated = svc.assign_course_rep(lecturer_id=lecturer["id"], student_id=alice["id"], course_id=course["id"], is_course_rep=True)
    assert updated["is_course_rep"] is True
    assert course["id"] in updated["course_rep_course_ids"]

    try:
        svc.assign_course_rep(lecturer_id=bobby["id"], student_id=alice["id"], course_id=course["id"], is_course_rep=False)
        assert False, "expected permission error"
    except Exception as exc:
        assert "Only a lecturer" in str(exc)


def test_process_video_marks_present_absent_and_flags_unknown_for_review(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, bobby, course, session = seed_basic(svc)

    # 10 -> alice, 30 -> unknown/review, no bobby frame => bobby flagged for review.
    video = make_video([10, 30, 10], tmp_path)
    result = svc.process_session_video(session_id=session["id"], actor_user_id=alice["id"], video_bytes=video, frame_stride=1)

    records = {(r["student_id"], r["status"]): r for r in result["records"] if r["student_id"] is not None}
    assert (alice["id"], "present") in records
    assert (bobby["id"], "review") in records
    review = [r for r in result["records"] if r["status"] == "review"]
    assert any(r["student_id"] is None for r in review)
    assert any(r["student_id"] == bobby["id"] for r in review)


def test_resolve_no_face_student_review_can_be_marked_present(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, bobby, course, session = seed_basic(svc)
    # Remove bobby's face embedding to force no-face review.
    svc.conn.execute("UPDATE users SET face_embedding = NULL, face_photo = NULL, face_photo_path = NULL WHERE id = ?", (bobby["id"],))
    svc.conn.commit()
    video = make_video([10], tmp_path)  # only alice appears
    result = svc.process_session_video(session_id=session["id"], actor_user_id=alice["id"], video_bytes=video, frame_stride=1)
    bobby_review = [r for r in result["records"] if r["student_id"] == bobby["id"] and r["status"] == "review"][0]
    resolved = svc.resolve_review_record(
        session_id=session["id"],
        record_id=bobby_review["id"],
        actor_user_id=alice["id"],
        student_id=bobby["id"],
        mark_present=True,
    )
    records = {(r["student_id"], r["status"]) for r in resolved["records"] if r["student_id"] is not None}
    assert (bobby["id"], "present") in records
    assert (bobby["id"], "review") not in records


def test_resolve_review_and_submit(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, bobby, course, session = seed_basic(svc)
    video = make_video([10, 30], tmp_path)
    result = svc.process_session_video(session_id=session["id"], actor_user_id=alice["id"], video_bytes=video, frame_stride=1)

    # dismiss unknown face detection
    unknown_review = [r for r in result["records"] if r["status"] == "review" and r["student_id"] is None][0]
    svc.resolve_review_record(
        session_id=session["id"],
        record_id=unknown_review["id"],
        actor_user_id=alice["id"],
        student_id=None,
        mark_present=False,
    )
    # resolve unidentified enrolled student as absent
    bobby_review = [r for r in svc.get_session(session["id"])["records"] if r["status"] == "review" and r["student_id"] == bobby["id"]][0]
    svc.resolve_review_record(
        session_id=session["id"],
        record_id=bobby_review["id"],
        actor_user_id=alice["id"],
        student_id=bobby["id"],
        mark_present=False,
    )
    submitted = svc.submit_session(session_id=session["id"], actor_user_id=alice["id"])
    assert submitted["status"] == "submitted"
    summary = svc.session_summary(session["id"])
    assert summary["counts"]["review"] == 0
    assert summary["counts"]["present"] == 1
    assert summary["counts"]["absent"] == 1

    lecturer_view = svc.list_sessions_for_lecturer(lecturer_id=lecturer["id"], status="submitted")
    assert len(lecturer_view) == 1
    assert lecturer_view[0]["id"] == session["id"]


def test_course_rep_must_be_assigned_for_course(tmp_path):
    svc = make_service(tmp_path)
    lecturer = svc.create_user(name="Lecturer", email="lecturer@example.com", reg_number="LEC001", role="lecturer")
    alice = svc.create_user(name="Alice", email="alice@example.com", reg_number="STU001", role="student")
    course = svc.create_course(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], code="CSC101", title="Intro to CS")
    try:
        svc.create_attendance_session(course_id=course["id"], created_by=alice["id"], metadata={})
        assert False, "expected permission error"
    except Exception as exc:
        assert "assigned course representative" in str(exc)


def test_course_rep_can_create_session_with_course_metadata(tmp_path):
    svc = make_service(tmp_path)
    lecturer = svc.create_user(name="Lecturer", email="lecturer@example.com", reg_number="LEC001", role="lecturer")
    alice = svc.create_user(name="Alice", email="alice@example.com", reg_number="STU001", role="student")
    course = svc.create_course(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], code="CSC101", title="Intro to CS")
    svc.assign_course_rep(lecturer_id=lecturer["id"], student_id=alice["id"], course_id=course["id"], is_course_rep=True)

    session = svc.create_attendance_session(
        created_by=alice["id"],
        course_id=course["id"],
        metadata={"topic": "Week 1", "venue": "LT1"},
    )
    assert session["course_code"] == "CSC101"
    assert session["course_title"] == "Intro to CS"
    assert session["metadata"]["topic"] == "Week 1"
    assert session["session_date"]


def test_invalid_threshold_rejected(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, bobby, course, session = seed_basic(svc)
    video = make_video([10], tmp_path)
    try:
        svc.process_session_video(session_id=session["id"], actor_user_id=alice["id"], video_bytes=video, frame_stride=1, match_threshold=1.5)
        assert False, "expected validation error"
    except AttendanceError as exc:
        assert "match_threshold" in str(exc)

def test_non_rep_cannot_process_or_submit(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, bobby, course, session = seed_basic(svc)
    # create another student not rep
    charlie = svc.create_user(name="Charlie", email="charlie@example.com", reg_number="STU003", role="student")
    svc.enroll_student(lecturer_id=lecturer["id"], course_id=course["id"], student_id=charlie["id"])
    video = make_video([10, 30], tmp_path)
    try:
        svc.process_session_video(session_id=session["id"], actor_user_id=charlie["id"], video_bytes=video, frame_stride=1)
        assert False, "expected permission error"
    except Exception as exc:
        assert "course representative" in str(exc).lower()

    # process as rep, then try submit as non-rep
    svc.process_session_video(session_id=session["id"], actor_user_id=alice["id"], video_bytes=video, frame_stride=1)
    # resolve review first
    session_data = svc.get_session(session["id"])
    review = [r for r in session_data["records"] if r["status"] == "review"][0]
    svc.resolve_review_record(session_id=session["id"], record_id=review["id"], actor_user_id=alice["id"], student_id=None, mark_present=False)
    try:
        svc.submit_session(session_id=session["id"], actor_user_id=charlie["id"])
        assert False, "expected permission error"
    except Exception as exc:
        assert "course representative" in str(exc).lower()

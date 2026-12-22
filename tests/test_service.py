from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import pytest

from src.db import connect, init_db
from src.service import AttendanceError, AttendanceService, NotFoundError, PermissionDeniedError

from .helpers import FakeFaceEngine, make_face_image, make_video


def make_service(tmp_path):
    conn = connect(tmp_path / "attendance.db")
    init_db(conn)
    svc = AttendanceService(conn=conn, face_engine=FakeFaceEngine(), data_dir=tmp_path / "data")
    return svc


def seed_basic(svc: AttendanceService):
    lecturer = svc.create_user(name="Lecturer One", email="lecturer@example.com", reg_number="LEC001", role="lecturer")
    alice = svc.create_user(name="Alice", email="alice@example.com", reg_number="STU001", role="student")
    bobby = svc.create_user(name="Bobby", email="bobby@example.com", reg_number="STU002", role="student")
    svc.register_face(user_id=alice["id"], actor_user_id=alice["id"], image_bytes=make_face_image((0, 0, 255)), filename="alice.jpg")
    svc.register_face(user_id=bobby["id"], actor_user_id=bobby["id"], image_bytes=make_face_image((0, 255, 0)), filename="bobby.jpg")
    course = svc.create_course(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], code="CSC101", title="Intro to CS")
    svc.enroll_student(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], course_id=course["id"], student_id=alice["id"])
    svc.enroll_student(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], course_id=course["id"], student_id=bobby["id"])
    svc.assign_course_rep(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], student_id=alice["id"], course_id=course["id"], is_course_rep=True)
    session = svc.create_attendance_session(
        course_id=course["id"],
        created_by=alice["id"],
        metadata={"week": 1, "venue": "Lab"},
    )
    return lecturer, alice, bobby, course, session


def unenroll_after_permission_check(*, svc, monkeypatch, course_id: int, student_id: int) -> None:
    require_rep = svc._require_course_rep_for_session

    def check_then_unenroll(*, session_id: int, actor_user_id: int):
        session = require_rep(session_id=session_id, actor_user_id=actor_user_id)
        with svc.conn.transaction():
            svc.conn.execute(
                "DELETE FROM enrollments WHERE course_id = ? AND student_id = ?",
                (course_id, student_id),
            )
        return session

    monkeypatch.setattr(svc, "_require_course_rep_for_session", check_then_unenroll)


def test_register_user_and_face(tmp_path):
    svc = make_service(tmp_path)
    student = svc.create_user(name="Alice", email="alice@example.com", reg_number="STU001", role="student")
    assert student["has_face"] is False

    updated = svc.register_face(user_id=student["id"], actor_user_id=student["id"], image_bytes=make_face_image((0, 0, 255)), filename="alice.jpg")
    assert updated["has_face"] is True
    assert updated["has_face_photo"] is True
    assert "face_photo_path" not in updated
    photo_path = svc.conn.execute("SELECT face_photo_path FROM users WHERE id = ?", (student["id"],)).fetchone()["face_photo_path"]
    assert "user_1_" in photo_path
    assert photo_path.endswith(".jpg")


def test_replaced_face_photo_removes_old_file(tmp_path):
    svc = make_service(tmp_path)
    student = svc.create_user(name="Alice", email="alice@example.com", reg_number="STU001", role="student")
    svc.register_face(user_id=student["id"], actor_user_id=student["id"], image_bytes=make_face_image((0, 0, 255)), filename="alice.jpg")
    first_path = svc.conn.execute("SELECT face_photo_path FROM users WHERE id = ?", (student["id"],)).fetchone()["face_photo_path"]
    svc.register_face(user_id=student["id"], actor_user_id=student["id"], image_bytes=make_face_image((0, 0, 255)), filename="alice.png")
    second_path = svc.conn.execute("SELECT face_photo_path FROM users WHERE id = ?", (student["id"],)).fetchone()["face_photo_path"]
    assert "user_1_" in first_path and first_path.endswith(".jpg")
    assert "user_1_" in second_path and second_path.endswith(".png")
    assert not Path(first_path).exists()
    assert Path(second_path).exists()


def test_failed_identical_face_upload_preserves_existing_photo(tmp_path):
    svc = make_service(tmp_path)
    student = svc.create_user(name="Alice", email="alice@example.com", reg_number="STU001", role="student")
    image_bytes = make_face_image((0, 0, 255))
    svc.register_face(user_id=student["id"], actor_user_id=student["id"], image_bytes=image_bytes, filename="alice.jpg")
    photo_path = svc.conn.execute(
        "SELECT face_photo_path FROM users WHERE id = ?", (student["id"],)
    ).fetchone()["face_photo_path"]
    svc.conn.execute(
        "CREATE TRIGGER fail_face_update BEFORE UPDATE OF face_embedding ON users "
        "BEGIN SELECT RAISE(ABORT, 'injected face update failure'); END"
    )
    svc.conn.commit()

    with pytest.raises(sqlite3.IntegrityError, match="injected face update failure"):
        svc.register_face(
            user_id=student["id"],
            actor_user_id=student["id"],
            image_bytes=image_bytes,
            filename="alice.jpg",
        )

    assert Path(photo_path).read_bytes() == image_bytes


def test_lecturer_face_assist_requires_enrollment(tmp_path):
    svc = make_service(tmp_path)
    lecturer = svc.create_user(name="Lecturer", email="lecturer@example.com", reg_number="LEC001", role="lecturer")
    student = svc.create_user(name="Alice", email="alice@example.com", reg_number="STU001", role="student")
    with pytest.raises(AttendanceError, match="enrolled in their course"):
        svc.register_face(user_id=student["id"], actor_user_id=lecturer["id"], image_bytes=make_face_image((0, 0, 255)), filename="alice.jpg")
    course = svc.create_course(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], code="CSC101", title="Intro to CS")
    svc.enroll_student(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], course_id=course["id"], student_id=student["id"])
    assisted = svc.register_face(user_id=student["id"], actor_user_id=lecturer["id"], image_bytes=make_face_image((0, 0, 255)), filename="alice.jpg")
    assert assisted["has_face"] is True


def test_only_lecturer_can_assign_course_rep(tmp_path):
    svc = make_service(tmp_path)
    lecturer = svc.create_user(name="Lecturer", email="lecturer@example.com", reg_number="LEC001", role="lecturer")
    alice = svc.create_user(name="Alice", email="alice@example.com", reg_number="STU001", role="student")
    bobby = svc.create_user(name="Bobby", email="bobby@example.com", reg_number="STU002", role="student")
    course = svc.create_course(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], code="CSC101", title="Intro to CS")
    svc.enroll_student(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], course_id=course["id"], student_id=alice["id"])

    updated = svc.assign_course_rep(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], student_id=alice["id"], course_id=course["id"], is_course_rep=True)
    assert updated["is_course_rep"] is True
    assert course["id"] in updated["course_rep_course_ids"]

    with pytest.raises(AttendanceError, match="Only a lecturer"):
        svc.assign_course_rep(lecturer_id=bobby["id"], actor_user_id=bobby["id"], student_id=alice["id"], course_id=course["id"], is_course_rep=False)


def test_assign_course_rep_requires_enrollment(tmp_path):
    svc = make_service(tmp_path)
    lecturer = svc.create_user(name="Lecturer", email="lecturer@example.com", reg_number="LEC001", role="lecturer")
    student = svc.create_user(name="Alice", email="alice@example.com", reg_number="STU001", role="student")
    course = svc.create_course(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], code="CSC101", title="Intro to CS")

    with pytest.raises(AttendanceError, match="must be enrolled in the course"):
        svc.assign_course_rep(
            lecturer_id=lecturer["id"],
            actor_user_id=lecturer["id"],
            student_id=student["id"],
            course_id=course["id"],
        )


def test_process_video_marks_present_absent_and_flags_unknown_for_review(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, bobby, course, session = seed_basic(svc)

    # 10 -> alice, 30 -> unknown/review, no bobby frame => bobby marked absent.
    video = make_video([10, 30, 10], tmp_path)
    result = svc.process_session_video(session_id=session["id"], actor_user_id=alice["id"], video_bytes=video, frame_stride=1)

    records = {(r["student_id"], r["status"]): r for r in result["records"] if r["student_id"] is not None}
    assert (alice["id"], "present") in records
    assert (bobby["id"], "absent") in records
    review = [r for r in result["records"] if r["status"] == "review"]
    assert any(r["student_id"] is None for r in review)
    assert not any(r["student_id"] == bobby["id"] for r in review)


def test_resolve_no_face_student_review_can_be_marked_present(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, bobby, course, session = seed_basic(svc)
    svc.conn.execute("UPDATE users SET face_embedding = NULL, face_photo = NULL, face_photo_path = NULL WHERE id = ?", (bobby["id"],))
    svc.conn.commit()
    video = make_video([10], tmp_path)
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


def test_resolving_unknown_into_existing_present_keeps_best_confidence(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, bobby, course, session = seed_basic(svc)
    video = make_video([10], tmp_path)
    result = svc.process_session_video(session_id=session["id"], actor_user_id=alice["id"], video_bytes=video, frame_stride=1)
    alice_record = [r for r in result["records"] if r["student_id"] == alice["id"] and r["status"] == "present"][0]
    # Lower the present confidence so the anonymous review's value wins.
    svc.conn.execute("UPDATE attendance_records SET confidence = 0.5 WHERE id = ?", (alice_record["id"],))
    cur = svc.conn.execute(
        "INSERT INTO attendance_records (session_id, student_id, status, confidence, evidence_json) VALUES (?, NULL, 'review', ?, ?)",
        (session["id"], 0.95, "{}"),
    )
    svc.conn.commit()
    resolved = svc.resolve_review_record(
        session_id=session["id"],
        record_id=int(cur.lastrowid),
        actor_user_id=alice["id"],
        student_id=alice["id"],
        mark_present=True,
    )
    alice_records = [r for r in resolved["records"] if r["student_id"] == alice["id"]]
    assert len(alice_records) == 1
    assert alice_records[0]["status"] == "present"
    assert float(alice_records[0]["confidence"]) == 0.95


def test_resolve_review_and_submit(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, bobby, course, session = seed_basic(svc)
    video = make_video([10, 30], tmp_path)
    result = svc.process_session_video(session_id=session["id"], actor_user_id=alice["id"], video_bytes=video, frame_stride=1)

    unknown_review = [r for r in result["records"] if r["status"] == "review" and r["student_id"] is None][0]
    svc.resolve_review_record(session_id=session["id"], record_id=unknown_review["id"], actor_user_id=alice["id"], student_id=None, mark_present=False)
    # Bobby was never detected, so he is absent; the rep can still flip him to present.
    bobby_absent = [r for r in svc.get_session(session["id"])["records"] if r["status"] == "absent" and r["student_id"] == bobby["id"]][0]
    svc.resolve_review_record(session_id=session["id"], record_id=bobby_absent["id"], actor_user_id=alice["id"], student_id=bobby["id"], mark_present=True)
    submitted = svc.submit_session(session_id=session["id"], actor_user_id=alice["id"])
    assert submitted["status"] == "submitted"
    summary = svc.session_summary(session_id=session["id"], actor_user_id=alice["id"])
    assert summary["counts"]["review"] == 0
    assert summary["counts"]["present"] == 2
    assert summary["counts"]["absent"] == 0

    lecturer_view = svc.list_sessions_for_lecturer(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], status="submitted")
    assert len(lecturer_view) == 1
    assert lecturer_view[0]["id"] == session["id"]


def test_course_rep_must_be_assigned_for_course(tmp_path):
    svc = make_service(tmp_path)
    lecturer = svc.create_user(name="Lecturer", email="lecturer@example.com", reg_number="LEC001", role="lecturer")
    alice = svc.create_user(name="Alice", email="alice@example.com", reg_number="STU001", role="student")
    course = svc.create_course(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], code="CSC101", title="Intro to CS")
    with pytest.raises(AttendanceError, match="assigned course representative"):
        svc.create_attendance_session(course_id=course["id"], created_by=alice["id"], metadata={})


def test_course_rep_sets_session_course_name_and_title(tmp_path):
    svc = make_service(tmp_path)
    lecturer = svc.create_user(name="Lecturer", email="lecturer@example.com", reg_number="LEC001", role="lecturer")
    alice = svc.create_user(name="Alice", email="alice@example.com", reg_number="STU001", role="student")
    course = svc.create_course(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], code="CSC101", title="Intro to CS")
    svc.enroll_student(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], course_id=course["id"], student_id=alice["id"])
    svc.assign_course_rep(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], student_id=alice["id"], course_id=course["id"], is_course_rep=True)

    session = svc.create_attendance_session(
        created_by=alice["id"],
        course_id=course["id"],
        metadata={
            "topic": "Week 1",
            "venue": "LT1",
            "course_name": "Intro to Computing",
            "course_title": "Data Structures",
        },
    )
    assert session["course_name"] == "Intro to Computing"
    assert session["course_title"] == "Data Structures"
    assert session["course_code"] == "CSC101"
    assert session["metadata"]["topic"] == "Week 1"
    assert session["metadata"]["course_title"] == "Data Structures"
    assert session["session_date"]

    # The canonical course record stays lecturer-owned.
    with pytest.raises(AttendanceError):
        svc.update_course(course_id=course["id"], actor_user_id=alice["id"], title="Renamed")
    # The lecturer can still rename it.
    renamed = svc.update_course(course_id=course["id"], actor_user_id=lecturer["id"], title="Renamed")
    assert renamed["title"] == "Renamed"


def test_top_level_course_labels_are_used(tmp_path):
    svc = make_service(tmp_path)
    lecturer = svc.create_user(name="Lecturer", email="lecturer@example.com", reg_number="LEC001", role="lecturer")
    alice = svc.create_user(name="Alice", email="alice@example.com", reg_number="STU001", role="student")
    course = svc.create_course(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], code="CSC101", title="Intro to CS")
    svc.enroll_student(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], course_id=course["id"], student_id=alice["id"])
    svc.assign_course_rep(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], student_id=alice["id"], course_id=course["id"], is_course_rep=True)

    session = svc.create_attendance_session(
        created_by=alice["id"],
        course_id=course["id"],
        course_name="Computing I",
        course_title="Algorithms",
        metadata={"week": 2},
    )
    assert session["course_name"] == "Computing I"
    assert session["course_title"] == "Algorithms"


def test_draft_session_can_be_reprocessed_after_new_enrollment(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, bobby, course, session = seed_basic(svc)
    # Bobby is un-enrolled before processing, then enrolled afterwards.
    svc.conn.execute("DELETE FROM enrollments WHERE course_id = ? AND student_id = ?", (course["id"], bobby["id"]))
    svc.conn.commit()
    svc.process_session_video(session_id=session["id"], actor_user_id=alice["id"], video_bytes=make_video([10], tmp_path), frame_stride=1)
    svc.enroll_student(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], course_id=course["id"], student_id=bobby["id"])
    # Reprocessing a draft replaces records and includes the new student.
    result = svc.process_session_video(session_id=session["id"], actor_user_id=alice["id"], video_bytes=make_video([10], tmp_path), frame_stride=1)
    assert any(r["student_id"] == bobby["id"] for r in result["records"])


def test_failed_identical_video_reprocess_preserves_previous_file_and_records(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, _, _, session = seed_basic(svc)
    video_bytes = make_video([10], tmp_path)
    svc.process_session_video(
        session_id=session["id"],
        actor_user_id=alice["id"],
        video_bytes=video_bytes,
        frame_stride=1,
    )
    video_path = svc.conn.execute(
        "SELECT video_path FROM attendance_sessions WHERE id = ?", (session["id"],)
    ).fetchone()["video_path"]
    records_before = [
        tuple(row)
        for row in svc.conn.execute(
            "SELECT student_id, status, evidence_json FROM attendance_records WHERE session_id = ? ORDER BY id",
            (session["id"],),
        ).fetchall()
    ]
    svc.conn.execute(
        "CREATE TRIGGER fail_record_insert BEFORE INSERT ON attendance_records "
        "BEGIN SELECT RAISE(ABORT, 'injected attendance insert failure'); END"
    )
    svc.conn.commit()

    with pytest.raises(AttendanceError, match="injected attendance insert failure"):
        svc.process_session_video(
            session_id=session["id"],
            actor_user_id=alice["id"],
            video_bytes=video_bytes,
            frame_stride=1,
        )

    records_after = [
        tuple(row)
        for row in svc.conn.execute(
            "SELECT student_id, status, evidence_json FROM attendance_records WHERE session_id = ? ORDER BY id",
            (session["id"],),
        ).fetchall()
    ]
    failed = svc.get_session(session["id"])
    assert Path(video_path).read_bytes() == video_bytes
    assert records_after == records_before
    assert failed["status"] == "draft"
    assert failed["processing_error"] == "injected attendance insert failure"

    svc.conn.execute("DROP TRIGGER fail_record_insert")
    svc.conn.commit()
    recovered = svc.process_session_video(
        session_id=session["id"],
        actor_user_id=alice["id"],
        video_bytes=video_bytes,
        frame_stride=1,
    )
    assert recovered["status"] == "draft"
    assert recovered["processing_error"] is None


def test_video_processing_rechecks_rep_after_inference(tmp_path, monkeypatch):
    svc = make_service(tmp_path)
    _, alice, _, course, session = seed_basic(svc)
    scan_video = svc._scan_video

    def scan_then_unenroll(**kwargs):
        result = scan_video(**kwargs)
        with svc.conn.transaction():
            svc.conn.execute(
                "DELETE FROM enrollments WHERE course_id = ? AND student_id = ?",
                (course["id"], alice["id"]),
            )
        return result

    monkeypatch.setattr(svc, "_scan_video", scan_then_unenroll)
    with pytest.raises(AttendanceError, match="course representative"):
        svc.process_session_video(
            session_id=session["id"],
            actor_user_id=alice["id"],
            video_bytes=make_video([10], tmp_path),
            frame_stride=1,
        )

    assert svc.get_session(session["id"])["status"] == "draft"
    assert svc.conn.execute(
        "SELECT COUNT(*) AS count FROM attendance_records WHERE session_id = ?",
        (session["id"],),
    ).fetchone()["count"] == 0


def test_submit_requires_every_enrolled_student_recorded(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, bobby, course, session = seed_basic(svc)
    # Remove bobby so only alice is enrolled, then record only an unknown face.
    svc.conn.execute("DELETE FROM enrollments WHERE course_id = ? AND student_id = ?", (course["id"], bobby["id"]))
    svc.conn.commit()
    video = make_video([30], tmp_path)
    result = svc.process_session_video(session_id=session["id"], actor_user_id=alice["id"], video_bytes=video, frame_stride=1)
    for record in result["records"]:
        if record["status"] == "review":
            svc.resolve_review_record(
                session_id=session["id"],
                record_id=record["id"],
                actor_user_id=alice["id"],
                student_id=None,
                mark_present=False,
            )
    # Remove the enrolled student's record but keep a non-review row so the
    # session is not treated as unprocessed.
    svc.conn.execute("DELETE FROM attendance_records WHERE session_id = ? AND student_id IS NOT NULL", (session["id"],))
    svc.conn.execute(
        "INSERT INTO attendance_records (session_id, student_id, status, evidence_json) VALUES (?, NULL, 'absent', '{}')",
        (session["id"],),
    )
    svc.conn.commit()
    # One enrolled student (alice) has no record at all, so submission is blocked.
    with pytest.raises(AttendanceError, match="Every enrolled student"):
        svc.submit_session(session_id=session["id"], actor_user_id=alice["id"])


def test_submit_rejects_records_for_students_removed_from_roster(tmp_path):
    svc = make_service(tmp_path)
    _, alice, bobby, course, session = seed_basic(svc)
    svc.process_session_video(
        session_id=session["id"],
        actor_user_id=alice["id"],
        video_bytes=make_video([10], tmp_path),
        frame_stride=1,
    )
    svc.conn.execute(
        "DELETE FROM enrollments WHERE course_id = ? AND student_id = ?",
        (course["id"], bobby["id"]),
    )
    svc.conn.commit()

    with pytest.raises(AttendanceError, match="no longer enrolled"):
        svc.submit_session(session_id=session["id"], actor_user_id=alice["id"])

    assert svc.get_session(session["id"])["status"] == "draft"
    assert any(
        record["student_id"] == bobby["id"]
        for record in svc.get_session(session["id"])["records"]
    )


def test_enroll_student_requires_matching_actor(tmp_path):
    svc = make_service(tmp_path)
    lecturer = svc.create_user(name="Lecturer", email="lecturer@example.com", reg_number="LEC001", role="lecturer")
    other = svc.create_user(name="Other", email="other@example.com", reg_number="LEC002", role="lecturer")
    alice = svc.create_user(name="Alice", email="alice@example.com", reg_number="STU001", role="student")
    course = svc.create_course(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], code="CSC101", title="Intro to CS")
    with pytest.raises(AttendanceError, match="enroll students"):
        svc.enroll_student(lecturer_id=lecturer["id"], actor_user_id=other["id"], course_id=course["id"], student_id=alice["id"])
    first = svc.enroll_student(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], course_id=course["id"], student_id=alice["id"])
    second = svc.enroll_student(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], course_id=course["id"], student_id=alice["id"])
    assert first["created"] is True
    assert second["created"] is False


def test_review_cannot_be_resolved_while_processing(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, bobby, course, session = seed_basic(svc)
    video = make_video([10, 30], tmp_path)
    result = svc.process_session_video(session_id=session["id"], actor_user_id=alice["id"], video_bytes=video, frame_stride=1)
    review = [r for r in result["records"] if r["status"] == "review"][0]
    svc.conn.execute("UPDATE attendance_sessions SET status = 'processing' WHERE id = ?", (session["id"],))
    svc.conn.commit()
    with pytest.raises(AttendanceError, match="draft"):
        svc.resolve_review_record(session_id=session["id"], record_id=review["id"], actor_user_id=alice["id"], student_id=None, mark_present=False)


def test_stale_processing_session_is_reset_on_startup(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, bobby, course, session = seed_basic(svc)
    svc.conn.execute("UPDATE attendance_sessions SET status = 'processing' WHERE id = ?", (session["id"],))
    svc.conn.commit()
    init_db(svc.conn)
    stale = svc.get_session(session["id"])
    assert stale["status"] == "draft"
    assert "interrupted" in stale["processing_error"]


def test_list_users_rejects_unknown_role(tmp_path):
    svc = make_service(tmp_path)
    with pytest.raises(AttendanceError, match="Role must be"):
        svc.list_users(role="admin")


def test_session_read_is_scoped(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, bobby, course, session = seed_basic(svc)
    outsider = svc.create_user(name="Outsider", email="outsider@example.com", reg_number="STU009", role="student")

    svc.assert_can_view_session(session_id=session["id"], actor_user_id=alice["id"])
    svc.assert_can_view_session(session_id=session["id"], actor_user_id=lecturer["id"])
    with pytest.raises(AttendanceError, match="course lecturer or assigned"):
        svc.assert_can_view_session(session_id=session["id"], actor_user_id=outsider["id"])


def test_unenrolled_representative_loses_course_access(tmp_path):
    svc = make_service(tmp_path)
    _, alice, _, course, session = seed_basic(svc)
    svc.conn.execute(
        "DELETE FROM enrollments WHERE course_id = ? AND student_id = ?",
        (course["id"], alice["id"]),
    )
    svc.conn.commit()

    with pytest.raises(AttendanceError, match="course lecturer or assigned"):
        svc.assert_can_view_session(session_id=session["id"], actor_user_id=alice["id"])
    with pytest.raises(AttendanceError, match="course representative"):
        svc.process_session_video(
            session_id=session["id"],
            actor_user_id=alice["id"],
            video_bytes=make_video([10], tmp_path),
            frame_stride=1,
        )
    assert svc.get_user(alice["id"])["is_course_rep"] is False
    assert alice["id"] not in svc.list_courses()[0]["course_rep_student_ids"]


def test_unenrolled_representative_cannot_resolve_review(tmp_path, monkeypatch):
    svc = make_service(tmp_path)
    _, alice, _, course, session = seed_basic(svc)
    result = svc.process_session_video(
        session_id=session["id"],
        actor_user_id=alice["id"],
        video_bytes=make_video([10, 30], tmp_path),
        frame_stride=1,
    )
    review = next(record for record in result["records"] if record["status"] == "review")
    unenroll_after_permission_check(
        svc=svc,
        monkeypatch=monkeypatch,
        course_id=course["id"],
        student_id=alice["id"],
    )

    with pytest.raises(AttendanceError, match="course representative"):
        svc.resolve_review_record(
            session_id=session["id"],
            record_id=review["id"],
            actor_user_id=alice["id"],
            student_id=None,
            mark_present=False,
        )

    current = svc.conn.execute(
        "SELECT status FROM attendance_records WHERE id = ?", (review["id"],)
    ).fetchone()
    assert current["status"] == "review"


def test_unenrolled_representative_cannot_submit(tmp_path, monkeypatch):
    svc = make_service(tmp_path)
    _, alice, _, course, session = seed_basic(svc)
    svc.process_session_video(
        session_id=session["id"],
        actor_user_id=alice["id"],
        video_bytes=make_video([10], tmp_path),
        frame_stride=1,
    )
    unenroll_after_permission_check(
        svc=svc,
        monkeypatch=monkeypatch,
        course_id=course["id"],
        student_id=alice["id"],
    )

    with pytest.raises(AttendanceError, match="course representative"):
        svc.submit_session(session_id=session["id"], actor_user_id=alice["id"])

    assert svc.get_session(session["id"])["status"] == "draft"


def test_session_creation_rechecks_rep_inside_insert_transaction(tmp_path, monkeypatch):
    svc = make_service(tmp_path)
    _, alice, _, course, _ = seed_basic(svc)
    require_rep = svc._require_course_rep

    def check_then_unenroll(*, course_id: int, actor_user_id: int, message: str):
        actor = require_rep(course_id=course_id, actor_user_id=actor_user_id, message=message)
        with svc.conn.transaction():
            svc.conn.execute(
                "DELETE FROM enrollments WHERE course_id = ? AND student_id = ?",
                (course_id, actor_user_id),
            )
        return actor

    monkeypatch.setattr(svc, "_require_course_rep", check_then_unenroll)
    sessions_before = svc.conn.execute(
        "SELECT COUNT(*) AS count FROM attendance_sessions"
    ).fetchone()["count"]

    with pytest.raises(AttendanceError, match="assigned course representative"):
        svc.create_attendance_session(
            course_id=course["id"],
            created_by=alice["id"],
            metadata={"week": 2},
        )

    sessions_after = svc.conn.execute(
        "SELECT COUNT(*) AS count FROM attendance_sessions"
    ).fetchone()["count"]
    assert sessions_after == sessions_before


def test_invalid_threshold_rejected(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, bobby, course, session = seed_basic(svc)
    video = make_video([10], tmp_path)
    with pytest.raises(AttendanceError, match="match_threshold"):
        svc.process_session_video(session_id=session["id"], actor_user_id=alice["id"], video_bytes=video, frame_stride=1, match_threshold=1.5)


def test_non_rep_cannot_process_or_submit(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, bobby, course, session = seed_basic(svc)
    charlie = svc.create_user(name="Charlie", email="charlie@example.com", reg_number="STU003", role="student")
    svc.enroll_student(lecturer_id=lecturer["id"], actor_user_id=lecturer["id"], course_id=course["id"], student_id=charlie["id"])
    video = make_video([10, 30], tmp_path)
    with pytest.raises(AttendanceError, match="course representative"):
        svc.process_session_video(session_id=session["id"], actor_user_id=charlie["id"], video_bytes=video, frame_stride=1)

    svc.process_session_video(session_id=session["id"], actor_user_id=alice["id"], video_bytes=video, frame_stride=1)
    review = [r for r in svc.get_session(session["id"])["records"] if r["status"] == "review"][0]
    svc.resolve_review_record(session_id=session["id"], record_id=review["id"], actor_user_id=alice["id"], student_id=None, mark_present=False)
    with pytest.raises(AttendanceError, match="course representative"):
        svc.submit_session(session_id=session["id"], actor_user_id=charlie["id"])


def test_second_video_upload_is_rejected_while_processing(tmp_path, monkeypatch):
    svc = make_service(tmp_path)
    _, alice, _, _, session = seed_basic(svc)
    video = make_video([10], tmp_path)
    entered = threading.Event()
    release = threading.Event()
    original = svc._run_video_job

    def blocking_job(**kwargs):
        entered.set()
        assert release.wait(5)
        return original(**kwargs)

    monkeypatch.setattr(svc, "_run_video_job", blocking_job)
    accepted = svc.start_session_video_processing(
        session_id=session["id"],
        actor_user_id=alice["id"],
        video_bytes=video,
        frame_stride=1,
    )
    assert accepted == {"session_id": session["id"], "status": "processing"}
    assert entered.wait(5)

    with pytest.raises(AttendanceError, match="being processed"):
        svc.start_session_video_processing(
            session_id=session["id"],
            actor_user_id=alice["id"],
            video_bytes=video,
            frame_stride=1,
        )

    release.set()
    svc.wait_for_video_jobs(timeout=5)
    assert svc.get_session(session["id"])["status"] == "draft"


def test_session_status_reports_processing_state_and_error(tmp_path):
    svc = make_service(tmp_path)
    _, alice, _, _, session = seed_basic(svc)
    outsider = svc.create_user(name="Outsider", email="outsider@example.com", reg_number="STU009", role="student")
    svc.conn.execute(
        "UPDATE attendance_sessions SET status = 'processing', processing_error = 'engine crashed' WHERE id = ?",
        (session["id"],),
    )
    svc.conn.commit()

    assert svc.session_status(session_id=session["id"], actor_user_id=alice["id"]) == {
        "session_id": session["id"],
        "status": "processing",
        "processing_error": "engine crashed",
    }
    with pytest.raises(PermissionDeniedError):
        svc.session_status(session_id=session["id"], actor_user_id=outsider["id"])


def test_unenroll_guards_and_cleans_representative(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, bobby, course, _ = seed_basic(svc)
    other = svc.create_user(name="Other", email="other@example.com", reg_number="LEC002", role="lecturer")

    with pytest.raises(AttendanceError, match="own courses"):
        svc.unenroll_student(
            lecturer_id=other["id"],
            actor_user_id=other["id"],
            course_id=course["id"],
            student_id=bobby["id"],
        )

    result = svc.unenroll_student(
        lecturer_id=lecturer["id"],
        actor_user_id=lecturer["id"],
        course_id=course["id"],
        student_id=alice["id"],
    )
    assert result == {"course_id": course["id"], "student_id": alice["id"], "removed": True}
    saved = svc.list_courses()[0]
    assert alice["id"] not in saved["enrolled_student_ids"]
    assert alice["id"] not in saved["course_rep_student_ids"]
    assert svc.get_user(alice["id"])["is_course_rep"] is False

    with pytest.raises(NotFoundError, match="Enrollment not found"):
        svc.unenroll_student(
            lecturer_id=lecturer["id"],
            actor_user_id=lecturer["id"],
            course_id=course["id"],
            student_id=alice["id"],
        )


def test_unenroll_blocks_open_session_records_but_keeps_submitted_history(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, bobby, course, session = seed_basic(svc)
    svc.process_session_video(
        session_id=session["id"],
        actor_user_id=alice["id"],
        video_bytes=make_video([10], tmp_path),
        frame_stride=1,
    )

    with pytest.raises(AttendanceError, match="open session"):
        svc.unenroll_student(
            lecturer_id=lecturer["id"],
            actor_user_id=lecturer["id"],
            course_id=course["id"],
            student_id=bobby["id"],
        )

    svc.submit_session(session_id=session["id"], actor_user_id=alice["id"])
    svc.unenroll_student(
        lecturer_id=lecturer["id"],
        actor_user_id=lecturer["id"],
        course_id=course["id"],
        student_id=bobby["id"],
    )
    history = svc.list_student_attendance(student_id=bobby["id"], actor_user_id=bobby["id"])
    assert len(history) == 1
    assert history[0]["session_id"] == session["id"]
    assert history[0]["status"] == "absent"


def test_delete_draft_session_removes_records_and_video(tmp_path):
    svc = make_service(tmp_path)
    _, alice, _, _, session = seed_basic(svc)
    svc.process_session_video(
        session_id=session["id"],
        actor_user_id=alice["id"],
        video_bytes=make_video([10], tmp_path),
        frame_stride=1,
    )
    video_path = svc.conn.execute(
        "SELECT video_path FROM attendance_sessions WHERE id = ?", (session["id"],)
    ).fetchone()["video_path"]

    assert svc.delete_session(session_id=session["id"], actor_user_id=alice["id"]) == {
        "session_id": session["id"],
        "deleted": True,
    }
    assert not Path(video_path).exists()
    assert svc.conn.execute(
        "SELECT COUNT(*) AS count FROM attendance_records WHERE session_id = ?", (session["id"],)
    ).fetchone()["count"] == 0
    with pytest.raises(NotFoundError):
        svc.get_session(session["id"])


def test_delete_session_guards_access_and_submitted(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, _, _, session = seed_basic(svc)
    outsider = svc.create_user(name="Outsider", email="outsider@example.com", reg_number="STU009", role="student")

    with pytest.raises(PermissionDeniedError, match="course lecturer or assigned"):
        svc.delete_session(session_id=session["id"], actor_user_id=outsider["id"])

    svc.process_session_video(
        session_id=session["id"],
        actor_user_id=alice["id"],
        video_bytes=make_video([10], tmp_path),
        frame_stride=1,
    )
    svc.submit_session(session_id=session["id"], actor_user_id=alice["id"])
    with pytest.raises(AttendanceError, match="Submitted"):
        svc.delete_session(session_id=session["id"], actor_user_id=lecturer["id"])


def test_delete_course_requires_owner_and_refuses_submitted(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, _, course, session = seed_basic(svc)
    other = svc.create_user(name="Other", email="other@example.com", reg_number="LEC002", role="lecturer")

    with pytest.raises(AttendanceError, match="owning lecturer"):
        svc.delete_course(course_id=course["id"], actor_user_id=other["id"])

    svc.process_session_video(
        session_id=session["id"],
        actor_user_id=alice["id"],
        video_bytes=make_video([10], tmp_path),
        frame_stride=1,
    )
    svc.submit_session(session_id=session["id"], actor_user_id=alice["id"])
    with pytest.raises(AttendanceError, match="submitted attendance"):
        svc.delete_course(course_id=course["id"], actor_user_id=lecturer["id"])


def test_delete_course_removes_draft_sessions_records_and_roster(tmp_path):
    svc = make_service(tmp_path)
    lecturer, alice, _, course, session = seed_basic(svc)
    svc.process_session_video(
        session_id=session["id"],
        actor_user_id=alice["id"],
        video_bytes=make_video([10], tmp_path),
        frame_stride=1,
    )
    video_path = svc.conn.execute(
        "SELECT video_path FROM attendance_sessions WHERE id = ?", (session["id"],)
    ).fetchone()["video_path"]

    assert svc.delete_course(course_id=course["id"], actor_user_id=lecturer["id"]) == {
        "course_id": course["id"],
        "deleted": True,
    }
    assert not Path(video_path).exists()
    assert svc.list_courses() == []
    for table in ("attendance_sessions", "attendance_records", "enrollments", "course_representatives"):
        assert svc.conn.execute(f"SELECT COUNT(*) AS count FROM {table}").fetchone()["count"] == 0


def test_student_attendance_history_is_self_scoped_and_submitted_only(tmp_path):
    svc = make_service(tmp_path)
    _, alice, bobby, _, session = seed_basic(svc)
    svc.process_session_video(
        session_id=session["id"],
        actor_user_id=alice["id"],
        video_bytes=make_video([10], tmp_path),
        frame_stride=1,
    )

    assert svc.list_student_attendance(student_id=bobby["id"], actor_user_id=bobby["id"]) == []

    svc.submit_session(session_id=session["id"], actor_user_id=alice["id"])
    history = svc.list_student_attendance(student_id=bobby["id"], actor_user_id=bobby["id"])
    assert len(history) == 1
    assert history[0]["course_code"] == "CSC101"
    assert history[0]["status"] == "absent"

    with pytest.raises(PermissionDeniedError, match="own attendance"):
        svc.list_student_attendance(student_id=bobby["id"], actor_user_id=alice["id"])


def test_claim_is_released_when_job_cannot_be_queued(tmp_path, monkeypatch):
    svc = make_service(tmp_path)
    _, alice, _, _, session = seed_basic(svc)

    def fail_submit(*args, **kwargs):
        raise RuntimeError("executor is shut down")

    monkeypatch.setattr(svc, "_submit_video_job", fail_submit)
    with pytest.raises(AttendanceError, match="Could not start video processing"):
        svc.start_session_video_processing(
            session_id=session["id"],
            actor_user_id=alice["id"],
            video_bytes=make_video([10], tmp_path),
            frame_stride=1,
        )

    failed = svc.get_session(session["id"])
    assert failed["status"] == "draft"
    assert failed["processing_error"] == "Could not start video processing."

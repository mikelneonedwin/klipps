from __future__ import annotations

from fastapi.testclient import TestClient

from src.api import create_app

from .helpers import FakeFaceEngine, make_face_image, make_video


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
    r = client.post(f"/courses/{course['id']}/enrollments", json={"lecturer_id": lecturer["id"], "actor_user_id": lecturer["id"], "student_id": alice["id"]})
    assert r.status_code == 200
    r = client.post(f"/courses/{course['id']}/enrollments", json={"lecturer_id": lecturer["id"], "actor_user_id": lecturer["id"], "student_id": bobby["id"]})
    assert r.status_code == 200

    r = client.post(f"/lecturers/{lecturer['id']}/course-reps/{alice['id']}", json={"course_id": course["id"], "actor_user_id": lecturer["id"]})
    assert r.status_code == 200
    assert r.json()["is_course_rep"] is True

    session = client.post(
        "/sessions",
        json={
            "course_id": course["id"],
            "created_by": alice["id"],
            "metadata": {"venue": "Lab", "topic": "Week 1", "course_name": "Computing", "course_title": "Data Structures"},
        },
    ).json()
    assert session["course_name"] == "Computing"
    assert session["course_title"] == "Data Structures"

    # With the default stride of 10, frame 0 is alice and frame 10 is unknown.
    video = make_video([10] + [0] * 9 + [30], tmp_path)
    r = client.post(
        f"/sessions/{session['id']}/video",
        files={"video": ("class.mp4", video, "video/mp4")},
        data={"actor_user_id": str(alice["id"])},
    )
    assert r.status_code == 200
    body = r.json()
    assert any(rec["status"] == "present" and rec["student_id"] == alice["id"] for rec in body["records"])
    bobby_rows = [rec for rec in body["records"] if rec["student_id"] == bobby["id"]]
    assert len(bobby_rows) == 1
    assert bobby_rows[0]["status"] == "absent"

    unknown_reviews = [rec for rec in body["records"] if rec["status"] == "review" and rec["student_id"] is None]
    assert len(unknown_reviews) == 1
    unknown_review = unknown_reviews[0]
    r = client.post(f"/sessions/{session['id']}/records/{unknown_review['id']}/resolve", json={"actor_user_id": alice["id"], "mark_present": False})
    assert r.status_code == 200
    resolved_body = r.json()
    dismissed = [rec for rec in resolved_body["records"] if rec["id"] == unknown_review["id"]]
    assert dismissed == []

    bobby_absent = [rec for rec in resolved_body["records"] if rec["student_id"] == bobby["id"] and rec["status"] == "absent"][0]
    r = client.post(
        f"/sessions/{session['id']}/records/{bobby_absent['id']}/resolve",
        json={"actor_user_id": alice["id"], "student_id": bobby["id"], "mark_present": True},
    )
    assert r.status_code == 200

    r = client.post(f"/sessions/{session['id']}/submit", json={"actor_user_id": alice["id"]})
    assert r.status_code == 200
    assert r.json()["status"] == "submitted"

    params = {"status": "submitted", "actor_user_id": lecturer["id"]}
    r = client.get(f"/lecturers/{lecturer['id']}/sessions", params=params)
    assert r.status_code == 200
    sessions = r.json()
    assert len(sessions) == 1
    assert sessions[0]["id"] == session["id"]

    r = client.get(f"/lecturers/{lecturer['id']}/sessions", params={"status": "submitted", "actor_user_id": alice["id"]})
    assert r.status_code == 403


def test_assign_course_rep_requires_matching_actor(tmp_path):
    app = create_app(db_path=tmp_path / "attendance.db", face_engine=FakeFaceEngine())
    client = TestClient(app)

    lecturer = client.post("/users", json={"name": "Lecturer", "email": "lec@example.com", "reg_number": "LEC1", "role": "lecturer"}).json()
    other = client.post("/users", json={"name": "Other", "email": "other@example.com", "reg_number": "LEC2", "role": "lecturer"}).json()
    student = client.post("/users", json={"name": "Alice", "email": "alice@example.com", "reg_number": "STU1", "role": "student"}).json()
    course = client.post("/courses", json={"lecturer_id": lecturer["id"], "actor_user_id": lecturer["id"], "code": "CSC101", "title": "Intro"}).json()

    r = client.post(
        f"/lecturers/{lecturer['id']}/course-reps/{student['id']}",
        json={"course_id": course["id"], "actor_user_id": other["id"]},
    )
    assert r.status_code == 403


def test_api_assign_course_rep_requires_enrollment(tmp_path):
    app = create_app(db_path=tmp_path / "attendance.db", face_engine=FakeFaceEngine())
    client = TestClient(app)

    lecturer = client.post("/users", json={"name": "Lecturer", "email": "lec@example.com", "reg_number": "LEC1", "role": "lecturer"}).json()
    student = client.post("/users", json={"name": "Alice", "email": "alice@example.com", "reg_number": "STU1", "role": "student"}).json()
    course = client.post("/courses", json={"lecturer_id": lecturer["id"], "actor_user_id": lecturer["id"], "code": "CSC101", "title": "Intro"}).json()

    response = client.post(
        f"/lecturers/{lecturer['id']}/course-reps/{student['id']}",
        json={"course_id": course["id"], "actor_user_id": lecturer["id"]},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "A course representative must be enrolled in the course."


def test_face_photo_is_not_exposed_by_api(tmp_path):
    app = create_app(db_path=tmp_path / "attendance.db", face_engine=FakeFaceEngine())
    client = TestClient(app)
    student = client.post("/users", json={"name": "Alice", "email": "alice@example.com", "reg_number": "STU1", "role": "student"}).json()
    uploaded = client.post(
        f"/users/{student['id']}/face",
        data={"actor_user_id": str(student["id"])},
        files={"photo": ("alice.jpg", make_face_image((0, 0, 255)), "image/jpeg")},
    )
    assert uploaded.status_code == 200

    response = client.get(f"/users/{student['id']}/face/photo")

    assert response.status_code == 404


def test_api_session_read_is_scoped(tmp_path):
    app = create_app(db_path=tmp_path / "attendance.db", face_engine=FakeFaceEngine())
    client = TestClient(app)

    lecturer = client.post("/users", json={"name": "Lecturer", "email": "lec@example.com", "reg_number": "LEC1", "role": "lecturer"}).json()
    alice = client.post("/users", json={"name": "Alice", "email": "alice@example.com", "reg_number": "STU1", "role": "student"}).json()
    outsider = client.post("/users", json={"name": "Outsider", "email": "out@example.com", "reg_number": "STU9", "role": "student"}).json()
    course = client.post("/courses", json={"lecturer_id": lecturer["id"], "actor_user_id": lecturer["id"], "code": "CSC101", "title": "Intro"}).json()
    client.post(f"/courses/{course['id']}/enrollments", json={"lecturer_id": lecturer["id"], "actor_user_id": lecturer["id"], "student_id": alice["id"]})
    client.post(f"/lecturers/{lecturer['id']}/course-reps/{alice['id']}", json={"course_id": course["id"], "actor_user_id": lecturer["id"]})
    session = client.post("/sessions", json={"course_id": course["id"], "created_by": alice["id"], "metadata": {}}).json()

    assert client.get(f"/sessions/{session['id']}", params={"actor_user_id": alice["id"]}).status_code == 200
    assert client.get(f"/sessions/{session['id']}", params={"actor_user_id": lecturer["id"]}).status_code == 200
    assert client.get(f"/sessions/{session['id']}", params={"actor_user_id": outsider["id"]}).status_code == 403


def test_web_frontend_is_served(tmp_path):
    app = create_app(db_path=tmp_path / "attendance.db", face_engine=FakeFaceEngine())
    client = TestClient(app)

    index = client.get("/")
    assert index.status_code == 200
    assert "Klipps" in index.text
    assert client.get("/app.js").status_code == 200
    assert client.get("/styles.css").status_code == 200

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .face_engine import FaceEngine, cosine_similarity, normalize_embedding, read_image_bytes


class AttendanceError(ValueError):
    pass


class NotFoundError(AttendanceError):
    pass


class PermissionDeniedError(AttendanceError):
    pass


def _encode_embedding(vector: np.ndarray) -> bytes:
    return normalize_embedding(vector).astype(np.float32).tobytes()


def _decode_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def _validate_match_threshold(value: float) -> float:
    threshold = float(value)
    if not 0.0 <= threshold <= 1.0:
        raise AttendanceError("match_threshold must be between 0.0 and 1.0.")
    return threshold


class AttendanceService:
    def __init__(self, conn: sqlite3.Connection, face_engine: FaceEngine, data_dir: str | Path = "data"):
        self.conn = conn
        self.face_engine = face_engine
        self.data_dir = Path(data_dir)
        self.faces_dir = self.data_dir / "faces"
        self.videos_dir = self.data_dir / "videos"
        self.faces_dir.mkdir(parents=True, exist_ok=True)
        self.videos_dir.mkdir(parents=True, exist_ok=True)

    def create_user(self, *, name: str, email: str, reg_number: str, role: str) -> dict[str, Any]:
        name = name.strip()
        email = email.strip().lower()
        reg_number = reg_number.strip()
        role = role.strip().lower()
        if not name or not email or not reg_number:
            raise AttendanceError("Name, email, and registration number are required.")
        if role not in {"student", "lecturer"}:
            raise AttendanceError("Role must be 'student' or 'lecturer'.")
        try:
            cur = self.conn.execute(
                "INSERT INTO users (name, email, reg_number, role) VALUES (?, ?, ?, ?)",
                (name, email, reg_number, role),
            )
            self.conn.commit()
        except sqlite3.IntegrityError as exc:
            self.conn.rollback()
            raise AttendanceError("A user with that email or registration number already exists.") from exc
        return self.get_user(int(cur.lastrowid))

    def get_user(self, user_id: int) -> dict[str, Any]:
        row = self.conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if row is None:
            raise NotFoundError("User not found.")
        data = dict(row)
        rep_rows = self.conn.execute("SELECT course_id FROM course_representatives WHERE student_id = ? ORDER BY course_id", (user_id,)).fetchall()
        data["course_rep_course_ids"] = [int(r["course_id"]) for r in rep_rows]
        data["is_course_rep"] = len(data["course_rep_course_ids"]) > 0
        data["has_face"] = data["face_embedding"] is not None
        data["has_face_photo"] = data["face_photo"] is not None
        data.pop("face_embedding", None)
        data.pop("face_photo", None)
        return data

    def list_users(self, *, role: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT id, name, email, reg_number, role, face_embedding IS NOT NULL AS has_face, face_photo IS NOT NULL AS has_face_photo, face_photo_path, created_at FROM users"
        params: tuple[Any, ...] = ()
        if role:
            query += " WHERE role = ?"
            params = (role,)
        query += " ORDER BY id"
        rows = self.conn.execute(query, params).fetchall()
        users: list[dict[str, Any]] = []
        for row in rows:
            data = dict(row)
            rep_rows = self.conn.execute("SELECT course_id FROM course_representatives WHERE student_id = ? ORDER BY course_id", (int(data["id"]),)).fetchall()
            data["course_rep_course_ids"] = [int(r["course_id"]) for r in rep_rows]
            data["is_course_rep"] = len(data["course_rep_course_ids"]) > 0
            data["has_face"] = bool(data["has_face"])
            data["has_face_photo"] = bool(data["has_face_photo"])
            users.append(data)
        return users

    def register_face(self, *, user_id: int, actor_user_id: int, image_bytes: bytes, filename: str = "face.jpg") -> dict[str, Any]:
        user = self.conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if user is None:
            raise NotFoundError("User not found.")
        actor = self.conn.execute("SELECT * FROM users WHERE id = ?", (actor_user_id,)).fetchone()
        if actor is None:
            raise NotFoundError("Actor user not found.")
        if int(actor_user_id) != int(user_id) and actor["role"] != "lecturer":
            raise PermissionDeniedError("Users can only upload their own face photo unless a lecturer assists.")
        try:
            image = read_image_bytes(image_bytes)
        except ValueError as exc:
            raise AttendanceError(str(exc)) from exc
        detected = self.face_engine.detect_faces(image)
        if len(detected) == 0:
            raise AttendanceError("No face detected in the image.")
        if len(detected) > 1:
            raise AttendanceError("Multiple faces detected. Upload a photo containing only the registered user.")
        embedding = detected[0].embedding
        suffix = Path(filename).suffix.lower() or ".jpg"
        if suffix not in {".jpg", ".jpeg", ".png"}:
            suffix = ".jpg"
        photo_path = self.faces_dir / f"user_{user_id}{suffix}"
        tmp_path = photo_path.with_suffix(photo_path.suffix + ".tmp")
        old_photo_path = Path(user["face_photo_path"]) if user["face_photo_path"] else None
        try:
            tmp_path.write_bytes(image_bytes)
            self.conn.execute(
                "UPDATE users SET face_embedding = ?, face_photo = ?, face_photo_path = ? WHERE id = ?",
                (_encode_embedding(embedding), sqlite3.Binary(image_bytes), str(photo_path), user_id),
            )
            tmp_path.replace(photo_path)
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            if tmp_path.exists():
                tmp_path.unlink()
            raise
        if old_photo_path and old_photo_path != photo_path and old_photo_path.exists():
            old_photo_path.unlink()
        return self.get_user(user_id)

    def assign_course_rep(self, *, lecturer_id: int, student_id: int, course_id: int, is_course_rep: bool = True) -> dict[str, Any]:
        lecturer = self.conn.execute("SELECT * FROM users WHERE id = ?", (lecturer_id,)).fetchone()
        if lecturer is None or lecturer["role"] != "lecturer":
            raise PermissionDeniedError("Only a lecturer can assign a course representative.")
        student = self.conn.execute("SELECT * FROM users WHERE id = ? AND role = 'student'", (student_id,)).fetchone()
        if student is None:
            raise NotFoundError("Student not found.")
        course = self.conn.execute("SELECT * FROM courses WHERE id = ?", (course_id,)).fetchone()
        if course is None:
            raise NotFoundError("Course not found.")
        if int(course["lecturer_id"]) != int(lecturer_id):
            raise PermissionDeniedError("Lecturers can only assign representatives for their own courses.")

        if is_course_rep:
            self.conn.execute(
                "INSERT OR IGNORE INTO course_representatives (course_id, student_id, assigned_by) VALUES (?, ?, ?)",
                (course_id, student_id, lecturer_id),
            )
            self.conn.execute("INSERT OR IGNORE INTO enrollments (course_id, student_id) VALUES (?, ?)", (course_id, student_id))
        else:
            self.conn.execute("DELETE FROM course_representatives WHERE course_id = ? AND student_id = ?", (course_id, student_id))
        self.conn.commit()
        return self.get_user(student_id)

    def enroll_student(self, *, lecturer_id: int, course_id: int, student_id: int) -> dict[str, Any]:
        lecturer = self.conn.execute("SELECT * FROM users WHERE id = ?", (lecturer_id,)).fetchone()
        if lecturer is None or lecturer["role"] != "lecturer":
            raise PermissionDeniedError("Only a lecturer can enroll students.")
        course = self.conn.execute("SELECT * FROM courses WHERE id = ?", (course_id,)).fetchone()
        if course is None:
            raise NotFoundError("Course not found.")
        if int(course["lecturer_id"]) != int(lecturer_id):
            raise PermissionDeniedError("Lecturers can only enroll students in their own courses.")
        student = self.conn.execute("SELECT * FROM users WHERE id = ? AND role = 'student'", (student_id,)).fetchone()
        if student is None:
            raise NotFoundError("Student not found.")
        self.conn.execute("INSERT OR IGNORE INTO enrollments (course_id, student_id) VALUES (?, ?)", (course_id, student_id))
        self.conn.commit()
        return {"course_id": course_id, "student_id": student_id, "enrolled": True}

    def create_course(self, *, lecturer_id: int, code: str, title: str, actor_user_id: int) -> dict[str, Any]:
        lecturer = self.conn.execute("SELECT * FROM users WHERE id = ?", (lecturer_id,)).fetchone()
        if lecturer is None or lecturer["role"] != "lecturer":
            raise PermissionDeniedError("A valid lecturer is required for a course.")
        actor = self.conn.execute("SELECT * FROM users WHERE id = ?", (actor_user_id,)).fetchone()
        if actor is None:
            raise NotFoundError("Actor user not found.")
        if int(actor_user_id) != int(lecturer_id) or actor["role"] != "lecturer":
            raise PermissionDeniedError("Only the owning lecturer can create a course.")
        code = code.strip().upper()
        title = title.strip()
        if not code or not title:
            raise AttendanceError("Course code and title are required.")
        existing = self.conn.execute(
            "SELECT * FROM courses WHERE code = ? AND title = ? AND lecturer_id = ?",
            (code, title, lecturer_id),
        ).fetchone()
        if existing is not None:
            return dict(existing)
        try:
            cur = self.conn.execute(
                "INSERT INTO courses (code, title, lecturer_id) VALUES (?, ?, ?)",
                (code, title, lecturer_id),
            )
            self.conn.commit()
        except sqlite3.IntegrityError as exc:
            self.conn.rollback()
            raise AttendanceError("Course already exists for this lecturer.") from exc
        row = self.conn.execute("SELECT * FROM courses WHERE id = ?", (int(cur.lastrowid),)).fetchone()
        return dict(row)

    def update_course(self, *, course_id: int, actor_user_id: int, code: str | None = None, title: str | None = None) -> dict[str, Any]:
        course = self.conn.execute("SELECT * FROM courses WHERE id = ?", (course_id,)).fetchone()
        if course is None:
            raise NotFoundError("Course not found.")
        actor = self.conn.execute("SELECT * FROM users WHERE id = ?", (actor_user_id,)).fetchone()
        if actor is None:
            raise NotFoundError("Actor user not found.")
        is_lecturer_owner = actor["role"] == "lecturer" and int(course["lecturer_id"]) == int(actor_user_id)
        is_rep = self.conn.execute(
            "SELECT 1 FROM course_representatives WHERE course_id = ? AND student_id = ?",
            (course_id, actor_user_id),
        ).fetchone() is not None
        if not (is_lecturer_owner or is_rep):
            raise PermissionDeniedError("Only the course lecturer or assigned course representative can update course details.")

        new_code = code.strip().upper() if code is not None else course["code"]
        new_title = title.strip() if title is not None else course["title"]
        if not new_code or not new_title:
            raise AttendanceError("Course code and title are required.")
        try:
            self.conn.execute("UPDATE courses SET code = ?, title = ? WHERE id = ?", (new_code, new_title, course_id))
            self.conn.commit()
        except sqlite3.IntegrityError as exc:
            self.conn.rollback()
            raise AttendanceError("Course already exists for this lecturer.") from exc
        row = self.conn.execute("SELECT * FROM courses WHERE id = ?", (course_id,)).fetchone()
        return dict(row)

    def create_attendance_session(
        self,
        *,
        created_by: int,
        course_id: int | None = None,
        course_code: str | None = None,
        course_title: str | None = None,
        lecturer_id: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        creator = self.conn.execute("SELECT * FROM users WHERE id = ?", (created_by,)).fetchone()
        if creator is None or creator["role"] != "student":
            raise PermissionDeniedError("Only a course representative can create an attendance session.")

        resolved_course_id = course_id
        if resolved_course_id is None:
            if not course_code or not course_title or lecturer_id is None:
                raise AttendanceError("Provide course_id or course_code, course_title, and lecturer_id.")
            lecturer = self.conn.execute("SELECT * FROM users WHERE id = ?", (lecturer_id,)).fetchone()
            if lecturer is None or lecturer["role"] != "lecturer":
                raise NotFoundError("Lecturer not found.")
            code = course_code.strip().upper()
            title = course_title.strip()
            if not code or not title:
                raise AttendanceError("Course code and title are required.")
            existing = self.conn.execute(
                "SELECT id FROM courses WHERE code = ? AND title = ? AND lecturer_id = ?",
                (code, title, lecturer_id),
            ).fetchone()
            if existing is None:
                raise NotFoundError("Course not found. A lecturer must create the course before a session can be recorded.")
            resolved_course_id = int(existing["id"])

        course = self.conn.execute("SELECT * FROM courses WHERE id = ?", (resolved_course_id,)).fetchone()
        if course is None:
            raise NotFoundError("Course not found.")

        rep = self.conn.execute(
            "SELECT 1 FROM course_representatives WHERE course_id = ? AND student_id = ?",
            (int(course["id"]), created_by),
        ).fetchone()
        if rep is None:
            raise PermissionDeniedError("Only the assigned course representative can create an attendance session for this course.")

        payload = dict(metadata or {})
        # Course rep sets session metadata, including course name/title labels for this session.
        payload.setdefault("course_name", payload.get("course_title") or course["title"])
        payload.setdefault("course_title", course["title"])
        payload["course_code"] = course["code"]
        cur = self.conn.execute(
            "INSERT INTO attendance_sessions (course_id, created_by, metadata_json) VALUES (?, ?, ?)",
            (int(course["id"]), created_by, json.dumps(payload)),
        )
        self.conn.commit()
        return self.get_session(int(cur.lastrowid))

    def get_session(self, session_id: int) -> dict[str, Any]:
        row = self.conn.execute(
            """
            SELECT s.*, c.code AS course_code, c.title AS course_title, c.lecturer_id
            FROM attendance_sessions s
            JOIN courses c ON c.id = s.course_id
            WHERE s.id = ?
            """,
            (session_id,),
        ).fetchone()
        if row is None:
            raise NotFoundError("Attendance session not found.")
        data = dict(row)
        data["metadata"] = json.loads(data.pop("metadata_json") or "{}")
        records = self.conn.execute(
            """
            SELECT r.*, u.name AS student_name, u.reg_number AS student_reg_number
            FROM attendance_records r
            LEFT JOIN users u ON u.id = r.student_id
            WHERE r.session_id = ?
            ORDER BY r.id
            """,
            (session_id,),
        ).fetchall()
        data["records"] = []
        for rec in records:
            item = dict(rec)
            item["evidence"] = json.loads(item.pop("evidence_json") or "{}")
            data["records"].append(item)
        return data

    def _load_enrolled_students(self, *, course_id: int) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT u.id, u.name, u.reg_number, u.face_embedding
            FROM enrollments e
            JOIN users u ON u.id = e.student_id
            WHERE e.course_id = ? AND u.role = 'student'
            ORDER BY u.id
            """,
            (course_id,),
        ).fetchall()
        students: list[dict[str, Any]] = []
        for row in rows:
            students.append(
                {
                    "id": int(row["id"]),
                    "name": row["name"],
                    "reg_number": row["reg_number"],
                    "embedding": _decode_embedding(row["face_embedding"]) if row["face_embedding"] is not None else None,
                }
            )
        return students

    def _require_course_rep_for_session(self, *, session_id: int, actor_user_id: int) -> sqlite3.Row:
        session = self.conn.execute(
            "SELECT s.*, c.lecturer_id FROM attendance_sessions s JOIN courses c ON c.id = s.course_id WHERE s.id = ?",
            (session_id,),
        ).fetchone()
        if session is None:
            raise NotFoundError("Attendance session not found.")
        actor = self.conn.execute("SELECT * FROM users WHERE id = ?", (actor_user_id,)).fetchone()
        if actor is None or actor["role"] != "student":
            raise PermissionDeniedError("Only a course representative can perform this action.")
        rep = self.conn.execute(
            "SELECT 1 FROM course_representatives WHERE course_id = ? AND student_id = ?",
            (int(session["course_id"]), actor_user_id),
        ).fetchone()
        if rep is None:
            raise PermissionDeniedError("Only the assigned course representative can perform this action for this course.")
        return session

    def _match_face(self, embedding: np.ndarray, students: list[dict[str, Any]], *, threshold: float) -> tuple[int | None, float, str]:
        best_id = None
        best_score = -1.0
        second_score = -1.0
        for student in students:
            score = cosine_similarity(embedding, student["embedding"])
            if score > best_score:
                second_score = best_score
                best_score = score
                best_id = int(student["id"])
            elif score > second_score:
                second_score = score
        if best_id is None:
            return None, 0.0, "No registered student faces available."
        margin = best_score - second_score if second_score >= 0 else best_score
        if best_score < threshold:
            return None, best_score, f"Best match below confidence threshold (best_student_id={best_id}, score={best_score:.3f})."
        if second_score >= 0 and margin < 0.05:
            return None, best_score, f"Ambiguous match (best_student_id={best_id}, score={best_score:.3f}, margin={margin:.3f})."
        return best_id, best_score, "Matched."

    def process_session_video(
        self,
        *,
        session_id: int,
        actor_user_id: int,
        video_bytes: bytes,
        filename: str = "session.mp4",
        frame_stride: int = 10,
        match_threshold: float = 0.45,
    ) -> dict[str, Any]:
        session = self._require_course_rep_for_session(session_id=session_id, actor_user_id=actor_user_id)
        if session["status"] in {"submitted", "approved"}:
            raise AttendanceError("Submitted sessions cannot be reprocessed.")
        existing = self.conn.execute("SELECT COUNT(*) AS c FROM attendance_records WHERE session_id = ?", (session_id,)).fetchone()
        if existing is not None and int(existing["c"]) > 0:
            raise AttendanceError("This session already has attendance records. Resolve or submit the existing session instead of reprocessing it.")
        if frame_stride < 1:
            raise AttendanceError("frame_stride must be at least 1.")
        match_threshold = _validate_match_threshold(match_threshold)

        video_path = self.videos_dir / f"session_{session_id}_{Path(filename).name}"
        enrolled_students = self._load_enrolled_students(course_id=int(session["course_id"]))
        matchable_students = [s for s in enrolled_students if s["embedding"] is not None]
        present: dict[int, dict[str, Any]] = {}
        review_items: list[dict[str, Any]] = []
        frame_index = -1
        processed_frames = 0
        cap = None
        try:
            video_path.write_bytes(video_bytes)
            cap = cv2.VideoCapture(str(video_path))
            try:
                if not cap.isOpened():
                    raise AttendanceError("Could not open the uploaded video.")
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    frame_index += 1
                    if frame_index % frame_stride != 0:
                        continue
                    processed_frames += 1
                    faces = self.face_engine.detect_faces(frame)
                    for face in faces:
                        student_id, score, note = self._match_face(face.embedding, matchable_students, threshold=match_threshold)
                        evidence = {
                            "frame_index": frame_index,
                            "bbox": [round(x, 2) for x in face.bbox],
                            "det_score": round(face.score, 4),
                        }
                        if student_id is None:
                            review_items.append(
                                {
                                    "student_id": None,
                                    "status": "review",
                                    "confidence": score,
                                    "evidence": {**evidence, "note": note},
                                }
                            )
                            continue
                        existing = present.get(student_id)
                        if existing is None or score > float(existing["confidence"]):
                            present[student_id] = {
                                "student_id": student_id,
                                "status": "present",
                                "confidence": score,
                                "evidence": evidence,
                            }
            finally:
                cap.release()

            if processed_frames == 0:
                raise AttendanceError("The uploaded video contained no readable frames.")

            for student in enrolled_students:
                if student["embedding"] is None:
                    self.conn.execute(
                        "INSERT INTO attendance_records (session_id, student_id, status, confidence, evidence_json) VALUES (?, ?, 'review', NULL, ?)",
                        (session_id, int(student["id"]), json.dumps({"note": "Enrolled student has no registered face photo/embedding; manual review required."})),
                    )
                    continue
                record = present.get(int(student["id"]))
                if record is None:
                    self.conn.execute(
                        "INSERT INTO attendance_records (session_id, student_id, status, confidence, evidence_json) VALUES (?, ?, 'review', NULL, ?)",
                        (session_id, int(student["id"]), json.dumps({"note": "Enrolled student was not confidently identified in the video; manual review required."})),
                    )
                else:
                    self.conn.execute(
                        "INSERT INTO attendance_records (session_id, student_id, status, confidence, evidence_json) VALUES (?, ?, 'present', ?, ?)",
                        (session_id, int(student["id"]), float(record["confidence"]), json.dumps(record["evidence"])),
                    )

            # Dedupe obvious duplicate unknown detections by rounded bbox+score bucket to avoid noisy review lists.
            seen_review: set[tuple[int, int, int, int, int]] = set()
            unknown_inserted = 0
            max_unknown_reviews = 100
            capped = False
            for item in review_items:
                if unknown_inserted >= max_unknown_reviews:
                    capped = True
                    break
                bbox = item["evidence"].get("bbox", [0, 0, 0, 0])
                key = (
                    int(round(float(bbox[0]) / 20)),
                    int(round(float(bbox[1]) / 20)),
                    int(round(float(bbox[2]) / 20)),
                    int(round(float(bbox[3]) / 20)),
                    int(round(float(item["confidence"]) * 10)),
                )
                if key in seen_review:
                    continue
                seen_review.add(key)
                self.conn.execute(
                    "INSERT INTO attendance_records (session_id, student_id, status, confidence, evidence_json) VALUES (?, NULL, 'review', ?, ?)",
                    (session_id, float(item["confidence"]), json.dumps(item["evidence"])),
                )
                unknown_inserted += 1
            # Only add an overflow note when we actually hit the cap.
            if capped:
                self.conn.execute(
                    "INSERT INTO attendance_records (session_id, student_id, status, confidence, evidence_json) VALUES (?, NULL, 'review', NULL, ?)",
                    (session_id, json.dumps({"note": f"Additional unknown detections were omitted after {max_unknown_reviews} review items to keep the review queue manageable."})),
                )

            self.conn.execute(
                "UPDATE attendance_sessions SET video_path = ?, status = 'draft' WHERE id = ?",
                (str(video_path), session_id),
            )
            self.conn.commit()
            committed = True
            return self.get_session(session_id)
        except Exception:
            self.conn.rollback()
            if 'committed' not in locals() and video_path.exists():
                video_path.unlink()
            raise

    def resolve_review_record(self, *, session_id: int, record_id: int, actor_user_id: int, student_id: int | None, mark_present: bool) -> dict[str, Any]:
        session = self._require_course_rep_for_session(session_id=session_id, actor_user_id=actor_user_id)
        if session["status"] in {"submitted", "approved"}:
            raise AttendanceError("Submitted sessions cannot be modified.")
        record = self.conn.execute(
            "SELECT * FROM attendance_records WHERE id = ? AND session_id = ?",
            (record_id, session_id),
        ).fetchone()
        if record is None:
            raise NotFoundError("Attendance record not found.")
        if record["status"] != "review":
            raise AttendanceError("Only review records can be resolved.")

        if mark_present:
            if student_id is None:
                raise AttendanceError("student_id is required when marking a review record as present.")
            student = self.conn.execute("SELECT * FROM users WHERE id = ? AND role = 'student'", (student_id,)).fetchone()
            if student is None:
                raise NotFoundError("Student not found.")
            if record["student_id"] is not None and int(record["student_id"]) != int(student_id):
                raise AttendanceError("This review record belongs to a different student. Resolve it for that student.")
            enrollment = self.conn.execute(
                "SELECT 1 FROM enrollments WHERE course_id = ? AND student_id = ?",
                (int(session["course_id"]), student_id),
            ).fetchone()
            if enrollment is None:
                raise AttendanceError("Cannot mark an unenrolled student as present for this course.")

            existing = self.conn.execute(
                "SELECT * FROM attendance_records WHERE session_id = ? AND student_id = ? AND id != ?",
                (session_id, student_id, record_id),
            ).fetchone()
            evidence = json.loads(record["evidence_json"] or "{}")
            evidence["resolved_note"] = "Resolved by course representative."
            evidence["resolved_from_review_record"] = record_id
            if existing is None:
                self.conn.execute(
                    "UPDATE attendance_records SET student_id = ?, status = 'present', resolved_by = ?, evidence_json = ? WHERE id = ?",
                    (student_id, actor_user_id, json.dumps(evidence), record_id),
                )
            else:
                merged = json.loads(existing["evidence_json"] or "{}")
                merged["resolved_note"] = "Resolved by course representative."
                merged["resolved_from_review_record"] = record_id
                merged["review_evidence"] = evidence
                chosen_confidence = existing["confidence"] if existing["confidence"] is not None else record["confidence"]
                self.conn.execute(
                    "UPDATE attendance_records SET status = 'present', confidence = ?, resolved_by = ?, evidence_json = ? WHERE id = ?",
                    (chosen_confidence, actor_user_id, json.dumps(merged), int(existing["id"])),
                )
                self.conn.execute("DELETE FROM attendance_records WHERE id = ?", (record_id,))
        else:
            evidence = json.loads(record["evidence_json"] or "{}")
            evidence["dismissed_note"] = "Dismissed by course representative."
            # Unknown detections are dismissed as non-matches; enrolled students can be marked absent.
            if record["student_id"] is None:
                self.conn.execute("DELETE FROM attendance_records WHERE id = ?", (record_id,))
            else:
                self.conn.execute(
                    "UPDATE attendance_records SET status = 'absent', resolved_by = ?, evidence_json = ? WHERE id = ?",
                    (actor_user_id, json.dumps(evidence), record_id),
                )
        self.conn.commit()
        return self.get_session(session_id)

    def submit_session(self, *, session_id: int, actor_user_id: int) -> dict[str, Any]:
        session = self._require_course_rep_for_session(session_id=session_id, actor_user_id=actor_user_id)
        if session["status"] != "draft":
            raise AttendanceError("Only draft sessions can be submitted.")
        counts = self.conn.execute(
            """
            SELECT
                COUNT(*) AS total_count,
                SUM(CASE WHEN status = 'review' THEN 1 ELSE 0 END) AS review_count
            FROM attendance_records
            WHERE session_id = ?
            """,
            (session_id,),
        ).fetchone()
        total_count = int(counts["total_count"]) if counts is not None else 0
        review_count = int(counts["review_count"] or 0) if counts is not None else 0
        if total_count == 0:
            raise AttendanceError("Process a class video before submitting attendance.")
        if review_count > 0:
            raise AttendanceError("Resolve all review items before submitting.")
        self.conn.execute("UPDATE attendance_sessions SET status = 'submitted' WHERE id = ?", (session_id,))
        self.conn.commit()
        return self.get_session(session_id)

    def session_summary(self, session_id: int) -> dict[str, Any]:
        session = self.get_session(session_id)
        counts = {"present": 0, "absent": 0, "review": 0}
        for record in session["records"]:
            counts[record["status"]] = counts.get(record["status"], 0) + 1
        return {"session_id": session_id, "status": session["status"], "counts": counts}

    def approve_session(self, *, session_id: int, lecturer_id: int) -> dict[str, Any]:
        session = self.conn.execute(
            """
            SELECT s.*, c.lecturer_id
            FROM attendance_sessions s
            JOIN courses c ON c.id = s.course_id
            WHERE s.id = ?
            """,
            (session_id,),
        ).fetchone()
        if session is None:
            raise NotFoundError("Attendance session not found.")
        lecturer = self.conn.execute("SELECT * FROM users WHERE id = ?", (lecturer_id,)).fetchone()
        if lecturer is None or lecturer["role"] != "lecturer":
            raise PermissionDeniedError("Only a lecturer can approve attendance.")
        if int(session["lecturer_id"]) != int(lecturer_id):
            raise PermissionDeniedError("Lecturers can only approve sessions for their own courses.")
        if session["status"] != "submitted":
            raise AttendanceError("Only submitted sessions can be approved.")
        self.conn.execute("UPDATE attendance_sessions SET status = 'approved' WHERE id = ?", (session_id,))
        self.conn.commit()
        return self.get_session(session_id)

    def list_sessions_for_lecturer(self, *, lecturer_id: int, status: str | None = None) -> list[dict[str, Any]]:
        lecturer = self.conn.execute("SELECT * FROM users WHERE id = ?", (lecturer_id,)).fetchone()
        if lecturer is None or lecturer["role"] != "lecturer":
            raise PermissionDeniedError("Only a lecturer can view attendance sessions.")
        query = """
            SELECT s.id
            FROM attendance_sessions s
            JOIN courses c ON c.id = s.course_id
            WHERE c.lecturer_id = ?
        """
        params: list[Any] = [lecturer_id]
        if status:
            query += " AND s.status = ?"
            params.append(status)
        query += " ORDER BY s.id DESC"
        rows = self.conn.execute(query, tuple(params)).fetchall()
        return [self.get_session(int(row["id"])) for row in rows]

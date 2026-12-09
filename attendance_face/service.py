from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .face_engine import FaceEngine, cosine_similarity, normalize_embedding, read_image_bytes


class AttendanceError(ValueError):
    pass


class NotFoundError(AttendanceError):
    pass


class PermissionError(AttendanceError):
    pass


@dataclass
class MatchResult:
    student_id: int | None
    confidence: float
    status: str
    bbox: tuple[float, float, float, float]
    note: str = ""


def _encode_embedding(vector: np.ndarray) -> bytes:
    return normalize_embedding(vector).astype(np.float32).tobytes()


def _decode_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return dict(row)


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
        data["is_course_rep"] = bool(data["is_course_rep"])
        data["has_face"] = data["face_embedding"] is not None
        data.pop("face_embedding", None)
        return data

    def list_users(self, *, role: str | None = None) -> list[dict[str, Any]]:
        if role:
            rows = self.conn.execute("SELECT id FROM users WHERE role = ? ORDER BY id", (role,)).fetchall()
        else:
            rows = self.conn.execute("SELECT id FROM users ORDER BY id").fetchall()
        return [self.get_user(int(r["id"])) for r in rows]

    def register_face(self, *, user_id: int, image_bytes: bytes, filename: str = "face.jpg") -> dict[str, Any]:
        user = self.conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if user is None:
            raise NotFoundError("User not found.")
        if user["role"] != "student":
            raise AttendanceError("Only students can register a face for attendance.")
        image = read_image_bytes(image_bytes)
        embedding = self.face_engine.extract_embedding(image)
        suffix = Path(filename).suffix or ".jpg"
        photo_path = self.faces_dir / f"user_{user_id}{suffix}"
        photo_path.write_bytes(image_bytes)
        self.conn.execute(
            "UPDATE users SET face_embedding = ?, face_photo_path = ? WHERE id = ?",
            (_encode_embedding(embedding), str(photo_path), user_id),
        )
        self.conn.commit()
        return self.get_user(user_id)

    def assign_course_rep(self, *, lecturer_id: int, student_id: int, is_course_rep: bool = True) -> dict[str, Any]:
        lecturer = self.conn.execute("SELECT * FROM users WHERE id = ?", (lecturer_id,)).fetchone()
        if lecturer is None or lecturer["role"] != "lecturer":
            raise PermissionError("Only a lecturer can assign a course representative.")
        student = self.conn.execute("SELECT * FROM users WHERE id = ?", (student_id,)).fetchone()
        if student is None or student["role"] != "student":
            raise NotFoundError("Student not found.")
        self.conn.execute("UPDATE users SET is_course_rep = ? WHERE id = ?", (1 if is_course_rep else 0, student_id))
        self.conn.commit()
        return self.get_user(student_id)

    def create_course(self, *, lecturer_id: int, code: str, title: str) -> dict[str, Any]:
        lecturer = self.conn.execute("SELECT * FROM users WHERE id = ?", (lecturer_id,)).fetchone()
        if lecturer is None or lecturer["role"] != "lecturer":
            raise PermissionError("Only a lecturer can create a course.")
        code = code.strip().upper()
        title = title.strip()
        if not code or not title:
            raise AttendanceError("Course code and title are required.")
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

    def create_attendance_session(self, *, course_id: int, created_by: int, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        course = self.conn.execute("SELECT * FROM courses WHERE id = ?", (course_id,)).fetchone()
        if course is None:
            raise NotFoundError("Course not found.")
        creator = self.conn.execute("SELECT * FROM users WHERE id = ?", (created_by,)).fetchone()
        if creator is None or creator["role"] != "student" or not bool(creator["is_course_rep"]):
            raise PermissionError("Only a course representative can create an attendance session.")
        payload = metadata or {}
        cur = self.conn.execute(
            "INSERT INTO attendance_sessions (course_id, created_by, metadata_json) VALUES (?, ?, ?)",
            (course_id, created_by, json.dumps(payload)),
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

    def _load_student_embeddings(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT id, name, reg_number, face_embedding FROM users WHERE role = 'student' AND face_embedding IS NOT NULL"
        ).fetchall()
        students: list[dict[str, Any]] = []
        for row in rows:
            students.append(
                {
                    "id": int(row["id"]),
                    "name": row["name"],
                    "reg_number": row["reg_number"],
                    "embedding": _decode_embedding(row["face_embedding"]),
                }
            )
        return students

    def _match_face(self, embedding: np.ndarray, students: list[dict[str, Any]], *, threshold: float) -> tuple[int | None, float, str]:
        best_id = None
        best_score = -1.0
        for student in students:
            score = cosine_similarity(embedding, student["embedding"])
            if score > best_score:
                best_score = score
                best_id = int(student["id"])
        if best_id is None:
            return None, 0.0, "No registered student faces available."
        if best_score < threshold:
            return None, best_score, "Best match below confidence threshold."
        return best_id, best_score, "Matched."

    def process_session_video(
        self,
        *,
        session_id: int,
        video_bytes: bytes,
        filename: str = "session.mp4",
        frame_stride: int = 30,
        match_threshold: float = 0.45,
        max_frames: int | None = None,
    ) -> dict[str, Any]:
        session = self.conn.execute("SELECT * FROM attendance_sessions WHERE id = ?", (session_id,)).fetchone()
        if session is None:
            raise NotFoundError("Attendance session not found.")
        if session["status"] == "submitted":
            raise AttendanceError("Submitted sessions cannot be reprocessed.")
        if frame_stride < 1:
            raise AttendanceError("frame_stride must be at least 1.")

        video_path = self.videos_dir / f"session_{session_id}_{Path(filename).name}"
        video_path.write_bytes(video_bytes)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise AttendanceError("Could not open the uploaded video.")

        students = self._load_student_embeddings()
        present: dict[int, dict[str, Any]] = {}
        review_items: list[dict[str, Any]] = []
        frame_index = -1
        processed_frames = 0
        try:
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
                    student_id, score, note = self._match_face(face.embedding, students, threshold=match_threshold)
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
                if max_frames is not None and processed_frames >= max_frames:
                    break
        finally:
            cap.release()

        # Store recognized students as present and keep unrecognized detections for review.
        # This prototype does not model course enrollment, so it does not mark every registered
        # student in the system as absent.
        self.conn.execute("DELETE FROM attendance_records WHERE session_id = ?", (session_id,))
        for record in present.values():
            self.conn.execute(
                "INSERT INTO attendance_records (session_id, student_id, status, confidence, evidence_json) VALUES (?, ?, 'present', ?, ?)",
                (session_id, int(record["student_id"]), float(record["confidence"]), json.dumps(record["evidence"])),
            )
        for item in review_items:
            self.conn.execute(
                "INSERT INTO attendance_records (session_id, student_id, status, confidence, evidence_json) VALUES (?, NULL, 'review', ?, ?)",
                (session_id, float(item["confidence"]), json.dumps(item["evidence"])),
            )
        self.conn.execute(
            "UPDATE attendance_sessions SET video_path = ?, status = 'draft' WHERE id = ?",
            (str(video_path), session_id),
        )
        self.conn.commit()
        return self.get_session(session_id)

    def resolve_review_record(self, *, session_id: int, record_id: int, actor_user_id: int, student_id: int | None, mark_present: bool) -> dict[str, Any]:
        session = self.conn.execute("SELECT * FROM attendance_sessions WHERE id = ?", (session_id,)).fetchone()
        if session is None:
            raise NotFoundError("Attendance session not found.")
        actor = self.conn.execute("SELECT * FROM users WHERE id = ?", (actor_user_id,)).fetchone()
        if actor is None or actor["role"] != "student" or not bool(actor["is_course_rep"]):
            raise PermissionError("Only a course representative can resolve review items.")
        if session["status"] == "submitted":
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
            # If the student already has a row, upgrade it to present; remove the review row.
            existing = self.conn.execute(
                "SELECT id FROM attendance_records WHERE session_id = ? AND student_id = ?",
                (session_id, student_id),
            ).fetchone()
            if existing is not None:
                self.conn.execute(
                    "UPDATE attendance_records SET status = 'present', confidence = COALESCE(confidence, ?), resolved_by = ?, evidence_json = ? WHERE id = ?",
                    (
                        record["confidence"],
                        actor_user_id,
                        json.dumps({"note": "Resolved by course representative.", "from_review_record": record_id}),
                        int(existing["id"]),
                    ),
                )
                self.conn.execute("DELETE FROM attendance_records WHERE id = ?", (record_id,))
            else:
                self.conn.execute(
                    "UPDATE attendance_records SET student_id = ?, status = 'present', resolved_by = ? WHERE id = ?",
                    (student_id, actor_user_id, record_id),
                )
        else:
            # Dismiss unidentified/low-confidence detections so they do not appear as phantom students.
            self.conn.execute("DELETE FROM attendance_records WHERE id = ?", (record_id,))
        self.conn.commit()
        return self.get_session(session_id)

    def submit_session(self, *, session_id: int, actor_user_id: int) -> dict[str, Any]:
        session = self.conn.execute("SELECT * FROM attendance_sessions WHERE id = ?", (session_id,)).fetchone()
        if session is None:
            raise NotFoundError("Attendance session not found.")
        actor = self.conn.execute("SELECT * FROM users WHERE id = ?", (actor_user_id,)).fetchone()
        if actor is None or actor["role"] != "student" or not bool(actor["is_course_rep"]):
            raise PermissionError("Only a course representative can submit attendance.")
        pending = self.conn.execute(
            "SELECT COUNT(*) AS c FROM attendance_records WHERE session_id = ? AND status = 'review'",
            (session_id,),
        ).fetchone()
        if pending is None or int(pending["c"]) > 0:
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

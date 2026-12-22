"""Business rules for the klipps attendance prototype."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .domain import (
    AMBIGUITY_MARGIN,
    DEFAULT_FRAME_STRIDE,
    DEFAULT_MATCH_THRESHOLD,
    FACE_PHOTO_SUFFIXES,
    FINAL_SESSION_STATUSES,
    MAX_UNKNOWN_REVIEWS,
    RECORD_ABSENT,
    RECORD_PRESENT,
    RECORD_REVIEW,
    ROLE_LECTURER,
    ROLE_STUDENT,
    SESSION_DRAFT,
    SESSION_PROCESSING,
    SESSION_SUBMITTED,
    UNKNOWN_REVIEW_BBOX_BUCKET_SIZE,
    UNKNOWN_REVIEW_CONFIDENCE_BUCKET_SIZE,
    VALID_ROLES,
    VIDEO_SUFFIXES,
    RecordStatus,
    Role,
    SessionStatus,
)
from .db import LockedConnection
from .face_engine import FaceEngine, cosine_similarity, normalize_embedding, read_image_bytes


class AttendanceError(ValueError):
    pass


class NotFoundError(AttendanceError):
    pass


class PermissionDeniedError(AttendanceError):
    pass


@dataclass(frozen=True)
class MatchResult:
    student_id: int | None
    confidence: float
    note: str
    best_candidate_id: int | None = None


def _encode_embedding(vector: np.ndarray) -> bytes:
    return normalize_embedding(vector).astype(np.float32).tobytes()


def _decode_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def _validate_match_threshold(value: float) -> float:
    threshold = float(value)
    if not 0.0 <= threshold <= 1.0:
        raise AttendanceError("match_threshold must be between 0.0 and 1.0.")
    return threshold


def _write_content_addressed_file(path: Path, content: bytes) -> bool:
    created = False
    try:
        with path.open("xb") as file:
            created = True
            if file.write(content) != len(content):
                raise OSError("Incomplete write to content-addressed file.")
    except FileExistsError:
        if path.read_bytes() != content:
            raise AttendanceError(f"Existing file {path.name} does not match its content-addressed name.")
        return False
    except OSError:
        if created and path.exists():
            path.unlink()
        raise
    return True


class AttendanceService:
    def __init__(
        self,
        conn: LockedConnection,
        face_engine: FaceEngine,
        data_dir: str | Path = "data",
        executor: Executor | None = None,
    ) -> None:
        self.conn = conn
        self.face_engine = face_engine
        self.data_dir = Path(data_dir)
        self.faces_dir = self.data_dir / "faces"
        self.videos_dir = self.data_dir / "videos"
        self.faces_dir.mkdir(parents=True, exist_ok=True)
        self.videos_dir.mkdir(parents=True, exist_ok=True)
        self._executor = executor or ThreadPoolExecutor(max_workers=1, thread_name_prefix="klipps-video")
        self._owns_executor = executor is None
        self._jobs_lock = threading.Lock()
        self._video_jobs: set[Future] = set()

    def shutdown(self) -> None:
        self.wait_for_video_jobs()
        if self._owns_executor:
            self._executor.shutdown(wait=True)

    def wait_for_video_jobs(self, timeout: float | None = None) -> None:
        """Wait for accepted video jobs; tests use this instead of polling."""
        with self._jobs_lock:
            pending = list(self._video_jobs)
        deadline = None if timeout is None else time.monotonic() + timeout
        for job in pending:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            job.result(timeout=remaining)

    def _discard_video_job(self, job: Future) -> None:
        with self._jobs_lock:
            self._video_jobs.discard(job)

    def _submit_video_job(self, fn, *args, **kwargs) -> None:
        job = self._executor.submit(fn, *args, **kwargs)
        with self._jobs_lock:
            self._video_jobs.add(job)
        job.add_done_callback(self._discard_video_job)

    # Shared permission guards. Keeping them here avoids drifting copies of the
    # same role/ownership SQL in every mutating method.
    def _require_user(self, user_id: int, *, message: str = "User not found.") -> sqlite3.Row:
        user = self.conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if user is None:
            raise NotFoundError(message)
        return user

    def _require_lecturer(self, user_id: int) -> sqlite3.Row:
        user = self._require_user(user_id, message="Lecturer not found.")
        if user["role"] != ROLE_LECTURER:
            raise PermissionDeniedError("Only a lecturer can perform this action.")
        return user

    def _require_student(self, user_id: int) -> sqlite3.Row:
        user = self._require_user(user_id, message="Student not found.")
        if user["role"] != ROLE_STUDENT:
            raise NotFoundError("Student not found.")
        return user

    def _require_course(self, course_id: int) -> sqlite3.Row:
        course = self.conn.execute("SELECT * FROM courses WHERE id = ?", (course_id,)).fetchone()
        if course is None:
            raise NotFoundError("Course not found.")
        return course

    def _find_course(self, *, code: str, title: str, lecturer_id: int) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM courses WHERE code = ? AND title = ? AND lecturer_id = ?",
            (code, title, lecturer_id),
        ).fetchone()

    def _insert_attendance_record(
        self,
        *,
        session_id: int,
        student_id: int | None,
        status: RecordStatus,
        confidence: float | None = None,
        evidence: dict[str, Any] | None = None,
    ) -> None:
        self.conn.execute(
            "INSERT INTO attendance_records (session_id, student_id, status, confidence, evidence_json) VALUES (?, ?, ?, ?, ?)",
            (session_id, student_id, status, confidence, json.dumps(evidence or {})),
        )

    def _require_lecturer_owns_course(self, *, lecturer_id: int, course_id: int, message: str) -> sqlite3.Row:
        self._require_lecturer(lecturer_id)
        course = self._require_course(course_id)
        if int(course["lecturer_id"]) != int(lecturer_id):
            raise PermissionDeniedError(message)
        return course

    def _require_course_rep(self, *, course_id: int, actor_user_id: int, message: str) -> sqlite3.Row:
        actor = self._require_user(actor_user_id, message="Actor user not found.")
        if actor["role"] != ROLE_STUDENT:
            raise PermissionDeniedError(message)
        if not self._is_course_rep(course_id=course_id, student_id=actor_user_id):
            raise PermissionDeniedError(message)
        return actor

    def _is_course_rep(self, *, course_id: int, student_id: int) -> bool:
        return self.conn.execute(
            """
            SELECT 1
            FROM course_representatives cr
            JOIN enrollments e ON e.course_id = cr.course_id AND e.student_id = cr.student_id
            WHERE cr.course_id = ? AND cr.student_id = ?
            """,
            (course_id, student_id),
        ).fetchone() is not None

    def _require_lecturer_actor(self, *, actor_user_id: int, lecturer_id: int, message: str) -> None:
        if int(actor_user_id) != int(lecturer_id):
            raise PermissionDeniedError(message)

    def create_user(self, *, name: str, email: str, reg_number: str, role: Role) -> dict[str, Any]:
        name = name.strip()
        email = email.strip().lower()
        reg_number = reg_number.strip()
        role = role.strip().lower()
        if not name or not email or not reg_number:
            raise AttendanceError("Name, email, and registration number are required.")
        if re.fullmatch(r"[^@\s]+@[^@\s]+", email) is None:
            raise AttendanceError("A valid email address is required.")
        if role not in VALID_ROLES:
            raise AttendanceError("Role must be 'student' or 'lecturer'.")
        try:
            with self.conn.transaction():
                cur = self.conn.execute(
                    "INSERT INTO users (name, email, reg_number, role) VALUES (?, ?, ?, ?)",
                    (name, email, reg_number, role),
                )
        except sqlite3.IntegrityError as exc:
            raise AttendanceError("A user with that email or registration number already exists.") from exc
        return self.get_user(int(cur.lastrowid))

    def get_user(self, user_id: int) -> dict[str, Any]:
        return self._shape_user(self._require_user(user_id))

    def list_users(self, *, role: Role | None = None) -> list[dict[str, Any]]:
        if role is not None and role not in VALID_ROLES:
            raise AttendanceError("Role must be 'student' or 'lecturer'.")
        query = "SELECT * FROM users"
        params: tuple[Any, ...] = ()
        if role:
            query += " WHERE role = ?"
            params = (role,)
        query += " ORDER BY id"
        rows = self.conn.execute(query, params).fetchall()
        users: list[dict[str, Any]] = []
        for row in rows:
            data = self._shape_user(row)
            users.append(data)
        return users

    def _shape_user(self, row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        rep_rows = self.conn.execute(
            """
            SELECT cr.course_id
            FROM course_representatives cr
            JOIN enrollments e ON e.course_id = cr.course_id AND e.student_id = cr.student_id
            WHERE cr.student_id = ?
            ORDER BY cr.course_id
            """,
            (int(data["id"]),),
        ).fetchall()
        data["course_rep_course_ids"] = [int(r["course_id"]) for r in rep_rows]
        data["is_course_rep"] = bool(data["course_rep_course_ids"])
        data["has_face"] = data["face_embedding"] is not None
        data["has_face_photo"] = data["face_photo"] is not None
        data.pop("face_embedding", None)
        data.pop("face_photo", None)
        data.pop("face_photo_path", None)
        return data

    def register_face(self, *, user_id: int, actor_user_id: int, image_bytes: bytes, filename: str = "face.jpg") -> dict[str, Any]:
        user = self._require_user(user_id)
        actor = self._require_user(actor_user_id, message="Actor user not found.")
        if int(actor_user_id) != int(user_id):
            if actor["role"] != ROLE_LECTURER:
                raise PermissionDeniedError("Users can only upload their own face photo unless a lecturer assists.")
            supervised = self.conn.execute(
                """
                SELECT 1 FROM enrollments e
                JOIN courses c ON c.id = e.course_id
                WHERE e.student_id = ? AND c.lecturer_id = ?
                """,
                (user_id, actor_user_id),
            ).fetchone()
            if supervised is None:
                raise PermissionDeniedError("A lecturer can only assist face upload for a student enrolled in their course.")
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
        if suffix not in FACE_PHOTO_SUFFIXES:
            suffix = ".jpg"
        # Content-addressed name: a re-upload never overwrites the old file, so
        # a failed DB update cannot destroy the previously registered photo.
        digest = hashlib.sha256(image_bytes).hexdigest()[:12]
        photo_path = self.faces_dir / f"user_{user_id}_{digest}{suffix}"
        old_photo_path = Path(user["face_photo_path"]) if user["face_photo_path"] else None
        photo_file_created = _write_content_addressed_file(photo_path, image_bytes)
        try:
            with self.conn.transaction():
                self.conn.execute(
                    "UPDATE users SET face_embedding = ?, face_photo = ?, face_photo_path = ? WHERE id = ?",
                    (_encode_embedding(embedding), sqlite3.Binary(image_bytes), str(photo_path), user_id),
                )
        except Exception:
            if photo_file_created and photo_path.exists():
                photo_path.unlink()
            raise
        if old_photo_path and old_photo_path != photo_path and old_photo_path.exists():
            old_photo_path.unlink()
        return self.get_user(user_id)

    def assign_course_rep(
        self,
        *,
        lecturer_id: int,
        student_id: int,
        course_id: int,
        is_course_rep: bool = True,
        actor_user_id: int,
    ) -> dict[str, Any]:
        self._require_lecturer_actor(
            actor_user_id=actor_user_id,
            lecturer_id=lecturer_id,
            message="Only the owning lecturer can assign a course representative.",
        )
        self._require_lecturer_owns_course(
            lecturer_id=lecturer_id,
            course_id=course_id,
            message="Lecturers can only assign representatives for their own courses.",
        )
        self._require_student(student_id)
        with self.conn.transaction():
            if is_course_rep:
                enrolled = self.conn.execute(
                    "SELECT 1 FROM enrollments WHERE course_id = ? AND student_id = ?",
                    (course_id, student_id),
                ).fetchone()
                if enrolled is None:
                    raise AttendanceError("A course representative must be enrolled in the course.")
                self.conn.execute(
                    "INSERT OR IGNORE INTO course_representatives (course_id, student_id, assigned_by) VALUES (?, ?, ?)",
                    (course_id, student_id, lecturer_id),
                )
            else:
                self.conn.execute("DELETE FROM course_representatives WHERE course_id = ? AND student_id = ?", (course_id, student_id))
        return self.get_user(student_id)

    def enroll_student(self, *, lecturer_id: int, actor_user_id: int, course_id: int, student_id: int) -> dict[str, Any]:
        self._require_lecturer_actor(
            actor_user_id=actor_user_id,
            lecturer_id=lecturer_id,
            message="Only the owning lecturer can enroll students in this course.",
        )
        self._require_lecturer_owns_course(
            lecturer_id=lecturer_id,
            course_id=course_id,
            message="Lecturers can only enroll students in their own courses.",
        )
        self._require_student(student_id)
        with self.conn.transaction():
            existing = self.conn.execute(
                "SELECT 1 FROM enrollments WHERE course_id = ? AND student_id = ?", (course_id, student_id)
            ).fetchone()
            created = existing is None
            if created:
                try:
                    self.conn.execute("INSERT INTO enrollments (course_id, student_id) VALUES (?, ?)", (course_id, student_id))
                except sqlite3.IntegrityError:
                    created = False
        return {"course_id": course_id, "student_id": student_id, "created": created}

    def create_course(self, *, lecturer_id: int, code: str, title: str, actor_user_id: int) -> dict[str, Any]:
        self._require_lecturer(lecturer_id)
        self._require_lecturer_actor(
            actor_user_id=actor_user_id,
            lecturer_id=lecturer_id,
            message="Only the owning lecturer can create a course.",
        )
        code = code.strip().upper()
        title = title.strip()
        if not code or not title:
            raise AttendanceError("Course code and title are required.")
        if self._find_course(code=code, title=title, lecturer_id=lecturer_id) is not None:
            raise AttendanceError("Course already exists for this lecturer.")
        try:
            with self.conn.transaction():
                cur = self.conn.execute(
                    "INSERT INTO courses (code, title, lecturer_id) VALUES (?, ?, ?)",
                    (code, title, lecturer_id),
                )
        except sqlite3.IntegrityError as exc:
            raise AttendanceError("Course already exists for this lecturer.") from exc
        return dict(self._require_course(int(cur.lastrowid)))

    def update_course(self, *, course_id: int, actor_user_id: int, code: str | None = None, title: str | None = None) -> dict[str, Any]:
        course = self._require_lecturer_owns_course(
            lecturer_id=actor_user_id,
            course_id=course_id,
            message="Only the owning lecturer can update course details.",
        )
        new_code = code.strip().upper() if code is not None else course["code"]
        new_title = title.strip() if title is not None else course["title"]
        if not new_code or not new_title:
            raise AttendanceError("Course code and title are required.")
        try:
            with self.conn.transaction():
                self.conn.execute("UPDATE courses SET code = ?, title = ? WHERE id = ?", (new_code, new_title, course_id))
        except sqlite3.IntegrityError as exc:
            raise AttendanceError("Course already exists for this lecturer.") from exc
        return dict(self._require_course(course_id))

    def create_attendance_session(
        self,
        *,
        created_by: int,
        course_id: int | None = None,
        course_code: str | None = None,
        course_title: str | None = None,
        course_name: str | None = None,
        lecturer_id: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        creator = self._require_user(created_by, message="Actor user not found.")
        if creator["role"] != ROLE_STUDENT:
            raise PermissionDeniedError("Only a course representative can create an attendance session.")

        resolved_course_id = course_id
        if resolved_course_id is None:
            if not course_code or not course_title or lecturer_id is None:
                raise AttendanceError("Provide course_id or course_code, course_title, and lecturer_id.")
            lecturer = self._require_lecturer(lecturer_id)
            code = course_code.strip().upper()
            title = course_title.strip()
            if not code or not title:
                raise AttendanceError("Course code and title are required.")
            existing = self._find_course(code=code, title=title, lecturer_id=lecturer_id)
            if existing is None:
                raise NotFoundError("Course not found. A lecturer must create the course before a session can be recorded.")
            resolved_course_id = int(existing["id"])

        course = self._require_course(resolved_course_id)
        self._require_course_rep(
            course_id=int(course["id"]),
            actor_user_id=created_by,
            message="Only the assigned course representative can create an attendance session for this course.",
        )

        payload = dict(metadata or {})
        course_title_value = (
            payload.get("course_title")
            or (course_title.strip() if course_title else None)
            or course["title"]
        )
        course_name_value = (
            payload.get("course_name")
            or (course_name.strip() if course_name else None)
            or course_title_value
        )
        payload["course_name"] = course_name_value
        payload["course_title"] = course_title_value
        payload["course_code"] = course["code"]
        with self.conn.transaction():
            self._require_course_rep(
                course_id=int(course["id"]),
                actor_user_id=created_by,
                message="Only the assigned course representative can create an attendance session for this course.",
            )
            cur = self.conn.execute(
                """
                INSERT INTO attendance_sessions
                    (course_id, created_by, session_date, course_name, course_title, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (int(course["id"]), created_by, date.today().isoformat(), course_name_value, course_title_value, json.dumps(payload)),
            )
        return self.get_session(int(cur.lastrowid))

    def get_session(self, session_id: int) -> dict[str, Any]:
        # Read the session and its records under one lock hold so concurrent
        # writes cannot produce a mixed snapshot.
        with self.conn.transaction():
            row = self.conn.execute(
                """
                SELECT s.*, c.code AS course_code, c.title AS canonical_course_title, c.lecturer_id
                FROM attendance_sessions s
                JOIN courses c ON c.id = s.course_id
                WHERE s.id = ?
                """,
                (session_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError("Attendance session not found.")
            data = dict(row)
            metadata = json.loads(data.pop("metadata_json") or "{}")
            canonical_title = data.pop("canonical_course_title")
            if not data.get("course_title"):
                data["course_title"] = metadata.get("course_title") or canonical_title
            if not data.get("course_name"):
                data["course_name"] = metadata.get("course_name") or data["course_title"]
            data["metadata"] = metadata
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

    def assert_can_view_session(
        self,
        *,
        session_id: int,
        actor_user_id: int,
        session: dict[str, Any] | None = None,
    ) -> None:
        """Scope read access to the owning lecturer or an assigned course rep."""
        session = session if session is not None else self.get_session(session_id)
        actor = self._require_user(actor_user_id, message="Actor user not found.")
        if actor["role"] == ROLE_LECTURER and int(session["lecturer_id"]) == int(actor_user_id):
            return
        if actor["role"] == ROLE_STUDENT and self._is_course_rep(course_id=int(session["course_id"]), student_id=actor_user_id):
            return
        raise PermissionDeniedError("Only the course lecturer or assigned course representative can view this session.")

    def _load_enrolled_students(self, *, course_id: int) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT u.id, u.name, u.reg_number, u.face_embedding
            FROM enrollments e
            JOIN users u ON u.id = e.student_id
            WHERE e.course_id = ? AND u.role = ?
            ORDER BY u.id
            """,
            (course_id, ROLE_STUDENT),
        ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "name": row["name"],
                "reg_number": row["reg_number"],
                "embedding": _decode_embedding(row["face_embedding"]) if row["face_embedding"] is not None else None,
            }
            for row in rows
        ]

    def _require_course_rep_for_session(self, *, session_id: int, actor_user_id: int) -> sqlite3.Row:
        session_row = self.conn.execute(
            "SELECT s.*, c.lecturer_id FROM attendance_sessions s JOIN courses c ON c.id = s.course_id WHERE s.id = ?",
            (session_id,),
        ).fetchone()
        if session_row is None:
            raise NotFoundError("Attendance session not found.")
        self._require_course_rep(
            course_id=int(session_row["course_id"]),
            actor_user_id=actor_user_id,
            message="Only the assigned course representative can perform this action for this course.",
        )
        return session_row

    def _match_face(self, embedding: np.ndarray, students: list[dict[str, Any]], *, threshold: float) -> MatchResult:
        best_id = None
        best_score = -1.0
        second_score = -1.0
        for student in students:
            try:
                score = cosine_similarity(embedding, student["embedding"])
            except ValueError:
                # A corrupt stored embedding must not crash the whole scan.
                continue
            if score > best_score:
                second_score = best_score
                best_score = score
                best_id = int(student["id"])
            elif score > second_score:
                second_score = score
        if best_id is None:
            return MatchResult(None, 0.0, "No registered student faces available.")
        margin = best_score - second_score if second_score >= 0 else best_score
        if best_score < threshold:
            return MatchResult(None, best_score, f"Best match below confidence threshold (best_student_id={best_id}, score={best_score:.3f}).", best_id)
        if second_score >= 0 and margin < AMBIGUITY_MARGIN:
            return MatchResult(None, best_score, f"Ambiguous match (best_student_id={best_id}, score={best_score:.3f}, margin={margin:.3f}).", best_id)
        return MatchResult(best_id, best_score, "Matched.", best_id)

    def _scan_video(
        self,
        *,
        video_path: Path,
        matchable_students: list[dict[str, Any]],
        frame_stride: int,
        threshold: float,
    ) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
        """Decode sampled frames and collect best matches plus uncertain detections."""
        cap = cv2.VideoCapture(str(video_path))
        present: dict[int, dict[str, Any]] = {}
        review_items: list[dict[str, Any]] = []
        processed_frames = 0
        frame_index = -1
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
                for face in self.face_engine.detect_faces(frame):
                    match = self._match_face(face.embedding, matchable_students, threshold=threshold)
                    evidence = {
                        "frame_index": frame_index,
                        "bbox": [round(x, 2) for x in face.bbox],
                        "det_score": round(face.score, 4),
                    }
                    if match.student_id is None:
                        review_evidence = {
                            **evidence,
                            "note": match.note,
                            "best_candidate_student_id": match.best_candidate_id,
                        }
                        review_items.append(
                            {
                                "student_id": None,
                                "status": RECORD_REVIEW,
                                "confidence": match.confidence,
                                "evidence": review_evidence,
                            }
                        )
                        continue
                    current = present.get(match.student_id)
                    if current is None or match.confidence > float(current["confidence"]):
                        present[match.student_id] = {
                            "student_id": match.student_id,
                            "status": RECORD_PRESENT,
                            "confidence": match.confidence,
                            "evidence": evidence,
                        }
        finally:
            cap.release()
        if processed_frames == 0:
            raise AttendanceError("The uploaded video contained no readable frames.")
        return present, review_items

    def _persist_video_results(
        self,
        *,
        session_id: int,
        enrolled_students: list[dict[str, Any]],
        present: dict[int, dict[str, Any]],
        review_items: list[dict[str, Any]],
    ) -> None:
        for student in enrolled_students:
            if student["embedding"] is None:
                # No face to match against, so the system cannot say whether the
                # student was present; flag for the rep to decide.
                self._insert_attendance_record(
                    session_id=session_id,
                    student_id=int(student["id"]),
                    status=RECORD_REVIEW,
                    evidence={"note": "Enrolled student has no registered face photo/embedding; manual review required."},
                )
                continue
            record = present.get(int(student["id"]))
            if record is not None:
                self._insert_attendance_record(
                    session_id=session_id,
                    student_id=int(student["id"]),
                    status=RECORD_PRESENT,
                    confidence=float(record["confidence"]),
                    evidence=record["evidence"],
                )
            else:
                # An enrolled student with a face who was never confidently
                # detected is absent, not uncertain; the rep can still flip the
                # record to present through resolve_review_record.
                self._insert_attendance_record(
                    session_id=session_id,
                    student_id=int(student["id"]),
                    status=RECORD_ABSENT,
                    evidence={"note": "Enrolled student was not confidently identified in the video."},
                )

        # Collapse near-identical unknown detections so one stranger does not
        # flood the review queue, and cap the queue at a predictable size.
        seen: set[tuple[int, int, int, int, int]] = set()
        inserted = 0
        capped = False
        for item in review_items:
            if inserted >= MAX_UNKNOWN_REVIEWS:
                capped = True
                break
            bbox = item["evidence"].get("bbox", [0, 0, 0, 0])
            key = (
                int(round(float(bbox[0]) / UNKNOWN_REVIEW_BBOX_BUCKET_SIZE)),
                int(round(float(bbox[1]) / UNKNOWN_REVIEW_BBOX_BUCKET_SIZE)),
                int(round(float(bbox[2]) / UNKNOWN_REVIEW_BBOX_BUCKET_SIZE)),
                int(round(float(bbox[3]) / UNKNOWN_REVIEW_BBOX_BUCKET_SIZE)),
                int(round(float(item["confidence"]) * UNKNOWN_REVIEW_CONFIDENCE_BUCKET_SIZE)),
            )
            if key in seen:
                continue
            seen.add(key)
            self._insert_attendance_record(
                session_id=session_id,
                student_id=None,
                status=RECORD_REVIEW,
                confidence=float(item["confidence"]),
                evidence=item["evidence"],
            )
            inserted += 1
        if capped:
            self._insert_attendance_record(
                session_id=session_id,
                student_id=None,
                status=RECORD_REVIEW,
                evidence={"note": f"Additional unknown detections were omitted after {MAX_UNKNOWN_REVIEWS} review items."},
            )

    def start_session_video_processing(
        self,
        *,
        session_id: int,
        actor_user_id: int,
        video_bytes: bytes,
        filename: str = "session.mp4",
        frame_stride: int = DEFAULT_FRAME_STRIDE,
        match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    ) -> dict[str, Any]:
        """Claim a draft session and queue the slow video scan in the background."""
        session = self._require_course_rep_for_session(session_id=session_id, actor_user_id=actor_user_id)
        if session["status"] in FINAL_SESSION_STATUSES:
            raise AttendanceError("Submitted sessions cannot be reprocessed.")
        if frame_stride < 1:
            raise AttendanceError("frame_stride must be at least 1.")
        match_threshold = _validate_match_threshold(match_threshold)

        old_video_path = session["video_path"]
        digest = hashlib.sha256(video_bytes).hexdigest()[:12]
        suffix = Path(filename).suffix.lower()
        if suffix not in VIDEO_SUFFIXES:
            suffix = ".mp4"
        video_path = self.videos_dir / f"session_{session_id}_{digest}{suffix}"
        # Claim by status only. Inference is slow and must not hold the DB lock,
        # so the prior records and video path stay untouched until the final
        # atomic write. A failed reprocess therefore loses nothing.
        with self.conn.transaction():
            # Re-verify the rep assignment inside the claim so a rep removed
            # between the permission check and this transaction cannot proceed.
            self._require_course_rep(
                course_id=int(session["course_id"]),
                actor_user_id=actor_user_id,
                message="Only the assigned course representative can perform this action for this course.",
            )
            resolved = self.conn.execute(
                "SELECT 1 FROM attendance_records WHERE session_id = ? AND resolved_by IS NOT NULL LIMIT 1",
                (session_id,),
            ).fetchone()
            if resolved is not None:
                raise AttendanceError("Resolved reviews exist. Submit this session instead of reprocessing it.")
            claimed = self.conn.execute(
                "UPDATE attendance_sessions SET status = ?, processing_error = NULL WHERE id = ? AND status = ?",
                (SESSION_PROCESSING, session_id, SESSION_DRAFT),
            )
            if claimed.rowcount != 1:
                raise AttendanceError("This session is being processed or is no longer a draft.")

        try:
            self._submit_video_job(
                self._run_video_job,
                session_id=session_id,
                course_id=int(session["course_id"]),
                actor_user_id=actor_user_id,
                video_bytes=video_bytes,
                video_path=video_path,
                old_video_path=old_video_path,
                frame_stride=frame_stride,
                match_threshold=match_threshold,
            )
        except Exception as exc:
            with self.conn.transaction():
                self.conn.execute(
                    "UPDATE attendance_sessions SET status = ?, processing_error = ? WHERE id = ?",
                    (SESSION_DRAFT, "Could not start video processing.", session_id),
                )
            raise AttendanceError("Could not start video processing.") from exc
        return {"session_id": session_id, "status": SESSION_PROCESSING}

    def _run_video_job(
        self,
        *,
        session_id: int,
        course_id: int,
        actor_user_id: int,
        video_bytes: bytes,
        video_path: Path,
        old_video_path: str | None,
        frame_stride: int,
        match_threshold: float,
    ) -> None:
        video_file_created = False
        try:
            video_file_created = _write_content_addressed_file(video_path, video_bytes)
            enrolled_students = self._load_enrolled_students(course_id=course_id)
            matchable_students = [s for s in enrolled_students if s["embedding"] is not None]
            present, review_items = self._scan_video(
                video_path=video_path,
                matchable_students=matchable_students,
                frame_stride=frame_stride,
                threshold=match_threshold,
            )
            with self.conn.transaction():
                self._require_course_rep(
                    course_id=course_id,
                    actor_user_id=actor_user_id,
                    message="Only the assigned course representative can perform this action for this course.",
                )
                self.conn.execute("DELETE FROM attendance_records WHERE session_id = ?", (session_id,))
                # Re-read the roster at write time: a student enrolled during
                # inference must still get a record or submission would stall.
                final_students = self._load_enrolled_students(course_id=course_id)
                self._persist_video_results(
                    session_id=session_id,
                    enrolled_students=final_students,
                    present=present,
                    review_items=review_items,
                )
                self.conn.execute(
                    "UPDATE attendance_sessions SET video_path = ?, status = ?, processing_error = NULL WHERE id = ?",
                    (str(video_path), SESSION_DRAFT, session_id),
                )
        except Exception as exc:
            # The client polls the session, so a failure must end in a readable
            # state: back to draft with the reason attached, records untouched.
            with self.conn.transaction():
                self.conn.execute(
                    "UPDATE attendance_sessions SET status = ?, processing_error = ? WHERE id = ?",
                    (SESSION_DRAFT, str(exc), session_id),
                )
            if video_file_created and video_path.exists():
                video_path.unlink()
            return
        if old_video_path and old_video_path != str(video_path):
            stale = Path(old_video_path)
            if stale.exists():
                stale.unlink()

    def process_session_video(self, **kwargs: Any) -> dict[str, Any]:
        """Synchronous convenience wrapper used by scripts and tests."""
        accepted = self.start_session_video_processing(**kwargs)
        self.wait_for_video_jobs()
        session = self.get_session(int(accepted["session_id"]))
        if session.get("processing_error"):
            raise AttendanceError(session["processing_error"])
        return session

    def session_status(self, *, session_id: int, actor_user_id: int) -> dict[str, Any]:
        session = self.get_session(session_id)
        self.assert_can_view_session(session_id=session_id, actor_user_id=actor_user_id, session=session)
        return {
            "session_id": int(session["id"]),
            "status": session["status"],
            "processing_error": session.get("processing_error"),
        }

    def _require_draft_session(self, *, session_id: int, message: str) -> None:
        # Call inside a transaction: a 'processing' session is mid-inference and
        # its records are about to be replaced, so mutating it now would be lost.
        current = self.conn.execute(
            "SELECT status FROM attendance_sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if current is None or current["status"] != SESSION_DRAFT:
            raise AttendanceError(message)

    @staticmethod
    def _stamp_resolution(evidence: dict[str, Any], record_id: int) -> dict[str, Any]:
        evidence["resolved_note"] = "Resolved by course representative."
        evidence["resolved_from_review_record"] = record_id
        return evidence

    def resolve_review_record(self, *, session_id: int, record_id: int, actor_user_id: int, student_id: int | None, mark_present: bool) -> dict[str, Any]:
        session = self._require_course_rep_for_session(session_id=session_id, actor_user_id=actor_user_id)
        with self.conn.transaction():
            self._require_course_rep(
                course_id=int(session["course_id"]),
                actor_user_id=actor_user_id,
                message="Only the assigned course representative can perform this action for this course.",
            )
            self._require_draft_session(session_id=session_id, message="Only draft sessions can be modified.")
            record = self.conn.execute(
                "SELECT * FROM attendance_records WHERE id = ? AND session_id = ?",
                (record_id, session_id),
            ).fetchone()
            if record is None:
                raise NotFoundError("Attendance record not found.")
            if record["status"] not in (RECORD_REVIEW, RECORD_ABSENT):
                raise AttendanceError("Only review or absent records can be resolved.")

            if mark_present:
                if student_id is None:
                    raise AttendanceError("student_id is required when marking a review record as present.")
                self._require_student(student_id)
                if record["student_id"] is not None and int(record["student_id"]) != int(student_id):
                    raise AttendanceError("This review record belongs to a different student. Resolve it for that student.")
                enrollment = self.conn.execute(
                    "SELECT 1 FROM enrollments WHERE course_id = ? AND student_id = ?",
                    (int(session["course_id"]), student_id),
                ).fetchone()
                if enrollment is None:
                    raise AttendanceError("Cannot mark an unenrolled student as present for this course.")
            elif student_id is not None and record["student_id"] is not None and int(record["student_id"]) != int(student_id):
                raise AttendanceError("This review record belongs to a different student. Resolve it for that student.")

            evidence = json.loads(record["evidence_json"] or "{}")
            if mark_present:
                self._stamp_resolution(evidence, record_id)
                existing = self.conn.execute(
                    "SELECT * FROM attendance_records WHERE session_id = ? AND student_id = ? AND id != ?",
                    (session_id, student_id, record_id),
                ).fetchone()
                if existing is None:
                    self.conn.execute(
                        "UPDATE attendance_records SET student_id = ?, status = ?, resolved_by = ?, evidence_json = ? WHERE id = ?",
                        (student_id, RECORD_PRESENT, actor_user_id, json.dumps(evidence), record_id),
                    )
                else:
                    merged = json.loads(existing["evidence_json"] or "{}")
                    self._stamp_resolution(merged, record_id)
                    merged["review_evidence"] = evidence
                    confidences = [value for value in (existing["confidence"], record["confidence"]) if value is not None]
                    chosen = max(confidences) if confidences else None
                    self.conn.execute(
                        "UPDATE attendance_records SET status = ?, confidence = ?, resolved_by = ?, evidence_json = ? WHERE id = ?",
                        (RECORD_PRESENT, chosen, actor_user_id, json.dumps(merged), int(existing["id"])),
                    )
                    self.conn.execute("DELETE FROM attendance_records WHERE id = ?", (record_id,))
            else:
                evidence["dismissed_note"] = "Dismissed by course representative."
                if record["student_id"] is None:
                    self.conn.execute("DELETE FROM attendance_records WHERE id = ?", (record_id,))
                else:
                    self.conn.execute(
                        "UPDATE attendance_records SET status = ?, resolved_by = ?, evidence_json = ? WHERE id = ?",
                        (RECORD_ABSENT, actor_user_id, json.dumps(evidence), record_id),
                    )
        return self.get_session(session_id)

    def submit_session(self, *, session_id: int, actor_user_id: int) -> dict[str, Any]:
        session = self._require_course_rep_for_session(session_id=session_id, actor_user_id=actor_user_id)
        with self.conn.transaction():
            self._require_course_rep(
                course_id=int(session["course_id"]),
                actor_user_id=actor_user_id,
                message="Only the assigned course representative can submit this session.",
            )
            # Re-read status inside the lock so a concurrent submit cannot be
            # missed between the permission check and this transaction.
            self._require_draft_session(session_id=session_id, message="Only draft sessions can be submitted.")
            counts = self.conn.execute(
                """
                SELECT COUNT(*) AS total_count,
                       SUM(CASE WHEN status = ? THEN 1 ELSE 0 END) AS review_count
                FROM attendance_records WHERE session_id = ?
                """,
                (RECORD_REVIEW, session_id),
            ).fetchone()
            total_count = int(counts["total_count"]) if counts is not None else 0
            review_count = int(counts["review_count"] or 0) if counts is not None else 0
            if total_count == 0:
                raise AttendanceError("Process a class video before submitting attendance.")
            missing = self.conn.execute(
                """
                SELECT e.student_id
                FROM enrollments e
                WHERE e.course_id = ?
                  AND NOT EXISTS (
                      SELECT 1 FROM attendance_records r
                      WHERE r.session_id = ? AND r.student_id = e.student_id
                  )
                LIMIT 1
                """,
                (int(session["course_id"]), session_id),
            ).fetchone()
            if missing is not None:
                raise AttendanceError("Every enrolled student must have an attendance record before submitting.")
            stray = self.conn.execute(
                """
                SELECT r.student_id
                FROM attendance_records r
                WHERE r.session_id = ?
                  AND r.student_id IS NOT NULL
                  AND NOT EXISTS (
                      SELECT 1 FROM enrollments e
                      WHERE e.course_id = ? AND e.student_id = r.student_id
                  )
                LIMIT 1
                """,
                (session_id, int(session["course_id"])),
            ).fetchone()
            if stray is not None:
                raise AttendanceError(
                    "Attendance contains students who are no longer enrolled. Restore their enrollment before submitting."
                )
            if review_count > 0:
                raise AttendanceError("Resolve all review items before submitting.")
            self.conn.execute("UPDATE attendance_sessions SET status = ? WHERE id = ?", (SESSION_SUBMITTED, session_id))
        return self.get_session(session_id)

    def session_summary(self, *, session_id: int, actor_user_id: int) -> dict[str, Any]:
        session = self.get_session(session_id)
        self.assert_can_view_session(session_id=session_id, actor_user_id=actor_user_id, session=session)
        counts: dict[RecordStatus, int] = {RECORD_PRESENT: 0, RECORD_ABSENT: 0, RECORD_REVIEW: 0}
        for record in session["records"]:
            status = record["status"]
            if status in counts:
                counts[status] += 1
        return {"session_id": session_id, "status": session["status"], "counts": counts}

    def list_sessions_for_lecturer(
        self,
        *,
        lecturer_id: int,
        actor_user_id: int,
        status: SessionStatus | None = None,
    ) -> list[dict[str, Any]]:
        self._require_lecturer(lecturer_id)
        self._require_lecturer_actor(
            actor_user_id=actor_user_id,
            lecturer_id=lecturer_id,
            message="Lecturers can only list sessions for their own courses.",
        )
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

    def list_courses(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT c.*, u.name AS lecturer_name
            FROM courses c
            JOIN users u ON u.id = c.lecturer_id
            ORDER BY c.code, c.title
            """
        ).fetchall()
        courses: list[dict[str, Any]] = []
        for row in rows:
            course = dict(row)
            course_id = int(course["id"])
            course["enrolled_student_ids"] = [
                int(r["student_id"])
                for r in self.conn.execute(
                    "SELECT student_id FROM enrollments WHERE course_id = ? ORDER BY student_id",
                    (course_id,),
                ).fetchall()
            ]
            course["course_rep_student_ids"] = [
                int(r["student_id"])
                for r in self.conn.execute(
                    """
                    SELECT cr.student_id
                    FROM course_representatives cr
                    JOIN enrollments e ON e.course_id = cr.course_id AND e.student_id = cr.student_id
                    WHERE cr.course_id = ?
                    ORDER BY cr.student_id
                    """,
                    (course_id,),
                ).fetchall()
            ]
            courses.append(course)
        return courses

    def list_sessions_for_course(self, *, course_id: int, actor_user_id: int) -> list[dict[str, Any]]:
        course = self._require_course(course_id)
        actor = self._require_user(actor_user_id, message="Actor user not found.")
        is_lecturer = actor["role"] == ROLE_LECTURER and int(course["lecturer_id"]) == int(actor_user_id)
        is_rep = actor["role"] == ROLE_STUDENT and self._is_course_rep(course_id=course_id, student_id=actor_user_id)
        if not (is_lecturer or is_rep):
            raise PermissionDeniedError("Only the course lecturer or assigned course representative can view this course's sessions.")
        rows = self.conn.execute(
            "SELECT id FROM attendance_sessions WHERE course_id = ? ORDER BY session_date DESC, id DESC",
            (course_id,),
        ).fetchall()
        sessions = []
        for row in rows:
            session = self.get_session(int(row["id"]))
            session.pop("records", None)
            sessions.append(session)
        return sessions

    def unenroll_student(self, *, lecturer_id: int, actor_user_id: int, course_id: int, student_id: int) -> dict[str, Any]:
        self._require_lecturer_actor(
            actor_user_id=actor_user_id,
            lecturer_id=lecturer_id,
            message="Only the owning lecturer can unenroll students from this course.",
        )
        self._require_lecturer_owns_course(
            lecturer_id=lecturer_id,
            course_id=course_id,
            message="Lecturers can only unenroll students from their own courses.",
        )
        self._require_student(student_id)
        with self.conn.transaction():
            enrollment = self.conn.execute(
                "SELECT 1 FROM enrollments WHERE course_id = ? AND student_id = ?",
                (course_id, student_id),
            ).fetchone()
            if enrollment is None:
                raise NotFoundError("Enrollment not found.")
            open_records = self.conn.execute(
                """
                SELECT 1
                FROM attendance_records r
                JOIN attendance_sessions s ON s.id = r.session_id
                WHERE s.course_id = ? AND r.student_id = ? AND s.status != ?
                LIMIT 1
                """,
                (course_id, student_id, SESSION_SUBMITTED),
            ).fetchone()
            if open_records is not None:
                raise AttendanceError(
                    "This student has attendance records in an open session. Delete or submit that session first."
                )
            self.conn.execute(
                "DELETE FROM course_representatives WHERE course_id = ? AND student_id = ?",
                (course_id, student_id),
            )
            self.conn.execute(
                "DELETE FROM enrollments WHERE course_id = ? AND student_id = ?",
                (course_id, student_id),
            )
        return {"course_id": course_id, "student_id": student_id, "removed": True}

    def delete_session(self, *, session_id: int, actor_user_id: int) -> dict[str, Any]:
        with self.conn.transaction():
            row = self.conn.execute(
                """
                SELECT s.*, c.lecturer_id
                FROM attendance_sessions s
                JOIN courses c ON c.id = s.course_id
                WHERE s.id = ?
                """,
                (session_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError("Attendance session not found.")
            actor = self._require_user(actor_user_id, message="Actor user not found.")
            is_lecturer = actor["role"] == ROLE_LECTURER and int(row["lecturer_id"]) == int(actor_user_id)
            is_rep = actor["role"] == ROLE_STUDENT and self._is_course_rep(
                course_id=int(row["course_id"]), student_id=actor_user_id
            )
            if not (is_lecturer or is_rep):
                raise PermissionDeniedError(
                    "Only the course lecturer or assigned course representative can delete this session."
                )
            if row["status"] == SESSION_PROCESSING:
                raise AttendanceError("Cannot delete a session while its video is processing.")
            if row["status"] in FINAL_SESSION_STATUSES:
                raise AttendanceError("Submitted sessions cannot be deleted.")
            video_path = row["video_path"]
            self.conn.execute("DELETE FROM attendance_records WHERE session_id = ?", (session_id,))
            self.conn.execute("DELETE FROM attendance_sessions WHERE id = ?", (session_id,))
        if video_path:
            stale = Path(video_path)
            if stale.exists():
                stale.unlink()
        return {"session_id": session_id, "deleted": True}

    def delete_course(self, *, course_id: int, actor_user_id: int) -> dict[str, Any]:
        self._require_lecturer_owns_course(
            lecturer_id=actor_user_id,
            course_id=course_id,
            message="Only the owning lecturer can delete this course.",
        )
        with self.conn.transaction():
            self._require_lecturer_owns_course(
                lecturer_id=actor_user_id,
                course_id=course_id,
                message="Only the owning lecturer can delete this course.",
            )
            sessions = self.conn.execute(
                "SELECT id, status, video_path FROM attendance_sessions WHERE course_id = ?",
                (course_id,),
            ).fetchall()
            if any(row["status"] == SESSION_PROCESSING for row in sessions):
                raise AttendanceError("Cannot delete a course while a session video is processing.")
            if any(row["status"] in FINAL_SESSION_STATUSES for row in sessions):
                raise AttendanceError("Courses with submitted attendance cannot be deleted.")
            video_paths = [row["video_path"] for row in sessions if row["video_path"]]
            self.conn.execute(
                "DELETE FROM attendance_records WHERE session_id IN (SELECT id FROM attendance_sessions WHERE course_id = ?)",
                (course_id,),
            )
            self.conn.execute("DELETE FROM attendance_sessions WHERE course_id = ?", (course_id,))
            self.conn.execute("DELETE FROM course_representatives WHERE course_id = ?", (course_id,))
            self.conn.execute("DELETE FROM enrollments WHERE course_id = ?", (course_id,))
            self.conn.execute("DELETE FROM courses WHERE id = ?", (course_id,))
        for path in video_paths:
            stale = Path(path)
            if stale.exists():
                stale.unlink()
        return {"course_id": course_id, "deleted": True}

    def list_student_attendance(self, *, student_id: int, actor_user_id: int) -> list[dict[str, Any]]:
        self._require_student(student_id)
        self._require_user(actor_user_id, message="Actor user not found.")
        if int(actor_user_id) != int(student_id):
            raise PermissionDeniedError("Students can only view their own attendance history.")
        rows = self.conn.execute(
            """
            SELECT r.id AS record_id, r.status, r.confidence, r.session_id,
                   s.session_date, s.course_name, s.course_title,
                   c.id AS course_id, c.code AS course_code,
                   c.title AS canonical_course_title
            FROM attendance_records r
            JOIN attendance_sessions s ON s.id = r.session_id
            JOIN courses c ON c.id = s.course_id
            WHERE r.student_id = ? AND s.status = ?
            ORDER BY s.session_date DESC, s.id DESC, r.id
            """,
            (student_id, SESSION_SUBMITTED),
        ).fetchall()
        return [dict(row) for row in rows]

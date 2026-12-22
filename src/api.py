"""HTTP layer for the klipps attendance prototype."""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .db import LockedConnection, connect, init_db
from .domain import MAX_PHOTO_BYTES, MAX_VIDEO_BYTES, Role, SessionStatus
from .face_engine import InsightFaceEngine
from .service import AttendanceError, AttendanceService, NotFoundError, PermissionDeniedError


def _read_upload(upload: UploadFile, max_bytes: int, label: str) -> bytes:
    data = upload.file.read(max_bytes + 1)
    if not data:
        raise HTTPException(status_code=400, detail=f"{label} file is empty.")
    if len(data) > max_bytes:
        raise HTTPException(status_code=400, detail=f"{label} file is too large.")
    return data


class CreateUserRequest(BaseModel):
    name: str = Field(min_length=1)
    email: str = Field(min_length=3)
    reg_number: str = Field(min_length=1)
    role: Role


class CreateCourseRequest(BaseModel):
    lecturer_id: int
    actor_user_id: int
    code: str = Field(min_length=1)
    title: str = Field(min_length=1)


class UpdateCourseRequest(BaseModel):
    actor_user_id: int
    code: str | None = None
    title: str | None = None


class AssignCourseRepRequest(BaseModel):
    actor_user_id: int
    course_id: int
    is_course_rep: bool = True


class EnrollmentRequest(BaseModel):
    lecturer_id: int
    actor_user_id: int
    student_id: int


class CreateSessionRequest(BaseModel):
    created_by: int
    course_id: int | None = None
    course_code: str | None = None
    course_title: str | None = None
    course_name: str | None = None
    lecturer_id: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ResolveRecordRequest(BaseModel):
    actor_user_id: int
    student_id: int | None = None
    mark_present: bool = False


class SubmitSessionRequest(BaseModel):
    actor_user_id: int


def create_app(db_path: str | Path = "data/attendance.db", face_engine: Any | None = None) -> FastAPI:
    data_dir = Path(db_path).resolve().parent
    state: dict[str, AttendanceService] = {}
    lock = threading.Lock()

    def get_service() -> AttendanceService:
        svc = state.get("service")
        if svc is not None:
            return svc
        with lock:
            svc = state.get("service")
            if svc is None:
                conn: LockedConnection = connect(db_path)
                init_db(conn)
                engine = face_engine or InsightFaceEngine()
                svc = AttendanceService(conn=conn, face_engine=engine, data_dir=data_dir)
                state["service"] = svc
            return svc

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        get_service()
        yield
        svc = state.get("service")
        if svc is not None:
            svc.shutdown()
            svc.conn.close()

    app = FastAPI(title="Klipps", version="0.1.0", lifespan=lifespan)

    @app.exception_handler(AttendanceError)
    def handle_attendance_error(_, exc: AttendanceError):
        status = 404 if isinstance(exc, NotFoundError) else 403 if isinstance(exc, PermissionDeniedError) else 400
        return JSONResponse(status_code=status, content={"detail": str(exc)})

    @app.post("/users")
    def create_user(payload: CreateUserRequest, svc: AttendanceService = Depends(get_service)):
        return svc.create_user(name=payload.name, email=payload.email, reg_number=payload.reg_number, role=payload.role)

    @app.get("/users")
    def list_users(role: Role | None = None, svc: AttendanceService = Depends(get_service)):
        return svc.list_users(role=role)

    @app.get("/users/{user_id}")
    def get_user(user_id: int, svc: AttendanceService = Depends(get_service)):
        return svc.get_user(user_id)

    @app.post("/users/{user_id}/face")
    def register_face(user_id: int, actor_user_id: int = Form(...), photo: UploadFile = File(...), svc: AttendanceService = Depends(get_service)):
        data = _read_upload(photo, MAX_PHOTO_BYTES, "Photo")
        return svc.register_face(user_id=user_id, actor_user_id=actor_user_id, image_bytes=data, filename=photo.filename or "face.jpg")

    @app.post("/lecturers/{lecturer_id}/course-reps/{student_id}")
    def assign_course_rep(lecturer_id: int, student_id: int, payload: AssignCourseRepRequest, svc: AttendanceService = Depends(get_service)):
        return svc.assign_course_rep(
            lecturer_id=lecturer_id,
            actor_user_id=payload.actor_user_id,
            student_id=student_id,
            course_id=payload.course_id,
            is_course_rep=payload.is_course_rep,
        )

    @app.post("/courses")
    def create_course(payload: CreateCourseRequest, svc: AttendanceService = Depends(get_service)):
        return svc.create_course(lecturer_id=payload.lecturer_id, actor_user_id=payload.actor_user_id, code=payload.code, title=payload.title)

    @app.patch("/courses/{course_id}")
    def update_course(course_id: int, payload: UpdateCourseRequest, svc: AttendanceService = Depends(get_service)):
        return svc.update_course(course_id=course_id, actor_user_id=payload.actor_user_id, code=payload.code, title=payload.title)

    @app.delete("/courses/{course_id}")
    def delete_course(course_id: int, actor_user_id: int, svc: AttendanceService = Depends(get_service)):
        return svc.delete_course(course_id=course_id, actor_user_id=actor_user_id)

    @app.get("/courses")
    def list_courses(svc: AttendanceService = Depends(get_service)):
        return svc.list_courses()

    @app.get("/courses/{course_id}/sessions")
    def list_course_sessions(course_id: int, actor_user_id: int, svc: AttendanceService = Depends(get_service)):
        return svc.list_sessions_for_course(course_id=course_id, actor_user_id=actor_user_id)

    @app.post("/courses/{course_id}/enrollments")
    def enroll_student(course_id: int, payload: EnrollmentRequest, svc: AttendanceService = Depends(get_service)):
        return svc.enroll_student(lecturer_id=payload.lecturer_id, actor_user_id=payload.actor_user_id, course_id=course_id, student_id=payload.student_id)

    @app.delete("/courses/{course_id}/enrollments/{student_id}")
    def unenroll_student(
        course_id: int,
        student_id: int,
        lecturer_id: int,
        actor_user_id: int,
        svc: AttendanceService = Depends(get_service),
    ):
        return svc.unenroll_student(
            lecturer_id=lecturer_id,
            actor_user_id=actor_user_id,
            course_id=course_id,
            student_id=student_id,
        )

    @app.post("/sessions")
    def create_session(payload: CreateSessionRequest, svc: AttendanceService = Depends(get_service)):
        return svc.create_attendance_session(
            created_by=payload.created_by,
            course_id=payload.course_id,
            course_code=payload.course_code,
            course_title=payload.course_title,
            course_name=payload.course_name,
            lecturer_id=payload.lecturer_id,
            metadata=payload.metadata,
        )

    @app.get("/sessions/{session_id}")
    def get_session(session_id: int, actor_user_id: int, svc: AttendanceService = Depends(get_service)):
        session = svc.get_session(session_id)
        svc.assert_can_view_session(session_id=session_id, actor_user_id=actor_user_id, session=session)
        return session

    @app.get("/sessions/{session_id}/status")
    def get_session_status(session_id: int, actor_user_id: int, svc: AttendanceService = Depends(get_service)):
        return svc.session_status(session_id=session_id, actor_user_id=actor_user_id)

    @app.delete("/sessions/{session_id}")
    def delete_session(session_id: int, actor_user_id: int, svc: AttendanceService = Depends(get_service)):
        return svc.delete_session(session_id=session_id, actor_user_id=actor_user_id)

    @app.post("/sessions/{session_id}/video", status_code=202)
    def upload_video(
        session_id: int,
        actor_user_id: int = Form(...),
        video: UploadFile = File(...),
        svc: AttendanceService = Depends(get_service),
    ):
        data = _read_upload(video, MAX_VIDEO_BYTES, "Video")
        return svc.start_session_video_processing(
            session_id=session_id,
            actor_user_id=actor_user_id,
            video_bytes=data,
            filename=video.filename or "session.mp4",
        )

    @app.post("/sessions/{session_id}/records/{record_id}/resolve")
    def resolve_record(session_id: int, record_id: int, payload: ResolveRecordRequest, svc: AttendanceService = Depends(get_service)):
        return svc.resolve_review_record(
            session_id=session_id,
            record_id=record_id,
            actor_user_id=payload.actor_user_id,
            student_id=payload.student_id,
            mark_present=payload.mark_present,
        )

    @app.post("/sessions/{session_id}/submit")
    def submit_session(session_id: int, payload: SubmitSessionRequest, svc: AttendanceService = Depends(get_service)):
        return svc.submit_session(session_id=session_id, actor_user_id=payload.actor_user_id)

    @app.get("/sessions/{session_id}/summary")
    def get_summary(session_id: int, actor_user_id: int, svc: AttendanceService = Depends(get_service)):
        return svc.session_summary(session_id=session_id, actor_user_id=actor_user_id)

    @app.get("/lecturers/{lecturer_id}/sessions")
    def list_lecturer_sessions(
        lecturer_id: int,
        actor_user_id: int,
        status: SessionStatus | None = "submitted",
        svc: AttendanceService = Depends(get_service),
    ):
        return svc.list_sessions_for_lecturer(lecturer_id=lecturer_id, actor_user_id=actor_user_id, status=status)

    @app.get("/students/{student_id}/attendance")
    def list_student_attendance(student_id: int, actor_user_id: int, svc: AttendanceService = Depends(get_service)):
        return svc.list_student_attendance(student_id=student_id, actor_user_id=actor_user_id)

    web_dir = Path(__file__).resolve().parent.parent / "web"
    if web_dir.is_dir():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")

    return app


app = create_app()

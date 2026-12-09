from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from .db import connect, init_db
from .face_engine import InsightFaceEngine
from .service import AttendanceError, AttendanceService, NotFoundError, PermissionError as ServicePermissionError


def create_app(db_path: str | Path = "data/attendance.db", face_engine: Any | None = None) -> FastAPI:
    app = FastAPI(title="Attendance Face", version="0.1.0")
    data_dir = Path(db_path).resolve().parent
    conn = connect(db_path)
    init_db(conn)
    engine = face_engine or InsightFaceEngine()
    service = AttendanceService(conn=conn, face_engine=engine, data_dir=data_dir)

    def get_service() -> AttendanceService:
        return service

    @app.exception_handler(AttendanceError)
    def handle_attendance_error(_, exc: AttendanceError):
        status = 404 if isinstance(exc, NotFoundError) else 403 if isinstance(exc, ServicePermissionError) else 400
        return JSONResponse(status_code=status, content={"detail": str(exc)})

    @app.post("/users")
    def create_user(payload: dict[str, Any], svc: AttendanceService = Depends(get_service)):
        return svc.create_user(
            name=payload.get("name", ""),
            email=payload.get("email", ""),
            reg_number=payload.get("reg_number", ""),
            role=payload.get("role", ""),
        )

    @app.get("/users")
    def list_users(role: str | None = None, svc: AttendanceService = Depends(get_service)):
        return svc.list_users(role=role)

    @app.get("/users/{user_id}")
    def get_user(user_id: int, svc: AttendanceService = Depends(get_service)):
        return svc.get_user(user_id)

    @app.post("/users/{user_id}/face")
    async def register_face(user_id: int, photo: UploadFile = File(...), svc: AttendanceService = Depends(get_service)):
        data = await photo.read()
        if not data:
            raise HTTPException(status_code=400, detail="Photo file is empty.")
        return svc.register_face(user_id=user_id, image_bytes=data, filename=photo.filename or "face.jpg")

    @app.post("/lecturers/{lecturer_id}/course-reps/{student_id}")
    def assign_course_rep(lecturer_id: int, student_id: int, svc: AttendanceService = Depends(get_service)):
        return svc.assign_course_rep(lecturer_id=lecturer_id, student_id=student_id, is_course_rep=True)

    @app.post("/courses")
    def create_course(payload: dict[str, Any], svc: AttendanceService = Depends(get_service)):
        return svc.create_course(
            lecturer_id=int(payload["lecturer_id"]),
            code=payload.get("code", ""),
            title=payload.get("title", ""),
        )

    @app.post("/sessions")
    def create_session(payload: dict[str, Any], svc: AttendanceService = Depends(get_service)):
        return svc.create_attendance_session(
            course_id=int(payload["course_id"]),
            created_by=int(payload["created_by"]),
            metadata=payload.get("metadata") or {},
        )

    @app.get("/sessions/{session_id}")
    def get_session(session_id: int, svc: AttendanceService = Depends(get_service)):
        return svc.get_session(session_id)

    @app.post("/sessions/{session_id}/video")
    async def upload_video(
        session_id: int,
        video: UploadFile = File(...),
        frame_stride: int = Form(30),
        match_threshold: float = Form(0.45),
        svc: AttendanceService = Depends(get_service),
    ):
        data = await video.read()
        if not data:
            raise HTTPException(status_code=400, detail="Video file is empty.")
        return svc.process_session_video(
            session_id=session_id,
            video_bytes=data,
            filename=video.filename or "session.mp4",
            frame_stride=frame_stride,
            match_threshold=match_threshold,
        )

    @app.post("/sessions/{session_id}/records/{record_id}/resolve")
    def resolve_record(session_id: int, record_id: int, payload: dict[str, Any], svc: AttendanceService = Depends(get_service)):
        return svc.resolve_review_record(
            session_id=session_id,
            record_id=record_id,
            actor_user_id=int(payload["actor_user_id"]),
            student_id=payload.get("student_id"),
            mark_present=bool(payload.get("mark_present", False)),
        )

    @app.post("/sessions/{session_id}/submit")
    def submit_session(session_id: int, payload: dict[str, Any], svc: AttendanceService = Depends(get_service)):
        return svc.submit_session(session_id=session_id, actor_user_id=int(payload["actor_user_id"]))

    @app.get("/sessions/{session_id}/summary")
    def get_summary(session_id: int, svc: AttendanceService = Depends(get_service)):
        return svc.session_summary(session_id)

    return app


app = create_app()

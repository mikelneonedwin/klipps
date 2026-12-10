# InsightFace Attendance

Prototype attendance system that uses InsightFace embeddings to identify students in class videos.

## What it does

- Registers lecturers and students with name, email, and registration number.
- Stores a face photo as bytes in SQLite (and also saves a local file path) plus a face embedding for each student.
- Lets a lecturer create courses, enroll students, and assign a course representative for a specific course.
- Lets an assigned course representative create an attendance session for an assigned course and set session metadata (course code/title are set by the lecturer when creating the course). The session date is applied automatically by SQLite.
- Processes the video with InsightFace (`FaceAnalysis`) to detect faces and compare embeddings against enrolled student faces for that course.
- Marks confident matches as present, marks enrolled students who were not confidently identified as absent, and flags unknown/low-confidence detections for review.
- Lets the course representative resolve flagged items and submit the session. Lecturers can list submitted sessions for their courses.

## Project layout

- `attendance_face/db.py` SQLite schema/connection.
- `attendance_face/face_engine.py` InsightFace engine wrapper (real model) plus embedding helpers.
- `attendance_face/service.py` business logic.
- `attendance_face/api.py` FastAPI routes.
- `tests/` unit/API tests using a fake face engine (no model download).

## InsightFace reference

For local research, the InsightFace repo was shallow-cloned to:

`/home/winner/workspace/pkgs/insightface`

The implementation is based on InsightFace's `FaceAnalysis` app/embedding flow (`FaceAnalysis.prepare/get`, embeddings compared by cosine similarity).

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
uvicorn attendance_face.api:app --reload
```

## Tests

```bash
.venv/bin/python -m pytest -q
```

## Notes

This is a prototype. It does not include production authentication; API callers pass actor IDs. Course-rep permissions are scoped to the assigned course, and video matching is scoped to enrolled students for that course. The real InsightFace model is loaded lazily by `InsightFaceEngine`; tests inject a fake engine.

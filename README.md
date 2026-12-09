# Attendance Face

Prototype attendance system that uses InsightFace embeddings to identify students in class videos.

## What it does

- Registers lecturers and students with name, email, and registration number.
- Stores a face photo and a face embedding for each student.
- Lets a lecturer mark a student as a course representative.
- Lets a course representative create an attendance session for a course, upload a class video, and run face recognition.
- Matches detected faces against registered students, marks confident matches as present, and flags unknown or low-confidence detections for review.
- Lets the course representative resolve flagged items and submit the session to the lecturer.

## Stack

- Python
- FastAPI
- SQLite
- InsightFace (`FaceAnalysis`) for detection and embeddings

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
uvicorn attendance_face.api:app --reload
```

The API stores its SQLite database at `./data/attendance.db` by default. You can override the location by passing a custom database path when creating the app.

## Notes

The real InsightFace model is loaded lazily by `InsightFaceEngine`. Unit tests use a fake engine so they do not download model packs.

# Klipps

Prototype attendance system that uses InsightFace embeddings to identify students in class videos.

## What it does

- Registers lecturers and students with name, email, and registration number.
- Stores a face photo as bytes in SQLite (and also saves a local file path) plus a face embedding for each student.
- Lets a lecturer create courses, enroll students (with an actor check matching the owning lecturer), and assign a representative for a specific course.
- Lets an assigned course representative create an attendance session, set the course name and title for that session along with other metadata, and rely on SQLite for the automatic session date. The canonical course record remains lecturer-owned.
- Processes the video with InsightFace (`FaceAnalysis`) to detect faces and compare embeddings against enrolled student faces for that course.
- Marks confident matches as present, records enrolled students who were never detected as absent, and flags unknown detections, low-confidence matches, and enrolled students without a face photo for review. The review queue deduplicates obvious repeated detections and is capped at a predictable size.
- Lets the course representative resolve flagged items, flip an absent record back to present when the video missed a student, and submit the attendance. Lecturers can list submitted sessions for their courses. Reading a session is scoped to its lecturer or assigned representative.

## Project layout

- `src/domain.py` shared roles, statuses, and tuning constants.
- `src/db.py` SQLite schema and a connection wrapper that locks whole transactions.
- `src/face_engine.py` InsightFace engine wrapper (real model) plus embedding helpers.
- `src/service.py` business logic and permission rules.
- `src/api.py` FastAPI routes.
- `tests/` unit and API tests using a deterministic fake face engine, plus a mocked test of the real engine wrapper.

## InsightFace reference

For local research, the InsightFace repo was shallow-cloned to:

`/home/winner/workspace/pkgs/insightface`

The clone step is reproducible with `bash scripts/fetch_insightface.sh` (override the target path with the first argument). The app itself uses the `insightface` package declared in `pyproject.toml`.

The implementation is based on InsightFace's `FaceAnalysis` app and embedding flow (`FaceAnalysis.prepare/get`, embeddings compared by cosine similarity).

### Research notes from the clone

Studying `deepinsight/insightface` turned up the concrete API surface this app relies on. `FaceAnalysis(name="buffalo_l")` selects a model pack; `prepare(ctx_id=..., det_size=...)` downloads and loads the detector plus recognition models, where `ctx_id=0` requests GPU and `ctx_id=-1` forces CPU, so the engine tries GPU first and falls back. `app.get(bgr_image)` runs detection and returns face objects carrying `bbox`, `det_score`, and `normed_embedding`, an already L2-normalized recognition vector, which is why cosine similarity reduces to a dot product after a defensive re-normalization. Faces without `normed_embedding` are skipped. All faces in a scan go through the same `FaceAnalysis` instance, so every embedding being compared comes from the same model pack. `insightface` (the pip package) and the cloned repo are separate artifacts: the package provides the runtime, the clone was used only to verify the API contract.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
uvicorn src.api:app --reload
```

## Tests

```bash
.venv/bin/python -m pytest -q
```

## Notes

This is a prototype. It does not include production authentication, so API callers pass actor IDs. Role, course-ownership, and course-representative rules are enforced in the service layer, and session reads are scoped to the owning lecturer or assigned representative. The real InsightFace model is loaded lazily by `InsightFaceEngine`; the unit tests inject a fake engine and separately exercise the real wrapper with a mocked `FaceAnalysis`.

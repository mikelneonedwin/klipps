# Klipps

Prototype attendance system that uses InsightFace embeddings to identify students in class videos.

## What it does

- Registers lecturers and students with name, email, and registration number.
- Stores a face photo as bytes in SQLite (and also saves a local file path) plus a face embedding for each student.
- Lets a lecturer create courses, enroll students (with an actor check matching the owning lecturer), and assign a representative for a specific course. Lecturers can also unenroll a student and delete their own courses; a course with submitted attendance cannot be deleted, and deleting one removes its draft sessions, records, and stored videos.
- Lets an assigned course representative create an attendance session, set the course name and title for that session along with other metadata, and rely on SQLite for the automatic session date. The canonical course record remains lecturer-owned. The course lecturer or representative can delete a draft session, including its records and stored video.
- Processes the video with InsightFace (`FaceAnalysis`) to detect faces and compare embeddings against enrolled student faces for that course. Uploads return as soon as the job is accepted; the scan runs in the background and the UI polls the session until it finishes. A failed scan puts the session back into draft with the error attached, and a server restart resets any interrupted job.
- Marks confident matches as present, records enrolled students who were never detected as absent, and flags unknown detections, low-confidence matches, and enrolled students without a face photo for review. The review queue deduplicates obvious repeated detections and is capped at a predictable size.
- Lets the course representative resolve flagged items, flip an absent record back to present when the video missed a student, and submit the attendance. Lecturers can list submitted sessions for their courses. Reading a session is scoped to its lecturer or assigned representative.
- Gives every student their own submitted attendance history, scoped to the signed-in prototype identity.
- Provides client-side search over the People and Courses lists once they grow past a handful of entries.

## Project layout

- `src/domain.py` shared roles, statuses, and tuning constants.
- `src/db.py` SQLite schema and a connection wrapper that locks whole transactions.
- `src/face_engine.py` InsightFace engine wrapper (real model) plus embedding helpers.
- `src/service.py` business logic and permission rules.
- `src/api.py` FastAPI routes, plus a static single-page frontend in `web/` served at `/` (API docs remain at `/docs`). The UI follows the attendance workflow: create a profile and add a student's face photo, let a lecturer create a course and assign its representative, then let the rep create a dated session with title and metadata, upload class video, resolve uncertain matches, and submit attendance to the lecturer inbox. Video uploads show transfer progress, then the page polls the session while matching runs in the background. Views are hash-routed (`#/attendance/course/1`, `#/inbox/session/3`), so refreshing or using the browser back button keeps your place. Since there is no authentication, the prototype identity selector simulates the current user.
- `tests/` unit and API tests using a deterministic fake face engine, plus a mocked test of the real engine wrapper.

## InsightFace reference

For local research, the InsightFace repo can be shallow-cloned with `bash scripts/fetch_insightface.sh` (it defaults to `$HOME/workspace/pkgs/insightface`, and the target path can be overridden with the first argument). The app itself uses the `insightface` package declared in `pyproject.toml`.

The implementation is based on InsightFace's `FaceAnalysis` app and embedding flow (`FaceAnalysis.prepare/get`, embeddings compared by cosine similarity).

### Research notes from the clone

Studying `deepinsight/insightface` turned up the concrete API surface this app relies on. `FaceAnalysis(name="buffalo_l")` selects a model pack; `prepare(ctx_id=..., det_size=...)` downloads and loads the detector plus recognition models, where `ctx_id=0` requests GPU and `ctx_id=-1` forces CPU, so the engine tries GPU first and falls back. `app.get(bgr_image)` runs detection and returns face objects carrying `bbox`, `det_score`, and `normed_embedding`, an already L2-normalized recognition vector, which is why cosine similarity reduces to a dot product after a defensive re-normalization. Faces without `normed_embedding` are skipped. All faces in a scan go through the same `FaceAnalysis` instance, so every embedding being compared comes from the same model pack. `insightface` (the pip package) and the cloned repo are separate artifacts: the package provides the runtime, the clone was used only to verify the API contract.

## Run

The tested environment is Python 3.14 with the exact versions in `requirements.lock.txt`, which were frozen from a venv that passes the full test suite. Python 3.14 is also recorded in `.python-version` for setup tools that read it.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock.txt
pip install --no-deps -e .
uvicorn src.api:app --reload
```

`pyproject.toml` pins its direct dependencies to the same versions, and the lockfile additionally pins every transitive dependency, so a fresh install does not silently float to newer releases of the face recognition stack. Regenerate the lockfile only as part of a deliberate upgrade, and rerun the tests afterwards. The local database and uploaded media under `data/` are demo state for the prototype and are not committed.

## Tests

```bash
.venv/bin/python -m pytest -q
```

## Notes

This is a prototype, not safe to expose publicly. It does not include authentication, so API callers can supply actor IDs; service-layer role and ownership checks are workflow guards, not a security boundary. Session reads are scoped to the owning lecturer or assigned representative, and face photos are stored for matching but are not served by a public route. The real InsightFace model is loaded lazily by `InsightFaceEngine`; the unit tests inject a fake engine and separately exercise the real wrapper with a mocked `FaceAnalysis`.

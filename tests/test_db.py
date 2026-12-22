from src.db import connect, init_db


def test_init_db_adds_processing_error_to_existing_sessions(tmp_path):
    conn = connect(tmp_path / "legacy.db")
    conn.executescript(
        """
        CREATE TABLE users (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            reg_number TEXT NOT NULL UNIQUE,
            role TEXT NOT NULL,
            face_embedding BLOB,
            face_photo_path TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        CREATE TABLE courses (
            id INTEGER PRIMARY KEY,
            code TEXT NOT NULL,
            title TEXT NOT NULL,
            lecturer_id INTEGER NOT NULL REFERENCES users(id)
        );
        CREATE TABLE attendance_sessions (
            id INTEGER PRIMARY KEY,
            course_id INTEGER NOT NULL REFERENCES courses(id),
            created_by INTEGER NOT NULL REFERENCES users(id),
            session_date TEXT NOT NULL,
            course_name TEXT,
            course_title TEXT,
            video_path TEXT,
            status TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'processing', 'submitted')),
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        """
    )

    init_db(conn)

    columns = {row["name"] for row in conn.execute("PRAGMA table_info(attendance_sessions)").fetchall()}
    assert "processing_error" in columns


def test_init_db_rebuilds_legacy_sessions_without_losing_records(tmp_path):
    conn = connect(tmp_path / "legacy.db")
    conn.executescript(
        """
        CREATE TABLE users (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            reg_number TEXT NOT NULL UNIQUE,
            role TEXT NOT NULL,
            face_embedding BLOB,
            face_photo_path TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        CREATE TABLE courses (
            id INTEGER PRIMARY KEY,
            code TEXT NOT NULL,
            title TEXT NOT NULL,
            lecturer_id INTEGER NOT NULL REFERENCES users(id)
        );
        CREATE TABLE attendance_sessions (
            id INTEGER PRIMARY KEY,
            course_id INTEGER NOT NULL REFERENCES courses(id),
            created_by INTEGER NOT NULL REFERENCES users(id),
            session_date TEXT NOT NULL,
            video_path TEXT,
            status TEXT NOT NULL CHECK (status IN ('draft', 'approved')),
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        CREATE TABLE attendance_records (
            id INTEGER PRIMARY KEY,
            session_id INTEGER NOT NULL REFERENCES attendance_sessions(id),
            student_id INTEGER REFERENCES users(id),
            status TEXT NOT NULL,
            confidence REAL,
            evidence_json TEXT NOT NULL DEFAULT '{}',
            resolved_by INTEGER REFERENCES users(id),
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            UNIQUE(session_id, student_id)
        );
        INSERT INTO users (id, name, email, reg_number, role)
            VALUES (1, 'Lecturer', 'lecturer@example.com', 'LEC001', 'lecturer'),
                   (2, 'Student', 'student@example.com', 'STU001', 'student');
        INSERT INTO courses (id, code, title, lecturer_id)
            VALUES (1, 'CSC101', 'Intro to CS', 1);
        INSERT INTO attendance_sessions
            (id, course_id, created_by, session_date, status, metadata_json)
            VALUES (3, 1, 2, '2024-01-15', 'approved', '{}');
        INSERT INTO attendance_records (id, session_id, student_id, status)
            VALUES (9, 3, 2, 'present');
        """
    )

    init_db(conn)

    session = conn.execute(
        "SELECT status FROM attendance_sessions WHERE id = 3"
    ).fetchone()
    record = conn.execute(
        "SELECT session_id, student_id, status FROM attendance_records WHERE id = 9"
    ).fetchone()
    assert session["status"] == "submitted"
    assert tuple(record) == (3, 2, "present")
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []

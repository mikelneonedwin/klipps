"""SQLite schema and a connection wrapper with transaction-scoped locking."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .domain import SESSION_DRAFT, SESSION_PROCESSING


class _LockedCursor:
    """Cursor wrapper that holds the connection lock while rows are fetched."""

    def __init__(self, cursor, lock: threading.RLock):
        self._cursor = cursor
        self._lock = lock

    def fetchone(self):
        with self._lock:
            return self._cursor.fetchone()

    def fetchall(self):
        with self._lock:
            return self._cursor.fetchall()

    @property
    def rowcount(self):
        return self._cursor.rowcount

    @property
    def lastrowid(self):
        return self._cursor.lastrowid


class LockedConnection:
    """Serialises access to a single shared SQLite connection.

    FastAPI runs synchronous routes in a threadpool, so one connection is shared
    across threads. Locking individual statements is not enough: a service
    operation performs several statements and one commit, so the lock is held for
    the whole operation through :meth:`transaction`.
    """

    def __init__(self, conn: sqlite3.Connection):
        self._conn = conn
        self._lock = threading.RLock()

    def execute(self, *args, **kwargs):
        with self._lock:
            return _LockedCursor(self._conn.execute(*args, **kwargs), self._lock)

    def executescript(self, *args, **kwargs):
        with self._lock:
            return self._conn.executescript(*args, **kwargs)

    def commit(self) -> None:
        with self._lock:
            self._conn.commit()

    def rollback(self) -> None:
        with self._lock:
            self._conn.rollback()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Hold the lock for a whole read-modify-write operation.

        The lock is re-entrant, so calls to :meth:`execute` inside the block are
        safe. The transaction is committed on success and rolled back on error.
        """
        with self._lock:
            try:
                yield
            except Exception:
                self._conn.rollback()
                raise
            else:
                self._conn.commit()


SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    reg_number TEXT NOT NULL UNIQUE,
    role TEXT NOT NULL CHECK (role IN ('student', 'lecturer')),
    face_embedding BLOB,
    face_photo BLOB,
    face_photo_path TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS courses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    code TEXT NOT NULL,
    title TEXT NOT NULL,
    lecturer_id INTEGER NOT NULL REFERENCES users(id),
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(code, title, lecturer_id)
);

CREATE TABLE IF NOT EXISTS course_representatives (
    course_id INTEGER NOT NULL REFERENCES courses(id),
    student_id INTEGER NOT NULL REFERENCES users(id),
    assigned_by INTEGER NOT NULL REFERENCES users(id),
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (course_id, student_id)
);

CREATE TABLE IF NOT EXISTS enrollments (
    course_id INTEGER NOT NULL REFERENCES courses(id),
    student_id INTEGER NOT NULL REFERENCES users(id),
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (course_id, student_id)
);

CREATE TABLE IF NOT EXISTS attendance_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    course_id INTEGER NOT NULL REFERENCES courses(id),
    created_by INTEGER NOT NULL REFERENCES users(id),
    session_date TEXT NOT NULL DEFAULT (date('now')),
    course_name TEXT,
    course_title TEXT,
    video_path TEXT,
    status TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'processing', 'submitted')),
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS attendance_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES attendance_sessions(id),
    student_id INTEGER REFERENCES users(id),
    status TEXT NOT NULL CHECK (status IN ('present', 'absent', 'review')),
    confidence REAL,
    evidence_json TEXT NOT NULL DEFAULT '{}',
    resolved_by INTEGER REFERENCES users(id),
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(session_id, student_id)
);

CREATE INDEX IF NOT EXISTS idx_users_role ON users(role);
CREATE INDEX IF NOT EXISTS idx_records_session ON attendance_records(session_id);
CREATE INDEX IF NOT EXISTS idx_sessions_course ON attendance_sessions(course_id);
"""


def connect(db_path: str | Path) -> LockedConnection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return LockedConnection(conn)


def _migrate_attendance_sessions(conn: LockedConnection) -> None:
    """Add attendance_sessions columns introduced after the first prototype schema."""
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(attendance_sessions)").fetchall()}
    for name in ("course_name", "course_title"):
        if name not in columns:
            conn.execute(f"ALTER TABLE attendance_sessions ADD COLUMN {name} TEXT")


def init_db(conn: LockedConnection) -> None:
    conn.executescript(SCHEMA)
    _migrate_attendance_sessions(conn)
    # 'processing' only exists while this process runs inference. Any rows left
    # in that state at startup are stale from a crashed run, so reset them to
    # draft; otherwise the session could never be reprocessed or submitted.
    conn.execute(
        "UPDATE attendance_sessions SET status = ? WHERE status = ?",
        (SESSION_DRAFT, SESSION_PROCESSING),
    )
    conn.commit()

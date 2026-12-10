"""Shared vocabulary for the attendance domain.

Centralising roles, statuses, and tuning constants here keeps the service and
API layers from repeating raw string literals and unexplained numbers.
"""

from __future__ import annotations

from typing import Literal

Role = Literal["student", "lecturer"]
SessionStatus = Literal["draft", "processing", "submitted"]
RecordStatus = Literal["present", "absent", "review"]

FINAL_SESSION_STATUSES: frozenset[str] = frozenset({"submitted"})

ROLE_STUDENT = "student"
ROLE_LECTURER = "lecturer"
VALID_ROLES: frozenset[str] = frozenset({ROLE_STUDENT, ROLE_LECTURER})

SESSION_DRAFT = "draft"
SESSION_PROCESSING = "processing"
SESSION_SUBMITTED = "submitted"

RECORD_PRESENT = "present"
RECORD_ABSENT = "absent"
RECORD_REVIEW = "review"

# Face matching policy.
DEFAULT_MATCH_THRESHOLD = 0.45
AMBIGUITY_MARGIN = 0.05
DEFAULT_FRAME_STRIDE = 10

# Unknown-detection review queue policy.
MAX_UNKNOWN_REVIEWS = 100
UNKNOWN_REVIEW_BBOX_BUCKET_SIZE = 20
UNKNOWN_REVIEW_CONFIDENCE_BUCKET_SIZE = 10

# Upload limits.
MAX_PHOTO_BYTES = 10 * 1024 * 1024
MAX_VIDEO_BYTES = 200 * 1024 * 1024
FACE_PHOTO_SUFFIXES: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})
VIDEO_SUFFIXES: frozenset[str] = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm"})

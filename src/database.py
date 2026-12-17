"""Module 13.10: SQLite Database & History Module (Chapter 12 Schema)."""

from datetime import datetime
from pathlib import Path
import re
import sqlite3
from typing import Any

from src.auth import hash_password, verify_password
from src.config import DB_PATH

_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class DatabaseError(RuntimeError):
    """Raised when a database operation fails."""


class DatabaseManager:
    """Manages USER, TEXT_ANALYSIS, and DETECTION_HISTORY tables in SQLite."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def init_db(self) -> None:
        """Create tables matching Tables 12.1, 12.2, and 12.3 of the synopsis."""
        try:
            with self._connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS USER (
                        user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        username VARCHAR(50) NOT NULL UNIQUE,
                        email VARCHAR(100) NOT NULL UNIQUE,
                        password_hash VARCHAR(255) NOT NULL,
                        created_at DATETIME NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS TEXT_ANALYSIS (
                        analysis_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER NOT NULL,
                        input_text TEXT NOT NULL,
                        word_count INTEGER NOT NULL,
                        predicted_result VARCHAR(30) NOT NULL,
                        ai_probability REAL NOT NULL,
                        human_probability REAL NOT NULL,
                        confidence_score REAL NOT NULL,
                        analysis_date DATETIME NOT NULL,
                        FOREIGN KEY (user_id) REFERENCES USER(user_id) ON DELETE CASCADE
                    );

                    CREATE TABLE IF NOT EXISTS DETECTION_HISTORY (
                        history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        analysis_id INTEGER NOT NULL UNIQUE,
                        user_id INTEGER NOT NULL,
                        analysis_timestamp DATETIME NOT NULL,
                        FOREIGN KEY (analysis_id) REFERENCES TEXT_ANALYSIS(analysis_id) ON DELETE CASCADE,
                        FOREIGN KEY (user_id) REFERENCES USER(user_id) ON DELETE CASCADE
                    );

                    CREATE INDEX IF NOT EXISTS idx_history_user_id
                        ON DETECTION_HISTORY(user_id, analysis_timestamp DESC);
                    """
                )
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to initialize database: {exc}") from exc

    def register_user(
        self, username: str, email: str, password: str
    ) -> tuple[bool, str, int | None]:
        """Register a new user account with salted hashed password."""
        clean_user = username.strip()
        clean_email = email.strip().lower()

        if len(clean_user) < 3 or len(clean_user) > 50:
            return False, "Username must be between 3 and 50 characters.", None
        if not _EMAIL_PATTERN.match(clean_email) or len(clean_email) > 100:
            return False, "Please enter a valid email address.", None
        if len(password) < 6:
            return False, "Password must be at least 6 characters long.", None

        pw_hash = hash_password(password)
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        try:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO USER (username, email, password_hash, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (clean_user, clean_email, pw_hash, now),
                )
                return True, "Account created successfully. You can now log in.", int(cur.lastrowid)
        except sqlite3.IntegrityError:
            return False, "Username or email is already registered.", None
        except sqlite3.Error as exc:
            raise DatabaseError(f"Registration failed: {exc}") from exc

    def authenticate_user(
        self, username_or_email: str, password: str
    ) -> dict[str, Any] | None:
        """Verify credentials and return user details if valid, else None."""
        identifier = username_or_email.strip()
        if not identifier or not password:
            return None

        try:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    SELECT user_id, username, email, password_hash, created_at
                    FROM USER
                    WHERE username = ? OR LOWER(email) = LOWER(?)
                    """,
                    (identifier, identifier),
                ).fetchone()
        except sqlite3.Error as exc:
            raise DatabaseError(f"Authentication query failed: {exc}") from exc

        if row is None or not verify_password(password, row["password_hash"]):
            return None

        return {
            "user_id": row["user_id"],
            "username": row["username"],
            "email": row["email"],
            "created_at": row["created_at"],
        }

    def save_analysis(
        self,
        user_id: int,
        input_text: str,
        word_count: int,
        predicted_result: str,
        ai_probability: float,
        human_probability: float,
        confidence_score: float,
    ) -> int:
        """Persist a detection run to TEXT_ANALYSIS and DETECTION_HISTORY."""
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO TEXT_ANALYSIS (
                        user_id, input_text, word_count, predicted_result,
                        ai_probability, human_probability, confidence_score, analysis_date
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        user_id,
                        input_text,
                        word_count,
                        predicted_result,
                        ai_probability,
                        human_probability,
                        confidence_score,
                        now,
                    ),
                )
                analysis_id = int(cur.lastrowid)
                conn.execute(
                    """
                    INSERT INTO DETECTION_HISTORY (analysis_id, user_id, analysis_timestamp)
                    VALUES (?, ?, ?)
                    """,
                    (analysis_id, user_id, now),
                )
                return analysis_id
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not save analysis record: {exc}") from exc

    def get_user_history(self, user_id: int) -> list[dict[str, Any]]:
        """Return saved detection history records for a logged-in user."""
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT
                        dh.history_id,
                        dh.analysis_id,
                        dh.analysis_timestamp,
                        ta.input_text,
                        ta.word_count,
                        ta.predicted_result,
                        ta.ai_probability,
                        ta.human_probability,
                        ta.confidence_score,
                        ta.analysis_date
                    FROM DETECTION_HISTORY dh
                    JOIN TEXT_ANALYSIS ta ON dh.analysis_id = ta.analysis_id
                    WHERE dh.user_id = ?
                    ORDER BY dh.analysis_timestamp DESC, dh.history_id DESC
                    """,
                    (user_id,),
                ).fetchall()
                return [dict(r) for r in rows]
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not retrieve history: {exc}") from exc

    def delete_history_record(self, user_id: int, history_id: int) -> bool:
        """Delete a user's history record and its associated TEXT_ANALYSIS entry."""
        try:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    SELECT analysis_id
                    FROM DETECTION_HISTORY
                    WHERE history_id = ? AND user_id = ?
                    """,
                    (history_id, user_id),
                ).fetchone()
                if row is None:
                    return False

                analysis_id = row["analysis_id"]
                conn.execute(
                    "DELETE FROM DETECTION_HISTORY WHERE history_id = ? AND user_id = ?",
                    (history_id, user_id),
                )
                conn.execute(
                    "DELETE FROM TEXT_ANALYSIS WHERE analysis_id = ? AND user_id = ?",
                    (analysis_id, user_id),
                )
                return True
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not delete history record: {exc}") from exc

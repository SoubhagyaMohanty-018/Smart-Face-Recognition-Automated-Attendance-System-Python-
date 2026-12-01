"""Normalized database layer with MySQL/SQLite fallback and O(1) duplicate cache."""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import secrets
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

logger = logging.getLogger("smart_attendance.database")


class DuplicateAttendanceError(Exception):
    """Raised when attendance is already recorded for (student_id, class_window, date)."""


def utc_now_iso() -> str:
    """Return canonical ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_today_str() -> str:
    """Return today's UTC date string (YYYY-MM-DD)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def hash_password(password: str, salt: str | None = None) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random salt."""
    resolved_salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        resolved_salt.encode("utf-8"),
        100_000,
    ).hex()
    return f"{resolved_salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored ``salt$digest`` string."""
    if "$" not in stored_hash:
        return False
    salt, expected_digest = stored_hash.split("$", 1)
    candidate = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        100_000,
    ).hex()
    return hmac.compare_digest(candidate, expected_digest)


def mysql_env_configured() -> bool:
    """Return True when required MySQL environment variables are present."""
    required = ("MYSQL_HOST", "MYSQL_USER", "MYSQL_DATABASE")
    return all(bool(os.getenv(k, "").strip()) for k in required)


class AttendanceDatabase:
    """Repository managing students, faculty, and attendance_logs with O(1) dedup."""

    def __init__(
        self,
        sqlite_path: str | None = None,
        force_sqlite: bool = False,
    ) -> None:
        self._lock = threading.Lock()
        self._memory_conn: sqlite3.Connection | None = None
        # O(1) in-memory duplicate guard: (student_id, class_window, attendance_date)
        self._attendance_keys: set[tuple[int, str, str]] = set()

        if not force_sqlite and mysql_env_configured():
            self.backend = "mysql"
            self._mysql_config = {
                "host": os.environ["MYSQL_HOST"].strip(),
                "port": int(os.getenv("MYSQL_PORT", "3306")),
                "user": os.environ["MYSQL_USER"].strip(),
                "password": os.getenv("MYSQL_PASSWORD", ""),
                "database": os.environ["MYSQL_DATABASE"].strip(),
            }
            self.sqlite_path = None
            logger.info(
                "Using MySQL database backend (%s:%s/%s).",
                self._mysql_config["host"],
                self._mysql_config["port"],
                self._mysql_config["database"],
            )
        else:
            self.backend = "sqlite"
            self._mysql_config = None
            default_sqlite = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "attendance.db"
            )
            self.sqlite_path = (
                sqlite_path
                if sqlite_path is not None
                else os.getenv("SQLITE_DB_PATH", default_sqlite)
            )
            logger.info("Using SQLite fallback backend (%s).", self.sqlite_path)

    def _adapt_sql(self, query: str) -> str:
        if self.backend == "mysql":
            return query.replace("?", "%s")
        return query

    @contextmanager
    def _get_cursor(self, commit: bool = False) -> Iterator[Any]:
        if self.backend == "mysql":
            import mysql.connector

            conn = mysql.connector.connect(**self._mysql_config)
            cursor = conn.cursor(dictionary=True)
            try:
                yield cursor
                if commit:
                    conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                cursor.close()
                conn.close()
        else:
            if self.sqlite_path == ":memory:":
                if self._memory_conn is None:
                    self._memory_conn = sqlite3.connect(
                        ":memory:", check_same_thread=False
                    )
                    self._memory_conn.row_factory = sqlite3.Row
                    self._memory_conn.execute("PRAGMA foreign_keys = ON")
                conn = self._memory_conn
                cursor = conn.cursor()
                try:
                    yield cursor
                    if commit:
                        conn.commit()
                except Exception:
                    conn.rollback()
                    raise
                finally:
                    cursor.close()
            else:
                conn = sqlite3.connect(
                    self.sqlite_path, timeout=10.0, check_same_thread=False
                )
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA foreign_keys = ON")
                cursor = conn.cursor()
                try:
                    yield cursor
                    if commit:
                        conn.commit()
                except Exception:
                    conn.rollback()
                    raise
                finally:
                    cursor.close()
                    conn.close()

    def init_db(self) -> None:
        """Create normalized tables and hydrate the O(1) attendance deduplication set."""
        if self.backend == "mysql":
            statements = [
                """
                CREATE TABLE IF NOT EXISTS students (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    roll_number VARCHAR(32) NOT NULL UNIQUE,
                    full_name VARCHAR(128) NOT NULL,
                    email VARCHAR(255) NOT NULL UNIQUE,
                    department VARCHAR(64) NOT NULL,
                    face_signature TEXT NOT NULL,
                    created_at VARCHAR(32) NOT NULL
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
                """,
                """
                CREATE TABLE IF NOT EXISTS faculty (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    employee_code VARCHAR(32) NOT NULL UNIQUE,
                    full_name VARCHAR(128) NOT NULL,
                    email VARCHAR(255) NOT NULL UNIQUE,
                    password_hash VARCHAR(255) NOT NULL,
                    department VARCHAR(64) NOT NULL,
                    role VARCHAR(32) NOT NULL DEFAULT 'FACULTY',
                    created_at VARCHAR(32) NOT NULL
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
                """,
                """
                CREATE TABLE IF NOT EXISTS attendance_logs (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    student_id INT NOT NULL,
                    faculty_id INT NOT NULL,
                    class_window VARCHAR(64) NOT NULL,
                    attendance_date VARCHAR(10) NOT NULL,
                    status VARCHAR(16) NOT NULL DEFAULT 'PRESENT',
                    confidence_score DOUBLE NOT NULL,
                    marked_at VARCHAR(32) NOT NULL,
                    UNIQUE KEY uq_student_window_date (student_id, class_window, attendance_date),
                    INDEX idx_attendance_date_window (attendance_date, class_window),
                    CONSTRAINT fk_attendance_student FOREIGN KEY (student_id)
                        REFERENCES students(id) ON DELETE CASCADE,
                    CONSTRAINT fk_attendance_faculty FOREIGN KEY (faculty_id)
                        REFERENCES faculty(id) ON DELETE RESTRICT
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
                """,
            ]
        else:
            statements = [
                """
                CREATE TABLE IF NOT EXISTS students (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    roll_number VARCHAR(32) NOT NULL UNIQUE,
                    full_name VARCHAR(128) NOT NULL,
                    email VARCHAR(255) NOT NULL UNIQUE,
                    department VARCHAR(64) NOT NULL,
                    face_signature TEXT NOT NULL,
                    created_at VARCHAR(32) NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS faculty (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    employee_code VARCHAR(32) NOT NULL UNIQUE,
                    full_name VARCHAR(128) NOT NULL,
                    email VARCHAR(255) NOT NULL UNIQUE,
                    password_hash VARCHAR(255) NOT NULL,
                    department VARCHAR(64) NOT NULL,
                    role VARCHAR(32) NOT NULL DEFAULT 'FACULTY',
                    created_at VARCHAR(32) NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS attendance_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL,
                    faculty_id INTEGER NOT NULL,
                    class_window VARCHAR(64) NOT NULL,
                    attendance_date VARCHAR(10) NOT NULL,
                    status VARCHAR(16) NOT NULL DEFAULT 'PRESENT',
                    confidence_score REAL NOT NULL,
                    marked_at VARCHAR(32) NOT NULL,
                    UNIQUE (student_id, class_window, attendance_date),
                    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                    FOREIGN KEY (faculty_id) REFERENCES faculty(id) ON DELETE RESTRICT
                )
                """,
                "CREATE INDEX IF NOT EXISTS idx_attendance_date_window "
                "ON attendance_logs (attendance_date, class_window)",
            ]

        with self._get_cursor(commit=True) as cursor:
            for ddl in statements:
                cursor.execute(ddl)

        self._hydrate_attendance_cache()

    def _hydrate_attendance_cache(self) -> None:
        with self._lock:
            self._attendance_keys.clear()
            with self._get_cursor() as cursor:
                cursor.execute(
                    "SELECT student_id, class_window, attendance_date FROM attendance_logs"
                )
                for row in cursor.fetchall():
                    rec = dict(row)
                    self._attendance_keys.add(
                        (
                            int(rec["student_id"]),
                            str(rec["class_window"]),
                            str(rec["attendance_date"]),
                        )
                    )

    def attendance_cache_size(self) -> int:
        """Return count of tracked (student_id, class_window, date) entries."""
        with self._lock:
            return len(self._attendance_keys)

    def is_duplicate_attendance(
        self, student_id: int, class_window: str, attendance_date: str
    ) -> bool:
        """O(1) lookup checking whether attendance already exists for this window."""
        key = (int(student_id), class_window.strip(), attendance_date.strip())
        with self._lock:
            return key in self._attendance_keys

    def create_student(
        self,
        roll_number: str,
        full_name: str,
        email: str,
        department: str,
        face_signature: str,
    ) -> dict[str, Any]:
        """Insert a student record and return the stored dictionary."""
        now_iso = utc_now_iso()
        query = self._adapt_sql(
            """
            INSERT INTO students (
                roll_number, full_name, email, department, face_signature, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """
        )
        with self._get_cursor(commit=True) as cursor:
            cursor.execute(
                query,
                (
                    roll_number.strip(),
                    full_name.strip(),
                    email.strip().lower(),
                    department.strip(),
                    face_signature,
                    now_iso,
                ),
            )
            student_id = int(cursor.lastrowid)
        student = self.get_student(student_id)
        assert student is not None
        return student

    def get_student(self, student_id: int) -> dict[str, Any] | None:
        """Fetch a student by primary key ID."""
        query = self._adapt_sql("SELECT * FROM students WHERE id = ?")
        with self._get_cursor() as cursor:
            cursor.execute(query, (int(student_id),))
            row = cursor.fetchone()
        if row is None:
            return None
        record = dict(row)
        record["id"] = int(record["id"])
        return record

    def create_faculty(
        self,
        employee_code: str,
        full_name: str,
        email: str,
        password: str,
        department: str,
        role: str = "FACULTY",
    ) -> dict[str, Any]:
        """Insert a faculty user with a salted PBKDF2 password hash."""
        now_iso = utc_now_iso()
        pw_hash = hash_password(password)
        query = self._adapt_sql(
            """
            INSERT INTO faculty (
                employee_code, full_name, email, password_hash, department, role, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """
        )
        with self._get_cursor(commit=True) as cursor:
            cursor.execute(
                query,
                (
                    employee_code.strip(),
                    full_name.strip(),
                    email.strip().lower(),
                    pw_hash,
                    department.strip(),
                    role.strip().upper(),
                    now_iso,
                ),
            )
            faculty_id = int(cursor.lastrowid)
        faculty = self.get_faculty_by_id(faculty_id)
        assert faculty is not None
        return faculty

    def get_faculty_by_id(self, faculty_id: int) -> dict[str, Any] | None:
        """Fetch a faculty record without exposing ``password_hash``."""
        query = self._adapt_sql(
            "SELECT id, employee_code, full_name, email, department, role, created_at "
            "FROM faculty WHERE id = ?"
        )
        with self._get_cursor() as cursor:
            cursor.execute(query, (int(faculty_id),))
            row = cursor.fetchone()
        if row is None:
            return None
        record = dict(row)
        record["id"] = int(record["id"])
        return record

    def verify_faculty_credentials(
        self, email: str, password: str
    ) -> dict[str, Any] | None:
        """Authenticate faculty email + password and return public profile or None."""
        query = self._adapt_sql("SELECT * FROM faculty WHERE email = ?")
        with self._get_cursor() as cursor:
            cursor.execute(query, (email.strip().lower(),))
            row = cursor.fetchone()
        if row is None:
            return None
        record = dict(row)
        if not verify_password(password, record["password_hash"]):
            return None
        return {
            "id": int(record["id"]),
            "employee_code": record["employee_code"],
            "full_name": record["full_name"],
            "email": record["email"],
            "department": record["department"],
            "role": record["role"],
            "created_at": record["created_at"],
        }

    def mark_attendance(
        self,
        student_id: int,
        faculty_id: int,
        class_window: str,
        attendance_date: str,
        confidence_score: float,
        status: str = "PRESENT",
    ) -> dict[str, Any]:
        """Record attendance with O(1) in-memory duplicate check and DB persistence."""
        clean_window = class_window.strip()
        clean_date = attendance_date.strip()
        key = (int(student_id), clean_window, clean_date)

        with self._lock:
            if key in self._attendance_keys:
                raise DuplicateAttendanceError(
                    f"Attendance already marked for student_id={student_id}, "
                    f"class_window='{clean_window}', date='{clean_date}'."
                )

            now_iso = utc_now_iso()
            query = self._adapt_sql(
                """
                INSERT INTO attendance_logs (
                    student_id, faculty_id, class_window, attendance_date,
                    status, confidence_score, marked_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """
            )
            try:
                with self._get_cursor(commit=True) as cursor:
                    cursor.execute(
                        query,
                        (
                            int(student_id),
                            int(faculty_id),
                            clean_window,
                            clean_date,
                            status,
                            float(confidence_score),
                            now_iso,
                        ),
                    )
                    log_id = int(cursor.lastrowid)
            except Exception as exc:
                if "unique" in str(exc).lower() or "duplicate" in str(exc).lower():
                    self._attendance_keys.add(key)
                    raise DuplicateAttendanceError(
                        f"Attendance already marked for student_id={student_id}, "
                        f"class_window='{clean_window}', date='{clean_date}'."
                    ) from exc
                raise

            self._attendance_keys.add(key)

        return {
            "id": log_id,
            "student_id": int(student_id),
            "faculty_id": int(faculty_id),
            "class_window": clean_window,
            "attendance_date": clean_date,
            "status": status,
            "confidence_score": round(float(confidence_score), 4),
            "marked_at": now_iso,
        }

    def get_attendance_report(
        self,
        attendance_date: str | None = None,
        class_window: str | None = None,
        student_id: int | None = None,
        page: int = 1,
        limit: int = 20,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return paginated normalized attendance report joined with student & faculty."""
        clauses: list[str] = []
        params: list[Any] = []

        if attendance_date is not None:
            clauses.append("a.attendance_date = ?")
            params.append(attendance_date.strip())
        if class_window is not None:
            clauses.append("a.class_window = ?")
            params.append(class_window.strip())
        if student_id is not None:
            clauses.append("a.student_id = ?")
            params.append(int(student_id))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        offset = (page - 1) * limit

        count_query = self._adapt_sql(
            f"SELECT COUNT(*) AS total FROM attendance_logs a {where_sql}"
        )
        data_query = self._adapt_sql(
            f"""
            SELECT
                a.id,
                a.student_id,
                s.roll_number,
                s.full_name AS student_name,
                s.department AS student_department,
                a.faculty_id,
                f.full_name AS faculty_name,
                a.class_window,
                a.attendance_date,
                a.status,
                a.confidence_score,
                a.marked_at
            FROM attendance_logs a
            INNER JOIN students s ON s.id = a.student_id
            INNER JOIN faculty f ON f.id = a.faculty_id
            {where_sql}
            ORDER BY a.attendance_date DESC, a.marked_at DESC, a.id DESC
            LIMIT ? OFFSET ?
            """
        )

        with self._get_cursor() as cursor:
            cursor.execute(count_query, tuple(params))
            total = int(dict(cursor.fetchone())["total"])
            cursor.execute(data_query, tuple(params + [limit, offset]))
            rows = cursor.fetchall()

        records: list[dict[str, Any]] = []
        for row in rows:
            rec = dict(row)
            rec["id"] = int(rec["id"])
            rec["student_id"] = int(rec["student_id"])
            rec["faculty_id"] = int(rec["faculty_id"])
            rec["confidence_score"] = round(float(rec["confidence_score"]), 4)
            records.append(rec)

        return records, total

    def close(self) -> None:
        """Close persistent in-memory SQLite connection if held."""
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

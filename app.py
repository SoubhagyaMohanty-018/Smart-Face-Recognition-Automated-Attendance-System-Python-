"""Smart Face Recognition & Automated Attendance System – Flask REST API."""

from __future__ import annotations

import logging
import math
import os
import re
from datetime import datetime, timedelta, timezone
from functools import wraps
from typing import Any, Callable

import jwt
from flask import Flask, g, jsonify, request
from werkzeug.exceptions import HTTPException

from database import AttendanceDatabase, DuplicateAttendanceError, utc_today_str
from vision.face_detector import (
    FaceDetector,
    InvalidImageError,
    NoFaceDetectedError,
)

logger = logging.getLogger("smart_attendance.app")

DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DEFAULT_JWT_SECRET = "dev-smart-attendance-jwt-secret-key-min-32-bytes"


class APIError(Exception):
    """Structured HTTP error converted to JSON by Flask error handlers."""

    def __init__(
        self,
        status_code: int,
        message: str,
        error_type: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type or {
            400: "Bad Request",
            401: "Unauthorized",
            403: "Forbidden",
            404: "Not Found",
            405: "Method Not Allowed",
            409: "Conflict",
            500: "Internal Server Error",
        }.get(status_code, "Error")


def _configure_logging(level: str | None = None) -> None:
    root_logger = logging.getLogger("smart_attendance")
    resolved_level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    root_logger.setLevel(getattr(logging, resolved_level, logging.INFO))
    if not root_logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%SZ",
        )
        handler = logging.StreamHandler()
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)


def _error_response(status_code: int, error_type: str, message: str):
    return (
        jsonify(
            {
                "error": {
                    "code": status_code,
                    "type": error_type,
                    "message": message,
                }
            }
        ),
        status_code,
    )


def _validate_date_str(raw_date: str, field_name: str = "date") -> str:
    cleaned = raw_date.strip()
    if not DATE_PATTERN.match(cleaned):
        raise APIError(400, f"Field '{field_name}' must be formatted as YYYY-MM-DD.")
    try:
        datetime.strptime(cleaned, "%Y-%m-%d")
    except ValueError as exc:
        raise APIError(400, f"Field '{field_name}' is not a valid calendar date.") from exc
    return cleaned


def _parse_positive_int(raw_value: Any, field_name: str) -> int:
    if isinstance(raw_value, bool):
        raise APIError(400, f"Field '{field_name}' must be a positive integer.")
    try:
        parsed = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise APIError(400, f"Field '{field_name}' must be a positive integer.") from exc
    if parsed < 1:
        raise APIError(400, f"Field '{field_name}' must be greater than or equal to 1.")
    return parsed


def create_app(config: dict[str, Any] | None = None) -> Flask:
    """Application factory wiring DB, OpenCV FaceDetector, and PyJWT endpoints."""
    _configure_logging()
    flask_app = Flask(__name__)

    flask_app.config["JWT_SECRET_KEY"] = os.getenv("JWT_SECRET_KEY", DEFAULT_JWT_SECRET)
    flask_app.config["JWT_EXPIRATION_SECONDS"] = int(
        os.getenv("JWT_EXPIRATION_SECONDS", "3600")
    )
    flask_app.config["FACE_MATCH_THRESHOLD"] = float(
        os.getenv("FACE_MATCH_THRESHOLD", "0.72")
    )

    if config:
        flask_app.config.update(config)

    db = AttendanceDatabase(
        sqlite_path=flask_app.config.get("SQLITE_DB_PATH"),
        force_sqlite=bool(flask_app.config.get("FORCE_SQLITE", False)),
    )
    db.init_db()

    face_detector = flask_app.config.get("FACE_DETECTOR") or FaceDetector(
        match_threshold=float(flask_app.config["FACE_MATCH_THRESHOLD"])
    )

    flask_app.extensions["smart_attendance"] = {
        "db": db,
        "face_detector": face_detector,
    }

    def require_jwt(view_fn: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(view_fn)
        def wrapper(*args: Any, **kwargs: Any):
            auth_header = request.headers.get("Authorization", "").strip()
            if not auth_header or not auth_header.startswith("Bearer "):
                raise APIError(
                    401, "Missing or malformed Authorization Bearer token."
                )

            token = auth_header[len("Bearer ") :].strip()
            if not token:
                raise APIError(401, "Bearer token must not be empty.")

            try:
                claims = jwt.decode(
                    token,
                    flask_app.config["JWT_SECRET_KEY"],
                    algorithms=["HS256"],
                )
            except jwt.ExpiredSignatureError as exc:
                raise APIError(401, "JWT token has expired.") from exc
            except jwt.InvalidTokenError as exc:
                raise APIError(401, "Invalid JWT token.") from exc

            if "sub" not in claims or "email" not in claims:
                raise APIError(401, "JWT token is missing required subject claims.")

            g.current_faculty = {
                "id": int(claims["sub"]),
                "email": claims["email"],
                "role": claims.get("role", "FACULTY"),
            }
            return view_fn(*args, **kwargs)

        return wrapper

    @flask_app.get("/health")
    def health_check():
        return (
            jsonify(
                {
                    "status": "ok",
                    "database_backend": db.backend,
                    "tracked_attendance_keys": db.attendance_cache_size(),
                }
            ),
            200,
        )

    @flask_app.post("/auth/login")
    def login():
        if not request.data:
            raise APIError(400, "Request body must not be empty.")
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise APIError(400, "Request body must be a valid JSON object.")

        email = payload.get("email")
        password = payload.get("password")
        if (
            not isinstance(email, str)
            or not email.strip()
            or not isinstance(password, str)
            or not password
        ):
            raise APIError(400, "Fields 'email' and 'password' are required.")

        faculty = db.verify_faculty_credentials(email=email, password=password)
        if faculty is None:
            raise APIError(401, "Invalid faculty email or password.")

        now = datetime.now(timezone.utc)
        ttl = int(flask_app.config["JWT_EXPIRATION_SECONDS"])
        claims = {
            "sub": str(faculty["id"]),
            "email": faculty["email"],
            "role": faculty["role"],
            "iat": now,
            "exp": now + timedelta(seconds=ttl),
        }
        token = jwt.encode(
            claims,
            flask_app.config["JWT_SECRET_KEY"],
            algorithm="HS256",
        )
        return (
            jsonify(
                {
                    "access_token": token,
                    "token_type": "Bearer",
                    "expires_in": ttl,
                    "faculty": faculty,
                }
            ),
            200,
        )

    @flask_app.post("/attendance/mark")
    @require_jwt
    def mark_attendance():
        if request.content_type and request.content_type.startswith(
            "multipart/form-data"
        ):
            raw_student_id = request.form.get("student_id")
            raw_class_window = request.form.get("class_window")
            raw_date = request.form.get("date")
            uploaded_file = request.files.get("image")
            if uploaded_file is None:
                raise APIError(400, "Multipart form field 'image' is required.")
            image_source: str | bytes = uploaded_file.read()
        else:
            if not request.data:
                raise APIError(400, "Request body must not be empty.")
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict):
                raise APIError(400, "Request body must be a valid JSON object.")
            raw_student_id = payload.get("student_id")
            raw_class_window = payload.get("class_window")
            raw_date = payload.get("date")
            image_base64 = payload.get("image_base64")
            if not isinstance(image_base64, str) or not image_base64.strip():
                raise APIError(
                    400,
                    "Field 'image_base64' is required when sending JSON.",
                )
            image_source = image_base64

        student_id = _parse_positive_int(raw_student_id, "student_id")
        if not isinstance(raw_class_window, str) or not raw_class_window.strip():
            raise APIError(
                400, "Field 'class_window' is required and must be a non-empty string."
            )
        class_window = raw_class_window.strip()
        if len(class_window) > 64:
            raise APIError(400, "Field 'class_window' must not exceed 64 characters.")

        if raw_date is not None and str(raw_date).strip() != "":
            if not isinstance(raw_date, str):
                raise APIError(400, "Field 'date' must be a string formatted YYYY-MM-DD.")
            attendance_date = _validate_date_str(raw_date, "date")
        else:
            attendance_date = utc_today_str()

        student = db.get_student(student_id)
        if student is None:
            raise APIError(404, f"Student #{student_id} was not found.")

        # O(1) duplicate attendance check before biometric verification
        if db.is_duplicate_attendance(student_id, class_window, attendance_date):
            raise APIError(
                409,
                f"Duplicate attendance blocked for student #{student_id} in "
                f"'{class_window}' on {attendance_date}.",
            )

        try:
            verification = face_detector.verify_face(
                probe_source=image_source,
                enrolled_signature=student["face_signature"],
            )
        except (InvalidImageError, NoFaceDetectedError) as exc:
            raise APIError(400, str(exc)) from exc

        if not verification["matched"]:
            raise APIError(
                403,
                f"Face verification failed (confidence={verification['confidence']}).",
            )

        try:
            record = db.mark_attendance(
                student_id=student_id,
                faculty_id=g.current_faculty["id"],
                class_window=class_window,
                attendance_date=attendance_date,
                confidence_score=verification["confidence"],
                status="PRESENT",
            )
        except DuplicateAttendanceError as exc:
            raise APIError(409, str(exc)) from exc

        logger.info(
            "Marked attendance | student_id=%s class_window=%s date=%s confidence=%.4f",
            student_id,
            class_window,
            attendance_date,
            verification["confidence"],
        )
        return (
            jsonify(
                {
                    "attendance": record,
                    "verification": verification,
                }
            ),
            201,
        )

    @flask_app.get("/attendance/report")
    @require_jwt
    def attendance_report():
        page = _parse_positive_int(
            request.args.get("page", "1"), "page"
        )
        limit = _parse_positive_int(
            request.args.get("limit", "20"), "limit"
        )
        if limit > 100:
            raise APIError(400, "Query parameter 'limit' must not exceed 100.")

        attendance_date: str | None = None
        if request.args.get("date"):
            attendance_date = _validate_date_str(request.args["date"], "date")

        class_window: str | None = None
        if request.args.get("class_window"):
            class_window = request.args["class_window"].strip()

        student_id: int | None = None
        if request.args.get("student_id"):
            student_id = _parse_positive_int(
                request.args["student_id"], "student_id"
            )

        records, total_items = db.get_attendance_report(
            attendance_date=attendance_date,
            class_window=class_window,
            student_id=student_id,
            page=page,
            limit=limit,
        )
        total_pages = math.ceil(total_items / limit) if total_items > 0 else 0

        return (
            jsonify(
                {
                    "data": records,
                    "pagination": {
                        "page": page,
                        "limit": limit,
                        "total_items": total_items,
                        "total_pages": total_pages,
                        "has_next": page < total_pages,
                        "has_prev": page > 1 and total_pages > 0,
                    },
                }
            ),
            200,
        )

    @flask_app.errorhandler(APIError)
    def handle_api_error(exc: APIError):
        return _error_response(exc.status_code, exc.error_type, exc.message)

    @flask_app.errorhandler(404)
    def handle_not_found(exc: HTTPException):
        return _error_response(
            404, "Not Found", exc.description or "The requested resource was not found."
        )

    @flask_app.errorhandler(405)
    def handle_method_not_allowed(exc: HTTPException):
        return _error_response(
            405,
            "Method Not Allowed",
            exc.description or "HTTP method is not allowed for this endpoint.",
        )

    @flask_app.errorhandler(Exception)
    def handle_unexpected_error(exc: Exception):
        if isinstance(exc, HTTPException):
            code = exc.code or 500
            return _error_response(code, exc.name, exc.description or str(exc))
        logger.exception("Unhandled internal error: %s", exc)
        return _error_response(
            500,
            "Internal Server Error",
            "An unexpected internal server error occurred.",
        )

    return flask_app


app = create_app()


if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "false").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    app.run(host=host, port=port, debug=debug)

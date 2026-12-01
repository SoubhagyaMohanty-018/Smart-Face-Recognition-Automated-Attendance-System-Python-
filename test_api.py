"""Comprehensive pytest suite for Smart Face Recognition & Attendance System."""

from __future__ import annotations

import base64
import os
import sys
from datetime import datetime, timedelta, timezone
from io import BytesIO
from unittest.mock import patch

import cv2
import jwt
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app import create_app
from database import AttendanceDatabase
from vision.face_detector import (
    FaceDetector,
    InvalidImageError,
    NoFaceDetectedError,
    serialize_signature,
)


def _make_textured_image(seed: int = 42, size: int = 200) -> np.ndarray:
    """Create a deterministic structured BGR image for real OpenCV LBPH tests."""
    y_grid, x_grid = np.mgrid[0:size, 0:size]
    freq = 0.08 + (seed % 7) * 0.05
    if seed % 2 == 0:
        pattern = ((np.sin(x_grid * freq) + 1.0) * 110).astype(np.uint8)
    else:
        pattern = ((np.cos(y_grid * freq) + 1.0) * 110).astype(np.uint8)
    base = np.stack([pattern, np.roll(pattern, seed % 20, axis=1), pattern], axis=-1)
    cv2.circle(base, (size // 2, size // 2), size // 4, (190, 170, 160), 3)
    cv2.circle(base, (size // 2 - 20, size // 2 - 15), 8, (25, 25, 25), -1)
    cv2.circle(base, (size // 2 + 20, size // 2 - 15), 8, (25, 25, 25), -1)
    return base


def _encode_png_bytes(image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return buf.tobytes()


def _encode_base64_png(image: np.ndarray) -> str:
    return base64.b64encode(_encode_png_bytes(image)).decode("ascii")


@pytest.fixture()
def seeded_app(tmp_path):
    """Create an isolated Flask app with one enrolled student and one faculty user."""
    db_file = tmp_path / "test_attendance.db"
    detector = FaceDetector(match_threshold=0.72)

    student_face = _make_textured_image(seed=101)
    enrolled_sig = detector.compute_lbph_signature(
        cv2.cvtColor(student_face[20:180, 20:180], cv2.COLOR_BGR2GRAY)
    )

    application = create_app(
        {
            "TESTING": True,
            "FORCE_SQLITE": True,
            "SQLITE_DB_PATH": str(db_file),
            "JWT_SECRET_KEY": "pytest-smart-attendance-secret-key-32-bytes",
            "FACE_DETECTOR": detector,
        }
    )

    db: AttendanceDatabase = application.extensions["smart_attendance"]["db"]
    faculty = db.create_faculty(
        employee_code="FAC-001",
        full_name="Dr. Ada Lovelace",
        email="ada@university.edu",
        password="StrongPassword123!",
        department="Computer Science",
    )
    student = db.create_student(
        roll_number="CS2026-01",
        full_name="Alan Turing",
        email="alan@university.edu",
        department="Computer Science",
        face_signature=serialize_signature(enrolled_sig),
    )

    yield {
        "app": application,
        "client": application.test_client(),
        "db": db,
        "detector": detector,
        "faculty": faculty,
        "student": student,
        "student_face": student_face,
    }
    db.close()


def _auth_header(client, email="ada@university.edu", password="StrongPassword123!"):
    resp = client.post(
        "/auth/login",
        json={"email": email, "password": password},
    )
    assert resp.status_code == 200
    token = resp.get_json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------------------
# Vision / OpenCV FaceDetector Tests
# ---------------------------------------------------------------------------


def test_face_detector_loads_builtin_cascade_and_rejects_blank_image(tmp_path):
    detector = FaceDetector()
    blank = np.zeros((160, 160, 3), dtype=np.uint8)
    assert detector.detect_faces(blank) == []

    with pytest.raises(NoFaceDetectedError):
        detector.extract_face_signature(blank)

    # Verify image file path loading + invalid image handling
    bad_file = tmp_path / "not_an_image.png"
    bad_file.write_text("corrupt", encoding="utf-8")
    with pytest.raises(InvalidImageError):
        detector.decode_image(str(bad_file))


def test_face_detector_lbph_matching_and_rejection():
    detector = FaceDetector(match_threshold=0.72)
    face_a = _make_textured_image(seed=8)
    face_b = _make_textured_image(seed=999)

    roi_a = cv2.cvtColor(face_a[20:180, 20:180], cv2.COLOR_BGR2GRAY)
    roi_b = cv2.cvtColor(face_b[20:180, 20:180], cv2.COLOR_BGR2GRAY)

    sig_a = detector.compute_lbph_signature(roi_a)
    sig_b = detector.compute_lbph_signature(roi_b)

    matched_same, score_same = detector.compare_signatures(sig_a, sig_a)
    assert matched_same is True
    assert score_same >= 0.99

    matched_diff, score_diff = detector.compare_signatures(sig_a, sig_b)
    assert matched_diff is False
    assert score_diff < 0.72


# ---------------------------------------------------------------------------
# Authentication & PyJWT Middleware Tests
# ---------------------------------------------------------------------------


def test_unauthorized_requests_without_or_invalid_jwt(seeded_app):
    client = seeded_app["client"]

    # Missing Authorization header
    r1 = client.post(
        "/attendance/mark",
        json={"student_id": 1, "class_window": "CS101-09:00", "image_base64": "abc"},
    )
    assert r1.status_code == 401
    assert r1.get_json()["error"]["code"] == 401

    r2 = client.get("/attendance/report")
    assert r2.status_code == 401

    # Invalid JWT token
    r3 = client.get(
        "/attendance/report",
        headers={"Authorization": "Bearer invalid.jwt.token"},
    )
    assert r3.status_code == 401

    # Expired JWT token
    expired_token = jwt.encode(
        {
            "sub": "1",
            "email": "ada@university.edu",
            "exp": datetime.now(timezone.utc) - timedelta(minutes=5),
        },
        seeded_app["app"].config["JWT_SECRET_KEY"],
        algorithm="HS256",
    )
    r4 = client.get(
        "/attendance/report",
        headers={"Authorization": f"Bearer {expired_token}"},
    )
    assert r4.status_code == 401
    assert "expired" in r4.get_json()["error"]["message"].lower()


def test_login_invalid_credentials_and_payload(seeded_app):
    client = seeded_app["client"]

    bad_pw = client.post(
        "/auth/login",
        json={"email": "ada@university.edu", "password": "wrong"},
    )
    assert bad_pw.status_code == 401

    missing_fields = client.post("/auth/login", json={"email": "ada@university.edu"})
    assert missing_fields.status_code == 400


# ---------------------------------------------------------------------------
# Attendance Marking, O(1) Duplicate Prevention & Reporting Tests
# ---------------------------------------------------------------------------


def test_valid_attendance_marking_and_report(seeded_app):
    client = seeded_app["client"]
    detector = seeded_app["detector"]
    student = seeded_app["student"]
    headers = _auth_header(client)
    img_b64 = _encode_base64_png(seeded_app["student_face"])

    with patch.object(detector, "detect_faces", return_value=[(20, 20, 160, 160)]):
        resp = client.post(
            "/attendance/mark",
            headers=headers,
            json={
                "student_id": student["id"],
                "class_window": "CS101-09:00",
                "date": "2026-12-01",
                "image_base64": img_b64,
            },
        )

    assert resp.status_code == 201
    body = resp.get_json()
    assert body["attendance"]["student_id"] == student["id"]
    assert body["attendance"]["class_window"] == "CS101-09:00"
    assert body["attendance"]["attendance_date"] == "2026-12-01"
    assert body["attendance"]["status"] == "PRESENT"
    assert body["verification"]["matched"] is True
    assert body["verification"]["confidence"] >= 0.99

    # Verify normalized attendance report endpoint
    report = client.get(
        "/attendance/report?date=2026-12-01&class_window=CS101-09:00",
        headers=headers,
    )
    assert report.status_code == 200
    report_body = report.get_json()
    assert report_body["pagination"]["total_items"] == 1
    row = report_body["data"][0]
    assert row["roll_number"] == "CS2026-01"
    assert row["student_name"] == "Alan Turing"
    assert row["faculty_name"] == "Dr. Ada Lovelace"


def test_duplicate_attendance_prevented_in_same_class_window(seeded_app):
    client = seeded_app["client"]
    detector = seeded_app["detector"]
    db: AttendanceDatabase = seeded_app["db"]
    student = seeded_app["student"]
    headers = _auth_header(client)
    png_bytes = _encode_png_bytes(seeded_app["student_face"])

    with patch.object(detector, "detect_faces", return_value=[(20, 20, 160, 160)]):
        # Mark via multipart/form-data upload
        first = client.post(
            "/attendance/mark",
            headers=headers,
            data={
                "student_id": str(student["id"]),
                "class_window": "CS101-09:00",
                "date": "2026-12-01",
                "image": (BytesIO(png_bytes), "probe.png"),
            },
            content_type="multipart/form-data",
        )
        assert first.status_code == 201
        assert db.is_duplicate_attendance(student["id"], "CS101-09:00", "2026-12-01")

        # Duplicate attempt in same class_window & date -> 409 Conflict via O(1) set
        duplicate = client.post(
            "/attendance/mark",
            headers=headers,
            json={
                "student_id": student["id"],
                "class_window": "CS101-09:00",
                "date": "2026-12-01",
                "image_base64": _encode_base64_png(seeded_app["student_face"]),
            },
        )
        assert duplicate.status_code == 409
        assert duplicate.get_json()["error"]["code"] == 409

        # Different class_window on the same day is allowed
        different_window = client.post(
            "/attendance/mark",
            headers=headers,
            json={
                "student_id": student["id"],
                "class_window": "CS102-11:00",
                "date": "2026-12-01",
                "image_base64": _encode_base64_png(seeded_app["student_face"]),
            },
        )
        assert different_window.status_code == 201


def test_face_mismatch_and_no_face_detected_errors(seeded_app):
    client = seeded_app["client"]
    detector = seeded_app["detector"]
    student = seeded_app["student"]
    headers = _auth_header(client)

    # Blank image with real Haar Cascade -> 400 NoFaceDetectedError
    blank_b64 = _encode_base64_png(np.zeros((160, 160, 3), dtype=np.uint8))
    no_face_resp = client.post(
        "/attendance/mark",
        headers=headers,
        json={
            "student_id": student["id"],
            "class_window": "CS101-09:00",
            "date": "2026-12-01",
            "image_base64": blank_b64,
        },
    )
    assert no_face_resp.status_code == 400
    assert "no frontal face" in no_face_resp.get_json()["error"]["message"].lower()

    # Different face -> 403 Forbidden
    imposter_b64 = _encode_base64_png(_make_textured_image(seed=556))
    with patch.object(detector, "detect_faces", return_value=[(20, 20, 160, 160)]):
        mismatch_resp = client.post(
            "/attendance/mark",
            headers=headers,
            json={
                "student_id": student["id"],
                "class_window": "CS101-09:00",
                "date": "2026-12-01",
                "image_base64": imposter_b64,
            },
        )
    assert mismatch_resp.status_code == 403
    assert mismatch_resp.get_json()["error"]["code"] == 403


@pytest.mark.parametrize(
    "bad_payload",
    [
        {},
        {"student_id": "abc", "class_window": "CS101", "image_base64": "aGVsbG8="},
        {"student_id": 0, "class_window": "CS101", "image_base64": "aGVsbG8="},
        {"student_id": 1, "class_window": "   ", "image_base64": "aGVsbG8="},
        {"student_id": 1, "class_window": "CS101"},
        {
            "student_id": 1,
            "class_window": "CS101",
            "date": "12-01-2026",
            "image_base64": "aGVsbG8=",
        },
        {
            "student_id": 1,
            "class_window": "CS101",
            "date": "2026-12-01",
            "image_base64": "not-valid-base64!!!",
        },
    ],
)
def test_mark_attendance_invalid_payloads(seeded_app, bad_payload):
    client = seeded_app["client"]
    headers = _auth_header(client)
    resp = client.post("/attendance/mark", headers=headers, json=bad_payload)
    assert resp.status_code == 400
    assert resp.get_json()["error"]["code"] == 400

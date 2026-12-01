# Smart Face Recognition & Automated Attendance System

A lightweight, modular REST API for biometric attendance tracking built with **Python**, **OpenCV (`cv2`)**, **Flask**, **MySQL** (`mysql-connector-python` with automatic **SQLite** fallback), **PyJWT**, and **pytest**.

## Key Features

- **OpenCV Biometric Pipeline (`vision/face_detector.py`)**: Detects frontal faces with OpenCV's built-in Haar Cascade (`haarcascade_frontalface_default.xml`) and performs spatial LBPH + grayscale histogram verification without external model downloads.
- **Normalized Schema & O(1) Duplicate Guard (`database.py`)**: Relational schema (`students`, `faculty`, `attendance_logs`) with MySQL/SQLite dual support and an in-memory Python `set` of `(student_id, class_window, date)` tuples for O(1) duplicate attendance prevention.
- **JWT-Secured REST API (`app.py`)**: `POST /auth/login`, `POST /attendance/mark` (supports JSON base64 or `multipart/form-data` image upload), and `GET /attendance/report` secured with HS256 `PyJWT` middleware.

## Project Structure

```text
smart-attendance/
├── app.py                      # Flask app factory, PyJWT middleware, REST endpoints
├── database.py                 # Normalized MySQL/SQLite schema & O(1) deduplication set
├── vision/
│   ├── __init__.py
│   └── face_detector.py        # Haar Cascade face detection + spatial LBPH matching
├── tests/
│   └── test_api.py             # pytest suite for auth, vision, O(1) dedup, & reports
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Quickstart

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python app.py
```

By default (with MySQL environment variables unset), the service initializes a local SQLite database (`attendance.db`) and runs on `http://127.0.0.1:5000`.

## API Reference

- **`POST /auth/login`**: Authenticates faculty email/password and returns a Bearer JWT (`access_token`).
- **`POST /attendance/mark`** *(Bearer JWT required)*: Verifies the submitted face image (`image` file upload or `image_base64`) against the enrolled student's LBPH signature, checks O(1) duplicate attendance for `(student_id, class_window, date)`, and inserts into `attendance_logs`.
- **`GET /attendance/report`** *(Bearer JWT required)*: Returns paginated attendance logs joined with student and faculty metadata (filterable by `date`, `class_window`, and `student_id`).

## Running Tests

```bash
pytest -v
```

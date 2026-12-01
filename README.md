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


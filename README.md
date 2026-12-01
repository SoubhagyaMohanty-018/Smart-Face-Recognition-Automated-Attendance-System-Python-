# Smart Face Recognition & Automated Attendance System

An automated real-time attendance pipeline and REST API built with Python, OpenCV, Flask, and MySQL featuring JWT authentication, O(1) duplicate prevention, and PyTest validation.

## Tech Stack
- **Language:** Python 3.10+
- **Computer Vision:** OpenCV (`opencv-python`)
- **Backend & Security:** Flask, REST APIs, JWT (`PyJWT`)
- **Database & Testing:** MySQL, PyTest

## Key Features
- **Real-Time Face Detection & Verification:** Uses OpenCV Haar Cascades / LBPH recognizer in Python to detect and verify student faces from webcam frames or image inputs.
- **Normalized MySQL Schema & Duplicate Prevention:** Stores `students`, `faculty`, and `attendance_logs` in normalized tables and uses Python `set` lookups alongside SQL constraints to prevent duplicate attendance entries within the same class window.
- **JWT-Protected REST APIs:** Secures faculty login and attendance endpoints using JSON Web Tokens (`PyJWT`).
- **Automated API Testing:** Comprehensive `PyTest` suite validating JWT authorization, attendance logging, and duplicate-entry edge cases.

## Project Structure
```text
Smart-Attendance-Backend-API/
├── app.py                  # Flask REST API with JWT authentication
├── vision/
│   └── face_detector.py    # OpenCV face detection & verification pipeline
├── database.py             # Normalized MySQL schema (students, faculty, logs)
├── tests/
│   └── test_api.py         # PyTest suite for endpoints & edge cases
├── requirements.txt
└── .env.example
```

python app.py
```

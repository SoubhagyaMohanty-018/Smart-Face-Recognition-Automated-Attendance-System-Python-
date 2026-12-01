"""Computer vision package for face detection and verification."""

from vision.face_detector import (
    FaceDetector,
    InvalidImageError,
    NoFaceDetectedError,
    deserialize_signature,
    serialize_signature,
)

__all__ = [
    "FaceDetector",
    "InvalidImageError",
    "NoFaceDetectedError",
    "deserialize_signature",
    "serialize_signature",
]

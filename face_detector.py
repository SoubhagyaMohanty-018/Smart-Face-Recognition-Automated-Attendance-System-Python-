"""OpenCV Haar Cascade face detection and spatial LBPH/histogram verification."""

from __future__ import annotations

import base64
import binascii
import json
import os
from typing import Any

import cv2
import numpy as np


class InvalidImageError(ValueError):
    """Raised when an input image path, bytes buffer, or frame cannot be decoded."""


class NoFaceDetectedError(ValueError):
    """Raised when Haar Cascade detects zero faces in a submitted image."""


def serialize_signature(signature: np.ndarray) -> str:
    """Serialize a 1D float32 face signature vector to JSON text for DB storage."""
    return json.dumps([round(float(x), 6) for x in signature.tolist()])


def deserialize_signature(raw: str) -> np.ndarray:
    """Deserialize a stored JSON face signature back into a float32 NumPy array."""
    values = json.loads(raw)
    return np.asarray(values, dtype=np.float32)


class FaceDetector:
    """Face detection and verification using built-in OpenCV Haar Cascade + LBPH."""

    def __init__(
        self,
        cascade_path: str | None = None,
        match_threshold: float = 0.72,
    ) -> None:
        resolved_cascade = cascade_path or os.path.join(
            cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
        )
        if not os.path.isfile(resolved_cascade):
            raise FileNotFoundError(
                f"Haar cascade file not found at: {resolved_cascade}"
            )
        self._cascade = cv2.CascadeClassifier(resolved_cascade)
        if self._cascade.empty():
            raise RuntimeError(
                f"Failed to load OpenCV Haar cascade from: {resolved_cascade}"
            )
        self.match_threshold = float(match_threshold)

    @staticmethod
    def decode_image(source: str | bytes | np.ndarray) -> np.ndarray:
        """Decode a file path, base64 string, raw image bytes, or BGR ndarray."""
        if isinstance(source, np.ndarray):
            if source.size == 0:
                raise InvalidImageError("Image array is empty.")
            return source

        if isinstance(source, (bytes, bytearray)):
            arr = np.frombuffer(source, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None or frame.size == 0:
                raise InvalidImageError("Unable to decode raw image bytes.")
            return frame

        if isinstance(source, str):
            stripped = source.strip()
            if not stripped:
                raise InvalidImageError("Image string is empty.")

            if os.path.isfile(stripped):
                frame = cv2.imread(stripped, cv2.IMREAD_COLOR)
                if frame is None or frame.size == 0:
                    raise InvalidImageError(
                        f"Unable to read image file: {stripped}"
                    )
                return frame

            # Support optional data URI prefix (e.g. data:image/png;base64,...)
            if "," in stripped and stripped.lower().startswith("data:image"):
                stripped = stripped.split(",", 1)[1]

            try:
                raw_bytes = base64.b64decode(stripped, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise InvalidImageError(
                    "Image string is neither an existing file path nor valid base64."
                ) from exc

            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None or frame.size == 0:
                raise InvalidImageError("Decoded base64 payload is not a valid image.")
            return frame

        raise InvalidImageError(f"Unsupported image input type: {type(source).__name__}")

    @staticmethod
    def _to_grayscale(image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return image
        if image.ndim == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        if image.ndim == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        raise InvalidImageError("Image must have 1, 3, or 4 channels.")

    def detect_faces(self, image: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Detect frontal faces via Haar Cascade, sorted largest area first."""
        gray = self._to_grayscale(image)
        equalized = cv2.equalizeHist(gray)
        detections = self._cascade.detectMultiScale(
            equalized,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
        )
        if detections is None or len(detections) == 0:
            return []

        boxes = [tuple(int(v) for v in box) for box in detections]
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        return boxes

    @staticmethod
    def compute_lbph_signature(face_roi_gray: np.ndarray) -> np.ndarray:
        """Compute spatial 4x4 LBPH + intensity histogram signature for a face ROI."""
        resized = cv2.resize(face_roi_gray, (128, 128), interpolation=cv2.INTER_AREA)
        norm_face = cv2.equalizeHist(resized)

        # Compute 8-neighbor Local Binary Pattern (LBP) codes on interior 126x126 pixels
        center = norm_face[1:-1, 1:-1]
        neighbors = [
            norm_face[0:-2, 0:-2],
            norm_face[0:-2, 1:-1],
            norm_face[0:-2, 2:],
            norm_face[1:-1, 2:],
            norm_face[2:, 2:],
            norm_face[2:, 1:-1],
            norm_face[2:, 0:-2],
            norm_face[1:-1, 0:-2],
        ]
        lbp = np.zeros_like(center, dtype=np.uint8)
        for bit_idx, neighbor in enumerate(neighbors):
            lbp |= ((neighbor >= center).astype(np.uint8) << bit_idx)

        # Split LBP map into a 4x4 spatial grid (16 cells x 64 bins = 1024 features)
        cell_h, cell_w = lbp.shape[0] // 4, lbp.shape[1] // 4
        hist_parts: list[np.ndarray] = []
        for row_idx in range(4):
            for col_idx in range(4):
                cell = lbp[
                    row_idx * cell_h : (row_idx + 1) * cell_h,
                    col_idx * cell_w : (col_idx + 1) * cell_w,
                ]
                cell_hist = cv2.calcHist([cell], [0], None, [64], [0, 256]).flatten()
                cell_norm = float(np.linalg.norm(cell_hist))
                if cell_norm > 0.0:
                    cell_hist = cell_hist / cell_norm
                hist_parts.append(cell_hist)

        # Append normalized 64-bin grayscale intensity histogram
        intensity_hist = cv2.calcHist([norm_face], [0], None, [64], [0, 256]).flatten()
        int_norm = float(np.linalg.norm(intensity_hist))
        if int_norm > 0.0:
            intensity_hist = intensity_hist / int_norm
        hist_parts.append(intensity_hist)

        vector = np.concatenate(hist_parts).astype(np.float32)
        norm = float(np.linalg.norm(vector))
        if norm > 0.0:
            vector /= norm
        return vector

    def extract_face_signature(
        self,
        source: str | bytes | np.ndarray,
    ) -> tuple[np.ndarray, tuple[int, int, int, int], int]:
        """Detect primary face and return ``(signature, primary_box, face_count)``."""
        frame = self.decode_image(source)
        faces = self.detect_faces(frame)
        if not faces:
            raise NoFaceDetectedError(
                "No frontal face detected in the submitted image."
            )

        x, y, w, h = faces[0]
        gray = self._to_grayscale(frame)
        roi = gray[y : y + h, x : x + w]
        signature = self.compute_lbph_signature(roi)
        return signature, (x, y, w, h), len(faces)

    def compare_signatures(
        self,
        probe_sig: np.ndarray,
        enrolled_sig: np.ndarray,
        threshold: float | None = None,
    ) -> tuple[bool, float]:
        """Compare two normalized LBPH/histogram signatures using correlation."""
        cutoff = self.match_threshold if threshold is None else float(threshold)
        score = cv2.compareHist(
            probe_sig.astype(np.float32),
            enrolled_sig.astype(np.float32),
            cv2.HISTCMP_CORREL,
        )
        confidence = max(0.0, min(1.0, float(score)))
        return confidence >= cutoff, round(confidence, 4)

    def verify_face(
        self,
        probe_source: str | bytes | np.ndarray,
        enrolled_signature: str | np.ndarray,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Detect a face in ``probe_source`` and verify against ``enrolled_signature``."""
        reference = (
            deserialize_signature(enrolled_signature)
            if isinstance(enrolled_signature, str)
            else np.asarray(enrolled_signature, dtype=np.float32)
        )
        probe_sig, primary_box, face_count = self.extract_face_signature(probe_source)
        matched, confidence = self.compare_signatures(
            probe_sig, reference, threshold=threshold
        )
        return {
            "matched": matched,
            "confidence": confidence,
            "faces_detected": face_count,
            "face_box": list(primary_box),
        }

"""Ekspresi wajah untuk grammar BISINDO.

Memakai MediaPipe Face Landmarker (Tasks API) yang menghasilkan 52 blendshape
dan matriks transformasi kepala. Aturan di sini sengaja sederhana:

    TANYA   : alis terangkat
    NEGASI  : geleng kepala + sudut mulut turun
    TEGAS   : mulut terbuka + alis turun
    NETRAL  : selain itu

Penanda ekspresi baru diterapkan saat kata ditutup, bukan tiap frame, supaya
teks tidak berubah-ubah.
"""

from __future__ import annotations

import math
import os
import sys
import time
import urllib.request
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

import config

# Kurangi log internal MediaPipe/TFLite supaya terminal tidak penuh.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

try:  # MediaPipe 1.x hanya menyediakan Tasks API (mp.solutions sudah dihapus)
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    _MEDIAPIPE_AVAILABLE = True
except Exception:  # pragma: no cover - environment tanpa mediapipe
    mp = None  # type: ignore[assignment]
    mp_python = None  # type: ignore[assignment]
    mp_vision = None  # type: ignore[assignment]
    _MEDIAPIPE_AVAILABLE = False


@dataclass
class FaceState:
    """Hasil klasifikasi ekspresi satu frame."""

    label: str = "NETRAL"
    confidence: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def marker(self) -> str:
        """Penanda yang ditempel ke kata saat commit."""
        return {
            "TANYA": "?",
            "NEGASI": "TIDAK ",
            "TEGAS": "!",
        }.get(self.label, "")


def _download_model(path: Path) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".part")
        print(f"Mengunduh model wajah ke {path} ...", file=sys.stderr)
        urllib.request.urlretrieve(config.FACE_MODEL_URL, temporary)
        temporary.replace(path)
        return True
    except Exception as exc:  # pragma: no cover - tergantung jaringan
        print(f"WARNING: gagal mengunduh model wajah: {exc}", file=sys.stderr)
        return False


def _rotation_to_euler(matrix: np.ndarray) -> tuple[float, float, float]:
    """Ubah matriks rotasi 4x4 menjadi (pitch, yaw, roll) radian."""
    rotation = np.asarray(matrix, dtype=np.float64)[:3, :3]
    sy = math.sqrt(rotation[0, 0] ** 2 + rotation[1, 0] ** 2)
    if sy > 1e-6:
        pitch = math.atan2(-rotation[2, 0], sy)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        roll = math.atan2(rotation[2, 1], rotation[2, 2])
    else:
        pitch = math.atan2(-rotation[2, 0], sy)
        yaw = 0.0
        roll = math.atan2(-rotation[1, 2], rotation[1, 1])
    return float(pitch), float(yaw), float(roll)


class FaceExpressionDetector:
    """Detektor ekspresi wajah yang tahan gagal (graceful degradation)."""

    def __init__(
        self,
        model_path: str | Path = config.FACE_MODEL_PATH,
        min_confidence: float = config.FACE_MIN_CONFIDENCE,
    ) -> None:
        self.available = False
        self.min_confidence = float(min_confidence)
        self._landmarker = None
        self._last_timestamp_ms = -1
        self._last_state = FaceState()
        # (timestamp, yaw) supaya smoothing berbasis waktu, bukan jumlah frame.
        self._yaw_history: deque[tuple[float, float]] = deque(maxlen=120)
        self._label_history: deque[str] = deque(maxlen=5)

        if not _MEDIAPIPE_AVAILABLE:
            print(
                "WARNING: mediapipe tidak tersedia; fitur wajah dimatikan.",
                file=sys.stderr,
            )
            return

        model_path = Path(model_path)
        if not model_path.exists() and not _download_model(model_path):
            return

        try:
            base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
            self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
            self.available = True
        except Exception as exc:  # pragma: no cover - tergantung model
            print(f"WARNING: wajah tidak aktif: {exc}", file=sys.stderr)

    # ------------------------------------------------------------------
    def process(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: int | None = None,
    ) -> FaceState:
        """Proses satu frame BGR dan kembalikan ekspresi yang sudah dihaluskan."""
        if not self.available or self._landmarker is None:
            return self._last_state

        if timestamp_ms is None:
            timestamp_ms = int(time.monotonic() * 1000)
        timestamp_ms = int(timestamp_ms)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        try:
            result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        except Exception:
            return self._last_state

        if not result.face_blendshapes:
            self._yaw_history.clear()
            self._label_history.clear()
            return FaceState()

        scores = {
            category.category_name: float(category.score)
            for category in result.face_blendshapes[0]
        }

        pitch = yaw = roll = 0.0
        if result.facial_transformation_matrixes:
            pitch, yaw, roll = _rotation_to_euler(
                result.facial_transformation_matrixes[0]
            )

        current_time = time.monotonic()
        self._yaw_history.append((current_time, yaw))
        label, confidence = self._classify(scores, current_time)
        self._label_history.append(label)
        if self._label_history:
            label = Counter(self._label_history).most_common(1)[0][0]

        state = FaceState(
            label=label,
            confidence=confidence,
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            scores=scores,
        )
        self._last_state = state
        return state

    # ------------------------------------------------------------------
    def _head_shake(self, now: float) -> bool:
        """Deteksi gerakan yaw bolak-balik dalam 1.5 detik terakhir."""
        values = [
            yaw
            for timestamp, yaw in self._yaw_history
            if now - timestamp <= 1.5
        ]
        # Kamera 10 FPS + wajah tiap 2 frame hanya menghasilkan ~7 sampel,
        # jadi ambang minimal dibuat rendah.
        if len(values) < 4:
            return False

        span = max(values) - min(values)
        if span < 0.16:  # ~9 derajat
            return False

        changes = 0
        previous_sign = 0
        for first, second in zip(values, values[1:]):
            delta = second - first
            if abs(delta) < 1e-4:
                continue
            sign = 1 if delta > 0 else -1
            if previous_sign and sign != previous_sign:
                changes += 1
            previous_sign = sign
        return changes >= 2

    def _classify(
        self, scores: dict[str, float], now: float
    ) -> tuple[str, float]:
        brow_up = (
            scores.get("browInnerUp", 0.0)
            + scores.get("browOuterUpLeft", 0.0)
            + scores.get("browOuterUpRight", 0.0)
        ) / 3.0
        brow_down = (
            scores.get("browDownLeft", 0.0) + scores.get("browDownRight", 0.0)
        ) / 2.0
        frown = (
            scores.get("mouthFrownLeft", 0.0) + scores.get("mouthFrownRight", 0.0)
        ) / 2.0
        jaw_open = scores.get("jawOpen", 0.0)

        # Prioritas: negasi (geleng) > tanya (alis) > tegas (mulut).
        if self._head_shake(now) and (frown > 0.15 or brow_down > 0.20):
            return "NEGASI", min(1.0, 0.5 + frown + brow_down)
        if brow_up > 0.55 and jaw_open < 0.60:
            return "TANYA", min(1.0, brow_up)
        if jaw_open > 0.45 and brow_down > 0.25:
            return "TEGAS", min(1.0, jaw_open)
        return "NETRAL", 1.0 - max(brow_up, brow_down, frown, jaw_open)

    # ------------------------------------------------------------------
    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

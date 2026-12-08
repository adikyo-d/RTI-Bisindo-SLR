"""Wrapper YOLO untuk deteksi huruf BISINDO.

Model yang dipakai adalah model deteksi objek: satu gambar bisa menghasilkan
beberapa box. Untuk isyarat dua tangan dataset ini tetap memakai satu box,
tetapi kita tetap mengurutkan box berdasarkan confidence agar pemanggil bisa
mengambil kandidat terbaik.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ultralytics import YOLO

import config


@dataclass(frozen=True)
class Detection:
    """Satu hasil deteksi huruf."""

    label: str
    confidence: float
    box: tuple[int, int, int, int] | None = None


def _select_device() -> str:
    """Pakai GPU kalau tersedia, kalau tidak fallback ke CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            return "0"
    except Exception:
        pass
    return "cpu"


class SignDetector:
    """Pembungkus tipis di atas Ultralytics YOLO."""

    def __init__(
        self,
        weights: str | Path = config.WEIGHTS,
        conf: float = config.CONF_THRESHOLD,
        iou: float = config.IOU_THRESHOLD,
        device: str | None = None,
    ) -> None:
        weights = Path(weights)
        if not weights.exists():
            raise FileNotFoundError(
                f"Model tidak ditemukan: {weights}\n"
                "Pastikan sudah training atau arahkan config.WEIGHTS ke best.pt."
            )
        self.weights = weights
        self.conf = float(conf)
        self.iou = float(iou)
        self.device = device or _select_device()
        self.model = YOLO(str(weights))
        self.names = self.model.names

    # ------------------------------------------------------------------
    def predict(self, frame: np.ndarray):
        """Kembalikan (detections, result_ultralytics).

        `detections` sudah diurutkan dari confidence tertinggi.
        `result` bisa dipakai untuk `result.plot()`.
        """
        results = self.model.predict(
            source=frame,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        result = results[0]
        detections: list[Detection] = []

        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                cls_id = int(box.cls.item())
                confidence = float(box.conf.item())
                xyxy = tuple(int(v) for v in box.xyxy[0].tolist())
                detections.append(
                    Detection(
                        label=self.names[cls_id],
                        confidence=confidence,
                        box=xyxy,
                    )
                )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections, result

    # ------------------------------------------------------------------
    @staticmethod
    def annotate(result) -> np.ndarray:
        """Gambar box + label di atas frame (BGR)."""
        return result.plot()

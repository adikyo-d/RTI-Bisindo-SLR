"""Evaluasi model, logger sesi, dan mode kuis.

Tiga hal yang disediakan:
    evaluate_model     : jalankan YOLO.val dan simpan laporan per kelas.
    SessionLogger      : catat setiap huruf yang terkonfirmasi ke CSV.
    QuizSession        : ukur akurasi end-to-end lewat target acak.
"""

from __future__ import annotations

import csv
import json
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

import config


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _floats(value) -> list[float]:
    if value is None:
        return []
    try:
        return [float(item) for item in np.asarray(value, dtype=float).ravel()]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Evaluasi model
# ---------------------------------------------------------------------------


def evaluate_model(
    weights: str | Path = config.WEIGHTS,
    data: str | Path = config.DATA_YAML,
    split: str = "val",
    conf: float = 0.001,
    iou: float = 0.6,
    plots: bool = True,
) -> dict:
    """Jalankan validasi YOLO dan kembalikan laporan ringkas."""
    from ultralytics import YOLO

    weights = Path(weights)
    if not weights.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {weights}")

    model = YOLO(str(weights))
    results = model.val(
        data=str(data),
        split=split,
        conf=conf,
        iou=iou,
        plots=plots,
        verbose=False,
    )

    box = results.box
    names = results.names
    if isinstance(names, dict):
        class_names = [names[index] for index in sorted(names)]
    else:
        class_names = list(names)

    precision = _floats(getattr(box, "p", []))
    recall = _floats(getattr(box, "r", []))
    map50 = _floats(getattr(box, "ap50", []))
    map5095 = _floats(getattr(box, "ap", []))
    if not map50:
        map50 = map5095

    rows: list[dict] = []
    for index, name in enumerate(class_names):
        p = precision[index] if index < len(precision) else None
        r = recall[index] if index < len(recall) else None
        f1 = (
            2 * p * r / (p + r)
            if p is not None and r is not None and (p + r)
            else None
        )
        rows.append(
            {
                "class": name,
                "precision": p,
                "recall": r,
                "f1": f1,
                "mAP50": map50[index] if index < len(map50) else None,
                "mAP50-95": map5095[index] if index < len(map5095) else None,
            }
        )

    f1_values = [row["f1"] for row in rows if row["f1"] is not None]
    macro_f1 = float(np.mean(f1_values)) if f1_values else 0.0

    overall = {
        key: float(value)
        for key, value in results.results_dict.items()
        if isinstance(value, (int, float, np.integer, np.floating))
    }
    overall["macro_f1"] = macro_f1
    overall["n_classes"] = len(class_names)

    output_dir = config.REPORTS_DIR / f"eval_{_timestamp()}"
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "weights": str(weights),
        "data": str(data),
        "split": split,
        "conf": conf,
        "iou": iou,
        "overall": overall,
        "per_class": rows,
        "output_dir": str(output_dir),
    }

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    with open(output_dir / "per_class.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["class", "precision", "recall", "f1", "mAP50", "mAP50-95"],
        )
        writer.writeheader()
        writer.writerows(rows)

    save_dir = Path(getattr(results, "save_dir", "") or "")
    if save_dir.exists():
        for pattern in ("*.png", "*.jpg", "*.jpeg"):
            for source in save_dir.glob(pattern):
                try:
                    shutil.copy2(source, output_dir / source.name)
                except OSError:
                    pass

    return report


def print_evaluation(report: dict) -> None:
    """Cetak ringkasan evaluasi ke terminal."""
    overall = report.get("overall", {})
    print("\nHASIL EVALUASI MODEL")
    print("=" * 78)
    print(f"Model      : {report.get('weights')}")
    print(f"Data       : {report.get('data')}")
    print(f"Split      : {report.get('split')}")
    print("-" * 78)
    print(f"Precision  : {overall.get('metrics/precision(B)', 0.0):.4f}")
    print(f"Recall     : {overall.get('metrics/recall(B)', 0.0):.4f}")
    print(f"mAP50      : {overall.get('metrics/mAP50(B)', 0.0):.4f}")
    print(f"mAP50-95   : {overall.get('metrics/mAP50-95(B)', 0.0):.4f}")
    print(f"Macro F1   : {overall.get('macro_f1', 0.0):.4f}")
    print("-" * 78)

    header = f"{'Kelas':<8}{'Precision':>11}{'Recall':>10}{'F1':>9}{'mAP50':>9}{'mAP50-95':>11}"
    print(header)
    print("-" * len(header))
    for row in report.get("per_class", []):
        def fmt(value):
            return "  -  " if value is None else f"{value:.3f}"

        print(
            f"{row['class']:<8}"
            f"{fmt(row['precision']):>11}"
            f"{fmt(row['recall']):>10}"
            f"{fmt(row['f1']):>9}"
            f"{fmt(row['mAP50']):>9}"
            f"{fmt(row['mAP50-95']):>11}"
        )
    print("=" * 78)
    print(f"Laporan disimpan di: {report.get('output_dir')}")


# ---------------------------------------------------------------------------
# Logger sesi webcam
# ---------------------------------------------------------------------------


class SessionLogger:
    """Mencatat huruf terkonfirmasi ke CSV selama sesi webcam."""

    def __init__(self, path: str | Path | None = None) -> None:
        if path is None:
            config.TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
            path = config.TRANSCRIPTS_DIR / f"session_{_timestamp()}.csv"
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._handle)
        self._writer.writerow(
            ["timestamp", "letter", "confidence", "expression", "current_word"]
        )

    def log(
        self,
        letter: str,
        confidence: float = 0.0,
        expression: str = "",
        current_word: str = "",
    ) -> None:
        self._writer.writerow(
            [
                datetime.now().isoformat(timespec="milliseconds"),
                letter,
                f"{confidence:.4f}",
                expression,
                current_word,
            ]
        )
        self._handle.flush()

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()

    def __enter__(self) -> "SessionLogger":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Mode kuis
# ---------------------------------------------------------------------------


@dataclass
class QuizTrial:
    index: int
    target: str
    predicted: str
    correct: bool
    confidence: float
    latency_s: float


class QuizSession:
    """Sesi tes interaktif: target acak, catat benar/salah dan waktu."""

    def __init__(self, targets: list[str], timeout_s: float = 10.0) -> None:
        self.targets = list(targets)
        self.timeout_s = float(timeout_s)
        self.index = 0
        self.trials: list[QuizTrial] = []
        self.target_started_at = time.monotonic()

    @property
    def current_target(self) -> str | None:
        if self.done:
            return None
        return self.targets[self.index]

    @property
    def done(self) -> bool:
        return self.index >= len(self.targets)

    # ------------------------------------------------------------------
    def submit(
        self,
        predicted: str,
        confidence: float = 0.0,
        now: float | None = None,
    ) -> QuizTrial | None:
        if self.done:
            return None
        now = time.monotonic() if now is None else float(now)
        target = self.targets[self.index]
        latency = max(0.0, now - self.target_started_at)
        trial = QuizTrial(
            index=self.index,
            target=target,
            predicted=predicted,
            correct=predicted == target,
            confidence=float(confidence),
            latency_s=latency,
        )
        self.trials.append(trial)
        self.index += 1
        self.target_started_at = now
        return trial

    def timeout(self, now: float | None = None) -> QuizTrial | None:
        return self.submit("", 0.0, now)

    # ------------------------------------------------------------------
    def summary(self) -> dict:
        total = len(self.trials)
        correct = sum(1 for trial in self.trials if trial.correct)
        latencies = [trial.latency_s for trial in self.trials if trial.predicted]

        per_class: dict[str, dict] = {}
        for trial in self.trials:
            bucket = per_class.setdefault(
                trial.target, {"total": 0, "correct": 0}
            )
            bucket["total"] += 1
            bucket["correct"] += int(trial.correct)

        return {
            "n_trials": total,
            "n_correct": correct,
            "accuracy": correct / total if total else 0.0,
            "avg_latency_s": (
                float(np.mean(latencies)) if latencies else 0.0
            ),
            "per_class": per_class,
            "trials": [asdict(trial) for trial in self.trials],
        }


def save_quiz_report(session: QuizSession) -> Path:
    """Simpan hasil kuis ke reports/quiz_<timestamp>/."""
    output_dir = config.REPORTS_DIR / f"quiz_{_timestamp()}"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = session.summary()

    with open(output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    with open(output_dir / "trials.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["index", "target", "predicted", "correct", "confidence", "latency_s"]
        )
        for trial in session.trials:
            writer.writerow(
                [
                    trial.index,
                    trial.target,
                    trial.predicted,
                    int(trial.correct),
                    f"{trial.confidence:.4f}",
                    f"{trial.latency_s:.3f}",
                ]
            )

    return output_dir


def print_quiz_summary(summary: dict) -> None:
    print("\nHASIL KUIS")
    print("=" * 60)
    print(f"Total percobaan : {summary['n_trials']}")
    print(f"Benar           : {summary['n_correct']}")
    print(f"Akurasi         : {summary['accuracy'] * 100:.2f}%")
    print(f"Rata-rata waktu : {summary['avg_latency_s']:.2f} detik")
    print("-" * 60)
    for letter, bucket in sorted(summary["per_class"].items()):
        total = bucket["total"]
        correct = bucket["correct"]
        print(f"{letter}: {correct}/{total} ({correct / total * 100:.0f}%)")
    print("=" * 60)

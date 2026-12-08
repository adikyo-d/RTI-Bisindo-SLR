"""SIGN LANGUAGE DETECTION - YOLOv8 + buffer kata + ekspresi wajah.

Menu:
    1. Train model
    2. Test webcam (buffer + HUD + wajah)
    3. Test image
    4. Evaluasi model (akurasi per kelas)
    5. Tes interaktif (kuis)
    6. Lihat laporan sesi
    7. Exit
"""

from __future__ import annotations

import random
import string
import time
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

import config
from signlang.buffer import DwellConfirmer, TextBuffer
from signlang.detector import SignDetector
from signlang.face import FaceExpressionDetector, FaceState
from signlang.metrics import (
    QuizSession,
    SessionLogger,
    evaluate_model,
    print_evaluation,
    print_quiz_summary,
    save_quiz_report,
)
from signlang.ui import HudState, draw_hud
from signlang.words import WordAssistant


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _save_transcript(text: str) -> Path:
    config.TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.TRANSCRIPTS_DIR / f"transcript_{_timestamp()}.txt"
    path.write_text(text, encoding="utf-8")
    return path


def _open_camera() -> cv2.VideoCapture:
    capture = cv2.VideoCapture(config.CAMERA_INDEX)
    if not capture.isOpened():
        raise RuntimeError(
            f"Kamera {config.CAMERA_INDEX} tidak bisa dibuka. "
            "Cek izin kamera atau ganti config.CAMERA_INDEX."
        )
    # Resolusi dan buffer kecil supaya latensi tetap rendah.
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    capture.set(cv2.CAP_PROP_FPS, 30)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_model() -> None:
    data_yaml_path = Path(config.DATA_YAML)
    if not data_yaml_path.exists():
        print(f"Dataset tidak ditemukan: {data_yaml_path}")
        return

    print("Mulai training YOLOv8 (CPU mode)...\n")
    model = YOLO("yolov8n.yaml")
    model.train(
        data=str(data_yaml_path),
        epochs=300,
        imgsz=800,
        batch=4,
        device="cpu",
        workers=2,
        name="sign_language_cpu_scratch18",
        pretrained=False,
        augment=True,
        flipud=0.5,
        fliplr=0.5,
        degrees=15,
        translate=0.2,
        scale=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        lr0=0.001,
        lrf=0.0001,
        freeze=0,
        patience=50,
    )
    print("\nTraining selesai.")


# ---------------------------------------------------------------------------
# Webcam
# ---------------------------------------------------------------------------


def test_webcam() -> None:
    if not config.WEIGHTS.exists():
        print(f"Model tidak ditemukan: {config.WEIGHTS}")
        return

    print("Memuat model dan kamus...")
    detector = SignDetector()
    words = WordAssistant()
    face = FaceExpressionDetector()
    confirmer = DwellConfirmer()
    buffer = TextBuffer()
    logger = SessionLogger()

    capture = _open_camera()
    expression = FaceState()
    fps = 0.0
    fps_started = time.monotonic()
    fps_frames = 0
    frame_index = 0
    message = ""
    message_until = 0.0

    print("Webcam aktif. Tekan Q untuk keluar.")

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Gagal membaca frame kamera.")
                break

            frame = cv2.flip(frame, 1)
            now = time.monotonic()

            detections, result = detector.predict(frame)
            top = detections[0] if detections else None
            label = top.label if top else ""
            confidence = top.confidence if top else 0.0

            confirmed = confirmer.update(label or None, confidence, now)

            if top:
                buffer.hands_present()
            else:
                buffer.update_no_hands(now, expression.marker)

            if confirmed:
                buffer.append(confirmed, confidence, now)
                logger.log(
                    confirmed,
                    confidence,
                    expression.label,
                    buffer.current_word,
                )
                message = f"Terkonfirmasi: {confirmed}"
                message_until = now + 2.0

            if face.available and frame_index % config.FACE_EVERY_N_FRAMES == 0:
                expression = face.process(frame, int(now * 1000))

            if message and now > message_until:
                message = ""

            suggestions = (
                words.suggest(buffer.current_word) if buffer.current_word else []
            )

            if confirmed:
                status = "TERKONFIRMASI"
            elif top:
                status = "MENGENALI"
            else:
                status = "MENUNGGU TANGAN"

            fps_frames += 1
            if now - fps_started >= 0.5:
                fps = fps_frames / (now - fps_started)
                fps_started = now
                fps_frames = 0

            state = HudState(
                mode="static" if top else "idle",
                letter=label,
                confidence=confidence,
                status=status,
                text=buffer.text,
                current_word=buffer.current_word,
                suggestions=suggestions,
                expression=expression.label,
                expression_confidence=expression.confidence,
                fps=fps,
                message=message,
            )

            annotated = detector.annotate(result)
            draw_hud(annotated, state)
            cv2.imshow(config.WINDOW_NAME, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (8, 127):  # backspace
                buffer.backspace()
            elif key == ord("c"):
                buffer.clear()
            elif key == 32:  # spasi manual
                buffer.finish_word(expression.marker)
            elif key in (10, 13):  # enter: koreksi + tutup kata
                word = buffer.current_word
                if word and words.available:
                    corrected = words.commit(word)
                    if corrected != word:
                        buffer.text = (
                            buffer.text[: len(buffer.text) - len(word)] + corrected
                        )
                buffer.finish_word(expression.marker)
            elif key == ord("s"):
                path = _save_transcript(buffer.text)
                message = f"Tersimpan: {path.name}"
                message_until = now + 2.5

            frame_index += 1

    finally:
        logger.close()
        face.close()
        capture.release()
        cv2.destroyAllWindows()

        if buffer.text.strip():
            path = _save_transcript(buffer.text)
            print(f"Transcript disimpan: {path}")
        print(f"Teks akhir: {buffer.text!r}")


# ---------------------------------------------------------------------------
# Kuis
# ---------------------------------------------------------------------------


def _build_targets(total: int) -> list[str]:
    letters = list(string.ascii_uppercase)
    random.shuffle(letters)
    targets = (letters * ((total // len(letters)) + 1))[:total]
    random.shuffle(targets)
    return targets


def quiz_mode() -> None:
    if not config.WEIGHTS.exists():
        print(f"Model tidak ditemukan: {config.WEIGHTS}")
        return

    try:
        total = int(input("Jumlah percobaan (default 20): ").strip() or "20")
    except ValueError:
        total = 20
    total = max(1, total)

    print("Memuat model...")
    detector = SignDetector()
    face = FaceExpressionDetector()
    confirmer = DwellConfirmer()
    buffer = TextBuffer()

    session = QuizSession(_build_targets(total), timeout_s=10.0)
    capture = _open_camera()

    expression = FaceState()
    target_active = False
    feedback = ""
    feedback_until = 0.0
    fps = 0.0
    fps_started = time.monotonic()
    fps_frames = 0
    frame_index = 0

    print("Kuis dimulai. Peragakan target yang muncul. Tekan Q untuk berhenti.")

    try:
        while not session.done:
            ok, frame = capture.read()
            if not ok:
                print("Gagal membaca frame kamera.")
                break

            frame = cv2.flip(frame, 1)
            now = time.monotonic()

            detections, result = detector.predict(frame)
            top = detections[0] if detections else None
            label = top.label if top else ""
            confidence = top.confidence if top else 0.0

            if face.available and frame_index % config.FACE_EVERY_N_FRAMES == 0:
                expression = face.process(frame, int(now * 1000))

            if not target_active:
                # Tunggu tangan turun supaya target baru tidak langsung
                # terkonfirmasi oleh isyarat sebelumnya.
                status = "LEPAS TANGAN DULU"
                if not top:
                    target_active = True
                    session.target_started_at = now
                    confirmer.reset()
                    buffer.clear()
                    feedback = ""
            else:
                status = "PERAGAKAN TARGET"
                confirmed = confirmer.update(label or None, confidence, now)

                if confirmed:
                    trial = session.submit(confirmed, confidence, now)
                    if trial:
                        feedback = (
                            "BENAR"
                            if trial.correct
                            else f"SALAH (target {trial.target}, kamu {confirmed})"
                        )
                        feedback_until = now + 1.2
                    target_active = False
                    confirmer.reset()
                elif now - session.target_started_at > session.timeout_s:
                    trial = session.timeout(now)
                    if trial:
                        feedback = f"TIMEOUT (target {trial.target})"
                        feedback_until = now + 1.2
                    target_active = False
                    confirmer.reset()

            if feedback and now > feedback_until:
                feedback = ""

            fps_frames += 1
            if now - fps_started >= 0.5:
                fps = fps_frames / (now - fps_started)
                fps_started = now
                fps_frames = 0

            state = HudState(
                mode="static" if top else "idle",
                letter=label,
                confidence=confidence,
                status=status,
                text=buffer.text,
                current_word=buffer.current_word,
                expression=expression.label,
                expression_confidence=expression.confidence,
                fps=fps,
                quiz_target=session.current_target or "",
                quiz_progress=(
                    f"{min(session.index + 1, len(session.targets))}/"
                    f"{len(session.targets)}"
                ),
                feedback=feedback,
                show_controls=False,
            )

            annotated = detector.annotate(result)
            draw_hud(annotated, state)
            cv2.imshow(config.WINDOW_NAME, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            frame_index += 1

    finally:
        face.close()
        capture.release()
        cv2.destroyAllWindows()

    if session.trials:
        summary = session.summary()
        print_quiz_summary(summary)
        report_dir = save_quiz_report(session)
        print(f"Laporan kuis disimpan di: {report_dir}")
    else:
        print("Belum ada percobaan yang tercatat.")


# ---------------------------------------------------------------------------
# Gambar tunggal
# ---------------------------------------------------------------------------


def test_single_image() -> None:
    if not config.WEIGHTS.exists():
        print(f"Model tidak ditemukan: {config.WEIGHTS}")
        return

    raw_path = input("\nPath gambar: ").strip().strip('"').strip("'")
    image_path = Path(raw_path).expanduser()
    if not image_path.exists():
        print(f"Gambar tidak ditemukan: {image_path}")
        return

    frame = cv2.imread(str(image_path))
    if frame is None:
        print("Gambar tidak bisa dibaca.")
        return

    detector = SignDetector()
    detections, result = detector.predict(frame)

    print("\nHASIL PREDIKSI")
    print("=" * 40)
    if not detections:
        print("Tidak ada isyarat yang terdeteksi.")
    else:
        for index, detection in enumerate(detections, start=1):
            print(
                f"{index}. {detection.label:<5} "
                f"confidence={detection.confidence:.4f}"
            )
    print("=" * 40)

    annotated = detector.annotate(result)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = config.REPORTS_DIR / f"predict_{_timestamp()}.jpg"
    cv2.imwrite(str(output_path), annotated)
    print(f"Gambar beranotasi disimpan di: {output_path}")

    cv2.imshow("Prediction", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Evaluasi & laporan
# ---------------------------------------------------------------------------


def show_model_metrics() -> None:
    print("\nMenjalankan evaluasi model (bisa beberapa menit)...")
    try:
        report = evaluate_model()
    except Exception as exc:
        print(f"Evaluasi gagal: {type(exc).__name__}: {exc}")
        return
    print_evaluation(report)


def show_reports() -> None:
    for folder in (config.REPORTS_DIR, config.TRANSCRIPTS_DIR):
        print(f"\n{folder}")
        print("-" * 60)
        if not folder.exists():
            print("  (belum ada)")
            continue
        items = sorted(
            folder.iterdir(), key=lambda path: path.stat().st_mtime, reverse=True
        )
        if not items:
            print("  (kosong)")
            continue
        for item in items[:20]:
            kind = "dir" if item.is_dir() else "file"
            print(f"  [{kind}] {item.name}")


# ---------------------------------------------------------------------------
# Menu
# ---------------------------------------------------------------------------


def main_menu() -> None:
    while True:
        print("\nSIGN LANGUAGE DETECTION")
        print("=" * 40)
        print("1. Train model")
        print("2. Test webcam (buffer + HUD + wajah)")
        print("3. Test image")
        print("4. Evaluasi model (akurasi per kelas)")
        print("5. Tes interaktif (kuis)")
        print("6. Lihat laporan sesi")
        print("7. Exit")
        print("=" * 40)

        choice = input("Pilih (1-7): ").strip()

        try:
            if choice == "1":
                train_model()
            elif choice == "2":
                test_webcam()
            elif choice == "3":
                test_single_image()
            elif choice == "4":
                show_model_metrics()
            elif choice == "5":
                quiz_mode()
            elif choice == "6":
                show_reports()
            elif choice == "7":
                print("Sampai jumpa.")
                break
            else:
                print("Pilihan tidak valid.")
        except KeyboardInterrupt:
            print("\nDibatalkan.")
        except Exception as exc:
            print(f"ERROR: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main_menu()

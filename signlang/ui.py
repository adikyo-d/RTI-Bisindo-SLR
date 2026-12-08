"""HUD OpenCV untuk aplikasi Sign Language Detection."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX

WHITE = (255, 255, 255)
GREY = (170, 170, 170)
DARK = (24, 24, 24)
GREEN = (80, 220, 80)
YELLOW = (60, 220, 255)
BLUE = (255, 170, 60)
RED = (70, 70, 235)
ORANGE = (40, 170, 255)

MODE_COLORS = {
    "idle": GREY,
    "static": GREEN,
    "dynamic": BLUE,
}

EXPRESSION_COLORS = {
    "NETRAL": GREY,
    "TANYA": YELLOW,
    "NEGASI": RED,
    "TEGAS": ORANGE,
}


@dataclass
class HudState:
    """Semua data yang perlu ditampilkan di overlay."""

    mode: str = "idle"
    letter: str = ""
    confidence: float = 0.0
    status: str = ""
    text: str = ""
    current_word: str = ""
    suggestions: list[str] = field(default_factory=list)
    expression: str = "NETRAL"
    expression_confidence: float = 0.0
    fps: float = 0.0
    quiz_target: str = ""
    quiz_progress: str = ""
    feedback: str = ""
    message: str = ""
    show_controls: bool = True


def _truncate(text: str, max_chars: int) -> str:
    if max_chars <= 3:
        return text[-max_chars:] if text else ""
    if len(text) <= max_chars:
        return text
    return "..." + text[-(max_chars - 3) :]


def _text(
    frame: np.ndarray,
    value: str,
    position: tuple[int, int],
    scale: float = 0.6,
    color: tuple = WHITE,
    thickness: int = 1,
) -> None:
    # Bayangan tipis supaya teks tetap terbaca di background terang.
    cv2.putText(
        frame,
        value,
        (position[0] + 1, position[1] + 1),
        FONT,
        scale,
        (0, 0, 0),
        thickness + 1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        value,
        position,
        FONT,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _confidence_bar(
    frame: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    value: float,
) -> None:
    value = max(0.0, min(1.0, float(value)))
    cv2.rectangle(frame, (x, y), (x + width, y + height), WHITE, 1)
    fill = int(width * value)
    if fill > 0:
        color = GREEN if value >= 0.7 else (YELLOW if value >= 0.4 else RED)
        cv2.rectangle(frame, (x, y), (x + fill, y + height), color, -1)


def draw_hud(frame: np.ndarray, state: HudState) -> np.ndarray:
    """Gambar seluruh overlay ke frame (in-place) dan kembalikan frame."""
    height, width = frame.shape[:2]

    # --- kiri atas: mode, status, FPS ---------------------------------
    mode_color = MODE_COLORS.get(state.mode, GREY)
    _text(frame, f"MODE: {state.mode.upper()}", (20, 32), 0.65, mode_color, 2)
    if state.status:
        _text(frame, state.status, (20, 58), 0.55, WHITE, 1)
    _text(frame, f"FPS: {state.fps:.1f}", (20, 82), 0.5, GREY, 1)

    # --- kanan atas: ekspresi wajah -----------------------------------
    expression_color = EXPRESSION_COLORS.get(state.expression, GREY)
    badge = f"WAJAH: {state.expression}"
    size, _ = cv2.getTextSize(badge, FONT, 0.55, 1)
    badge_x = width - size[0] - 20
    _text(frame, badge, (badge_x, 32), 0.55, expression_color, 2)
    if state.expression_confidence > 0:
        _text(
            frame,
            f"{state.expression_confidence:.2f}",
            (badge_x, 54),
            0.45,
            GREY,
            1,
        )

    # --- tengah atas: huruf besar + confidence ------------------------
    if state.letter:
        size, _ = cv2.getTextSize(state.letter, FONT, 4.0, 9)
        letter_x = (width - size[0]) // 2
        _text(frame, state.letter, (letter_x, 120), 4.0, WHITE, 9)

        bar_width, bar_height = 220, 14
        bar_x = (width - bar_width) // 2
        bar_y = 138
        _confidence_bar(
            frame, bar_x, bar_y, bar_width, bar_height, state.confidence
        )
        _text(
            frame,
            f"{state.confidence * 100:.0f}%",
            (bar_x + bar_width + 12, bar_y + 13),
            0.5,
            WHITE,
            1,
        )

    # --- banner kuis ---------------------------------------------------
    if state.quiz_target:
        banner = f"TARGET: {state.quiz_target}"
        if state.quiz_progress:
            banner += f"   ({state.quiz_progress})"
        size, _ = cv2.getTextSize(banner, FONT, 0.9, 2)
        banner_x = (width - size[0]) // 2
        cv2.rectangle(
            frame,
            (banner_x - 18, 160),
            (banner_x + size[0] + 18, 205),
            DARK,
            -1,
        )
        _text(frame, banner, (banner_x, 192), 0.9, YELLOW, 2)

    # --- panel bawah ---------------------------------------------------
    panel_height = 128
    panel_top = height - panel_height
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, panel_top), (width, height), DARK, -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    # garis aksen
    cv2.line(frame, (0, panel_top), (width, panel_top), GREEN, 2)

    current_word = state.current_word or "-"
    _text(
        frame,
        f"KATA: {_truncate(current_word, max(10, width // 28))}",
        (20, panel_top + 32),
        0.7,
        WHITE,
        2,
    )

    if state.suggestions:
        suggestion_text = "SARAN: " + " / ".join(state.suggestions)
        _text(
            frame,
            _truncate(suggestion_text, max(12, width // 14)),
            (20, panel_top + 60),
            0.5,
            YELLOW,
            1,
        )

    _text(
        frame,
        f"KALIMAT: {_truncate(state.text, max(12, width // 20))}",
        (20, panel_top + 90),
        0.65,
        WHITE,
        1,
    )

    if state.message:
        _text(
            frame,
            _truncate(state.message, max(12, width // 20)),
            (20, panel_top + 116),
            0.5,
            GREEN,
            1,
        )
    elif state.feedback:
        _text(
            frame,
            _truncate(state.feedback, max(12, width // 20)),
            (20, panel_top + 116),
            0.55,
            YELLOW,
            2,
        )

    if state.show_controls:
        controls = "Q=keluar  BKSP=hapus  C=clear  SPACE=spasi  ENTER=kata  S=simpan"
        size, _ = cv2.getTextSize(controls, FONT, 0.42, 1)
        _text(
            frame,
            controls,
            (width - size[0] - 16, height - 8),
            0.42,
            GREY,
            1,
        )

    return frame

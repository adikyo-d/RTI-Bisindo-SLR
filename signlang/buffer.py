"""State machine konfirmasi huruf dan buffer teks.

Dua kelas utama:
    DwellConfirmer : memutuskan kapan sebuah prediksi cukup stabil untuk
                     dianggap sebagai huruf final.
    TextBuffer     : menampung huruf menjadi kata/kalimat, termasuk spasi
                     otomatis, backspace, hapus kata, dan penanda ekspresi.
"""

from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass, field

import config


@dataclass
class LetterEvent:
    """Catatan satu huruf yang sudah dikonfirmasi."""

    letter: str
    confidence: float
    timestamp: float
    word: str


class DwellConfirmer:
    """Konfirmasi huruf hanya jika stabil selama beberapa frame.

    Aturan:
    - minimal `min_votes` dari `window` frame terakhir memprediksi huruf yang sama;
    - rata-rata confidence huruf dominan >= `min_confidence`;
    - ada cooldown `cooldown` detik antar huruf;
    - huruf yang sama tidak bisa diulang sebelum tangan dilepas
      (`release_frames` frame tanpa deteksi).
    """

    def __init__(
        self,
        window: int = config.DWELL_WINDOW,
        min_votes: int = config.DWELL_MIN_VOTES,
        min_confidence: float = config.CONFIRM_CONFIDENCE,
        cooldown: float = config.COOLDOWN_S,
        release_frames: int = config.RELEASE_FRAMES,
    ) -> None:
        self.window = max(1, int(window))
        self.min_votes = max(1, int(min_votes))
        self.min_confidence = float(min_confidence)
        self.cooldown = float(cooldown)
        self.release_frames = max(1, int(release_frames))
        self.reset()

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Kosongkan vote dan izinkan huruf apa pun dikonfirmasi."""
        self._votes: deque[tuple[str, float]] = deque(maxlen=self.window)
        self._last_label = ""
        self._last_time = float("-inf")
        self._released = True
        self._missing_frames = 0

    @property
    def votes(self) -> int:
        return len(self._votes)

    # ------------------------------------------------------------------
    def update(
        self,
        label: str | None,
        confidence: float = 0.0,
        now: float | None = None,
    ) -> str:
        """Proses satu frame.

        Kembalikan huruf yang baru terkonfirmasi, atau string kosong.
        `now` bisa diisi untuk pengujian; default memakai time.monotonic().
        """
        now = time.monotonic() if now is None else float(now)

        if not label:
            self._votes.clear()
            self._missing_frames += 1
            if self._missing_frames >= self.release_frames:
                self._released = True
            return ""

        self._missing_frames = 0
        self._votes.append((label, float(confidence)))

        counts = Counter(item[0] for item in self._votes)
        dominant, votes = counts.most_common(1)[0]
        confidences = [c for lbl, c in self._votes if lbl == dominant]
        mean_confidence = sum(confidences) / len(confidences)

        if votes < self.min_votes:
            return ""
        if mean_confidence < self.min_confidence:
            return ""
        if now - self._last_time < self.cooldown:
            return ""
        if dominant == self._last_label and not self._released:
            return ""

        self._last_label = dominant
        self._last_time = now
        self._released = False
        # Kosongkan vote supaya huruf yang sama tidak langsung terkonfirmasi
        # lagi setelah cooldown habis.
        self._votes.clear()
        return dominant


class TextBuffer:
    """Buffer teks untuk menyusun huruf menjadi kata dan kalimat."""

    def __init__(
        self,
        word_gap_s: float = config.WORD_GAP_S,
        max_word_len: int = config.MAX_WORD_LEN,
        max_text_len: int = config.MAX_TEXT_LEN,
    ) -> None:
        self.word_gap_s = float(word_gap_s)
        self.max_word_len = int(max_word_len)
        self.max_text_len = int(max_text_len)
        self.text = ""
        self.events: list[LetterEvent] = []
        self._no_hands_since: float | None = None
        self._last_letter_time = float("-inf")

    # ------------------------------------------------------------------
    @property
    def current_word(self) -> str:
        """Kata yang sedang diketik (tanpa spasi di belakang)."""
        if not self.text:
            return ""
        return self.text.rsplit(" ", 1)[-1]

    @property
    def words(self) -> list[str]:
        return [word for word in self.text.split(" ") if word]

    # ------------------------------------------------------------------
    def append(
        self,
        letter: str,
        confidence: float = 0.0,
        now: float | None = None,
    ) -> bool:
        """Tambahkan satu huruf. Kembalikan True jika berhasil."""
        if not letter:
            return False
        now = time.monotonic() if now is None else float(now)

        # Kata terlalu panjang -> tutup otomatis.
        if len(self.current_word) >= self.max_word_len:
            self.finish_word()

        if len(self.text) >= self.max_text_len:
            self.text = self.text[-self.max_text_len :]

        self.text += letter
        self._last_letter_time = now
        self.events.append(
            LetterEvent(
                letter=letter,
                confidence=float(confidence),
                timestamp=now,
                word=self.current_word,
            )
        )
        return True

    # ------------------------------------------------------------------
    def finish_word(self, marker: str = "") -> bool:
        """Tutup kata aktif, opsional dengan penanda ekspresi.

        marker:
            "?"      -> kata + "?"
            "!"      -> kata + "!"
            "TIDAK " -> "TIDAK " + kata
        """
        word = self.current_word
        if not word:
            return False

        prefix = self.text[: len(self.text) - len(word)]
        if marker == "TIDAK ":
            word = "TIDAK " + word
        elif marker in ("?", "!"):
            word = word + marker

        self.text = prefix + word + " "
        return True

    def space(self, now: float | None = None) -> bool:
        """Tambahkan spasi tanpa penanda ekspresi."""
        return self.finish_word("")

    # ------------------------------------------------------------------
    def backspace(self) -> None:
        self.text = self.text[:-1]

    def delete_word(self) -> None:
        stripped = self.text.rstrip(" ")
        index = stripped.rfind(" ")
        self.text = stripped[: index + 1] if index >= 0 else ""

    def clear(self) -> None:
        self.text = ""
        self.events.clear()
        self._no_hands_since = None

    # ------------------------------------------------------------------
    def hands_present(self) -> None:
        """Dipanggil setiap frame saat ada tangan terdeteksi."""
        self._no_hands_since = None

    def update_no_hands(
        self,
        now: float | None = None,
        marker: str = "",
    ) -> bool:
        """Beri spasi otomatis setelah `word_gap_s` tanpa tangan.

        Kembalikan True jika kata baru saja ditutup.
        """
        now = time.monotonic() if now is None else float(now)
        if self._no_hands_since is None:
            self._no_hands_since = now
            return False

        if now - self._no_hands_since >= self.word_gap_s:
            # Reset timer supaya tidak menambah spasi berulang.
            self._no_hands_since = now
            return self.finish_word(marker)
        return False

    # ------------------------------------------------------------------
    def snapshot(self) -> dict:
        """Ringkasan untuk logging / laporan."""
        return {
            "text": self.text,
            "current_word": self.current_word,
            "words": self.words,
            "letters": len(self.events),
        }

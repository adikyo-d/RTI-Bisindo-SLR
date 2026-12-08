"""Koreksi ejaan dan autocomplete Bahasa Indonesia.

Kamus berasal dari daftar frekuensi kata Indonesia (50k) yang dipakai juga
oleh proyek gestura-bisindo. Koreksi bersifat konservatif: kalau ragu, kata
tidak diubah.
"""

from __future__ import annotations

import sys
from pathlib import Path

from spellchecker import SpellChecker

import config


def levenshtein(a: str, b: str) -> int:
    """Jarak edit antara dua string (dynamic programming dua baris)."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,          # hapus
                    current[j - 1] + 1,       # sisip
                    previous[j - 1] + (char_a != char_b),  # ganti
                )
            )
        previous = current
    return previous[-1]


def _restore_case(original: str, corrected: str) -> str:
    if original.isupper():
        return corrected.upper()
    if original.istitle():
        return corrected.title()
    return corrected


class WordAssistant:
    """Koreksi ejaan + saran kata berdasarkan frekuensi."""

    def __init__(self, dict_path: str | Path = config.DICT_PATH) -> None:
        self.dict_path = Path(dict_path)
        self._spell: SpellChecker | None = None
        self._frequencies: dict[str, int] = {}
        self._suggestion_cache: dict[str, list[str]] = {}
        self.available = False

        try:
            if not self.dict_path.exists():
                raise FileNotFoundError(self.dict_path)
            self._frequencies = self._parse(self.dict_path)
            spell = SpellChecker(language=None, case_sensitive=False)
            spell.word_frequency.load_json(self._frequencies)
            self._spell = spell
            self.available = True
        except Exception as exc:  # pragma: no cover - tergantung file
            print(
                f"WARNING: kamus Indonesia tidak tersedia ({exc}); "
                "koreksi ejaan dinonaktifkan.",
                file=sys.stderr,
            )

    # ------------------------------------------------------------------
    @staticmethod
    def _parse(path: Path) -> dict[str, int]:
        frequencies: dict[str, int] = {}
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                parts = line.split()
                if len(parts) == 2 and parts[1].isdigit():
                    frequencies[parts[0].lower()] = int(parts[1])
        if not frequencies:
            raise ValueError(f"tidak ada entri yang terbaca dari {path}")
        return frequencies

    # ------------------------------------------------------------------
    def correct(self, text: str) -> str:
        """Koreksi tiap kata; hanya jika jarak edit <= MAX_EDIT_DISTANCE."""
        if self._spell is None:
            return text
        return " ".join(self._correct_word(word) for word in text.split(" "))

    def _correct_word(self, word: str) -> str:
        lower = word.lower()
        if not lower or not lower.isalpha() or lower in self._spell:
            return word

        candidates = self._spell.candidates(lower)
        if not candidates:
            return word

        scored = [
            (
                levenshtein(lower, candidate),
                -self._spell.word_frequency[candidate],
                candidate,
            )
            for candidate in candidates
        ]
        distance, _, best = min(scored)
        if distance > config.MAX_EDIT_DISTANCE:
            return word
        return _restore_case(word, best)

    # ------------------------------------------------------------------
    def suggest(self, prefix: str, k: int = config.MAX_SUGGESTIONS) -> list[str]:
        """Saran kata yang diawali `prefix`, diurutkan berdasarkan frekuensi."""
        if not prefix or not self._frequencies:
            return []

        key = prefix.lower()
        if key not in self._suggestion_cache:
            matches = [
                (word, frequency)
                for word, frequency in self._frequencies.items()
                if word.startswith(key)
            ]
            matches.sort(key=lambda item: item[1], reverse=True)
            self._suggestion_cache[key] = [word.upper() for word, _ in matches[:20]]

        return self._suggestion_cache[key][:k]

    def is_known(self, word: str) -> bool:
        if self._spell is None:
            return False
        return word.lower() in self._spell

    def commit(self, word: str) -> str:
        """Koreksi satu kata saat user menekan Enter."""
        if not word:
            return word
        return self.correct(word)

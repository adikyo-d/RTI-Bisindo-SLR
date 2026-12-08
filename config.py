"""Konfigurasi terpusat aplikasi Sign Language Detection.

Semua path dan parameter penting dikumpulkan di sini supaya mudah diubah
tanpa menyentuh kode deteksi / UI.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# --- Model & dataset ---------------------------------------------------------
def _latest_weights() -> Path:
    """Pilih best.pt terbaru di runs/detect/*/weights/."""
    candidates = sorted(
        PROJECT_ROOT.glob("runs/detect/*/weights/best.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]
    return PROJECT_ROOT / "runs" / "detect" / "train-2" / "weights" / "best.pt"


# Model hasil training terakhir (26 huruf A-Z, dataset BISINDO).
WEIGHTS = _latest_weights()
DATA_YAML = Path("/home/adikyo/RTI/bisindo/bisindo.yaml")
CAMERA_INDEX = 0

# --- Deteksi YOLO ------------------------------------------------------------
CONF_THRESHOLD = 0.50
IOU_THRESHOLD = 0.45
MIN_CONFIDENCE = 0.60

# --- Konfirmasi huruf (state machine) ---------------------------------------
DWELL_WINDOW = 10          # jumlah frame yang dilihat
DWELL_MIN_VOTES = 8        # minimal 8 dari 10 frame harus sama
CONFIRM_CONFIDENCE = 0.60  # rata-rata confidence minimal
COOLDOWN_S = 1.2           # jeda sebelum huruf berikutnya boleh masuk
RELEASE_FRAMES = 5         # frame tanpa tangan sebelum huruf sama boleh diulang

# --- Buffer teks -------------------------------------------------------------
WORD_GAP_S = 2.0           # tanpa tangan selama ini -> otomatis spasi
MAX_WORD_LEN = 20
MAX_TEXT_LEN = 240

# --- Wajah / ekspresi --------------------------------------------------------
FACE_MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
FACE_EVERY_N_FRAMES = 2
FACE_SMOOTHING_S = 0.5
FACE_MIN_CONFIDENCE = 0.35

# --- Kata / koreksi ejaan ----------------------------------------------------
DICT_PATH = PROJECT_ROOT / "models" / "id_frequency_50k.txt"
MAX_EDIT_DISTANCE = 2
MAX_SUGGESTIONS = 3

# --- Output ------------------------------------------------------------------
REPORTS_DIR = PROJECT_ROOT / "reports"
TRANSCRIPTS_DIR = PROJECT_ROOT / "transcripts"

# --- Tampilan ----------------------------------------------------------------
WINDOW_NAME = "Sign Language Detection"

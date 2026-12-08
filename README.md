# Sign Language Detection (BISINDO)

Deteksi huruf BISINDO A–Z dengan YOLOv8, ditambah:

- **kontainer huruf → kata** (buffer teks, spasi otomatis, backspace, hapus kata),
- **koreksi ejaan & autocomplete** Bahasa Indonesia,
- **evaluasi model** per kelas (Precision, Recall, F1, mAP50, mAP50-95),
- **mode kuis** untuk mengukur akurasi end-to-end,
- **ekspresi wajah** untuk grammar sederhana: tanya, negasi, penegasan.

> Model yang dipakai adalah `best.pt` **terbaru** di `runs/detect/*/weights/`
> (saat ini `train-2`, 26 huruf A–Z). Dataset latih/val ada di
> `/home/adikyo/RTI/bisindo`. Kalau nanti training ulang, aplikasi otomatis
> memakai model terbaru.

---

## Struktur proyek

```
Sign-Language-Detection/
├── app.py                  # menu utama
├── evaluate.py             # CLI evaluasi model
├── config.py               # path & parameter
├── data.yaml               # dataset 26 huruf (path Linux)
├── signlang/
│   ├── detector.py         # wrapper YOLO
│   ├── buffer.py           # konfirmasi huruf + buffer teks
│   ├── words.py            # koreksi ejaan + autocomplete
│   ├── face.py             # ekspresi wajah (MediaPipe)
│   ├── metrics.py          # evaluasi, logger, kuis
│   └── ui.py               # HUD OpenCV
├── models/
│   ├── id_frequency_50k.txt    # kamus Bahasa Indonesia
│   └── face_landmarker.task    # model wajah (diunduh otomatis)
├── reports/                # hasil evaluasi, prediksi, kuis
├── transcripts/            # transcript sesi + CSV huruf
└── runs/detect/train-2/    # model hasil training
```

---

## Instalasi

```bash
cd /home/adikyo/RTI/Sign-Language-Detection
source myenv/bin/activate        # atau: ./myenv/bin/python ...
pip install -r requirements.txt
```

Dependensi utama: `ultralytics`, `opencv-python`, `mediapipe`, `pyspellchecker`,
`pandas`, `numpy`.

Model wajah (`models/face_landmarker.task`) akan diunduh otomatis saat pertama
kali `app.py` dijalankan. Kalau tidak ada internet, fitur wajah otomatis
dinonaktifkan dan sisa aplikasi tetap berjalan.

---

## Menjalankan

```bash
python app.py
```

Menu:

```
1. Train model
2. Test webcam (buffer + HUD + wajah)
3. Test image
4. Evaluasi model (akurasi per kelas)
5. Tes interaktif (kuis)
6. Lihat laporan sesi
7. Exit
```

### Kontrol webcam

| Tombol | Fungsi |
|---|---|
| `Q` / `ESC` | Keluar (transcript otomatis disimpan) |
| `Backspace` | Hapus huruf terakhir |
| `C` | Hapus semua teks |
| `Space` | Tutup kata + spasi |
| `Enter` | Koreksi ejaan lalu tutup kata |
| `S` | Simpan transcript sekarang |

Huruf otomatis masuk ke buffer setelah stabil **8 dari 10 frame** dengan
confidence rata-rata ≥ 0.6. Ada cooldown 1.2 detik, dan huruf yang sama harus
dilepas dulu sebelum bisa diulang.

Spasi otomatis ditambahkan setelah **2 detik tanpa tangan**.

---

## Evaluasi model

Dari menu `4`, atau langsung:

```bash
python evaluate.py
python evaluate.py --weights runs/detect/train-2/weights/best.pt \
                   --data /home/adikyo/RTI/bisindo/bisindo.yaml
```

Hasil disimpan di `reports/eval_<timestamp>/`:

- `metrics.json` — ringkasan overall + per kelas,
- `per_class.csv` — tabel per kelas,
- `confusion_matrix.png`, `BoxPR_curve.png`, dll.

Contoh hasil terakhir pada 1.963 gambar val:

| Metrik | Nilai |
|---|---|
| Precision | 0.9958 |
| Recall | 0.9954 |
| mAP50 | 0.9996 |
| mAP50-95 | 0.9216 |
| Macro F1 | 0.9955 |

Angka ini tinggi karena data val masih satu distribusi dengan data latih
(banyak augmentasi). Gunakan **mode kuis** untuk mengukur performa nyata di
depan kamera.

---

## Mode kuis

Menu `5` meminta jumlah percobaan (default 20). Aplikasi menampilkan target
huruf acak; peragakan huruf tersebut. Sistem mencatat:

- target vs prediksi,
- benar/salah,
- confidence,
- waktu konfirmasi.

Setelah selesai, ringkasan disimpan di `reports/quiz_<timestamp>/`
(`summary.json` + `trials.csv`).

---

## Kata dari ejaan

Contoh: peragakan `M-A-K-A-N`, lalu tekan `Enter`. Kata akan dikoreksi dengan
kamus 50k Bahasa Indonesia (Levenshtein ≤ 2) dan ditutup dengan spasi. Saran
kata muncul di HUD berdasarkan awalan yang sudah diketik.

Ini adalah **penyusunan kata dari huruf**, bukan pengenalan isyarat kata
BISINDO. Pengenalan kata isyarat (yang punya gerakan) membutuhkan dataset dan
model sequence terpisah — lihat bagian *Pengembangan lanjutan*.

---

## Ekspresi wajah

MediaPipe Face Landmarker memberi 52 blendshape + pose kepala. Aturan awal:

| Ekspresi | Sinyal | Efek saat kata ditutup |
|---|---|---|
| TANYA | alis terangkat | tambah `?` |
| NEGASI | geleng kepala + mulut turun | prefix `TIDAK ` |
| TEGAS | mulut terbuka + alis turun | tambah `!` |
| NETRAL | — | tidak ada |

Penanda diterapkan saat `Enter`, `Space`, atau spasi otomatis — bukan tiap
frame — supaya teks stabil.

---

## Catatan model & dataset

- Model: YOLOv8n, 26 kelas A–Z, input 640, dilatih di
  `/home/adikyo/RTI/bisindo`.
- `data.yaml` sudah diarahkan ke dataset Linux tersebut.
- `fliplr=0.5` pada training huruf bisa merugikan huruf asimetris (mis. J, Z).
  Kalau ingin meningkatkan akurasi, latih ulang tanpa flip horizontal atau
  dengan augmentasi yang lebih selektif.
- Untuk kata isyarat: kumpulkan 20–30 kata umum, 30–50 sampel/kata/penyanyi,
  minimal 3 penyanyi, lalu latih model sequence (LSTM/GRU/TCN) dari landmark
  MediaPipe. Simpan landmark, bukan video.

---

## Backup & restore

Backup sebelum perubahan ini ada di:

```
/home/adikyo/RTI/Sign-Language-Detection_backup_20261129_221125
```

Isinya: kode lama, `best.pt`, `pip-freeze.txt`, arsip kode, dan git bundle.
Instruksi lengkap ada di `RESTORE.md` di folder tersebut.

Restore cepat:

```bash
cp -a /home/adikyo/RTI/Sign-Language-Detection_backup_20261129_221125/code/. .
```

Atau lewat git:

```bash
git reset --hard backup-before-changes-20261129_221125
```

---

## Troubleshooting

- **`Model tidak ditemukan`** — cek `config.WEIGHTS`; pastikan ada
  `runs/detect/<run>/weights/best.pt`. Aplikasi otomatis memilih yang terbaru.
- **Kamera tidak terbuka** — ganti `config.CAMERA_INDEX` (0/1) atau cek izin
  kamera.
- **FPS rendah** — turunkan `FACE_EVERY_N_FRAMES` menjadi 3–4, atau matikan
  wajah dengan menghapus/rename `models/face_landmarker.task`.
- **Koreksi ejaan salah** — kamus bersifat konservatif; untuk nama diri,
  tekan `Enter` tanpa mengandalkan koreksi, atau hapus
  `models/id_frequency_50k.txt` untuk menonaktifkan.
- **Ekspresi wajah terlalu sensitif** — naikkan threshold `brow_up` (TANYA)
  atau `jaw_open` (TEGAS) di `signlang/face.py` bagian `_classify`.
- **Ada log `W0000 ... face_landmarker`** — itu log internal MediaPipe/TFLite,
  bukan error; aplikasi tetap berjalan normal.
# RTI-Bisindo-SLR
# RTI-Bisindo-SLR
# RTI-Bisindo-SLR
# RTI-Bisindo-SLR
# RTI-Bisindo-SLR
# RTI-Bisindo-SLR

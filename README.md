# 🎓 FaceAttend V2

> Sistem absensi kelas otomatis berbasis **multi-face recognition**, **hand gesture trigger (High-Five)**, **low-light enhancement (Zero-DCE++)**, dan **passive face anti-spoofing (MobileNetV3)** untuk skenario ruang kelas nyata.

![Frontend](https://img.shields.io/badge/Frontend-React_19_+_MediaPipe_Hands-61DAFB?logo=react)
![Backend](https://img.shields.io/badge/Backend-FastAPI_+_ONNX_Runtime-009688?logo=fastapi)
![Database](https://img.shields.io/badge/Database-SQLite_/_Supabase_PostgreSQL-3ECF8E?logo=postgresql)
![AI](https://img.shields.io/badge/CV-Buffalo__S_|_EdgeFace--XS_|_GhostFaceNetV2-FF6F00?logo=onnx)

---

## ✨ Peningkatan Utama FaceAttend V2 (vs V1)

Berdasarkan proposal penelitian **"Comparability of Face Anti-Spoofing Performance in Real Case Scenario" (Kelompok 12, BINUS University)**:

| Komponen | FaceAttend V1 | FaceAttend V2 |
|---|---|---|
| **Trigger Capture** | Smile (MediaPipe FaceMesh) | **High-Five (MediaPipe Hands)** + pembanding **Thumbs-Up** & **Smile** (21 landmarks, wrist/scale normalization, `conf >= 0.8`, 5 frame berturut-turut, cooldown 3 dtk) |
| **Capture Strategy** | 1 screenshot tunggal | **720p @ 30fps** + **Sharpest of 3 Frames** (Laplacian variance) |
| **Group Capture** | 1 wajah per request (`best_face`) | **Multi-face detection & batch attendance** (mendukung 5+ mahasiswa sekaligus dalam 1 frame) |
| **Low-Light Handling** | Tidak ada | **Low-Light Check + Zero-DCE++** (~10.5K parameter, mode `auto | on | off`) |
| **Face Anti-Spoofing** | Tidak ada | **Passive MobileNetV3 (`anti-spoof-mn3`)** menolak serangan *print* & *screen replay* sebelum FR |
| **Face Recognition** | Hanya `Buffalo_S` | **3 Model Ringan (Single-Shot Enrolment):** `Buffalo_S` (baseline), `EdgeFace-XS` (1.77M), `GhostFaceNetV2` |
| **Evaluasi & Telemetry** | Test sederhana | Mode Eksperimen **E1–E3**, export CSV (`/api/experiments/export.csv`), dan suite statistik (`ml_model/evaluate_v2.py`: APCER/BPCER/ACER, Paired t-test, RM-ANOVA, Wilcoxon/Friedman) |

---

## 🏗 Arsitektur Pipeline V2

```
React Web Client (720p @ 30fps)
 └── MediaPipe Hands (High-Five / Thumbs-Up) / FaceMesh (Smile)
      └── Sharpest-of-3 Frame Selection (Laplacian Variance)
           │  HTTP POST /api/face/recognize (JWT)
           ▼
FastAPI Backend (ONNX Runtime CPU)
 ├── 1. Low-Light Check + Zero-DCE++ (zero_dce_pp.onnx, ~10.5K params)
 ├── 2. Multi-Face Detection + 112×112 5-pt Alignment (SCRFD)
 ├── 3. Passive Face Anti-Spoofing per wajah (anti-spoof-mn3.onnx)
 ├── 4. Lightweight Face Embedding (Buffalo_S | EdgeFace-XS | GhostFaceNetV2)
 └── 5. Greedy 1-to-1 Cosine Matching → Batch Attendance + ExperimentLog (SQLite / Supabase)
```

---

## 🚀 Cara Menjalankan

### 1. Setup Backend & Download Model ONNX

```bash
cd backend
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # Mac/Linux

pip install -r requirements.txt
cp .env.example .env             # Default sudah menggunakan SQLite lokal (face_attend.db)
```

Unduh seluruh bobot pretrained ONNX (**EdgeFace-XS**, **GhostFaceNet**, **MobileNetV3 Anti-Spoofing**, dan ekspor otomatis **Zero-DCE++** dari `Epoch99.pth`):

```bash
python ..\ml_model\download_models.py
```

Isi data demo awal (Admin, Dosen, 3 Mahasiswa, Mata Kuliah, Jadwal):

```bash
python scripts/seed_demo.py
# Admin     : admin@faceattend.com  / admin123
# Dosen     : dosen@faceattend.com  / dosen123
# Mahasiswa : radith@faceattend.com / mahasiswa123
```

Jalankan server backend:

```bash
uvicorn app.main:app --reload --port 8000
```

### 2. Setup Frontend

```bash
cd frontend
npm install
npm run dev
# Buka http://localhost:5173
```

### 3. Menggunakan Supabase (Opsional)

Edit `backend/.env` dan ganti `DATABASE_URL` dari SQLite ke connection string PostgreSQL Supabase Anda (port `6543` Transaction pooler). Skema V2 akan otomatis terbuat saat backend dijalankan.

---

## 📊 Evaluasi Eksperimen & Uji Statistik (RQ1–RQ4)

1. Aktifkan **Mode Eksperimen (E1–E3)** di halaman **Dosen → Sesi Absensi Kelas** untuk mencatat trial trigger, latency backend, low-light, dan anti-spoofing, lalu klik **Export CSV**.
2. Jalankan analisa statistik atau benchmark CPU lokal:

```bash
# Benchmark latency CPU lokal (Zero-DCE++, MobileNetV3 FAS, Buffalo_S, EdgeFace-XS, GhostFaceNetV2)
python ml_model/evaluate_v2.py --benchmark-local --runs 15

# Analisa hasil CSV eksperimen (Mean, SD, 95% CI, APCER/BPCER/ACER, Paired t-test, RM-ANOVA/Friedman)
python ml_model/evaluate_v2.py --csv faceattend_v2_experiments.csv
```

---

## 🧪 Testing

```bash
cd backend
pytest -v
```

---

## 📄 Lisensi

MIT License — dikembangkan untuk keperluan akademik & penelitian (Kelompok 12, BINUS University).

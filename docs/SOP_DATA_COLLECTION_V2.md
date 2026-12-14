# SOP Pengambilan Data Kelas & Checklist Alat — FaceAttend V2

**Penelitian:** *Comparability of Face Anti-Spoofing Performance in Real Case Scenario*  
**Tim:** Kelompok 12 — School of Computer Science, BINUS University  
**Target Sampel:** `N = 30` relawan mahasiswa (6 grup `G01–G06`, masing-masing 5 peserta `P01–P30`)

---

## 1. Checklist Alat & Kesiapan Sistem (Pra-Sesi)

Pastikan seluruh item berikut sudah tercentang **minimal 30 menit sebelum sesi kelas dimulai**:

- [ ] **Laptop Operator** dengan FaceAttend V2 aktif (`uvicorn app.main:app --port 8000` + `npm run dev` di `http://localhost:5173`)
- [ ] **Bobot Model ONNX lengkap** di `ml_model/weights/` (verifikasi via `python ml_model/download_models.py` dan `GET /api/face/models`)
- [ ] **Database aktif** (Supabase PostgreSQL atau SQLite lokal + backup rutin)
- [ ] **Webcam 720p @ 30fps** (terpasang stabil pada tripod / meja dosen jarak ±1,5–2,5 meter dari bangku grup, tinggi sejajar dada/wajah)
- [ ] **Digital Lux Meter** (atau aplikasi lux meter terkalibrasi) untuk mengukur intensitas cahaya tepat di kursi peserta
- [ ] **30 Lembar Form Informed Consent** ([INFORMED_CONSENT_FORM_V2.md](./INFORMED_CONSENT_FORM_V2.md)) + pulpen
- [ ] **Media Serangan Print (E3):** Foto wajah masing-masing relawan dicetak warna pada kertas **A4** (resolusi jelas, tanpa lipatan berlebih)
- [ ] **Media Serangan Screen Replay (E3):** Smartphone/tablet layar penuh (brightness 75–100%, auto-lock mati) berisi foto/video pendek wajah tiap relawan
- [ ] **Kontrol Pencahayaan Ruang Kelas:**
  - Kondisi **Normal:** lampu kelas menyala penuh (`> 200 lux` di kursi peserta)
  - Kondisi **Dim:** lampu utama dimatikan / tirai ditutup (`< 50 lux` di kursi peserta)

---

## 2. Pembagian Peran Tim di Lapangan

| Peran | Tugas Utama Selama Sesi |
|---|---|
| **Operator Sistem (Member 1)** | Mengoperasikan laptop FaceAttend V2 (Mode Eksperimen aktif), mengatur `Group ID`, `Participant ID`, `Trial #`, menekan **Mulai Cue Timer E1**, **Uji Non-Trigger FTR**, **Catat Lux**, dan memverifikasi export CSV tiap selesai 1 grup. |
| **Koordinator Peserta & Lux Meter (Member 2)** | Membagikan & mengumpulkan *Informed Consent*, memetakan kode anonim `P01–P30` & `G01–G06`, mengukur lux meter sebelum setiap kondisi cahaya, dan memberi aba-aba gestur ke 5 peserta. |
| **Operator Serangan Spoofing (Member 3)** | Menyiapkan foto **Print A4** dan **HP Screen Replay** untuk tiap peserta pada Eksperimen E3 (10 kali print + 10 kali replay per kondisi cahaya), menjaga variasi jarak & sudut wajar (±30–60 cm dari kamera). |

---

## 3. Aturan Anonimisasi & Struktur Data

- Setiap peserta diberi kode anonim **`P01` s.d. `P30`**, dikelompokkan ke **`G01` s.d. `G06`**:
  - `G01`: `P01–P05` | `G02`: `P06–P10` | `G03`: `P11–P15`
  - `G04`: `P16–P20` | `G05`: `P21–P25` | `G06`: `P26–P30`
- Tabel pemetaan Nama/NIM ↔ `P01–P30` disimpan **terpisah secara offline** (tidak di-commit ke GitHub).
- Semua file log yang diunduh dari tombol **Export Log** di halaman Dosen disimpan dalam folder `data/raw/`:
  - `e1_triggers.csv`
  - `e2_recognition.csv`
  - `e3_antispoofing.csv`
  - `lux_log.csv`
  - `faceattend_v2_experiments.json`

---

## 4. Prosedur Eksekusi per Grup (Ulangi untuk `G01`–`G06`)

### Tahap A — Informed Consent & Single-Shot Enrolment (±5 menit/grup)
1. Jelaskan tujuan penelitian dan minta 5 relawan menandatangani [INFORMED_CONSENT_FORM_V2.md](./INFORMED_CONSENT_FORM_V2.md).
2. Ambil **1 foto frontal** tiap relawan di pencahayaan **Normal (`> 200 lux`)**, ekspresi netral, tanpa masker/kacamata gelap.
3. Login **Admin** → **Data Mahasiswa** → tambahkan akun `P01`–`P05`, *enroll* ke mata kuliah uji, lalu upload **1 foto frontal** masing-masing (pastikan badge menunjukkan **`3/3 Model`**).

### Tahap B — Pengukuran Pencahayaan & Catat Lux
1. Ukur pencahayaan di kursi peserta menggunakan lux meter.
2. Buka halaman **Dosen → Absensi** → buka sesi → aktifkan **Mode Eksperimen (E1–E3)** → pilih `Group ID` (`G01`), pilih `Normal (>200)` atau `Dim (<50)`, ketik angka lux → klik **💡 Catat Lux**.

### Tahap C — Eksperimen E1: Benchmark Trigger (Per Kondisi Cahaya)
Target total seluruh studi: **`3 trigger × 2 cahaya × 20 trial × 6 grup = 720 trigger trials`** + **`240 non-trigger trials`** (20 non-trigger per kondisi cahaya per grup, dibagi merata atau diuji per trigger).

1. Set **Eksperimen = `E1 — Trigger`**, `Participant ID = G01_ALL`, `Trial # = 1`.
2. Ulangi untuk masing-masing trigger: **`High-Five (V2)`**, **`Thumbs-Up (Uji E1)`**, dan **`Smile (V1)`**:
   - **20 Trigger Trials:** Operator klik **▶ Mulai Cue Timer E1** lalu beri aba-aba *"Mulai!"* → peserta melakukan gestur hingga sistem capture otomatis → `R_time (ms)` tercatat & `Trial #` naik otomatis. Tunggu cooldown 3 detik sebelum trial berikutnya.
   - **Non-Trigger Trials (FTR):** Klik **🔴 Uji Non-Trigger FTR** → minta 5 peserta berbicara santai, tertawa, atau melambai seperti kuliah biasa selama 10 detik per trial (ulangi sesuai kuota non-trigger) → sistem **otomatis menghitung setiap *false trigger*** tanpa mencatat absensi → klik **⏹ Stop FTR** untuk menyimpan trial.

### Tahap D — Eksperimen E2: Recognition 3 Model & Low-Light (Per Kondisi Cahaya)
Target total: **`120 tangkapan High-Five per cahaya × 5 wajah = 600 face instances/cahaya`** (1.200 total; pada kondisi Dim dijalankan dengan Zero-DCE++ **OFF** dan **ON** → 5.400 model runs).

1. Set **Eksperimen = `E2 — FR & Low-Light`**, **Trigger = `High-Five (V2)`**, `Participant ID = G01_ALL`, `Ground Truth = P01,P02,P03,P04,P05`.
2. **Kondisi Normal (`> 200 lux`):** Set **Zero-DCE++ = `Off`**, lakukan **20 tangkapan High-Five** (sistem otomatis menjalankan `Buffalo_S`, `EdgeFace-XS`, dan `GhostFaceNetV2` sekaligus dan mencatat 3 baris terpisah ke `e2_recognition.csv`).
3. **Kondisi Dim (`< 50 lux`):**
   - Ukur & catat lux (`< 50 lux`).
   - Set **Zero-DCE++ = `Off`** → lakukan **20 tangkapan High-Five**.
   - Set **Zero-DCE++ = `On`** → lakukan **20 tangkapan High-Five**.

### Tahap E — Eksperimen E3: Face Anti-Spoofing (Per Peserta, Per Kondisi Cahaya)
Target total: **10 print A4 + 10 screen replay + 20 bona fide per peserta per cahaya** (`600 attack + 600 bona fide per cahaya = 2.400 total`).

1. Set **Eksperimen = `E3 — Anti-Spoofing`**, **Anti-Spoofing = `Aktif`**, masukkan `Participant ID = P01` (ganti satu per satu `P01`–`P05`).
2. **Bona Fide (20 kali/peserta/cahaya):** Set `Attack / Tipe = Bona Fide (Asli)` → peserta menghadap kamera, lakukan capture (High-Five atau Manual).
3. **Print Attack (10 kali/peserta/cahaya):** Set `Attack / Tipe = Print A4 (Spoof)` → operator serangan menghadapkan cetakan A4 wajah `P01` ke kamera (variasi jarak & sedikit kemiringan).
4. **Screen Replay Attack (10 kali/peserta/cahaya):** Set `Attack / Tipe = Screen Replay (Spoof)` → operator serangan menghadapkan layar HP berisi foto/video `P01` ke kamera.
5. Ulangi langkah 2–4 pada kondisi **Dim (`< 50 lux`)**.

---

## 5. Backup & Verifikasi Akhir Sesi (Wajib Sebelum Bubar)

Setelah tiap grup selesai:
1. Klik seluruh tombol export di Panel Eksperimen:
   - `e1_triggers.csv`
   - `e2_recognition.csv`
   - `e3_antispoofing.csv`
   - `lux_log.csv`
   - `faceattend_v2_experiments.json`
2. Cek jumlah baris tiap CSV sesuai target (tidak ada kolom `group_id`, `participant_id`, atau `lux_value` yang kosong).
3. Salin backup ke Google Drive tim sebelum pindah ke grup berikutnya.

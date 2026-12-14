# Plan & Simulasi Pengujian Lapangan — 3 Grup (`N = 15`, `G01–G03`)

**Target Sampel:** 15 mahasiswa BINUS (`P01–P15`), dibagi menjadi **3 grup × 5 orang**:
- **Grup 1 (`G01`):** `P01, P02, P03, P04, P05`
- **Grup 2 (`G02`):** `P06, P07, P08, P09, P10`
- **Grup 3 (`G03`):** `P11, P12, P13, P14, P15`

**Total Estimasi Waktu:**
- Sesi bersama relawan: **±15–20 menit per grup** (±55 menit untuk 3 grup)
- Sesi serangan Print A4 & Screen Replay (tim sendiri tanpa relawan): **±30–40 menit**

---

## 0. Persiapan H-1 & Pra-Sesi (30 Menit Sebelum Mulai)

1. **Siapkan Ruangan & Posisi Kamera:**
   - Pasang webcam 720p@30fps di meja depan/tripod jarak **1,5–2,0 m** dari 5 kursi yang berjejer rapi (pastikan semua 5 wajah masuk frame jelas).
   - Cek **2 kondisi lampu**:
     - **Normal:** lampu penuh (`> 200 lux` di kursi peserta).
     - **Dim:** lampu utama mati / gorden tutup (`< 50 lux` di kursi peserta).
2. **Siapkan Aplikasi FaceAttend V2:**
   - Jalankan backend (`uvicorn app.main:app --port 8000`) & frontend (`http://localhost:5173`).
   - Pastikan akun Admin (`admin@faceattend.com`) & Dosen (`dosen@faceattend.com`) sudah bisa login.
   - Siapkan 15 lembar [INFORMED_CONSENT_FORM_V2.md](./INFORMED_CONSENT_FORM_V2.md) + pulpen + lux meter + HP untuk screen replay.
3. **Pembagian Peran 3 Anggota Tim:**
   - **Operator Laptop (Member 1):** Mengatur panel Mode Eksperimen (`Group ID`, `Participant ID`, `Trial #`, tombol Cue Timer, FTR, Lux, Export CSV).
   - **Pengarah Peserta & Lux Meter (Member 2):** Membagi form consent, mengatur duduk 5 peserta, mengukur lux meter, dan memberi aba-aba *"Mulai!"*.
   - **Operator Foto & Spoofing (Member 3):** Memotret 1 foto enrolmen tiap relawan (lalu kirim ke laptop & cetak A4 + simpan ke HP untuk Sesi 4 nanti).

---

## 1. Counterbalancing Urutan Trigger (Biar Bebas Bias Kelelahan!)

Agar urutan tidak memengaruhi kecepatan (*order effect*), putar urutan trigger E1 antar grup:
- **`G01`:** `Smile` → `Thumbs-Up` → `High-Five`
- **`G02`:** `Thumbs-Up` → `High-Five` → `Smile`
- **`G03`:** `High-Five` → `Smile` → `Thumbs-Up`

---

## 2. Simulasi Menit-per-Menit untuk 1 Grup (Contoh: `G01` = `P01–P05`)

> **Tips Penting:** Ulangi alur 18 menit ini persis untuk **`G02` (`P06–P10`)** dan **`G03` (`P11–P15`)**.

### ⏱ Menit 00–04 | Consent & Single-Shot Enrolment (1 Foto/Orang)
1. Kelima relawan menandatangani Informed Consent dan diberi kode **`P01–P05`**.
2. Member 3 memotret **1 foto wajah frontal** tiap relawan di cahaya Normal (`>200 lux`, ekspresi netral).
3. Member 1 login **Admin → Data Mahasiswa**: tambah `P01–P05`, *enroll* ke mata kuliah uji, lalu upload **1 foto** masing-masing (pastikan muncul badge **`3/3 Model`**).
4. Member 3 menyimpan 5 foto tersebut ke folder cetak A4 & galeri HP (untuk Sesi Serangan nanti).

### ⏱ Menit 04–11 | Blok Cahaya **NORMAL (`> 200 lux`)**
Login **Dosen → Sesi Kelas** → pilih jadwal → **Buka Sesi Absensi** → aktifkan **Mode Eksperimen**.

1. **Catat Lux Normal (±20 dtk):**
   - Ukur lux di kursi tengah (misal `245 lux`).
   - Pilih `Group ID = G01`, `Cahaya = Normal (>200)`, ketik `245` → klik **`💡 Catat Lux`**.

2. **Uji E1 — Trigger di Cahaya Normal (±4 menit):**
   - Set: `Eksperimen = E1 — Trigger`, `Group ID = G01`, `Participant ID = G01_ALL`, `Trial # = 1`.
   - Untuk tiap trigger (`Smile`, `Thumbs-Up`, `High-Five`):
     - **20× Trigger Trials:** Klik **`▶ Mulai Cue Timer E1`** → Member 2 teriak *"Mulai!"* → peserta lakukan gestur (bergiliran siapa yang angkat tangan tiap 4× agar semua 5 peserta ikut!) → capture otomatis & tunggu cooldown 3 detik.
     - **Non-Trigger FTR (20 trial dibagi 3 trigger ≈ 7× per trigger):** Klik **`🔴 Uji Non-Trigger FTR`** → 5 peserta ngobrol/ketawa/melambai santai selama 5–10 detik → klik **`⏹ Stop FTR`**. *(Sistem otomatis menghitung setiap salah picu!)*

3. **Uji E2 + Bona Fide E3 di Cahaya Normal (±2,5 menit):**
   - Set: `Eksperimen = E2 — FR & Low-Light`, `Trigger = High-Five (V2)`, `Zero-DCE++ = Off`, `Anti-Spoofing = Aktif`, `Participant ID = G01_ALL`, `Ground Truth = P01,P02,P03,P04,P05`, `Trial # = 1`.
   - Lakukan **20× High-Five** dengan 5 peserta menghadap kamera (sedikit variasi ekspresi/posisi kepala wajar tiap capture).
   - **Hasil otomatis:** 20 capture × 5 wajah = **100 face instances** × 3 model (`Buffalo_S`, `EdgeFace-XS`, `GhostFaceNetV2`) langsung masuk `e2_recognition.csv` (60 baris berpasangan) + skor liveness *bona fide* ikut terekam!
   - *(Opsional jika ingin `e3_antispoofing.csv` terpisah rapi per peserta: lakukan 1× sesi cepat per peserta `P01–P05` set `Eksperimen = E3 — Anti-Spoofing`, `Attack = Bona Fide (Asli)`, 20× klik **Capture Manual** cepat ~1 menit per orang — atau ambil langsung 20 bona fide per orang dari frame normal!)*

### ⏱ Menit 11–18 | Blok Cahaya **DIM (`< 50 lux`)**
Matikan lampu kelas / tutup tirai sampai lux meter di kursi menunjukkan **`< 50 lux`** (misal `30–40 lux`).

1. **Catat Lux Dim (±20 dtk):**
   - Pilih `Cahaya = Dim (<50)`, ketik angka lux (misal `35`) → klik **`💡 Catat Lux`**.

2. **Uji E1 — Trigger di Cahaya Dim (±3,5 menit):**
   - Persis sama seperti di Normal: 20× trigger + non-trigger FTR untuk `Smile`, `Thumbs-Up`, dan `High-Five`.

3. **Uji E2 — Recognition & Zero-DCE++ (`OFF` vs `ON`) di Cahaya Dim (±3 menit):**
   - Set `Eksperimen = E2 — FR & Low-Light`, `Trigger = High-Five (V2)`, `Ground Truth = P01,P02,P03,P04,P05`:
     - **Zero-DCE++ = `Off`:** lakukan **20× High-Five** (tercatat 60 baris untuk 3 model).
     - **Zero-DCE++ = `On`:** lakukan **20× High-Five** (tercatat 60 baris untuk 3 model).

### ⏱ Menit 18 | Selesai Sesi Relawan `G01` & Backup!
- Ucapkan terima kasih — **relawan `G01` boleh pulang!**
- Operator langsung klik tombol **`Export Log:`** (`e1_triggers.csv`, `e2_recognition.csv`, `e3_antispoofing.csv`, `lux_log.csv`, `JSON Lengkap`) dan simpan ke folder `backup_G01/`.
- Lanjutkan ke **`G02` (`P06–P10`)**, lalu **`G03` (`P11–P15`)** dengan alur identik!

---

## 3. Sesi Khusus Tim (Tanpa Relawan): Pengujian E3 Serangan Print & Screen Replay (±35 Menit)

Setelah seluruh 15 relawan pulang, cetak warna 15 foto enrolmen pada **kertas A4** dan masukkan ke **galeri HP** (brightness 85–100%).

### Di Cahaya **NORMAL (`> 200 lux`)** lalu ulangi di **DIM (`< 50 lux`)**:
1. Set: `Eksperimen = E3 — Anti-Spoofing`, `Anti-Spoofing = Aktif`, `Zero-DCE++ = Off` (atau `Auto` sesuai protokol), `Trigger = Manual`.
2. Untuk setiap peserta **`P01` s.d. `P15`** satu per satu:
   - Masukkan `Group ID` sesuai grupnya (`G01`/`G02`/`G03`) dan `Participant ID = P01`, `Trial # = 1`.
   - **10× Print A4 Attack:** Set `Attack / Tipe = Print A4 (Spoof)` → Member 3 hadapkan cetakan A4 wajah `P01` ke webcam (variasi jarak 30–50 cm & sedikit miring) → Member 1 klik **Capture Manual** 10×.
   - **10× Screen Replay Attack:** Set `Attack / Tipe = Screen Replay (Spoof)` → Member 3 hadapkan layar HP full-screen foto/video `P01` ke webcam → Member 1 klik **Capture Manual** 10×.
   - *(Jika bona fide belum dipisah ke `e3_antispoofing.csv` pada tahap sebelumnya, pastikan 20 bona fide/peserta/cahaya sudah tercatat di `e3_antispoofing.csv`!)*
3. Export final seluruh 4 file CSV + 1 JSON lengkap!

---

## 4. Checklist Verifikasi Jumlah Baris CSV Final (`N = 15`, 3 Grup)

Sebelum tutup laptop, pastikan jumlah baris data di 4 file CSV Anda cocok dengan tabel ini:

| File CSV | Rincian Pengambilan (`N = 15`, 3 Grup) | Target Jumlah Baris |
|---|---|---|
| **`lux_log.csv`** | 3 grup × 2 kondisi cahaya (Normal & Dim) | **≥ 6 baris** |
| **`e1_triggers.csv`** | `(3 trigger × 2 cahaya × 20 trial × 3 grup)` + `(20 non-trigger × 2 cahaya × 3 grup)` | **360 + 120 = 480 baris** |
| **`e2_recognition.csv`** | `(20 Normal OFF + 20 Dim OFF + 20 Dim ON)` × 3 grup × 3 model (`Buffalo_S`, `EdgeFace-XS`, `GhostFaceNetV2`) | **540 baris capture** *(berisi 600 face instances / 2.700 evaluasi wajah!)* |
| **`e3_antispoofing.csv`** | `(20 Bona Fide + 10 Print + 10 Replay)` × 15 orang × 2 cahaya | **1.200 baris** *(600 attack + 600 bona fide)* |

---

## 5. Lanjut ke Fase 3 (Olah Statistik Otomatis)

Setelah 4 file CSV lengkap terkumpul, langsung jalankan analisis statistik di laptop:
```bash
python ml_model/evaluate_v2.py --csv faceattend_v2_experiments.csv
```
Semua metrik (Mean, SD, 95% CI, APCER Print vs Replay, BPCER, ACER, Paired t-test / Wilcoxon, RM-ANOVA / Friedman, dan Effect Size) akan langsung keluar siap dimasukkan ke **TABLE IV–VI** dan **Fig. 3–6** Bab 4!

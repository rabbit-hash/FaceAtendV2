# Alur Testing Step-by-Step — FaceAttend V2 (`N = 15`, 3 Kloter × 5 Orang)

Panduan operasional lapangan ini disusun agar tim tinggal mengikuti **langkah demi langkah persis sesuai tombol dan dropdown** di aplikasi FaceAttend V2 (`http://localhost:5173/dosen/attendance`), tanpa ada setting yang terlewat.

---

## Ringkasan Cepat Desain Pengujian

- **Total Sampel:** `N = 15` mahasiswa BINUS (`P01` s.d. `P15`), dibagi menjadi **3 kloter (grup) × 5 orang**:
  - **Kloter 1 (`G01`):** `P01, P02, P03, P04, P05`
  - **Kloter 2 (`G02`):** `P06, P07, P08, P09, P10`
  - **Kloter 3 (`G03`):** `P11, P12, P13, P14, P15`
- **Urutan Trigger E1 (Counterbalancing agar bebas bias kelelahan):**
  - **`G01`:** `Smile (V1)` → `Thumbs-Up (Uji E1)` → `High-Five (V2)`
  - **`G02`:** `Thumbs-Up (Uji E1)` → `High-Five (V2)` → `Smile (V1)`
  - **`G03`:** `High-Five (V2)` → `Smile (V1)` → `Thumbs-Up (Uji E1)`
- **Estimasi Waktu:**
  - Kloter relawan: **±15–20 menit per grup** (±55 menit untuk 3 grup)
  - Sesi serangan Print A4 & Layar HP (tim sendiri tanpa relawan): **±30–40 menit**

### Target Jumlah Tes & Baris CSV Final

| File CSV | Rincian Pengambilan (`N = 15`, 3 Grup) | Total Aksi Tes | Target Baris CSV |
|---|---|---|---|
| `lux_log.csv` | 3 grup × 2 cahaya (Normal & Dim) | 6× klik `Catat Lux` | **≥ 6 baris** |
| `e1_triggers.csv` | `(3 trigger × 20 gestur + 20 FTR)` × 2 cahaya × 3 grup | 360× gestur + 120× FTR | **480 baris** |
| `e2_recognition.csv` | `(20 Normal Off + 20 Dim Off + 20 Dim On)` × 3 grup *(otomatis 3 model/capture)* | 180× High-Five | **540 baris** *(900 wajah / 2.700 eval)* |
| `e3_antispoofing.csv` | `(20 Bona Fide + 10 Print + 10 Replay)` × 15 orang × 2 cahaya | 1.200× capture | **1.200 baris** *(600 asli + 600 spoof)* |

---

## Tahap 0 — Persiapan Sebelum Mulai (10 Menit)

### 0.1. Pembagian Tugas 3 Anggota Tim
1. **Member 1 (Operator Laptop):** Mengatur setting Panel Eksperimen (`Group ID`, `Participant ID`, `Trial #`, dropdown, tombol Cue Timer, FTR, Lux, Capture Manual, Export CSV).
2. **Member 2 (Pengarah Relawan & Lux Meter):** Membagi form consent, mengatur duduk 5 peserta, mengukur lux meter, memberi aba-aba *"Mulai!"*.
3. **Member 3 (Operator Foto & Spoofing):** Memotret 1 foto enrolmen per peserta, kirim ke laptop, cetak A4 warna, dan simpan ke galeri HP untuk Tahap 6.

### 0.2. Setup Ruangan & Server
1. Pastikan server lokal aktif:
   - Backend: `http://127.0.0.1:8000`
   - Frontend: `http://localhost:5173`
2. Akun login lokal:
   - **Admin:** `admin@faceattend.com` / `admin123` *(bisa akses menu Admin & Sesi Kelas sekaligus)*
   - **Dosen:** `dosen@faceattend.com` / `dosen123`
3. Posisikan webcam 720p di depan 5 kursi berjejer dengan jarak **1,5–2,0 meter** sehingga seluruh 5 wajah masuk frame dengan jelas.
4. Uji dua kondisi pencahayaan dengan Lux Meter di kursi tengah:
   - **Normal:** lampu kelas menyala penuh → **`> 200 lux`**
   - **Dim:** lampu utama dimatikan / tirai ditutup → **`< 50 lux`**
5. Siapkan 15 lembar [INFORMED_CONSENT_FORM_V2.md](./INFORMED_CONSENT_FORM_V2.md), pulpen, Lux Meter, dan HP/printer untuk Tahap 6.
6. *(Opsional tapi disarankan)* Jika sebelumnya ada log uji coba/dry-run di panel eksperimen, bersihkan dulu sebelum sesi resmi agar data CSV bersih 100%.

---

## Tahap 1 — Consent & Pendaftaran 5 Relawan Kloter (Menit 00–04)

> Contoh di bawah menggunakan **Kloter 1 (`G01`: `P01–P05`)**. Untuk Kloter 2 dan 3, ganti `G01` → `G02`/`G03` dan `P01–P05` → `P06–P10` / `P11–P15`.

1. **Consent & Kode Peserta:**
   - Kelima relawan menandatangani form Informed Consent dan diberi kode **`P01`**, **`P02`**, **`P03`**, **`P04`**, **`P05`**.
2. **Ambil 1 Foto Enrolmen per Orang:**
   - Member 3 memotret **1 foto wajah frontal** tiap relawan di cahaya Normal (`> 200 lux`), ekspresi netral, tanpa masker/kacamata gelap.
   - Kirim 5 foto ke laptop Operator, dan simpan salinannya di folder cetak A4 + galeri HP.
3. **Upload Foto Mahasiswa di Aplikasi:**
   - Buka menu **Mahasiswa** (`/admin/mahasiswa`).
   - Klik **Tambah Mahasiswa** (atau pilih mahasiswa yang sudah dibuat), isi Nama/NIM/Email, lalu **upload 1 foto** masing-masing.
   - Pastikan badge di daftar mahasiswa bertuliskan **`3/3 Model`** *(jika belum, klik tombol **`Re-index 3 Model`**)*.
4. **WAJIB — Daftarkan ke Mata Kuliah (KRS):**
   - Buka menu **Mata Kuliah** (`/admin/courses`).
   - Klik tombol **KRS / Peserta** pada mata kuliah **`COMP6047 — Computer Vision & Face Anti-Spoofing`**.
   - Pilih ke-5 mahasiswa (`P01–P05`) atau klik **Pilih Semua** → klik **Simpan / Tugaskan**.
   - *Catatan: Mahasiswa yang belum masuk KRS mata kuliah akan terbaca `Unknown` saat absensi!*

---

## Tahap 2 — Membuka Sesi Kelas & Panel Eksperimen

1. Buka menu **Sesi Kelas** (`http://localhost:5173/dosen/attendance`).
2. Di dropdown **Pilih Jadwal Kelas**, pilih:
   `Computer Vision & Face Anti-Spoofing - Senin 08:00:00-10:00:00 (A101)`.
3. Klik **`Buka Sesi Absensi`** → pastikan kamera 720p aktif dan ke-5 relawan terlihat di frame.
4. Klik tombol **`Mode Eksperimen (E1-E3)`** di kanan atas hingga berubah menjadi hijau (**`Mode Eksperimen Aktif`**) dan **Panel Eksperimen Workplan** terbuka.

---

## Tahap 3 — Pengujian Blok Cahaya NORMAL (`> 200 lux`) (Menit 04–11)

Pastikan lampu kelas menyala penuh (`> 200 lux`).

### Langkah 3.1 — Catat Lux Normal
1. Ukur intensitas cahaya di kursi tengah dengan Lux Meter (misal `250`).
2. Isi Panel Eksperimen:
   - `Group ID` = **`G01`**
   - `Cahaya & Lux Meter` = **`Normal (>200)`** | ketik **`250`** di kotak `Lux`
3. Klik **`💡 Catat Lux`**.

### Langkah 3.2 — Uji E1 (Trigger & Non-Trigger FTR) di Cahaya Normal
1. Atur Panel Eksperimen:
   - `Eksperimen` = **`E1 — Trigger`**
   - `Group ID` = **`G01`**
   - `Participant ID` = **`G01_ALL`**
   - `Trial #` = **`1`** *(otomatis bertambah setiap capture)*
   - `Zero-DCE++ (RQ3)` = **`Auto`**
   - `Anti-Spoofing` = **`Aktif`**
   - `Cahaya` = **`Normal (>200)`**
2. Lakukan secara berurutan sesuai counterbalancing grup (untuk `G01`: **`Smile (V1)`** → **`Thumbs-Up (Uji E1)`** → **`High-Five (V2)`**):
   - **A. 20× Trigger Trials (per trigger):**
     1. Pilih `Trigger Uji (E1)` sesuai giliran.
     2. Klik **`▶ Mulai Cue Timer E1`** → Member 2 langsung teriak *"Mulai!"*.
     3. Salah satu peserta melakukan gestur (bergiliran tiap 4× agar semua 5 peserta kebagian).
     4. Tunggu capture otomatis selesai + cooldown 3 detik.
     5. Ulangi hingga **20×** (total 3 trigger = **60× gestur**).
   - **B. Uji Non-Trigger FTR (total 20× di Normal, dibagi 3 trigger ≈ 7× / 7× / 6×):**
     1. Klik **`🔴 Uji Non-Trigger FTR`**.
     2. Ke-5 peserta ngobrol santai / ketawa / melambai wajar selama **5–10 detik** tanpa sengaja membuat pose trigger.
     3. Klik **`⏹ Stop FTR`** *(sistem otomatis mencatat apakah terjadi false trigger)*.
     4. Ulangi sesuai jatah tiap trigger.

### Langkah 3.3 — Uji E2 (Face Recognition 3 Model) di Cahaya Normal
1. Atur Panel Eksperimen:
   - `Eksperimen` = **`E2 — FR & Low-Light`**
   - `Group ID` = **`G01`**
   - `Participant ID` = **`G01_ALL`**
   - `Trial #` = **`1`**
   - `Ground Truth` = **`P01,P02,P03,P04,P05`**
   - `Trigger Uji (E1)` = **`High-Five (V2)`**
   - `Zero-DCE++ (RQ3)` = **`Off`** *(wajib `Off` untuk baseline Normal!)*
   - `Anti-Spoofing` = **`Aktif`**
   - `Cahaya` = **`Normal (>200)`**
2. Ke-5 peserta duduk menghadap kamera (sedikit variasi ekspresi/posisi kepala wajar tiap capture).
3. Lakukan **20× High-Five** (tunggu cooldown 3 detik antar capture).
   - *Otomatis tercatat **60 baris** di `e2_recognition.csv` karena 1× capture langsung dievaluasi oleh `Buffalo_S`, `EdgeFace-XS`, dan `GhostFaceNetV2` sekaligus!*

### Langkah 3.4 — Uji E3 Bona Fide (Wajah Asli) di Cahaya Normal
1. Atur Panel Eksperimen:
   - `Eksperimen` = **`E3 — Anti-Spoofing`**
   - `Group ID` = **`G01`**
   - `Attack / Tipe (E3)` = **`Bona Fide (Asli)`**
   - `Ground Truth` = **`bona_fide`**
   - `Trigger Uji (E1)` = **`Manual`**
   - `Zero-DCE++ (RQ3)` = **`Auto`**
   - `Anti-Spoofing` = **`Aktif`**
   - `Cahaya` = **`Normal (>200)`**
2. Panggil peserta **satu per satu** ke depan kamera (`P01`, lalu `P02`, `P03`, `P04`, `P05`):
   - Ubah `Participant ID` sesuai peserta (misal **`P01`**) dan reset `Trial #` = **`1`**.
   - Klik tombol hijau **`Capture Manual`** sebanyak **20×** (peserta sedikit mengangguk/menoleh tipis wajar antar klik; jeda ~1–2 detik per klik).
   - Total untuk 5 peserta = **100 klik** (±3–4 menit).

---

## Tahap 4 — Pengujian Blok Cahaya DIM (`< 50 lux`) (Menit 11–18)

Matikan lampu utama / tutup tirai sampai Lux Meter di kursi tengah menunjukkan **`< 50 lux`** (misal `30–40 lux`).

### Langkah 4.1 — Catat Lux Dim
1. Ukur lux di kursi tengah (misal `35`).
2. Ubah `Cahaya & Lux Meter` = **`Dim (<50)`**, ketik **`35`** di kotak `Lux`.
3. Klik **`💡 Catat Lux`**.

### Langkah 4.2 — Uji E1 (Trigger & FTR) di Cahaya Dim
1. Setting **persis sama dengan Langkah 3.2**, hanya pastikan:
   - `Cahaya` = **`Dim (<50)`**
   - `Trial #` = **`1`**
2. Ulangi **20× gestur + FTR** untuk ketiga trigger sesuai urutan grup (`Smile`, `Thumbs-Up`, `High-Five`).

### Langkah 4.3 — Uji E2 di Cahaya Dim dengan `Zero-DCE++ = Off` (Baseline Gelap)
1. Atur Panel Eksperimen:
   - `Eksperimen` = **`E2 — FR & Low-Light`**
   - `Group ID` = **`G01`**
   - `Participant ID` = **`G01_ALL`**
   - `Trial #` = **`1`**
   - `Ground Truth` = **`P01,P02,P03,P04,P05`**
   - `Trigger Uji (E1)` = **`High-Five (V2)`**
   - `Zero-DCE++ (RQ3)` = **`Off`** *(WAJIB `Off` dulu!)*
   - `Anti-Spoofing` = **`Aktif`**
   - `Cahaya` = **`Dim (<50)`**
2. Ke-5 peserta duduk menghadap kamera → lakukan **20× High-Five** (tercatat 60 baris berpasangan).

### Langkah 4.4 — Uji E2 di Cahaya Dim dengan `Zero-DCE++ = Selalu On` (Enhancement Aktif)
1. **Hanya ubah 2 field** dari Langkah 4.3:
   - `Zero-DCE++ (RQ3)` = **`Selalu On`** *(WAJIB `Selalu On`!)*
   - `Trial #` = **`1`**
2. Ke-5 peserta tetap duduk di posisi yang sama → lakukan **20× High-Five** (tercatat 60 baris berpasangan).

### Langkah 4.5 — Uji E3 Bona Fide (Wajah Asli) di Cahaya Dim
1. Setting **persis sama dengan Langkah 3.4**, hanya ubah `Cahaya` = **`Dim (<50)`**.
2. Panggil `P01` s.d. `P05` satu per satu → ubah `Participant ID` dan reset `Trial #` = **`1`** → klik **`Capture Manual`** **20× per orang**.

---

## Tahap 5 — Selesai Kloter, Backup CSV, & Lanjut ke `G02` dan `G03`

1. Ucapkan terima kasih — **kelima relawan `G01` sudah selesai dan boleh pulang!**
2. **WAJIB BACKUP SEGERA:** Di bagian bawah Panel Eksperimen (`EXPORT LOG:`), klik kelima tombol ini dan simpan ke folder `backup_G01/`:
   - `e1_triggers.csv`
   - `e2_recognition.csv`
   - `e3_antispoofing.csv`
   - `lux_log.csv`
   - `JSON Lengkap`
3. Lanjutkan **Kloter 2 (`G02`: `P06–P10`)** dengan mengulang **Tahap 1 s.d. Tahap 5** (ingat urutan trigger E1: `Thumbs-Up` → `High-Five` → `Smile`), lalu backup ke `backup_G02/`.
4. Lanjutkan **Kloter 3 (`G03`: `P11–P15`)** dengan mengulang **Tahap 1 s.d. Tahap 5** (urutan trigger E1: `High-Five` → `Smile` → `Thumbs-Up`), lalu backup ke `backup_G03/`.

---

## Tahap 6 — Sesi Serangan Print A4 & Screen Replay (Tim Sendiri Tanpa Relawan, ±35 Menit)

Setelah seluruh 15 relawan pulang:
- Cetak warna **15 foto enrolmen (`P01–P15`)** di kertas **A4** (1 wajah per lembar).
- Masukkan ke-15 foto tersebut ke **galeri HP** (atur brightness layar HP **85–100%**).

### Langkah 6.1 — Serangan di Cahaya NORMAL (`> 200 lux`)
1. Pastikan lampu ruangan penuh (`> 200 lux`).
2. Atur Panel Eksperimen:
   - `Eksperimen` = **`E3 — Anti-Spoofing`**
   - `Trigger Uji (E1)` = **`Manual`**
   - `Zero-DCE++ (RQ3)` = **`Auto`**
   - `Anti-Spoofing` = **`Aktif`**
   - `Cahaya` = **`Normal (>200)`**
3. Kerjakan berurutan untuk setiap peserta **`P01` s.d. `P15`**:
   - Set `Group ID` sesuai grupnya (`P01–P05` = `G01`, `P06–P10` = `G02`, `P11–P15` = `G03`).
   - Set `Participant ID` = **`P01`** (lalu `P02`, ..., `P15`).
   - **A. 10× Print A4 Attack:**
     - Set `Attack / Tipe (E3)` = **`Print A4 (Spoof)`**, `Ground Truth` = **`print`**, `Trial #` = **`1`**.
     - Member 3 hadapkan kertas A4 wajah peserta ke webcam (jarak 30–50 cm, sedikit variasi sudut/miring tipis).
     - Member 1 klik **`Capture Manual`** **10×**.
   - **B. 10× Screen Replay Attack:**
     - Set `Attack / Tipe (E3)` = **`Screen Replay (Spoof)`**, `Ground Truth` = **`replay`**, `Trial #` = **`1`**.
     - Member 3 hadapkan layar HP full-screen foto peserta ke webcam (jarak 25–45 cm, sedikit variasi sudut).
     - Member 1 klik **`Capture Manual`** **10×**.

### Langkah 6.2 — Serangan di Cahaya DIM (`< 50 lux`)
1. Matikan lampu / tutup tirai sampai `< 50 lux`.
2. Ubah `Cahaya` = **`Dim (<50)`**.
3. Ulangi persis **10× Print A4** + **10× Screen Replay** untuk seluruh `P01` s.d. `P15`.

---

## Tahap 7 — Export Final, Verifikasi Data & Troubleshooting Cepat

### 7.1. Export Final & Cek Jumlah Baris
Klik kelima tombol Export terakhir dan simpan di folder `data_final_N15/`:
- [ ] `lux_log.csv` → **≥ 6 baris**
- [ ] `e1_triggers.csv` → **480 baris** (360 trigger + 120 non-trigger FTR)
- [ ] `e2_recognition.csv` → **540 baris** (180 capture × 3 model)
- [ ] `e3_antispoofing.csv` → **1.200 baris** (600 bona fide + 300 print + 300 replay)
- [ ] `JSON Lengkap` tersimpan sebagai backup master

### 7.2. Troubleshooting Cepat di Lapangan
- **Wajah teman muncul `Unknown`:** Cek **Admin → Mata Kuliah → KRS `COMP6047`**, pastikan mahasiswa sudah di-assign ke kelas dan di menu **Mahasiswa** sudah berstatus **`3/3 Model`**.
- **Wajah asli kena `SPOOF` karena jendela terang di belakang (backlight):** Geser posisi kursi/webcam agar jendela tidak tepat di belakang kepala, atau pastikan `Zero-DCE++ = Auto` saat E1/E3.
- **Gestur `High-Five`/`Thumbs-Up` belum langsung kepicu:** Tahan pose tangan jelas menghadap kamera selama ~0,5 detik (5 frame berturut-turut) dan pastikan cooldown 3 detik sudah lewat.
- **Kalau terlanjur salah klik 1 trial:** Tidak masalah — tetap lanjutkan; saat olah statistik Fase 3, baris yang salah tinggal difilter berdasarkan timestamp / `trial_no`.

### 7.3. Ceklis Centang Lapangan (Siap Cetak)

| Tahap | `G01` (`P01–P05`) | `G02` (`P06–P10`) | `G03` (`P11–P15`) |
|---|---|---|---|
| Consent + 1 Foto Enrolmen (`3/3 Model`) + KRS | `[ ]` | `[ ]` | `[ ]` |
| **Normal:** Catat Lux (`>200`) | `[ ]` | `[ ]` | `[ ]` |
| **Normal:** E1 (3 trigger × 20 + 20 FTR) | `[ ]` | `[ ]` | `[ ]` |
| **Normal:** E2 (`Zero-DCE++ Off`, 20× High-Five) | `[ ]` | `[ ]` | `[ ]` |
| **Normal:** E3 Bona Fide (5 org × 20× Manual) | `[ ]` | `[ ]` | `[ ]` |
| **Dim:** Catat Lux (`<50`) | `[ ]` | `[ ]` | `[ ]` |
| **Dim:** E1 (3 trigger × 20 + 20 FTR) | `[ ]` | `[ ]` | `[ ]` |
| **Dim:** E2 (`Zero-DCE++ Off`, 20× High-Five) | `[ ]` | `[ ]` | `[ ]` |
| **Dim:** E2 (`Zero-DCE++ Selalu On`, 20× High-Five) | `[ ]` | `[ ]` | `[ ]` |
| **Dim:** E3 Bona Fide (5 org × 20× Manual) | `[ ]` | `[ ]` | `[ ]` |
| Backup 4 CSV + 1 JSON | `[ ]` | `[ ]` | `[ ]` |
| **Tim Sendiri — Normal:** Print 10× + Replay 10× / org | `[ ]` | `[ ]` | `[ ]` |
| **Tim Sendiri — Dim:** Print 10× + Replay 10× / org | `[ ]` | `[ ]` | `[ ]` |

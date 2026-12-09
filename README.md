# Klasifikasi Keterisian Slot Parkir Giri Loka dengan HOG-SVM

Implementasi klasifikasi slot parkir mobil di Giri Loka UPN “Veteran” Jawa Timur menggunakan Histogram of Oriented Gradients (HOG) dan Support Vector Machine (SVM). Model dilatih dengan dataset publik CNRPark dan diterapkan pada rekaman kamera HP serta drone. Aplikasi Streamlit menggunakan model CNRPark dan 32 ROI drone untuk mengklasifikasikan foto atau frame video.

## Fitur aplikasi

- Upload gambar JPG/JPEG/PNG atau video.
- Sampling frame video otomatis berdasarkan interval dan waktu mulai yang dipilih pengguna.
- Klasifikasi slot kosong (0, hijau) dan terisi (1, merah), statistik prediksi per frame, navigasi hasil dan unduh gambar.
- Light Mode dan Dark Mode.

Aplikasi tidak melatih model, mencari lokasi slot baru, atau menghitung akurasi. Evaluasi dengan ground truth dilakukan terpisah melalui program penelitian.

## Daftar isi

- [Panduan cepat](#panduan-cepat)
- [Arsitektur dan alur data](#arsitektur-dan-alur-data)
- [Struktur proyek](#struktur-proyek)
- [Instalasi untuk developer baru](#instalasi-untuk-developer-baru)
- [Menjalankan web](#menjalankan-web)
- [Metode dan pelatihan model](#metode-dan-pelatihan-model)
- [Adaptasi ke sudut kamera atau lokasi parkir baru](#adaptasi-ke-sudut-kamera-atau-lokasi-parkir-baru)
- [Evaluasi metode ROI](#evaluasi-metode-roi)
- [Deployment](#deployment)
- [Pengembangan dan pemeliharaan](#pengembangan-dan-pemeliharaan)
- [Troubleshooting](#troubleshooting)
- [Keterbatasan](#keterbatasan)

## Panduan cepat

Pilih jalur sesuai kebutuhan. Semua perintah dijalankan dari root repository `hog-svm-parkir/`, dengan virtual environment aktif.

| Kebutuhan | Tahapan |
|---|---|
| Menjalankan web Giri Loka | Instalasi → periksa model dan JSON ROI → jalankan Streamlit → unggah media dengan posisi kamera sesuai |
| Menggunakan kamera/sudut/lokasi baru | Instalasi → siapkan video → anotasi ROI baru → inspeksi → arahkan web ke JSON baru → uji → evaluasi |
| Melatih ulang model CNRPark | Instalasi → siapkan dataset → inspeksi → ekstraksi HOG → training → evaluasi |
| Mengembangkan atau deploy web | Instalasi → perubahan kode → uji lokal → commit/push → periksa deployment |

**Tidak perlu training ulang hanya karena kamera atau jumlah slot berubah.** Model mengklasifikasikan satu citra slot menjadi kosong/terisi, sedangkan lokasi dan jumlah slot berasal dari JSON ROI. Kinerja pada sudut baru belum diketahui sebelum diuji.

## Arsitektur dan alur data

```mermaid
flowchart TD
    A[Dataset CNRPark] --> B[Inspeksi dan manifest]
    B --> C[Ekstraksi HOG]
    C --> D[Training SVM]
    D --> E[Model baseline joblib]
    F[Video kamera baru] --> G[Anotasi manual satu frame]
    G --> H[Konfigurasi ROI JSON]
    I[Upload gambar atau video] --> J[Ambil gambar atau frame sampel]
    H --> K[Perspective warp setiap ROI]
    J --> K
    K --> L[Grayscale dan HOG]
    E --> M[Prediksi SVM]
    L --> M
    M --> N[Overlay hijau atau merah dan statistik]
```

Training, anotasi, evaluasi, dan inferensi merupakan proses terpisah. Web hanya membaca model dan konfigurasi ROI; tidak membuat anotasi atau melakukan training. Modul `src/hog_features.py` digunakan bersama agar prapemrosesan dan konfigurasi fitur konsisten. Evaluasi offline membandingkan metode ROI dengan ground truth manual; hasilnya digunakan untuk memilih metode yang diterapkan pada web.

## Struktur proyek

```text
hog-svm-parkir/
├── .devcontainer/               # Konfigurasi development container
├── .streamlit/config.toml        # Tema web
├── src/
│   ├── training/
│   │   ├── inspect_dataset.py   # Inspeksi dan manifest CNRPark
│   │   ├── extract_features.py   # Ekstraksi HOG CNRPark
│   │   └── train_svm.py          # Training dan validation
│   ├── annotation/
│   │   ├── annotate_rois.py       # Anotasi kamera HP (modul bersama)
│   │   └── annotate_drone_rois.py # Anotasi drone
│   ├── evaluation/
│   │   ├── preview_roi.py        # Inspeksi tiga metode ROI
│   │   └── evaluate_roi_methods.py # Sampling, label, evaluasi
│   ├── hog_features.py           # Prapemrosesan dan HOG bersama
│   └── web_app_drone_media.py    # Entry point Streamlit
├── data/
│   ├── raw/                     # Data sumber lokal
│   │   ├── cnrpark/
│   │   │   ├── A/{busy,free}/
│   │   │   └── B/{busy,free}/
│   │   └── giri-loka/
│   │       └── drone/
│   ├── processed/
│   │   └── cnrpark_hog.npz      # Fitur HOG lokal
│   └── annotations/
│       ├── giri_loka_rois.json
│       └── giri_loka_drone_rois.json
├── models/
│   └── hog_svm_baseline.joblib    # Model aktif
├── outputs/                     # Hasil penelitian lokal
│   ├── cnrpark_split.npz
│   ├── manifest_cnrpark.csv
│   ├── validation_report.txt
│   ├── confusion_matrix_validation.png
│   ├── hog_preview.jpg
│   ├── preview_cnrpark.jpg
│   ├── roi_overview.jpg
│   ├── drone/
│   │   ├── reference_frame.jpg
│   │   └── roi_overview.jpg
│   └── roi_method_evaluation/
│       ├── dev_01/              # Evaluasi kamera HP
│       └── drone_01/            # Evaluasi kamera drone
├── requirements.txt
├── .gitignore
└── README.md
```

Struktur di atas menunjukkan proyek lokal; folder data mentah, fitur, dan hasil penelitian tidak disertakan di GitHub. Folder `.venv/`, `.git/` dan cache Python tidak ditampilkan. Kode, model, fitur, dataset turunan, dan laporan training ulang Giri Loka telah dikeluarkan dari proyek aktif. Tidak perlu membuatnya kembali untuk menjalankan web atau mengevaluasi model baseline.

## Instalasi untuk developer baru

### 1. Prasyarat

- Git dan Python 3.13 (lingkungan pengembangan awal: Python 3.13.6, 64-bit).
- Editor seperti VS Code, terminal PowerShell di Windows atau shell di Linux.
- Koneksi internet untuk clone dan instalasi paket.
- Untuk anotasi dan pelabelan manual: komputer dengan desktop/GUI dan OpenCV yang mendukung `imshow`. Tidak dapat dilakukan melalui terminal server headless biasa.
- Dataset CNRPark dan video sumber hanya diperlukan jika melakukan training, anotasi, atau evaluasi. Untuk menjalankan web dengan aset yang sudah tersedia, keduanya tidak wajib.

### 2. Clone dan buat virtual environment (Windows PowerShell)

```powershell
git clone -b feature/web-testing https://github.com/AlvinoWJ/hog-svm-parkir.git
cd hog-svm-parkir
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install -r requirements.txt
python -m pip check
```

Jika aktivasi PowerShell diblokir kebijakan script, gunakan interpreter secara langsung, misalnya `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` dan `.\.venv\Scripts\python.exe -m streamlit run src/web_app_drone_media.py`. Tidak perlu mengubah kebijakan keamanan sistem secara permanen.

Jika repository sudah di-clone, cukup masuk ke root dan aktifkan `.venv`. Gunakan branch yang berisi struktur terbaru. Branch pengembangan saat ini adalah `feature/web-testing`; panduan struktur baru berlaku setelah commit restrukturisasi tersedia pada branch itu.

### 3. Alternatif Linux (web/inferensi)

```bash
git clone -b feature/web-testing https://github.com/AlvinoWJ/hog-svm-parkir.git
cd hog-svm-parkir
python3.13 -m venv .venv
source .venv/bin/activate
python --version
python -m pip install -r requirements.txt
python -m pip check
```

Gunakan versi paket yang tercantum pada `requirements.txt`, khususnya scikit-learn, NumPy, SciPy, scikit-image, dan joblib. File model tersimpan tidak dijamin kompatibel antarversi scikit-learn. Konfigurasi dependensi menggunakan OpenCV desktop di Windows dan `opencv-python-headless` di Linux. Untuk melakukan anotasi pada Linux desktop, gunakan build `opencv-python` dengan versi yang kompatibel (lihat versi di `requirements.txt`), menggantikan paket headless dalam environment lokal yang memiliki dukungan GUI. Jangan memasang kedua varian sekaligus karena keduanya menyediakan modul `cv2`. Jangan mengganti konfigurasi hosting headless hanya untuk menjalankan anotasi.

### 4. Pemeriksaan instalasi dan aset

```powershell
python -m pip check
python -c "import cv2, numpy, skimage, sklearn, joblib, PIL, streamlit; print('Import OK')"
python -m compileall -q src
python -m src.annotation.annotate_drone_rois --help
python -m src.evaluation.evaluate_roi_methods --help
```

Periksa model dan ROI yang diperlukan web:

```powershell
Get-Item models/hog_svm_baseline.joblib, data/annotations/giri_loka_drone_rois.json
```

Di Linux, gunakan `ls -l` untuk memeriksa kedua file tersebut. Jika aset tidak tersedia, ambil dari repository/branch yang benar atau minta kepada pengelola. Model yang disimpan menggunakan joblib hanya boleh dimuat dari sumber tepercaya. Jangan menerima model `.joblib`/pickle dari pengguna web.

Folder `data/raw/`, `data/processed/`, dan `outputs/` tidak ikut clone karena dikecualikan Git. Buat folder yang dibutuhkan sesuai tahap pengembangan; file hasil yang tidak disertakan perlu diperoleh dari pemilik data atau dihasilkan melalui pipeline yang relevan. Jangan menjalankan training ulang hanya untuk mendapatkan aset web jika model baseline sudah tersedia.

## Menjalankan web

Dari root repository (tidak perlu training ulang):

```powershell
python -m streamlit run src\web_app_drone_media.py
```

Buka http://localhost:8501. Unggah media dari sudut, resolusi, dan posisi kamera yang sesuai dengan `data/annotations/giri_loka_drone_rois.json`. Periksa pratinjau ROI sebelum klasifikasi; untuk video, pilih interval sampling. Hasil berwarna hijau untuk prediksi kosong dan merah untuk prediksi terisi.

File yang wajib tersedia: `src/web_app_drone_media.py`, `src/hog_features.py`, `models/hog_svm_baseline.joblib`, `data/annotations/giri_loka_drone_rois.json`, dan `requirements.txt`. Tema berada di `.streamlit/config.toml`.

Batas upload video diatur oleh `MAX_VIDEO_BYTES` pada aplikasi (1 GiB jika disetel menjadi `1024 * 1024 * 1024`; cek nilai aktual pada source code); batas jumlah frame diatur oleh `MAX_SAMPLES` (60 pada versi dashboard), dan ukuran hasil oleh `MAX_RESULT_BYTES` (48 MiB pada versi dashboard). Widget upload memakai `max_upload_size` berdasarkan konstanta masing-masing media; sesuaikan juga pesan error `open_video()` jika mengubah batas. Kapasitas hosting dapat lebih rendah daripada batas widget. Upload besar menggunakan RAM server, sehingga tidak dijamin berhasil pada hosting gratis. 

## Metode dan pelatihan model

Dataset: [CNRPark](https://cnrpark.it/), 12.584 citra slot (4.182 kosong, 8.402 terisi). Konfigurasi HOG: grayscale 64 × 64, 9 orientations, pixels per cell 8 × 8, cells per block 2 × 2, L2-Hys, `transform_sqrt=False`, 1.764 fitur. Model: StandardScaler + LinearSVC (C=1, class_weight=balanced). Pembagian berdasarkan kelompok kamera dan slot menggunakan GroupShuffleSplit.

Jika ingin melatih kembali model CNRPark, siapkan dataset lokal dan `outputs/manifest_cnrpark.csv` terlebih dahulu. Dataset mentah tidak disertakan dalam repository. Susun data sesuai struktur `data/raw/cnrpark/` di atas, lalu jalankan inspeksi dataset untuk membuat manifest.

```powershell
python -m src.training.inspect_dataset
python -m src.training.extract_features
python -m src.training.train_svm
```

Perhatian: pelatihan ulang menulis model baseline dan keluaran pelatihan. Cadangkan model yang sedang digunakan sebelum menjalankannya. Web tidak membutuhkan pelatihan ulang.

### Validation CNRPark

| Metrik | Nilai |
|---|---:|
| Accuracy | 85,79% |
| Balanced Accuracy | 86,56% |
| Macro F1 | 85,76% |

Hasil tersebut berasal dari validation, bukan holdout testing CNRPark. Holdout testing belum digunakan pada laporan hasil ini.

## Adaptasi ke sudut kamera atau lokasi parkir baru

### 1. Siapkan media dan tentukan posisi kamera

Pilih kamera yang menunjukkan batas slot parkir dengan jelas. Jika menggunakan drone, pilih segmen yang stabil; posisi, arah, ketinggian, zoom, resolusi, dan framing harus konsisten pada setiap gambar/frame yang akan diproses. Resolusi tidak harus 1920 × 1080: web mengikuti ukuran yang tercatat pada JSON baru (dengan batas piksel aplikasi).

Anotator saat ini menerima **video lokal**, bukan upload melalui web. Gunakan satu frame representatif dari video untuk menandai setiap slot. Tidak perlu semua slot kosong ketika anotasi, tetapi batasnya harus dapat ditentukan dengan jelas. Jika hanya tersedia foto, anotator perlu disesuaikan untuk membaca foto atau foto tersebut dijadikan video yang mempertahankan ukuran dan posisi piksel. Web sendiri sudah menerima foto secara langsung setelah ROI tersedia.

Contoh lokasi baru (nama bebas):

```powershell
New-Item -ItemType Directory -Force data/raw/parkir-baru
```

Letakkan video misalnya di `data/raw/parkir-baru/kamera_01.mp4`. Video tetap lokal, tidak perlu diunggah ke GitHub.

### 2. Tentukan lokasi penyimpanan anotasi baru

`src/annotation/annotate_rois.py` menyediakan antarmuka anotasi bersama. `src/annotation/annotate_drone_rois.py` menggunakan antarmuka tersebut, mengatur lokasi output drone, serta menyimpan frame referensi asli. Keduanya menerima `--video`, `--second`, dan `--reset`; **belum memiliki argumen CLI untuk menentukan lokasi JSON output**.

Ada dua cara menggunakan kamera baru:

**A. Mengganti konfigurasi aktif (paling sederhana)**

Cadangkan dahulu JSON lama dan, jika diperlukan, folder `outputs/drone/` ke lokasi lain di luar repository. `--reset` akan mengabaikan ROI lama saat membuka anotator, tetapi file lama ditimpa saat pengguna menyimpan anotasi baru dengan `s`. Gambar overview, reference frame, serta crop inspeksi pada lokasi output yang sama juga dapat diganti.

```powershell
Copy-Item data/annotations/giri_loka_drone_rois.json ../giri_loka_drone_rois.backup.json
python -m src.annotation.annotate_drone_rois `
    --video "data/raw/parkir-baru/kamera_01.mp4" `
    --second 5 --reset
```

Cara ini tetap memakai nama `giri_loka_drone_rois.json`; web tidak perlu mengubah `ROI_PATH`. Namun, jika perubahan dikirim ke branch deployment, web Giri Loka yang lama akan memakai ROI baru. Gunakan branch/fork atau deployment terpisah jika ingin mempertahankan aplikasi lama.

**B. Menyimpan konfigurasi berbeda (disarankan untuk developer yang ingin mempertahankan Giri Loka)**

Di `src/annotation/annotate_drone_rois.py`, sesuaikan konstanta yang sudah ada. Jangan membuat duplikat seluruh script anotasi. Contoh untuk lokasi/kamera baru:

```python
roi.DEFAULT_VIDEO = ROOT / 'data/raw/parkir-baru/kamera_01.mp4'
roi.CONFIG_FILE = ROOT / 'data/annotations/parkir_baru_rois.json'
roi.OVERVIEW_FILE = ROOT / 'outputs/parkir-baru/roi_overview.jpg'
roi.CROP_DIR = ROOT / 'outputs/parkir-baru/roi_crops'
roi.WINDOW = 'Anotasi ROI - Parkir Baru'
REFERENCE = ROOT / 'outputs/parkir-baru/reference_frame.jpg'
```

Pertahankan import relatif `from . import annotate_rois as roi`, `ROOT = roi.ROOT`, dan fungsi `save_with_reference`. Ubah konstanta pada file yang sama, lalu jalankan perintah anotasi di atas. Jika JSON baru belum tersedia, `--reset` boleh dihilangkan. Simpan satu JSON dan referensi yang berbeda untuk setiap konfigurasi kamera. Untuk berganti kamera, ubah konfigurasi aktif; fitur pemilihan beberapa kamera melalui UI belum tersedia.

### 3. Jalankan anotasi dan tandai setiap slot

Perintah berikut menggunakan detik ke-5 sebagai contoh; pilih detik lain jika sudut kamera belum stabil.

```powershell
python -m src.annotation.annotate_drone_rois `
    --video "data/raw/parkir-baru/kamera_01.mp4" `
    --second 5 --reset
```

Jendela OpenCV menampilkan frame yang dipilih. Untuk setiap slot, klik empat sudut secara berurutan: **kiri atas → kiri bawah → kanan bawah → kanan atas**, lalu tekan Enter.

```text
       1 (TL) ────────── 4 (TR)
          │                │
          │   satu slot    │
          │                │
       2 (BL) ────────── 3 (BR)

Urutan klik: 1 → 2 → 3 → 4 → Enter
```

Untuk slot miring, ikuti empat sudut fisik slot dengan orientasi yang konsisten (TL, BL, BR, TR), bukan sekadar urutan titik acak. Anotator memeriksa bentuk poligon, tetapi tidak otomatis menentukan orientasinya. Urutan tersebut dibutuhkan `warp_roi()` agar transformasi tidak terbalik atau tercermin. Hindari poligon bersilangan, terlalu kecil, tumpang tindih, atau mencakup kendaraan di slot sebelah. Anotasi **area slot**, bukan kotak kendaraan. Jumlah slot bebas sesuai lokasi, tidak harus 32.

| Input (fokus jendela OpenCV) | Fungsi |
|---|---|
| Klik kiri 4 kali | Menentukan empat sudut |
| Enter | Konfirmasi satu slot; ID dibuat otomatis (`slot_001`, dst.) |
| `z` | Undo titik terakhir yang belum dikonfirmasi |
| `c` | Batalkan titik pada slot yang sedang dibuat |
| `u` | Hapus slot terakhir yang sudah dikonfirmasi |
| `s` | Simpan JSON, overview, crop inspeksi, dan frame referensi (wrapper drone) |
| `q` | Keluar; perubahan yang belum disimpan akan hilang |

Ulangi klik dan Enter hingga seluruh slot ditandai. Tekan `s` dahulu, lalu `q`. Jika ingin melanjutkan anotasi lama, jalankan dengan **video dan detik referensi yang sama**, tanpa `--reset`. Script memeriksa kecocokan video dan resolusi, tetapi tidak memeriksa perubahan sudut di dalam video; jangan memuat ROI lama pada detik dengan framing berbeda.

### 4. Periksa keluaran anotasi

Untuk cara B, keluaran yang diharapkan:

| File | Fungsi |
|---|---|
| `data/annotations/parkir_baru_rois.json` | Konfigurasi yang dibaca oleh web dan evaluasi |
| `outputs/parkir-baru/reference_frame.jpg` | Frame asli untuk uji web |
| `outputs/parkir-baru/roi_overview.jpg` | Gambar berpoligon kuning untuk memeriksa batas slot |
| `outputs/parkir-baru/roi_crops/` | Potongan citra untuk inspeksi manual, bukan input tetap model |

Untuk cara A, keluaran berada pada `data/annotations/giri_loka_drone_rois.json` dan `outputs/drone/`. Jangan menggunakan gambar overview beranotasi sebagai input prediksi karena garis dan teks dapat mengubah fitur HOG.

Contoh format JSON (koordinat ilustratif, bukan konfigurasi Giri Loka):

```json
{
  "video": "data/raw/parkir-baru/kamera_01.mp4",
  "frame_index": 150,
  "requested_second": 5.0,
  "frame_width": 1920,
  "frame_height": 1080,
  "slots": [
    {"id": "slot_001", "points": [[100, 200], [100, 320], [160, 320], [160, 200]]},
    {"id": "slot_002", "points": [[165, 200], [165, 320], [225, 320], [225, 200]]}
  ]
}
```

Koordinat `[x, y]` mengacu pada piksel frame asli, dengan titik asal di kiri atas, x bertambah ke kanan dan y ke bawah. Anotator mengonversi koordinat dari ukuran tampilan ke resolusi asli secara otomatis. Jangan menyalin koordinat contoh; gunakan hasil anotasi nyata. Jumlah ROI adalah `len(slots)`. Pastikan setiap ID unik, poligon cembung dan tidak keluar batas frame.

### 5. Hubungkan konfigurasi baru ke web

Jika menggunakan cara B, buka `src/web_app_drone_media.py` dan ganti konstanta berikut:

```python
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / 'models/hog_svm_baseline.joblib'
ROI_PATH = ROOT / 'data/annotations/parkir_baru_rois.json'
```

Untuk cara A, pertahankan `ROI_PATH` lama. Model tidak perlu diubah. `load_rois()` membaca ukuran frame, ID, dan poligon; `classify()` menghasilkan satu prediksi per ROI dan statistik berdasarkan jumlah sebenarnya. Tidak perlu mengganti angka 32 secara manual. Sesuaikan juga judul/branding Giri Loka pada fungsi antarmuka jika menggunakan lokasi berbeda.

Hentikan server yang masih berjalan dengan Ctrl+C, lalu jalankan kembali untuk memuat JSON baru (model dan ROI menggunakan cache resource). Untuk Streamlit Cloud, commit JSON aktif dan perubahan `ROI_PATH`, kemudian pastikan aplikasi memuat versi baru. Reboot aplikasi bila konfigurasi lama masih tersimpan di cache.

```powershell
python -m streamlit run src/web_app_drone_media.py
```

### 6. Uji di web sebelum evaluasi

1. Unggah `reference_frame.jpg` yang bersih. Pastikan poligon kuning mengikuti seluruh slot; jumlah slot harus sesuai JSON baru.
2. Centang **Posisi ROI sudah sesuai** lalu proses gambar. Hijau berarti prediksi kosong; merah berarti prediksi terisi. Jumlah kosong + terisi harus sama dengan jumlah ROI.
3. Unggah video dengan kamera yang sama. Pilih waktu mulai dan interval (misalnya 30 detik). Periksa pratinjau dan navigasi hasil per frame; pilih interval yang menghasilkan paling banyak `MAX_SAMPLES` frame.
4. Periksa hasil dari beberapa waktu dan kondisi berbeda. Resolusi yang sama tidak menjamin posisi ROI benar. Jika kamera bergeser, gunakan segmen stabil atau buat anotasi baru. Web belum melakukan tracking atau registrasi frame otomatis.
5. Lanjutkan evaluasi formal pada bagian berikut untuk menentukan apakah perspective warp dan model lama masih sesuai. Inspeksi visual web saja bukan pengukuran akurasi.

## Evaluasi metode ROI

Evaluasi membandingkan bounding box, polygon masking, dan perspective warp dengan model, frame, serta ground truth yang sama. Gunakan folder output baru agar hasil yang sudah ada tidak tertimpa.

```powershell
python -m src.evaluation.evaluate_roi_methods prepare `
    --video "data/raw/giri-loka/drone/parkir_drone.mp4" `
    --rois "data/annotations/giri_loka_drone_rois.json" `
    --samples 15 --start 5 `
    --output "outputs/roi_method_evaluation/drone_02"

python -m src.evaluation.evaluate_roi_methods label `
    --output "outputs/roi_method_evaluation/drone_02"

python -m src.evaluation.evaluate_roi_methods evaluate `
    --output "outputs/roi_method_evaluation/drone_02"
```

Pilih rentang kamera stabil (`--start` dan `--end` bila diperlukan). Label: `0` kosong, `1` terisi, `X` tidak pasti. Sampel X dikeluarkan dari evaluasi. Hasil berupa `ground_truth.csv`, `predictions.csv`, `metrics.csv`, `evaluation.json` dan frame sampel. Untuk inspeksi satu frame, gunakan `python -m src.evaluation.preview_roi --help`.

### Evaluasi konfigurasi kamera baru

Gunakan video dan JSON baru dari bagian adaptasi. Contoh berikut mengasumsikan video stabil dari detik 5 sampai 60; sesuaikan dengan rekaman aktual. `--samples` menentukan jumlah frame merata dalam rentang tersebut (berbeda dari interval sampling web).

```powershell
python -m src.evaluation.evaluate_roi_methods prepare `
    --video "data/raw/parkir-baru/kamera_01.mp4" `
    --rois "data/annotations/parkir_baru_rois.json" `
    --samples 15 --start 5 --end 60 `
    --output "outputs/roi_method_evaluation/parkir_baru_01"

python -m src.evaluation.evaluate_roi_methods label `
    --output "outputs/roi_method_evaluation/parkir_baru_01"

python -m src.evaluation.evaluate_roi_methods evaluate `
    --output "outputs/roi_method_evaluation/parkir_baru_01"
```

Perintah `prepare` menyimpan frame dan snapshot ROI dalam `session.json`; gunakan direktori sesi baru untuk setiap percobaan. Saat label, amati citra asli dan konteks slot tanpa melihat prediksi: `0` kosong, `1` terisi, `x` tidak pasti/ROI tidak sesuai, `b` kembali, `n` lewati sementara, `q` keluar. Label tersimpan otomatis; jalankan `label` lagi untuk melanjutkan. Tambahkan `--review` untuk meninjau ulang label. Semua label harus diisi, dan kedua kelas harus memiliki sampel valid agar evaluasi dapat berjalan. Catat alasan pengecualian X, terutama jika jumlahnya besar.

Baca `metrics.csv` untuk membandingkan accuracy, balanced accuracy, macro F1, precision/recall kelas terisi dan confusion matrix. Pilih metode berdasarkan data pengembangan; gunakan rekaman lain yang tidak digunakan dalam pemilihan metode untuk pengujian independen. Script membandingkan ketiga metode dan menandai hasil sebagai development; untuk pengujian akhir, tetapkan metode terlebih dahulu dan laporkan hanya hasil metode yang sudah ditetapkan, tanpa memilih ulang berdasarkan hasil test. Jika metode terbaik tetap warp, tidak ada perubahan kode web. Jika berbeda, sesuaikan pengambilan ROI dalam fungsi `classify()` dengan implementasi `crops()` pada `src/evaluation/preview_roi.py`, perbarui label metode di UI, dan uji ulang konsistensi HOG sebelum deployment.

Jika model lama tidak cukup baik pada domain baru, pertimbangkan pengumpulan data berlabel dan pelatihan model tambahan sebagai pekerjaan terpisah. Jangan melatih pada data yang digunakan sebagai test akhir.

### Hasil evaluasi Giri Loka

| Metode ROI | Accuracy kamera HP | Accuracy drone | Macro F1 drone |
|---|---:|---:|---:|
| Bounding box | 55,89% | 77,23% | 67,50% |
| Polygon masking | 61,20% | 79,58% | 72,28% |
| Perspective warp | 68,82% | **84,55%** | **76,99%** |

Evaluasi kamera HP: 15 frame, 433 sampel valid. Evaluasi drone `drone_01`: 15 frame × 32 slot = 480 sampel; 382 valid (69 kosong, 313 terisi), 98 X dikeluarkan. Pada perspective warp, 323 prediksi benar dan 59 salah (17 false positive, 42 false negative, kelas positif = terisi). Perspective warp dipertahankan karena menghasilkan accuracy dan macro F1 tertinggi di antara metode yang diuji pada sampel drone tersebut. Data ini digunakan untuk pemilihan metode; belum merupakan pengujian independen akhir. Perbedaan hasil kamera HP dan drone tidak membuktikan pengaruh sudut kamera secara terisolasi.

### Reproduksi hasil yang sudah ada

Untuk mengevaluasi ulang sesi drone yang telah dilabel (tanpa sampling atau pelabelan ulang):

```powershell
python -m src.evaluation.evaluate_roi_methods evaluate `
    --output "outputs/roi_method_evaluation/drone_01"
```

Setelah restrukturisasi dan pembersihan, perintah tersebut telah dijalankan kembali dengan hasil yang sama: 382/480 sampel valid dan accuracy serta Macro F1 sesuai tabel. Pertahankan `frames/`, `session.json`, `ground_truth.csv` serta hasil evaluasi pada kedua sesi. Perintah `evaluate` dapat menulis ulang file hasil; cadangkan jika ingin menyimpan versi historis.

## Deployment

Aplikasi dihosting menggunakan Streamlit Community Cloud. Konfigurasi: repository `AlvinoWJ/hog-svm-parkir`, branch `feature/web-testing`, main file `src/web_app_drone_media.py`, Python 3.13. Model baseline dan konfigurasi ROI drone disertakan dalam GitHub agar server dapat menjalankan inferensi. Entry point web tetap berada di `src/`, terpisah dari program training, anotasi, dan evaluasi; pemindahan program penelitian tidak memerlukan perubahan konfigurasi deployment. Dataset mentah, video, fitur `.npz`, model eksperimen, output evaluasi dan virtual environment tetap lokal. Perubahan aplikasi dapat dikirim melalui commit dan push ke branch tersebut.

## Pengembangan dan pemeliharaan

| Ingin mengubah | File / fungsi |
|---|---|
| Prapemrosesan dan fitur HOG | `src/hog_features.py` (`preprocess_image`, `extract_hog`) |
| Training dan pembagian dataset | `src/training/train_svm.py` |
| Lokasi hasil anotasi | `src/annotation/annotate_drone_rois.py` |
| Antarmuka dan kontrol anotasi | `src/annotation/annotate_rois.py` |
| Metode crop untuk perbandingan | `src/evaluation/preview_roi.py` (`crops`) |
| Sampling, label, dan metrik evaluasi | `src/evaluation/evaluate_roi_methods.py` |
| Model dan ROI aktif | `MODEL_PATH`, `ROI_PATH` di `src/web_app_drone_media.py` |
| Metode inferensi | `classify()`, `warp_roi()` pada file web |
| Batas upload/sampling | `MAX_BYTES`, `MAX_VIDEO_BYTES`, `MAX_PIXELS`, `MAX_SAMPLES`, `MAX_RESULT_BYTES` pada file web |
| Layout web | Fungsi UI pada `src/web_app_drone_media.py` |
| Light/Dark Mode | `.streamlit/config.toml` |

Konfigurasi HOG dan format model harus kompatibel dengan training. Model yang dimuat web berupa dictionary dengan key `model` (pipeline classifier), menerima 1.764 fitur dan kelas 0/1. Perubahan konfigurasi HOG memerlukan ekstraksi ulang dan training model yang kompatibel; jangan mengganti konfigurasi saat inferensi saja. Jika mengubah metode crop, pertahankan konsistensi antara evaluasi dan web.

Untuk mengembangkan tanpa memengaruhi web aktif, buat branch baru dari branch yang sudah berisi restrukturisasi (atau fork jika tidak memiliki akses push):

```powershell
git switch -c feature/kamera-baru
```

Sebelum commit, periksa sintaks, CLI, dan dependensi seperti pada instalasi. Lakukan uji gambar referensi, video, tampilan tema, jumlah ROI, serta ulangi evaluasi dengan sesi yang tersedia bila mengubah pipeline. Periksa `git status` dan `git diff`.

Untuk deployment kamera baru, stage file yang benar-benar diperlukan (contoh cara B):

```powershell
git add src/annotation/annotate_drone_rois.py src/web_app_drone_media.py
git add data/annotations/parkir_baru_rois.json README.md
git diff --cached --stat
git commit -m "Support new parking camera configuration"
git push -u origin feature/kamera-baru
```

Jika mengubah dependensi atau tema, stage juga `requirements.txt` atau `.streamlit/config.toml`. Jangan commit data mentah, video, `.venv/`, atau keluaran evaluasi besar. Pada Streamlit Community Cloud buat aplikasi terpisah dengan branch baru jika ingin mempertahankan web Giri Loka. Gunakan entry point `src/web_app_drone_media.py`, Python 3.13 dan pastikan model baseline serta ROI aktif sudah masuk Git. Untuk perubahan web aktif, gunakan branch deployment yang sama dan sinkronkan perubahan remote sebelum push. Jika push ditolak karena remote lebih baru, periksa perubahan dengan `git fetch origin` dan integrasikan secara aman; jangan force push tanpa mengetahui perubahan remote.

## Troubleshooting

| Masalah | Pemeriksaan / tindakan |
|---|---|
| `ModuleNotFoundError` | Aktifkan `.venv`, instal `requirements.txt`, jalankan dari root. Program penelitian dijalankan dengan `python -m src...`. |
| OpenCV `imshow` tidak didukung | Gunakan komputer desktop dengan build OpenCV GUI, bukan headless. |
| Anotator menolak konfigurasi lama | Cadangkan JSON/output lalu gunakan `--reset` atau set path konfigurasi baru. |
| Video tidak ditemukan/tidak terbaca | Periksa path, ekstensi, codec; coba video MP4 H.264 yang kompatibel. |
| ROI meleset walaupun resolusi cocok | Posisi kamera berubah; pilih frame/segmen stabil atau anotasi ulang. |
| Web menolak resolusi | Ukuran media harus sama dengan `frame_width` dan `frame_height` JSON. Jangan resize sembarangan; perubahan framing memerlukan konfigurasi baru. |
| Poligon warp terbalik | Periksa urutan TL, BL, BR, TR pada keempat titik. |
| Web tidak memuat model atau ROI | Periksa `MODEL_PATH`, `ROI_PATH`, keberadaan file di branch deployment, skema JSON, dan versi library. |
| ROI lama masih tampil | Restart/reboot Streamlit untuk membersihkan cache resource, periksa branch dan konfigurasi aktif. |
| Video terlalu besar atau proses gagal di cloud | Coba klip lebih pendek atau kompres video tanpa mengubah framing/resolusi; perbesar interval jika jumlah/ukuran hasil terlalu besar. Batas upload bukan jaminan kapasitas RAM server. |
| Evaluasi menolak label | Lengkapi label 0/1/X; pastikan kedua kelas valid dan `frames/`, `session.json`, `ground_truth.csv` tetap berpasangan. |

## Keterbatasan

- ROI tetap: pergeseran, rotasi, atau perubahan ketinggian kamera drone dapat menyebabkan ketidaksesuaian poligon.
- HOG-SVM dilatih dengan CNRPark, bukan dataset drone; domain shift, bayangan, dan pencahayaan dapat memengaruhi prediksi.
- Hasil prediksi bukan jaminan slot tersedia. Aplikasi bukan sistem pendeteksian lokasi slot otomatis atau monitoring real-time.
- Video diproses melalui sampling frame, bukan klasifikasi setiap frame. Evaluasi pada rekaman independen masih diperlukan.

# SatwaLens 🐾

Klasifikasi gambar satwa kampus dengan **MobileNetV2 + transfer learning**, dilengkapi web app Flask untuk upload foto dan melihat prediksi beserta nama latin, habitat, dan cara berkembang biak.

> Model (`.h5`) dan dataset **tidak** ikut di repository. Setiap orang yang men-deploy **menyiapkan data dan melatih modelnya sendiri** dengan langkah di bawah.

---

## Alur singkat

```
git clone → install dependencies → siapkan folder data → training → jalankan web app
```

---

## 1. Prasyarat

- Python 3.10–3.14 dan `git`
- `pip`, ruang disk ±3 GB (untuk TensorFlow + data)
- CPU biasa sudah bisa; training ±10 menit di laptop 4 core (dibatasi 2 thread agar tidak lag)

---

## 2. Clone repository

```bash
git clone https://github.com/radhityax/satwalens.git
cd satwalens
```

Struktur setelah clone:

```
satwa-lens/
├── requirements.txt
├── README.md
└── wkwk/
    ├── web_app.py          # web app Flask
    ├── train_satwa.py      # training multi-kelas
    ├── test_angsa.py       # training biner (opsional)
    ├── eval_kampus.py      # evaluasi + CSV (opsional)
    ├── TUTORIAL.md         # penjelasan lengkap + FAQ
    └── ...
```

---

## 3. Buat virtual environment dan install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 4. Siapkan dataset

Buat folder `satwa7/` di **root repository** (sejajar dengan `wkwk/`), lalu isi dengan foto per kelas. Nama folder menjadi label kelas.

```
satwa7/
├── angsa/      *.jpg
├── ayam/       *.jpg
├── burung_air/ *.jpg
├── iguana/     *.jpg
├── merak/      *.jpg
├── merpati/    *.jpg
├── rusa/       *.jpg
└── ular/       *.jpg
```

Ketentuan:

- Foto boleh dari Kaggle, foto sendiri, atau gabungan. Minimal ±60 foto per kelas agar model tidak bias.
- Nama folder huruf kecil, tanpa spasi (pakai underscore), misal `burung_air`.
- Jumlah dan nama kelas **bebas** — jumlah kelas diambil otomatis dari jumlah folder.
- Format gambar JPG/PNG. Foto iPhone (`.heic`) untuk data latih sebaiknya dikonversi dulu ke JPG. Web app sudah bisa menerima HEIC saat upload, tetapi `image_dataset_from_directory` butuh JPG. Konversi massal:

```bash
python - <<'PY'
import glob, pillow_heif
from PIL import Image
pillow_heif.register_heif_opener()
for f in glob.glob("satwa7/**/*.heic", recursive=True):
    Image.open(f).convert("RGB").save(f[:-5] + ".jpg", "JPEG")
    print("OK", f)
PY
```

---

## 5. Training model

```bash
python wkwk/train_satwa.py
```

Yang terjadi:

- Data dibagi 80% latih / 20% validasi (`seed=42`, hasil dapat direproduksi).
- MobileNetV2 pretrained ImageNet dibekukan, lalu dilatih kepala klasifikasinya; memakai augmentasi (flip, rotasi, zoom) dan `class_weight` untuk kelas yang jumlah fotonya tidak seimbang.
- Di akhir tampil akurasi validasi dan confusion matrix per kelas.
- Model tersimpan sebagai **`satwa7_model.h5`** di root repository.

> Catatan: akurasi validasi adalah metrik yang jujur untuk generalisasi. Jika foto kampus ikut dilatih, hasil uji pada foto yang sama itu bersifat *in-sample* — jangan diklaim sebagai akurasi uji buta. Untuk klaim paling bersih, sisakan 15–20% foto sebagai test set yang tidak pernah masuk training.

---

## 6. Jalankan web app

Setelah `satwa7_model.h5` muncul di root:

```bash
python wkwk/web_app.py
```

Buka browser:

```
http://127.0.0.1:5000
```

Upload foto (JPG/PNG/HEIC). Hasil berisi:

- kelas + persentase keyakinan
- probabilitas seluruh kelas
- nama latin, habitat, dan cara berkembang biak

Cek cepat tanpa browser (dari folder `wkwk/`):

```bash
curl -s -F "file=@heic_jpg/angsa.jpg" http://127.0.0.1:5000/predict
```

---

## Troubleshooting

| Masalah | Solusi |
|---|---|
| `Model tidak ditemukan ... satwa7_model.h5` | Training dulu (langkah 5). Web butuh model hasil training sendiri. |
| `ModuleNotFoundError` | Pastikan venv aktif dan `pip install -r requirements.txt` jalan. |
| `PIL.UnidentifiedImageError` saat upload HEIC | `pillow-heif` sudah di requirements; web otomatis daftarin opener dan konversi ke JPEG. |
| Port 5000 dipakai | Hentikan proses lama, atau jalankan `flask --app web_app run --port 5001`. |
| Training lambat / laptop lag | Normal untuk CPU. Script sudah membatasi 2 thread; tutup aplikasi berat lain. |
| Hasil prediksi meleset di foto lapangan | *Domain shift*: data latih didominasi foto studio, foto HP lapangan lebih sulit. Tambah data atau foto yang lebih dekat. |

---

## Catatan

Penjelasan teknis lengkap, alur dari nol, tabel keputusan model, dan jawaban untuk dosen ada di [`wkwk/TUTORIAL.md`](wkwk/TUTORIAL.md). Ringkasan cara jalan lokal ada di [`wkwk/README.md`](wkwk/README.md).

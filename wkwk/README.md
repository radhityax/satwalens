# SatwaLens

Kode aplikasi dan skrip training. Panduan umum ada di `../README.md`. Jalankan semua perintah dari root repo.

## Web

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python wkwk/web_app.py
```

Buka http://127.0.0.1:5000

## Training

Susun data `satwa7/<kelas>/*.jpg`, minimal 60 gambar per kelas.

```bash
python wkwk/train_satwa.py
python wkwk/finetune_satwa.py   # opsional, partial fine-tuning
```

Model tersimpan ke `satwa7_model.h5`.

## Tambah data

- Kelas yang sudah ada: tambah JPG atau PNG ke `satwa7/<kelas>/`.
- Kelas baru: buat folder `satwa7/<nama_kelas>/`, huruf kecil dan underscore. Nama folder jadi label.
- HEIC dikonversi ke JPEG dulu untuk folder training. Web app mengonversi HEIC otomatis saat unggah.
- Kelas baru: tambahkan entri `INFO` dan daftar `CLASSES` fallback di `wkwk/web_app.py`.
- Sisakan beberapa foto sebagai test set buta. Jangan masukkan semua foto ke training.

## Evaluasi dan laporan

```bash
python wkwk/eval_kampus.py     # tulis csv/hasil_uji_kampus.csv
python wkwk/plot_report.py     # tulis images/training_curves.png dan images/validasi_per_kelas.png
```

## Catatan

`test_angsa.py` adalah eksperimen biner awal yang butuh path data Kaggle lokal. Tidak dipakai oleh web app.

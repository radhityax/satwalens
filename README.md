# SatwaLens

Klasifikasi foto satwa kampus. MobileNetV2, transfer learning, Flask.

Model siap pakai ada di `satwa7_model.h5`. Tidak perlu training ulang untuk mencoba.

## Jalankan

```bash
git clone git@github.com:radhityax/satwalens.git
cd satwalens
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python wkwk/web_app.py
```

Buka http://127.0.0.1:5000

Upload JPG atau HEIC, atau klik foto contoh di halaman.

## Training ulang (opsional)

Siapkan data di `satwa7/<kelas>/*.jpg`, minimal sekitar 60 foto per kelas.

```bash
python wkwk/train_satwa.py
```

Hasil tersimpan ke `satwa7_model.h5`.

Kelas: angsa, ayam, burung_air, iguana, merak, merpati, rusa, ular.

## Catatan

- Foto kampus dipakai sebagai data uji, dan sebagian ikut training atas saran dosen.
- Akurasi validasi 89% (174/195). Angka dari confusion matrix yang dihitung di seluruh data latih bukan akurasi uji.
- Flask dev server untuk demo lokal, bukan untuk produksi.
- Dataset Kaggle dan foto asli tidak ikut repo.

Penjelasan lengkap ada di `wkwk/TUTORIAL.md`. Laporan model ada di `wkwk/LAPORAN_MODEL.md`.

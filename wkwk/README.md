# SatwaLens - kode

Panduan utama ada di `../README.md`. Jalankan semua perintah dari root repo, bukan dari `wkwk/`.

## Menjalankan web

Dari root repo:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python wkwk/web_app.py
```

Buka http://127.0.0.1:5000

Di Windows, aktifkan venv dengan `.venv\Scripts\activate`.

## Retraining

Susun dataset gambar dengan satu subfolder per kelas di `satwa7/<kelas>/`, minimal sekitar 60 gambar per kelas.

Tahap pertama adalah pelatihan classification head dengan MobileNetV2 feature extractor dalam keadaan frozen:

```bash
python wkwk/train_satwa.py
```

Model hasil head training disimpan ke `satwa7_model.h5`.

Tahap kedua opsional berupa partial fine-tuning pada top layers:

```bash
python wkwk/finetune_satwa.py
```

`finetune_satwa.py` unfreeze 40 layer teratas dengan learning rate yang lebih kecil, menjaga seluruh layer BatchNormalization tetap non-trainable dalam mode inferensi, menggunakan full training set tanpa validation split, lalu menyimpan model akhir ke `satwa7_model.h5`.

## Menambah data atau kelas

- Untuk kelas yang sudah ada, salin gambar JPG atau PNG ke `satwa7/<kelas>/`.
- Untuk kelas baru, buat folder baru dengan nama huruf kecil dan underscore, misal `satwa7/kucing/`, lalu isi gambar. Nama folder dipakai sebagai label kelas.
- Gunakan minimal sekitar 60 gambar per kelas agar model tidak bias ke kelas yang lebih banyak fotonya.
- Gambar HEIC dari iPhone perlu diubah ke JPEG sebelum training. Web app mengonversi HEIC saat unggahan, tetapi folder training memakai JPG. Konversi massal dapat memakai `pillow-heif` seperti dicontohkan di `TUTORIAL.md`.
- Latih ulang dari root repo:

```bash
python wkwk/train_satwa.py
python wkwk/finetune_satwa.py   # opsional, fine-tuning lanjutan
```

- `image_dataset_from_directory` membagi data latih dan validasi secara otomatis dengan `seed=42`, dan jumlah output Dense menyesuaikan jumlah folder kelas.
- Jika menambah kelas baru, tambahkan entri `INFO` dan nama kelas pada daftar `CLASSES` fallback di `wkwk/web_app.py`. Pada clone tanpa folder `satwa7/`, daftar fallback itu yang dipakai.
- Foto yang ingin dipakai sebagai uji buta jangan dimasukkan ke `satwa7/`. Simpan terpisah untuk evaluasi, karena foto yang sudah ikut training tidak bisa lagi dipakai sebagai uji yang tidak pernah dilihat model.

## Evaluasi

Letakkan gambar evaluasi di `wkwk/heic_jpg/`, lalu dari root repo:

```bash
python wkwk/eval_kampus.py
```

Hasil inferensi ditulis ke `hasil_uji_kampus.csv`.

## Catatan

- `satwa7_model.h5` sudah tersedia di root repo, sehingga web dapat berjalan tanpa retraining.
- Jika model tidak ditemukan, `web_app.py` berhenti dan meminta `train_satwa.py` dijalankan lebih dulu.
- `test_angsa.py` adalah eksperimen biner awal yang bergantung pada path dataset Kaggle lokal; tidak diperlukan oleh web app.

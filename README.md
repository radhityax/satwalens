# SatwaLens

Klasifikasi gambar satwa kampus dengan MobileNetV2 transfer learning dan backend Flask.

Model terlatih tersedia di `satwa7_model.h5`. Tidak perlu retraining untuk menjalankan demo.

## Menjalankan aplikasi

```bash
git clone git@github.com:radhityax/satwalens.git
cd satwalens
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python wkwk/web_app.py
```

Buka http://127.0.0.1:5000

Unggah JPG atau HEIC, atau klik gambar contoh di halaman.

## Retraining (opsional)

Susun dataset di `satwa7/<kelas>/`, satu subfolder per kelas, minimal sekitar 60 gambar per kelas.

```bash
python wkwk/train_satwa.py
```

Tahap ini melatih classification head dengan frozen MobileNetV2 feature extractor dan menyimpan `satwa7_model.h5`. Partial fine-tuning lanjutan dapat dijalankan dengan `python wkwk/finetune_satwa.py`.

Kelas: angsa, ayam, burung_air, iguana, merak, merpati, rusa, ular.

## Catatan

- Gambar kampus awalnya merupakan held-out test set; atas masukan dosen, sebagian kemudian ditambahkan ke training set.
- Akurasi holdout validation 89% (174/195). Confusion matrix yang dihitung pada training set bersifat in-sample diagnostic, bukan held-out test accuracy.
- Flask development server ditujukan untuk demo lokal, bukan production WSGI server.
- Dataset Kaggle dan gambar asli tidak disertakan dalam repo.

Dokumentasi lengkap ada di `wkwk/TUTORIAL.md`.

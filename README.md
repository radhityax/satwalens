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

Kelas: angsa, ayam, burung_air, iguana, merak, merpati, rusa, ular.

Dokumentasi lengkap ada di `wkwk/TUTORIAL.md`.

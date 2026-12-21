# SatwaLens - kode

Panduan utama ada di `../README.md`. Jalankan semua perintah dari folder root repo, bukan dari `wkwk/`.

## Jalankan web

Dari root repo:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python wkwk/web_app.py
```

Buka http://127.0.0.1:5000

Di Windows, aktifkan venv dengan `.venv\Scripts\activate`.

## Training ulang

Siapkan data di `satwa7/<kelas>/*.jpg`, minimal sekitar 60 foto per kelas, lalu dari root repo:

```bash
python wkwk/train_satwa.py
```

Model tahap beku tersimpan ke `satwa7_model.h5`.

Fine-tune lanjutan opsional setelah `train_satwa.py` selesai:

```bash
python wkwk/finetune_satwa.py
```

`finetune_satwa.py` membuka 40 lapisan atas dengan learning rate kecil, seluruh BatchNorm tetap beku, memakai semua data, lalu menyimpan model akhir ke `satwa7_model.h5`.

## Evaluasi foto

Letakkan foto uji di `wkwk/heic_jpg/`, lalu dari root repo:

```bash
python wkwk/eval_kampus.py
```

Hasilnya ditulis ke `hasil_uji_kampus.csv`.

## Catatan

- `satwa7_model.h5` sudah ada di root repo, jadi web bisa jalan tanpa training.
- Kalau model tidak ada, `web_app.py` berhenti dan minta training dulu.
- `test_angsa.py` adalah eksperimen biner awal dan memakai path data Kaggle lokal; tidak diperlukan untuk web app.

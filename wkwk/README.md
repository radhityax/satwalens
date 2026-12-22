# SatwaLens

Deteksi satwa dari foto. MobileNetV2, 9 kelas:
angsa, ayam, burung_air, iguana, kalkun, merak, merpati, rusa, ular.

Penjelasan panjang: [TUTORIAL.md](TUTORIAL.md). Laporan: [LAPORAN_MODEL.md](LAPORAN_MODEL.md).

## Jalankan web

```bash
cd /mnt/430356562D272084/new-era-git/data_science/wkwk
../.venv/bin/flask --app web_app run --host 0.0.0.0 --port 5000
```

Buka http://127.0.0.1:5000

- `/` deteksi foto (JPG/PNG/HEIC langsung).
- `/studio` tambah data, hapus kelas, lalu **Train** (frozen + fine-tune otomatis).
- `/log` validasi + grafik, tombol Generate.
- `/setting` kelola model: tanggal/ukuran, Use candidate, Delete, Keep, Restore backup.

Training dari web **tidak menimpa model aktif**. Hasil masuk `../candidates/`; tukar lewat **Use**.

## Latih ulang dari terminal (opsional)

```bash
cd /mnt/430356562D272084/new-era-git/data_science
.venv/bin/python wkwk/train_satwa.py      # frozen -> satwa7_model.h5 + backup
.venv/bin/python wkwk/finetune_satwa.py  # fine-tune model aktif
.venv/bin/python wkwk/evaluate_report.py # hitung ulang csv + grafik
.venv/bin/python wkwk/eval_kampus.py     # uji foto kampus -> csv
```

Jangan jalanin training terminal bersamaan dengan Train di web.

## Data & model

- Latih: `../satwa7/` — 9 folder kelas, 1238 foto. Nama folder `satwa7` historis, jangan diganti (di-set di kode).
- Foto kampus: `heic_jpg/` (data uji); HEIC asli di `heic_raw/`.
- Model aktif `../satwa7_model.h5`; cadangan `../satwa7_model.backup*.h5`.
- Seed 42, 2 thread CPU.

Cek cepat:

```bash
curl -s -F "file=@heic_jpg/angsa.jpg" http://127.0.0.1:5000/predict
```

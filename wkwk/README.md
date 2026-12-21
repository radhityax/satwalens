# SatwaLens

Cara jalanin. Penjelasan panjang di [TUTORIAL.md](TUTORIAL.md).

```bash
cd /mnt/430356562D272084/new-era-git/data_science
PY=.venv/bin/python
```

Training:

```bash
$PY wkwk/test_angsa.py     # model biner angsa
$PY wkwk/train_satwa.py    # model multi-kelas
$PY wkwk/eval_kampus.py    # update hasil_uji_kampus.csv
```

Web:

```bash
cd /mnt/430356562D272084/new-era-git/data_science/wkwk
../.venv/bin/flask --app web_app run --host 0.0.0.0 --port 5000
```

Buka `http://127.0.0.1:5000`. Curl cepat (dari folder `wkwk`):

```bash
curl -s -F "file=@heic_jpg/angsa.jpg" http://127.0.0.1:5000/predict
```

Foto kampus awalnya data uji, tapi atas saran dosen sekarang ikut masuk training.
Tolok ukur jujur tetap akurasi validasi dari split 20% yang tidak dilatih; angka di
foto yang sudah masuk training bukan uji murni lagi.

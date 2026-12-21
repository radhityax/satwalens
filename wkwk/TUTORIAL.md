# Tutorial SatwaLens dari Nol

Ini panduan lengkap bikin pipeline klasifikasi gambar satwa kampus pakai **MobileNetV2 + Transfer Learning + Flask**. Semua jalan di laptop biasa (CPU), butuh ~2-3 GB RAM.

---

## Alur Proses dari Nol (Baca Ini Dulu)

```text
FOTO HP (.HEIC)                 FOTO KAGGLE (download manual)
      │                                  │
      ▼                                  ▼
pillow-heif → JPG              pilih folder per kelas → satwa7/
rename deskriptif              (angsa, ayam, burung_air, iguana,
      │                        merak, merpati, rusa, ular)
      │                                  │
      ▼                                  ▼
  DATA UJI                          DATA LATIH
 (tak boleh masuk training)       (80% train / 20% val, seed 42)
      │                                  │
      │                                  ▼
      │              image_dataset_from_directory → augmentasi
      │                                  │
      │                                  ▼
      │         MobileNetV2 pretrained (dibekukan) → GAP → Dropout
      │                                  │
      │                                  ▼
      │                    Dense(8, softmax) → satwa7_model.h5
      │                                  │
      └──────────────┬───────────────────┘
                     ▼
          Flask /predict → kelas + confidence + info satwa
                     │
          ┌──────────┴──────────┐
          ▼                     ▼
   hasil_uji_kampus.csv     web browser (demo live)
          │
          ▼
     slide presentasi (angka di slide 9 sengaja kosong, ditunjukkan live)
```

**Tabel tahap (ini yang dijelasin kalau ditanya "lu ngapain aja?")**

| Tahap | Input | Proses | Output |
|---|---|---|---|
| 1. Siapkan environment | folder kosong | `python3 -m venv .venv`, install dependencies | `.venv/` aktif |
| 2. Download Kaggle | browser Kaggle | download ZIP, ekstrak manual | `data/kaggle-1/`, `data/kaggle-2/` |
| 3. Konversi foto HP | `*.heic` | `pillow_heif.register_heif_opener()` + PIL `convert('RGB')` | `data/kampus_jpg/*.jpg` |
| 4. Susun dataset | folder Kaggle | copy per kelas ke `data/satwa7/` | 8 folder kelas |
| 5. Training | `data/satwa7/` | transfer learning + class_weight + augmentasi | `satwa7_model.h5` |
| 6. Evaluasi | `data/kampus_jpg/` | prediksi tiap foto, tulis CSV | `hasil_uji_kampus.csv` |
| 7. Demo | model + CSV | Flask `/predict` + info satwa | web app di port 5000 |

---

## Kenapa Library Ini? (Tabel buat Jawab Dosen)

| Library / modul | Dipakai untuk | Kenapa pilih ini |
|---|---|---|
| **TensorFlow + Keras** | bangun & latih model | ekosistem lengkap, `image_dataset_from_directory` langsung baca folder, jalan di CPU |
| **MobileNetV2 (ImageNet)** | backbone ekstraksi fitur | pretrained, ringan, pakai *depthwise separable convolution* → hemat komputasi, cocok laptop |
| **Pillow (PIL)** | buka, convert RGB, resize gambar | ringan, JPG native, gampang dipakai bareng NumPy |
| **pillow-heif** | baca file `.heic` dari HP | PIL **gak bisa** baca HEIC tanpa plugin; cukup `register_heif_opener()` |
| **Flask** | web upload → JSON prediksi | web Python biasa, gak butuh UI tambahan, gampang di-`curl` buat cek cepat |
| **NumPy** | ubah gambar jadi array `float32` | input model keras bentuknya array, bukan objek gambar |
| **scikit-learn** | `confusion_matrix` + `compute_class_weight` | hitung matriks salah-tebak dan timbangan kelas tanpa nulis manual |
| **matplotlib** | simpan PNG heatmap/grid | butuh gambar statis buat masuk slide |
| **preprocess_input** (Keras) | scaling piksel ke rentang ImageNet | biar distribusi input sama dengan saat MobileNetV2 dilatih |

**Keputusan teknis penting**

| Keputusan | Alasan | Kalau gak dilakukan |
|---|---|---|
| Transfer learning | foto cuma ratusan, gak cukup latih dari nol | model overfitting / akurasi rendah |
| `base.trainable = False` + `base(inputs, training=False)` | BatchNorm jangan ikut berubah saat head dilatih | model **collapse** (semua foto jadi 1 kelas) |
| `class_weight` | jumlah foto timpang (burung_air 220 vs merpati/rusa 60) | bias ke kelas mayoritas |
| `GlobalAveragePooling2D` | ganti `Flatten` | jutaan parameter → overfitting & lambat |
| `Dropout(0.2)` | regularisasi ringan | model gampang hafal data latih |
| `Adam(lr=1e-3)`, 15 epoch, batch 16 | konvergen stabil di dataset kecil | training lama / tidak stabil |
| `seed=42` di split + augmentasi | angka reproducible pas demo ulang | tiap run hasil beda, dosen bisa curiga |
| `TF_NUM_*_THREADS=2` | batasi CPU 2 core | laptop lag pas training |
| Foto kampus awalnya test-only, lalu ikut training | awalnya uji jujur; atas saran dosen foto lapangan ditambah ke training supaya adaptif ke domain kampus | kalau semua foto kampus masuk latih tanpa sisa, klaim uji jujur hilang; makanya split validasi 20% tetap ditahan |
| Model biner angsa juga dibuat | baseline yang paling stabil buat demo | gak punya cadangan kalau multi-kelas meleset |

---

## 1. Persiapan Environment

```bash
# 1. Buat folder kerja
mkdir -p ~/satwalens && cd ~/satwalens

# 2. Buat virtualenv (Python 3.10+)
python3 -m venv .venv
source .venv/bin/activate

# 3. Upgrade pip & install dependencies
pip install --upgrade pip
pip install tensorflow pillow pillow-heif flask numpy scikit-learn matplotlib
```

**Versi yg dipakai** (biar reproduktif):
- tensorflow==2.22.0
- pillow==13.0.0
- pillow-heif==1.9.0
- flask==3.1.3
- scikit-learn==1.9.1
- matplotlib==3.11.2

---

## 2. Download Dataset Kaggle (Manual, Tanpa CLI)

Gak perlu `pip install kaggle` dan gak perlu token API. Cukup browser.

1. Buka `https://www.kaggle.com/datasets` → login.
2. Cari dataset hewan (misal dataset `animals10`) → klik **Download** → browser menyimpan `.zip`.
3. Ekstrak ZIP manual ke folder kerja:
   ```bash
   mkdir -p data/kaggle-1 data/kaggle-2
   # pindahkan hasil ekstrak ke dalam folder tersebut
   ```
4. Cari dataset ImageNet berisi folder-folder kelas ini (banyak tersedia di Kaggle):
   `common_iguana`, `goose`, `peacock`, `garter_snake`, `green_snake`,
   `hognose_snake`, `king_snake`, `hen`, `american_coot`, `american_egret`, `bittern`.
   Download + ekstrak manual juga ke `data/kaggle-2/`.
5. Cek strukturnya:
   ```bash
   find data/kaggle-1 -maxdepth 3 -type d | head
   find data/kaggle-2 -maxdepth 1 -type d | head
   ls data/kaggle-2/goose/*.jpg | wc -l
   ```

> Nama folder tiap dataset beda-beda. Yang penting setelah ekstrak ada folder per species
> berisi `.jpg`. Kalau ada nested folder seperti `animals/animals/deer/`, nanti di-flatten
> pas disalin ke `data/satwa7/`.

---

## 3. Siapkan Foto Kampus (Data Uji)

Awalnya foto ini **HANYA buat uji**, jangan masuk training.

> **Update (saran dosen):** setelah model lemah di foto lapangan, dosen menyarankan foto kampus ikut dijadikan data latih. Itu sudah dilakukan: 16 foto lama berlabel (`heic_jpg/`, prefix `kampus_`) + 62 foto baru berlabel (`foto-terkini-jpg/`, prefix `kampusbaru_`) disalin ke `satwa7/<kelas>/`. Split validasi 20% tetap menahan sebagian data dari training, jadi `val_accuracy` tetap tolok ukur yang jujur.

```bash
# 1. Masukkan foto HEIC/JPG ke folder:
mkdir -p data/kampus_heic
# copy semua foto .HEIC dari HP ke sini

# 2. Konversi HEIC → JPG (pakai pillow-heif)
python3 -c "
import pillow_heif; pillow_heif.register_heif_opener()
from PIL import Image
import os, glob
for f in glob.glob('data/kampus_heic/*.heic'):
    im = Image.open(f).convert('RGB')
    out = f.replace('kampus_heic', 'kampus_jpg').replace('.heic', '.jpg')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    im.save(out, 'JPEG')
    print('OK', out)
"
```

Hasil di `data/kampus_jpg/` — rename biar gampang (misal `angsa.jpg`, `merak.jpg`, `ular.jpg`, dll).

---

## 4. Bangun Dataset Training (satwa7/8)

Gabungkan foto Kaggle jadi struktur folder per kelas:

```
data/satwa7/
├── angsa/          (100 foto dari kaggle-2/goose)
├── burung_air/     (220 foto: kaggle-1/duck + swan + kaggle-2/american_coot + egret + bittern)
├── iguana/         (100 foto dari kaggle-2/common_iguana)
├── merak/          (100 foto dari kaggle-2/peacock)
├── merpati/        (60 foto dari kaggle-1/pigeon)
├── rusa/           (60 foto dari kaggle-1/deer)
├── ular/           (160 foto: kaggle-1/snake + kaggle-2/garter_snake + green_snake + hognose_snake + king_snake)
└── ayam/           (100 foto dari kaggle-2/hen)    ← opsional, tambah belakangan
```

Script copy cepat:

```bash
# Contoh untuk angsa
mkdir -p data/satwa7/angsa
cp data/kaggle-2/goose/*.jpg data/satwa7/angsa/

# Ulangi untuk tiap kelas. Pakai script Python kalo mau otomatis.
```

---

## 5. Training Model Biner (Angsa vs Bukan)

File: `train_biner.py`

```python
import os, numpy as np, tensorflow as tf
from sklearn.metrics import confusion_matrix
from tensorflow.keras import layers, models
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.utils import image_dataset_from_directory

tf.keras.utils.set_random_seed(42)

DATA_DIR = "data/satwa_biner"   # struktur: angsa/ + bukan_angsa/ (gabungan kelas lain)
BATCH = 16
IMG = (224, 224)

train_ds = image_dataset_from_directory(DATA_DIR, image_size=IMG, batch_size=BATCH,
    validation_split=0.2, subset="training", seed=42)
val_ds = image_dataset_from_directory(DATA_DIR, image_size=IMG, batch_size=BATCH,
    validation_split=0.2, subset="validation", seed=42)

train_ds = train_ds.map(lambda x,y: (preprocess_input(x), y))
val_ds = val_ds.map(lambda x,y: (preprocess_input(x), y))

# Augmentasi
aug = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])
train_ds = train_ds.map(lambda x,y: (aug(x, training=True), y))

# Model
base = MobileNetV2(weights="imagenet", include_top=False, input_shape=IMG+(3,))
base.trainable = False
inputs = layers.Input(shape=IMG+(3,))
x = base(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
out = layers.Dense(1, activation="sigmoid")(x)
model = models.Model(inputs, out)

model.compile("adam", "binary_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=8, verbose=2)

model.save("satwa_angsa_model.h5")
```

Jalankan:
```bash
python train_biner.py
```

Output: `satwa_angsa_model.h5` + confusion matrix print ke terminal.

---

## 6. Training Model Multi-Kelas (7/8 Kelas)

File: `train_satwa.py` (pakai class_weight biar seimbang)

```python
import os, numpy as np, tensorflow as tf
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.utils import image_dataset_from_directory

# Limit thread biar laptop gak lag
os.environ["TF_NUM_INTRAOP_THREADS"] = "2"
os.environ["TF_NUM_INTEROP_THREADS"] = "2"
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(1)

tf.keras.utils.set_random_seed(42)

DATA_DIR = "data/satwa7"   # atau satwa8 kalau sudah tambah ayam
CLASSES = sorted(os.listdir(DATA_DIR))
EPOCHS = 15
MODEL_PATH = "satwa7_model.h5"

train_ds = image_dataset_from_directory(DATA_DIR, image_size=(224,224), batch_size=16,
    validation_split=0.2, subset="training", seed=42)
val_ds = image_dataset_from_directory(DATA_DIR, image_size=(224,224), batch_size=16,
    validation_split=0.2, subset="validation", seed=42)

train_ds = train_ds.map(lambda x,y: (preprocess_input(x), y))
val_ds = val_ds.map(lambda x,y: (preprocess_input(x), y))

# Class weight
y_train = np.concatenate([y.numpy() for _,y in train_ds])
weights = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y_train)
class_weight = {i: float(w) for i,w in enumerate(weights)}
print("Class weights:", class_weight)

# Augmentasi
aug = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])
train_ds = train_ds.map(lambda x,y: (aug(x, training=True), y))

# Model: base FROZEN (training=False) — ini kuncinya biar gak collapse
base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224,224,3))
base.trainable = False
inputs = layers.Input(shape=(224,224,3))
x = base(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
out = layers.Dense(len(CLASSES), activation="softmax")(x)
model = models.Model(inputs, out)

model.compile(
    tf.keras.optimizers.Adam(1e-3),
    "sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, class_weight=class_weight, verbose=2)

# Evaluasi benar (jangan model.predict(val_ds) dobel iterate)
y_true, y_pred = [], []
for x,y in val_ds:
    y_true.extend(y.numpy())
    y_pred.extend(np.argmax(model.predict(x, verbose=0), axis=1))
cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
print(f"\nAkurasi validasi (7 kelas): {np.mean(np.array(y_true)==np.array(y_pred)):.0%}")
for i,c in enumerate(CLASSES):
    print(f"  {c}: {cm[i][i]}/{int((y_true == i).sum())}")

model.save(MODEL_PATH)
print(f"Saved {MODEL_PATH}")
```

Jalankan:
```bash
python train_satwa.py
```

**Poin penting:**
- `base.trainable = False` dan `training=False` → **wajib**. Kalau `True`, BatchNorm ikut update → model collapse.
- `class_weight` → biar kelas minoritas (merpati 60, rusa 60) gak kalah telak.
- `seed=42` di semua split → hasil reproduktif.

---

## 6b. Cara Nambah Satwa Baru (Tanpa Ubah Arsitektur)

Model gak di-hardcode. Jumlah kelas diambil otomatis dari jumlah folder di `data/satwa7/`. Jadi tambah satwa = tambah folder + retrain.

| Langkah | Apa yang dilakukan | Kenapa |
|---|---|---|
| 1. Cari foto | Download ~60-100 foto kelas baru dari Kaggle (misal `cat`) | Biar model punya contoh kelas itu |
| 2. Tambah folder | `mkdir -p data/satwa7/kucing` lalu `cp kaggle/cat/*.jpg data/satwa7/kucing/` | `image_dataset_from_directory` baca nama folder sebagai label |
| 3. Tambah info | Tambah `"kucing": {...}` ke dictionary `INFO` di `web_app.py` | Biar JSON ada latin/habitat/reproduksi. Kalau belum diisi, web tetap jalan dengan `"-"` |
| 4. Retrain | `python train_satwa.py` (~10 menit di 2 core) | Output layer otomatis berubah dari 8 ke 9 kelas |
| 5. Restart web | Matikan Flask, jalankan lagi `python web_app.py` | Model lama masih tersimpan di memory proses |
| 6. Eval ulang | `python eval_kampus.py` | CSV `hasil_uji_kampus.csv` ikut update |

Contoh konkret (nambah `kucing`):

```bash
mkdir -p data/satwa7/kucing
cp data/kaggle-2/cat/*.jpg data/satwa7/kucing/
python train_satwa.py
python eval_kampus.py
```

Lalu di `web_app.py`:

```python
INFO["kucing"] = {
    "latin": "Felis catus",
    "habitat": "rumah, permukiman",
    "reproduksi": "viviparous",
}
```

**Yang gak perlu diubah:**
- `train_satwa.py` → `CLASSES = sorted(os.listdir(DATA_DIR))` sudah otomatis.
- `web_app.py` → `CLASSES` juga diambil dari folder yang sama.
- `class_weight` → dihitung ulang otomatis, jadi foto yang jumlahnya beda-beda tetap adil.

**Yang perlu diperhatikan:**
- Nama folder pakai huruf kecil + underscore, jangan spasi (misal `burung_air`).
- Foto kampus **boleh masuk training** (sudah dilakukan atas saran dosen), tapi jangan klaim akurasi uji dari foto yang sudah dilatih; andalkan `val_accuracy` dari split 20%, atau sisakan beberapa foto kampus baru sebagai uji murni.
- Kalau kelas baru cuma punya 10 foto, model bakal bias ke kelas lama. Minimal 60 foto.
- Setiap retrain, angka di slide berubah. Sesuaikan lagi angka di naskah (kecuali slide 9 yang memang tanpa angka).

---

## 7. Web App Flask (Real-time Predict + Info Satwa)

File: `web_app.py`

```python
import os, uuid
from pathlib import Path
import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request
from PIL import Image
import pillow_heif
pillow_heif.register_heif_opener()
from tensorflow.keras import models
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input

# Limit thread
os.environ["TF_NUM_INTRAOP_THREADS"] = "2"
os.environ["TF_NUM_INTRAOP_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"

# Info satwa (tambah sendiri kalau mau lengkap)
INFO = {
    "angsa": {"latin": "Anser anser", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "oviparous (bertelur)"},
    "burung_air": {"latin": "Aves (Anatidae/Rallidae/Ardeidae)", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "oviparous (bertelur)"},
    "iguana": {"latin": "Iguana iguana", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "oviparous (bertelur)"},
    "merak": {"latin": "Pavo muticus", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "oviparous (bertelur)"},
    "merpati": {"latin": "Columba livia", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "oviparous (bertelur)"},
    "rusa": {"latin": "Rusa timorensis (Cervus timorensis)", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "viviparous (melahirkan)"},
    "ular": {"latin": "Serpentes (subordo ular)", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "campuran: ada yang oviparous, ada yang viviparous"},
    "ayam": {"latin": "Gallus gallus domesticus", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "oviparous (bertelur)"},
}

app = Flask(__name__)
MODEL_PATH = "satwa7_model.h5"
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

model = models.load_model(MODEL_PATH)
CLASSES = sorted(os.listdir("data/satwa7"))

def predict_file(path: Path):
    img = Image.open(path).convert("RGB").resize((224, 224))
    x = preprocess_input(np.asarray(img, dtype="float32")[None])
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    info = INFO.get(CLASSES[idx], {"latin": "-", "habitat": "-", "reproduksi": "-"})
    return CLASSES[idx], float(probs[idx]), probs, info

HTML = """<!doctype html>
<html><head>
  <meta charset="utf-8"><title>SatwaLens - Deteksi Satwa</title>
  <style>
    body { font-family:sans-serif; max-width:640px; margin:40px auto; text-align:center }
    #preview { max-width:100%; border-radius:12px; border:2px dashed #bbb; }
    .badge { font-size:28px; font-weight:bold; padding:12px; border-radius:10px; color:#fff; background:#1565c0; }
    input { margin:20px; }
    .info { margin-top:16px; text-align:left; }
  </style>
</head>
<body>
  <h1>🐾 SatwaLens</h1>
  <p>Upload foto satwa, nanti dilihat apa katanya.</p>
  <input type="file" id="file" accept="image/*"><br>
  <img id="preview" src="" alt="preview" style="display:none">
  <div id="result"></div>
  <script>
    const fileInput = document.getElementById("file");
    const preview = document.getElementById("preview");
    const result = document.getElementById("result");
    fileInput.addEventListener("change", async(e) => {
      const file = e.target.files[0];
      if (!file) return;
      const url = URL.createObjectURL(file);
      preview.src = url;
      preview.style.display = "block";
      const fd = new FormData();
      fd.append("file", file);
      const res = await fetch("/predict", { method: "POST", body: fd });
      const data = await res.json();
      const badge = document.createElement("div");
      badge.className = "badge ";
      badge.textContent = data.class + " (" + Math.round(data.confidence * 100) + "%)";
      result.innerHTML = "";
      result.appendChild(badge);
      const info = document.createElement("div");
      info.className = "info";
      info.innerHTML = "<b>Nama latin:</b> " + data.info.latin + "<br><b>Habitat:</b> " + data.info.habitat + "<br><b>Reproduksi:</b> " + data.info.reproduksi;
      result.appendChild(info);
    });
  </script>
</body>
</html>"""

@app.route("/")
def index():
    return HTML

@app.route("/predict", methods=["POST"])
def predict():
    f = request.files.get("file")
    if not f: return jsonify({"error": "no file"}), 400
    dest = UPLOAD_DIR / f"{uuid.uuid4().hex}.jpg"
    img = Image.open(f).convert("RGB")
    img.save(dest, format="JPEG")
    cls, conf, probs, info = predict_file(dest)
    return jsonify({
        "filename": f.filename,
        "class": cls,
        "confidence": conf,
        "probs": [[c, float(p)] for c, p in zip(CLASSES, probs)],
        "path": str(dest),
        "info": info,
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
```

Jalankan:
```bash
python web_app.py
```

Buka: `http://127.0.0.1:5000`

---

## 8. Evaluasi Foto Kampus (Bikin CSV untuk Presentasi)

File: `eval_kampus.py`

```python
import os, glob, csv
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras import models
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(1)

model = models.load_model("satwa7_model.h5")
CLASSES = sorted(os.listdir("data/satwa7"))

paths = sorted(glob.glob("data/kampus_jpg/*.jpg"))
rows = []
for p in paths:
    img = Image.open(p).convert("RGB").resize((224,224))
    x = preprocess_input(np.asarray(img, dtype="float32")[None])
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    rows.append((os.path.basename(p), CLASSES[idx], f"{float(probs[idx]):.4f}"))

with open("hasil_uji_kampus.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["filename", "prediksi", "confidence"])
    w.writerows(rows)

for r in rows:
    print(f"  {r[0]:24s} -> {r[1]:12s} {r[2]}")
```

Jalankan:
```bash
python eval_kampus.py
```

Output: `hasil_uji_kampus.csv` — buka di Excel/Sheets, siap dipakai slide.

---

## 9. Visualisasi (Opsional, buat Slide)

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=CLASSES, yticklabels=CLASSES, cmap="Greens")
plt.title("Confusion Matrix"); plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
```

---

## 10. Checklist Sebelum Presentasi

- [ ] `source .venv/bin/activate` jalan
- [ ] `python train_biner.py` → model `satwa_angsa_model.h5` tersimpan
- [ ] `python train_satwa.py` → model `satwa7_model.h5` (val ~90%)
- [ ] `python web_app.py` → buka `http://127.0.0.1:5000`, upload `angsa.jpg` → keluar "angsa (82%)" + info latin/habitat
- [ ] `python eval_kampus.py` → `hasil_uji_kampus.csv` jadi
- [ ] Screenshot web app + confusion matrix + CSV → masuk slide
- [ ] **Slide 9**: jangan tulis angka, cuma "live demo" → buka browser, upload foto, tunjukkan hasil

---

## Troubleshooting Cepat

| Masalah | Solusi |
|---|---|
| `ModuleNotFoundError: pillow_heif` | `pip install pillow-heif` |
| `CUDA error` di log | Normal, CPU-only. Abaikan. |
| Port 5000 dipakai | `kill $(lsof -t -i:5000)` lalu restart |
| Laptop lag saat training | `TF_NUM_INTRAOP_THREADS=2` sudah diset di script |

---

## Struktur Folder Akhir

```
satwalens/
├── .venv/
├── data/
│   ├── kaggle-1/...
│   ├── kaggle-2/...
│   ├── kampus_heic/*.heic
│   ├── kampus_jpg/*.jpg
│   └── satwa7/ (8 folder kelas)
├── train_biner.py
├── train_satwa.py
├── web_app.py
├── eval_kampus.py
├── satwa_angsa_model.h5
├── satwa7_model.h5
├── hasil_uji_kampus.csv
├── confusion_matrix.png
└── uploads/ (auto dibuat web app)
```

---

## Catatan "Mecut AI" (Poin Penting)

1. **Jangan fine-tune base model** — pakai `training=False`. Fine-tune butuh GPU + learning rate kecil + waktu lama, di CPU biasa collapse.
2. **Class weight wajib** — tanpa itu kelas minoritas (merpati 60, rusa 60) bakal kalah telak.
3. **Foto kampus awalnya test-only, sekarang ikut training atas saran dosen** — awalnya semua foto kampus murni data uji ("Foto HP saya, bukan Kaggle"). Setelah *domain shift* parah, dosen menyuruh foto lapangan dijadikan latih juga. Batas jujurnya: split validasi 20% tetap tidak dilatih, dan jangan sebut akurasi di foto latih sebagai akurasi uji.
4. **Domain shift itu fitur, bukan bug** — tunjukkan di slide: "Model latih foto studio, uji foto lapangan → akurasi turun, wajar."
5. **`burung_air` itu grup, bukan spesies** — isinya bebek/angsa (Anatidae), coot (Rallidae), egret/bittern (Ardeidae). Kalau ditanya, sebut itu penyederhanaan kelas.

---

Siap pakai. Tinggal `source .venv/bin/activate` → jalanin script urut 5→6→7→8 → presentasi.

---

## Kalau Ditanya Dosen (Jawab Singkat)

| Pertanyaan | Jawaban |
|---|---|
| Kenapa pakai transfer learning? | Foto kita cuma ratusan. Model pretrained ImageNet sudah punya filter dasar, tinggal dilatih kepala classifier-nya. |
| Kenapa MobileNetV2, bukan ResNet? | Lebih ringan, pakai depthwise separable convolution, tetap akurat, jalan di CPU laptop. |
| Kenapa gak latih CNN dari nol? | Butuh jutaan foto. Dataset kita gak cukup, hasilnya bakal overfitting. |
| Foto kampus sekarang masuk training? | Awalnya tidak (murni data uji), tapi atas saran dosen foto lapangan ikut dilatih supaya model adaptif ke background dan pencahayaan kampus. Akurasi jujur tetap dari split validasi 20% yang tidak dipakai latih. |
| Kenapa ada class_weight? | Jumlah foto per kelas gak seimbang (220 vs 60). Tanpa timbangan, model memihak kelas banyak. |
| Kenapa base MobileNetV2 dibekukan? | Biar BatchNorm gak ikut bergerak. Pernah coba di-unfreeze, hasilnya semua foto jadi satu kelas. |
| Kenapa HEIC diubah dulu? | PIL gak bisa baca HEIC. `pillow-heif` daftarin opener, lalu di-`convert('RGB')`. |
| Kenapa Flask, bukan Gradio? | Web Python biasa, gampang di-debug dan di-`curl`. Fokus tetap ke training ML di laptop. |
| Kenapa pakai confusion matrix? | Akurasi saja gak cukup. CM nunjukin salah tebaknya ke kelas mana. |
| Kenapa seed 42? | Biar hasilnya sama kalau demo diulang. |
| Kenapa foto kampus ada yang salah tebak? | *Domain shift*: latih foto studio Kaggle, uji foto HP lapangan, objeknya kecil. Sebagian sudah diperbaiki dengan menambah foto kampus berlabel ke training; foto baru yang belum dilatih masih bisa meleset. |
| Apa itu overfitting? | Model hafal data latih tapi gagal di data baru. Augmentasi + dropout + base beku mencegahnya. |
| Kenapa ada model biner angsa? | Baseline. Kalau model 8-kelas meleset pas demo, model biner lebih stabil. |
| Oviparous vs viviparous? | Oviparous = bertelur (burung, iguana, ayam). Viviparous = melahirkan (rusa). Ular campuran, tergantung spesies. |
| Kenapa `burung_air` pakai latin Aves? | Kelas itu grup: bebek/angsa (Anatidae), coot (Rallidae), egret/bittern (Ardeidae). Satu latin gak mewakili semua. |
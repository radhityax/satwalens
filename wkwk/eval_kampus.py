import csv
import glob
import os

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras import models
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"

tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(1)

ROOT = "/mnt/430356562D272084/new-era-git/data_science"
MODEL_PATH = f"{ROOT}/satwa7_model.h5"
DATA_DIR = f"{ROOT}/satwa7"
GAMBAR = f"{ROOT}/wkwk/heic_jpg"
CSV_PATH = f"{ROOT}/hasil_uji_kampus.csv"

model = models.load_model(MODEL_PATH)
CLASSES = sorted(os.listdir(DATA_DIR))

paths = sorted(glob.glob(f"{GAMBAR}/*.jpg"))
seen = set()
rows = []
for p in paths:
    name = os.path.basename(p)
    if name in seen:
        continue
    seen.add(name)
    img = Image.open(p).convert("RGB").resize((224, 224))
    x = preprocess_input(np.asarray(img, dtype="float32")[None])
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    rows.append((name, CLASSES[idx], f"{float(probs[idx]):.4f}"))

with open(CSV_PATH, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["filename", "prediksi", "confidence"])
    w.writerows(rows)

for name, cls, conf in rows:
    print(f"  {name:24s} -> {cls:12s} {float(conf):.2%}")
print(f"\n{len(rows)} foto tersimpan ke {CSV_PATH}")

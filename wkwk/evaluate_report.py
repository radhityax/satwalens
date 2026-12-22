"""Evaluate the ACTIVE model on the seeded 20% validation split, write
csv/metrik_validasi_per_kelas.csv, then regenerate the report PNGs.

Dipakai oleh tombol "Generate now" di halaman /log setelah model berubah.
Jalan: python wkwk/evaluate_report.py
"""
import csv
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix
from tensorflow.keras import models
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

tf.keras.utils.set_random_seed(42)
_INTRA = int(os.environ.get("TF_NUM_INTRAOP_THREADS", "2"))
tf.config.threading.set_intra_op_parallelism_threads(_INTRA)
tf.config.threading.set_inter_op_parallelism_threads(1)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "satwa7"
MODEL_PATH = ROOT / "satwa7_model.h5"
CSV_DIR = ROOT / "csv"
IMG_DIR = ROOT / "images"

CLASSES = sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())

model = models.load_model(MODEL_PATH)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    image_size=(224, 224),
    batch_size=16,
    validation_split=0.2,
    subset="validation",
    seed=42,
)
val_ds = val_ds.map(lambda x, y: (preprocess_input(x), y))

y_true, y_pred = [], []
for x, y in val_ds:
    probs = model.predict(x, verbose=0)
    y_true.extend(y.numpy().tolist())
    y_pred.extend(np.argmax(probs, axis=1).tolist())

cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))

CSV_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(parents=True, exist_ok=True)

total_benar = 0
total_val = 0
rows = []
for i, name in enumerate(CLASSES):
    total = int((np.asarray(y_true) == i).sum())
    benar = int(cm[i, i])
    total_benar += benar
    total_val += total
    recall = round(benar / total, 2) if total else 0.0
    rows.append((name, benar, total, recall))

with open(CSV_DIR / "metrik_validasi_per_kelas.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["kelas", "benar", "total_validasi", "recall"])
    w.writerows(rows)
    w.writerow(["TOTAL", total_benar, total_val,
                round(total_benar / total_val, 2) if total_val else 0.0])

# Regenerate images/validasi_per_kelas.png + training_curves.png from the CSVs.
subprocess.run([sys.executable, str(ROOT / "wkwk" / "plot_report.py")],
               cwd=str(ROOT), check=False)

print(f"EVAL_OK {total_benar}/{total_val} classes={len(CLASSES)}")

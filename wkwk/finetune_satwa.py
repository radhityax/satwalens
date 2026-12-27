import os
from pathlib import Path

os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import models
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

tf.keras.utils.set_random_seed(42)
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(1)

# Urutan reproduksi model akhir:
# 1. python wkwk/train_satwa.py
#    Transfer learning tahap classification head: MobileNetV2 feature extractor
#    dalam keadaan frozen, classification head dilatih, holdout validation 89%.
#    Menyimpan model hasil head training ke satwa7_model.h5.
# 2. python wkwk/finetune_satwa.py  (file ini)
#    Partial fine-tuning: unfreeze 40 layer teratas dengan learning rate kecil,
#    seluruh BatchNormalization tetap non-trainable (mode inferensi),
#    fine-tuning pada full training set, lalu simpan model akhir ke file sama.

ROOT = Path(__file__).resolve().parent.parent
import os as _os
INPUT_MODEL = Path(_os.environ.get("FT_INPUT", str(ROOT / "satwa7_model.h5")))
OUTPUT_MODEL = Path(_os.environ.get("SATWALENS_MODEL_OUT", str(ROOT / "satwa7_model.h5")))
MODEL_PATH = INPUT_MODEL
DATA_DIR = ROOT / "satwa7"

TOP_UNFREEZE = 40
EPOCHS = 8
LEARNING_RATE = 1e-5
BATCH = 16

if not MODEL_PATH.exists():
    raise SystemExit(
        f"Model tidak ditemukan: {MODEL_PATH}\n"
        "Jalankan dulu: python wkwk/train_satwa.py"
    )

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    image_size=(224, 224),
    batch_size=BATCH,
    shuffle=True,
    seed=42,
)
CLASSES = train_ds.class_names
train_ds = train_ds.map(lambda x, y: (preprocess_input(x), y))

y_all = np.concatenate([y.numpy() for _, y in train_ds])
weights = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y_all)
class_weight = {i: float(w) for i, w in enumerate(weights)}
print("Class weights:", class_weight)

aug = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
])
train_ds = train_ds.map(lambda x, y: (aug(x, training=True), y))

model = models.load_model(MODEL_PATH, compile=False)

base = None
for layer in model.layers:
    if "mobilenetv2" in layer.name.lower():
        base = layer
        break
if base is None:
    base = model.layers[1]

# Aktifkan trainability backbone, lalu set BatchNormalization non-trainable
# dan batasi fine-tuning hanya pada 40 layer teratas.
base.trainable = True
n_layers = len(base.layers)
for i, layer in enumerate(base.layers):
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False
    elif i >= n_layers - TOP_UNFREEZE:
        layer.trainable = True
    else:
        layer.trainable = False

trainable_params = sum(
    int(w.shape.num_elements()) for w in model.trainable_weights
)
print(f"Kelas: {CLASSES}")
print(f"Lapisan backbone: {n_layers}, {TOP_UNFREEZE} teratas dilatih")
print(f"Parameter dilatih: {trainable_params}")

model.compile(
    tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    "sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

history = model.fit(
    train_ds,
    epochs=EPOCHS,
    class_weight=class_weight,
    verbose=2,
)

last_acc = history.history.get("accuracy", [None])[-1]
last_loss = history.history.get("loss", [None])[-1]
print(f"\nFine-tune selesai. accuracy latih terakhir: {last_acc:.4f}, loss: {last_loss:.4f}")
print("Catatan: ini data latih (in-sample), bukan akurasi uji buta.")

# Cadangan hanya untuk jalur CLI (menulis model utama). Saat training web, OUTPUT adalah file candidate
# yang boleh dibuang, dan cadangan antara justru mengotori folder candidate + salah dipilih saat promote.
if not _os.environ.get("SATWALENS_MODEL_OUT") and INPUT_MODEL.exists():
    import shutil, time
    bk = INPUT_MODEL.with_name(INPUT_MODEL.stem + ".backup-" + time.strftime("%Y%m%d-%H%M%S") + INPUT_MODEL.suffix)
    shutil.copy2(INPUT_MODEL, bk)
    print("Backup:", bk)
OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
model.save(OUTPUT_MODEL)
print(f"Saved {OUTPUT_MODEL}")

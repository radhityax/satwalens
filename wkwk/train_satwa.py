import os

os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input

tf.keras.utils.set_random_seed(42)
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(1)

DATA_DIR = "/mnt/430356562D272084/new-era-git/data_science/satwa7"
CLASSES = sorted(os.listdir(DATA_DIR))
EPOCHS = 15
MODEL_PATH = "/mnt/430356562D272084/new-era-git/data_science/satwa7_model.h5"

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, image_size=(224, 224), batch_size=16,
    validation_split=0.2, subset="training", seed=42,
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, image_size=(224, 224), batch_size=16,
    validation_split=0.2, subset="validation", seed=42,
)
train_ds = train_ds.map(lambda x, y: (preprocess_input(x), y))
val_ds = val_ds.map(lambda x, y: (preprocess_input(x), y))

y_train = np.concatenate([y.numpy() for _, y in train_ds])
weights = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y_train)
class_weight = {i: float(w) for i, w in enumerate(weights)}
print("Class weights:", class_weight)

aug = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])
train_ds = train_ds.map(lambda x, y: (aug(x, training=True), y))

base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
base.trainable = False
inputs = layers.Input(shape=(224, 224, 3))
x = base(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
out = layers.Dense(len(CLASSES), activation="softmax")(x)
model = models.Model(inputs, out)

model.compile(
    tf.keras.optimizers.Adam(learning_rate=1e-4),
    "sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS,
          class_weight=class_weight, verbose=2)

val_loss, val_acc = model.evaluate(val_ds, verbose=0)
print(f"\nAkurasi validasi ({len(CLASSES)} kelas): {val_acc:.0%}")
print(f"Class order: {CLASSES}")

y_true, y_pred = [], []
for x, y in val_ds:
    y_true.extend(y.numpy())
    y_pred.extend(np.argmax(model.predict(x, verbose=0), axis=1))
y_true = np.asarray(y_true)
y_pred = np.asarray(y_pred)
cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
print("\nConfusion matrix (nilai):")
for i, c in enumerate(CLASSES):
    print(f"  {c}: {cm[i][i]}/{int((y_true == i).sum())}")

model.save(MODEL_PATH)
print(f"Saved {MODEL_PATH}")
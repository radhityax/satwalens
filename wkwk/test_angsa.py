import glob
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input

K2 = "/mnt/13E5E3D30278060F/kaggle-2"
KAMPUS = "/mnt/430356562D272084/new-era-git/data_science/wkwk/jpg"
NEG_FOLDERS = ["black_swan", "white_stork", "crane", "peacock"]

tf.keras.utils.set_random_seed(42)  # biar tiap jalan ulang hasilnya sama


def load(paths, label):
    imgs = [tf.keras.utils.load_img(p, target_size=(224, 224)) for p in paths]
    x = preprocess_input(np.asarray(imgs, dtype="float32"))
    y = np.full(len(paths), label, dtype="float32")
    return x, y


def load_n(folder, n):
    paths = sorted(glob.glob(f"{K2}/{folder}/*.jpg"))[:n]
    return paths, folder


# ---------- 1. Kumpulkan data ----------
pos_paths, _ = load_n("goose", 100)
neg_paths = []
for f in NEG_FOLDERS:
    neg_paths += sorted(glob.glob(f"{K2}/{f}/*.jpg"))[:25]
print(f"Angsa: {len(pos_paths)} foto, Bukan angsa: {len(neg_paths)} foto "
      f"({', '.join(NEG_FOLDERS)})")

x_pos, y_pos = load(pos_paths, 1.0)
x_neg, y_neg = load(neg_paths, 0.0)
X = np.concatenate([x_pos, x_neg])
Y = np.concatenate([y_pos, y_neg])

rng = np.random.default_rng(42)
idx = rng.permutation(len(X))
X, Y = X[idx], Y[idx]
split = int(len(X) * 0.8)
Xtr, Ytr, Xva, Yva = X[:split], Y[:split], X[split:], Y[split:]
print(f"Train: {len(Xtr)} foto, Validasi: {len(Xva)} foto")

# ---------- 2. Model: MobileNetV2 beku + head baru ----------
base = MobileNetV2(weights="imagenet", include_top=False,
                   input_shape=(224, 224, 3))
base.trainable = False

aug = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

inp = layers.Input(shape=(224, 224, 3))
z = aug(inp)
z = base(z, training=False)
z = layers.GlobalAveragePooling2D()(z)
z = layers.Dropout(0.2)(z)
out = layers.Dense(1, activation="sigmoid")(z)
model = models.Model(inp, out)

model.compile("adam", "binary_crossentropy", metrics=["accuracy"])

# ---------- 3. Latih ----------
model.fit(Xtr, Ytr, validation_data=(Xva, Yva), epochs=8, batch_size=16,
          verbose=2)
val_loss, val_acc = model.evaluate(Xva, Yva, verbose=0)
model.save("/mnt/430356562D272084/new-era-git/data_science/satwa_angsa_model.h5")
print(f"\nAkurasi validasi (angsa vs bukan): {val_acc:.0%}")

# Confusion matrix, siapa dikira siapa
from sklearn.metrics import confusion_matrix
y_pred = (model.predict(Xva, verbose=0).ravel() > 0.5).astype(int)
cm = confusion_matrix(Yva, y_pred)  # baris = kenyataan, kolom = tebakan
n_neg, n_pos = int(cm[0].sum()), int(cm[1].sum())
print("\nConfusion matrix (validasi):")
print(f"  Bukan angsa ditebak BUKAN : {cm[0][0]}/{n_neg}")
print(f"  Bukan angsa ditebak ANGSA : {cm[0][1]}/{n_neg}  <- salah berbahaya")
print(f"  Angsa ditebak BUKAN       : {cm[1][0]}/{n_pos}")
print(f"  Angsa ditebak ANGSA       : {cm[1][1]}/{n_pos}")

# Heatmap confusion matrix, buat PPT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap="Greens", vmin=0)
labels = ["Bukan Angsa", "Angsa"]
ax.set_xticks([0, 1], ["Ditebak BUKAN", "Ditebak ANGSA"])
ax.set_yticks([0, 1], ["Nyata BUKAN", "Nyata ANGSA"])
ax.set_title("Confusion Matrix, Angsa vs Bukan Angsa")
tot = cm.sum()
for i in range(2):
    for j in range(2):
        warna = "white" if cm[i, j] > cm.max() / 2 else "black"
        ax.text(j, i, f"{cm[i, j]}\n({cm[i, j]/tot:.0%})",
                ha="center", va="center", fontsize=16, color=warna)
fig.colorbar(im)
fig.tight_layout()
fig.savefig("confusion_matrix.png", dpi=150)
print(f"\nHeatmap tersimpan ke confusion_matrix.png")

# Panel contoh data latihan, ini angsa vs ini bukan
def show_grid(paths, titles, outfile):
    n = len(paths)
    cols = (n + 1) // 2
    fig, axes = plt.subplots(2, cols, figsize=(3 * cols, 6.5))
    axes = np.ravel(axes)
    for ax in axes[n:]:
        ax.axis("off")
    for ax, p, t in zip(axes, paths, titles):
        ax.imshow(tf.keras.utils.load_img(p, target_size=(224, 224)))
        warna = "green" if "BUKAN" not in t else "red"
        ax.set_title(t, fontsize=11, color=warna)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(outfile, dpi=150)
    print(f"Panel tersimpan ke {outfile}")

judul_pos = ["Ini ANGSA"] * 4
judul_neg = ["Ini BUKAN angsa"] * 4
show_grid(pos_paths[:4] + neg_paths[:4], judul_pos + judul_neg,
          "contoh_data.png")

# Bukti augmentasi, 1 foto jadi banyak versi
# ponytail: sengaja pakai foto data latihan (Kaggle), bukan foto kampus.
# Foto kampus murni data uji, gak boleh ikut proses belajar.
src = tf.keras.utils.load_img(pos_paths[0], target_size=(224, 224))
src = preprocess_input(np.asarray(src, dtype="float32"))[None]
versi = ["asli", "flip", "rotate", "zoom", "kombinasi"]
hasil = [np.clip((src[0] + 1) / 2, 0, 1)]
for i in range(4):
    out = aug(src, training=True)[0].numpy()
    hasil.append(np.clip((out + 1) / 2, 0, 1))
fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
for ax, v, img in zip(axes, versi, hasil):
    ax.imshow(img)
    ax.set_title(v, fontsize=12)
    ax.axis("off")
fig.suptitle("1 foto asli jadi 5+ variasi latihan (augmentasi)", fontsize=14)
fig.tight_layout()
fig.savefig("augmentasi.png", dpi=150)
print(f"Panel tersimpan ke augmentasi.png")

# ---------- 4. Uji foto kampus ----------
tests = [
    (f"{KAMPUS}/angsa.jpg", "angsa"),
    (f"{KAMPUS}/angsa_2.jpg", "angsa"),
    (f"{KAMPUS}/20261116_083201.jpg", "angsa"),
    (f"{KAMPUS}/merpati.jpg", "bukan"),
]
print("\nHasil uji foto kampus:")
hasil_kampus = []
for p, benar in tests:
    img = tf.keras.utils.load_img(p, target_size=(224, 224))
    x = preprocess_input(np.asarray(img, dtype="float32")[None])
    p_angsa = float(model.predict(x, verbose=0)[0][0])
    verdict = "angsa" if p_angsa > 0.5 else "bukan"
    status = "BENAR" if verdict == benar else "SALAH"
    print(f"  {p.split('/')[-1]:22s} -> {verdict.upper():11s} "
          f"(yakin angsa {p_angsa:.0%})  {status}")
    hasil_kampus.append((p, verdict, p_angsa, status))

# Panel hasil uji foto kampus, buat PPT
fig, axes = plt.subplots(1, 4, figsize=(16, 4.6))
for ax, (p, verdict, p_angsa, status) in zip(axes, hasil_kampus):
    ax.imshow(tf.keras.utils.load_img(p, target_size=(224, 224)))
    ax.set_title(f"{p.split('/')[-1]}\n"
                 f"tebakan: {verdict.upper()} ({p_angsa:.0%})\n{status}",
                 fontsize=11, color="green" if status == "BENAR" else "red")
    ax.axis("off")
fig.suptitle("Hasil uji foto asli kampus", fontsize=15)
fig.tight_layout()
fig.savefig("uji_kampus.png", dpi=150)
print("Panel tersimpan ke uji_kampus.png")

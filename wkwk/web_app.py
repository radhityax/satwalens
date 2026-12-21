import os
import uuid
from pathlib import Path

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request
from PIL import Image
import pillow_heif
pillow_heif.register_heif_opener()
from tensorflow.keras import models
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input

# INFO species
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL_PATH = ROOT / "satwa7_model.h5"
DATA_DIR = ROOT / "satwa7"
UPLOAD_DIR = HERE / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

if not MODEL_PATH.exists():
    raise SystemExit(
        f"Model tidak ditemukan: {MODEL_PATH}\n"
        "Latih dulu: python wkwk/train_satwa.py"
    )

model = models.load_model(MODEL_PATH)
if DATA_DIR.exists():
    CLASSES = sorted(os.listdir(DATA_DIR))
else:
    CLASSES = ["angsa", "ayam", "burung_air", "iguana", "merak", "merpati", "rusa", "ular"]

def predict_file(path: Path):
    img = Image.open(path).convert("RGB").resize((224, 224))
    x = preprocess_input(np.asarray(img, dtype="float32")[None])
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    info = INFO.get(CLASSES[idx], {"latin": "-", "habitat": "-", "reproduksi": "-"})
    return CLASSES[idx], float(probs[idx]), probs, info

HTML = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>SatwaLens - Deteksi Satwa</title>
  <style>
    body { font-family: sans-serif; max-width: 640px; margin: 40px auto; text-align: center; }
    #preview { max-width: 100%; max-height: 340px; width: auto; margin: 0 auto; border-radius: 12px; border: 2px dashed #bbb; cursor: zoom-in; object-fit: contain; }
    .badge { font-size: 28px; font-weight: bold; padding: 12px; border-radius: 10px; color: #fff; background: #1565c0; }
    input { margin: 20px; }
    #lightbox { display: none; position: fixed; inset: 0; z-index: 999; background: rgba(0,0,0,.88); align-items: center; justify-content: center; }
    #lightbox.show { display: flex; }
    #lightbox img { max-width: 94%; max-height: 90%; border-radius: 8px; }
    #lbClose { position: absolute; top: 12px; right: 22px; font-size: 42px; line-height: 1; color: #fff; background: none; border: none; cursor: pointer; }
    #lbClose:hover { color: #ffcccc; }
  </style>
</head>
<body>
  <h1>🐾 SatwaLens</h1>
  <p>Upload foto satwa, nanti dilihat apa katanya.</p>
  <input type="file" id="file" accept="image/*">
  <br>
  <img id="preview" src="" alt="preview" style="display:none">
  <div id="result"></div>
  <div id="lightbox">
    <button id="lbClose" type="button" aria-label="Tutup">&times;</button>
    <img id="lbImg" src="" alt="foto asli">
  </div>
  <script>
    const fileInput = document.getElementById("file");
    const preview = document.getElementById("preview");
    const result = document.getElementById("result");
    fileInput.addEventListener("change", async (e) => {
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
      const info = document.createElement("div");
      info.style.marginTop = "16px";
      info.style.textAlign = "left";
      info.innerHTML = "<b>Nama latin:</b> " + data.info.latin +
        "<br><b>Habitat:</b> " + data.info.habitat +
        "<br><b>Reproduksi:</b> " + data.info.reproduksi;
      result.innerHTML = "";
      result.appendChild(badge);
      result.appendChild(info);
    });

    const lightbox = document.getElementById("lightbox");
    const lbImg = document.getElementById("lbImg");
    const lbClose = document.getElementById("lbClose");
    preview.addEventListener("click", () => {
      if (!preview.src) return;
      lbImg.src = preview.src;
      lightbox.classList.add("show");
    });
    const tutupLightbox = () => lightbox.classList.remove("show");
    lbClose.addEventListener("click", tutupLightbox);
    lightbox.addEventListener("click", (e) => { if (e.target === lightbox) tutupLightbox(); });
  </script>
</body>
</html>"""

@app.route("/")
def index():
    return HTML

@app.route("/predict", methods=["POST"])
def predict():
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "no file"}), 400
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

import os
import uuid
from pathlib import Path

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image
import pillow_heif
pillow_heif.register_heif_opener()
from tensorflow.keras import models
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input

INFO = {
    "angsa": {"latin": "Anser anser", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "oviparous (bertelur)"},
    "burung_air": {"latin": "Aves (Anatidae/Rallidae/Ardeidae)", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "oviparous (bertelur)"},
    "iguana": {"latin": "Iguana iguana", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "oviparous (bertelur)"},
    "merak": {"latin": "Pavo muticus", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "oviparous (bertelur)"},
    "merpati": {"latin": "Columba livia", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "oviparous (bertelur)"},
    "rusa": {"latin": "Rusa timorensis (Cervus timorensis)", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "viviparous (melahirkan)"},
    "ular": {"latin": "Serpentes (subordo ular)", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "campuran, ada yang oviparous dan ada yang viviparous"},
    "ayam": {"latin": "Gallus gallus domesticus", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "oviparous (bertelur)"},
}

app = Flask(__name__)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL_PATH = ROOT / "satwa7_model.h5"
DATA_DIR = ROOT / "satwa7"
UPLOAD_DIR = HERE / "uploads"
SAMPLES_DIR = HERE / "samples"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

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
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SatwaLens - Deteksi Satwa</title>
  <style>
    * { box-sizing: border-box; }
    body { font-family: sans-serif; margin: 0; background: #fff; color: #111; }
    .wrap { max-width: 980px; margin: 30px auto; padding: 0 18px; }
    header { text-align: center; }
    h1 { margin: 0 0 4px; }
    .sub { color: #555; margin: 0; }
    .grid { display: grid; grid-template-columns: 380px 1fr; gap: 26px; align-items: start; margin-top: 22px; }
    @media (max-width: 820px) {
      .grid { grid-template-columns: 1fr; }
      .right { min-height: 0; }
    }
    .left { text-align: center; }
    .samples p { color: #555; font-size: 14px; margin: 0 0 10px; }
    .thumbs { display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; margin-bottom: 14px; }
    .sample { width: 64px; height: 64px; object-fit: cover; border-radius: 6px; cursor: pointer; border: 2px solid #ddd; }
    .sample:hover { border-color: #111; }
    input[type=file] { margin: 6px 0 14px; font-size: 14px; }
    .shot { position: relative; width: 100%; max-width: 340px; aspect-ratio: 1 / 1; margin: 0 auto; border: 2px dashed #bbb; border-radius: 10px; background: #fafafa; overflow: hidden; display: grid; place-items: center; }
    .shot-hint { color: #888; font-size: 14px; padding: 14px; }
    #preview { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; display: none; cursor: zoom-in; border: none; border-radius: 0; max-height: none; margin: 0; }
    .right { border: 1px solid #e3e3e3; border-radius: 10px; padding: 18px; min-height: 340px; background: #fff; text-align: left; }
    .placeholder { color: #888; font-size: 14px; }
    .badge { display: inline-block; font-size: 22px; font-weight: bold; padding: 9px 18px; border-radius: 6px; color: #fff; background: #111; text-transform: capitalize; }
    .loading { color: #555; margin: 14px 0; }
    .probs { list-style: none; padding: 0; margin: 14px 0; max-width: 100%; text-align: left; }
    .probs li { display: flex; justify-content: space-between; padding: 7px 2px; border-bottom: 1px solid #e5e5e5; font-size: 15px; text-transform: capitalize; }
    .probs li.top { font-weight: bold; }
    .card { text-align: left; margin: 8px 0 0; max-width: 100%; background: #f5f5f5; border: 1px solid #ddd; border-radius: 8px; padding: 14px 16px; line-height: 1.5; }
    .card b { color: #111; }
    #lightbox { display: none; position: fixed; inset: 0; z-index: 999; background: rgba(0,0,0,.88); align-items: center; justify-content: center; }
    #lightbox.show { display: flex; }
    #lightbox img { max-width: 94%; max-height: 90%; border-radius: 8px; }
    #lbClose { position: absolute; top: 12px; right: 22px; font-size: 42px; line-height: 1; color: #fff; background: none; border: none; cursor: pointer; }
    #lbClose:hover { color: #ccc; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>SatwaLens</h1>
      <p class="sub">Upload foto satwa, atau klik foto contoh.</p>
    </header>

    <div class="grid">
      <section class="left">
        <div class="samples">
          <p>Foto contoh</p>
          <div class="thumbs">
            <img class="sample" data-name="angsa.jpg" src="/samples/angsa.jpg" alt="angsa">
            <img class="sample" data-name="ayam.jpg" src="/samples/ayam.jpg" alt="ayam">
            <img class="sample" data-name="merak_betina.jpg" src="/samples/merak_betina.jpg" alt="merak">
            <img class="sample" data-name="iguana.jpg" src="/samples/iguana.jpg" alt="iguana">
          </div>
        </div>

        <input type="file" id="file" accept="image/*">

        <div class="shot" id="shot">
          <span class="shot-hint" id="shotHint">Pilih foto atau klik foto contoh</span>
          <img id="preview" src="" alt="preview">
        </div>
      </section>

      <section class="right" id="result">
        <div class="placeholder">Hasil prediksi akan muncul di sini.</div>
      </section>
    </div>
  </div>

  <div id="lightbox">
    <button id="lbClose" type="button" aria-label="Tutup">&times;</button>
    <img id="lbImg" src="" alt="foto asli">
  </div>

  <script>
    const fileInput = document.getElementById("file");
    const preview = document.getElementById("preview");
    const result = document.getElementById("result");

    function el(tag, cls) {
      const e = document.createElement(tag);
      if (cls) e.className = cls;
      return e;
    }

    function render(data) {
      result.innerHTML = "";

      const badge = el("div", "badge");
      badge.textContent = data.class + " " + Math.round(data.confidence * 100) + "%";
      result.appendChild(badge);

      const top = [...data.probs].sort((a, b) => b[1] - a[1]).slice(0, 3);
      const list = el("ul", "probs");
      top.forEach(([c, p], i) => {
        const li = el("li", i === 0 ? "top" : "");
        const name = el("span");
        name.textContent = c;
        const val = el("span");
        val.textContent = Math.round(p * 100) + "%";
        li.append(name, val);
        list.appendChild(li);
      });
      result.appendChild(list);

      const info = el("div", "card");
      info.innerHTML =
        "<b>Nama latin</b><br>" + data.info.latin +
        "<br><br><b>Habitat</b><br>" + data.info.habitat +
        "<br><br><b>Reproduksi</b><br>" + data.info.reproduksi;
      result.appendChild(info);
    }

    async function sendFile(file, url) {
      preview.src = url;
      preview.style.display = "block";
      result.innerHTML = '<div class="loading">Memproses, tunggu beberapa detik...</div>';
      const fd = new FormData();
      fd.append("file", file);
      try {
        const res = await fetch("/predict", { method: "POST", body: fd });
        if (!res.ok) throw new Error("gagal");
        render(await res.json());
      } catch (e) {
        result.innerHTML = '<div class="loading">Gagal memproses foto. Coba foto lain.</div>';
      }
    }

    fileInput.addEventListener("change", (e) => {
      const file = e.target.files[0];
      if (file) sendFile(file, URL.createObjectURL(file));
    });

    document.querySelectorAll(".sample").forEach((img) => {
      img.addEventListener("click", async () => {
        const r = await fetch("/samples/" + encodeURIComponent(img.dataset.name));
        if (!r.ok) return;
        const blob = await r.blob();
        const file = new File([blob], img.dataset.name, { type: "image/jpeg" });
        sendFile(file, URL.createObjectURL(blob));
      });
    });

    const lightbox = document.getElementById("lightbox");
    const lbImg = document.getElementById("lbImg");
    const lbClose = document.getElementById("lbClose");
    preview.addEventListener("click", () => {
      if (!preview.src) return;
      lbImg.src = preview.src;
      lightbox.classList.add("show");
    });
    const tutup = () => lightbox.classList.remove("show");
    lbClose.addEventListener("click", tutup);
    lightbox.addEventListener("click", (e) => { if (e.target === lightbox) tutup(); });
  </script>
</body>
</html>"""


@app.route("/")
def index():
    return HTML


@app.route("/samples/<path:filename>")
def sample(filename):
    return send_from_directory(SAMPLES_DIR, filename)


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

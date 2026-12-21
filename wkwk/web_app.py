import os
import re
import sys
import uuid
import subprocess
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
    "kalkun": {"latin": "Meleagris gallopavo", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "oviparous (bertelur)"},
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
    CLASSES = ["angsa", "ayam", "burung_air", "iguana", "kalkun", "merak", "merpati", "rusa", "ular"]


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


TRAIN_SCRIPT = HERE / "train_satwa.py"
TRAIN_LOG = ROOT / "training_ui.log"
TRAIN = {"proc": None, "pid": None, "cmd": "python wkwk/train_satwa.py", "started": False, "handled": True}


STUDIO_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SatwaLens Studio</title>
<style>
  * { box-sizing: border-box; }
  body { font-family: sans-serif; margin: 0; background: #fff; color: #111; font-size: 16px; }
  .wrap { max-width: 1080px; margin: 28px auto; padding: 0 18px; }
  header { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; }
  h1 { margin: 0; font-size: 26px; }
  a { color: #111; }
  .grid { display: grid; grid-template-columns: 400px 1fr; gap: 24px; margin-top: 20px; align-items: start; }
  @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
  .card { border: 1px solid #ddd; border-radius: 10px; padding: 18px; background: #fff; }
  h2 { margin: 0 0 14px; font-size: 19px; }
  label { display: block; font-weight: bold; margin: 12px 0 6px; }
  select, input[type=text], input[type=file] { width: 100%; font-size: 15px; padding: 9px; border: 1px solid #bbb; border-radius: 6px; background: #fff; }
  input[type=file] { padding: 8px; }
  button { margin-top: 16px; width: 100%; font-size: 17px; font-weight: bold; padding: 13px; border-radius: 8px; border: 1px solid #111; background: #111; color: #fff; cursor: pointer; }
  button:disabled { background: #777; border-color: #777; cursor: wait; }
  .ghost { background: #fff; color: #111; }
  .msg { margin-top: 12px; font-size: 14px; color: #333; min-height: 20px; }
  ul.classes { list-style: none; padding: 0; margin: 10px 0 0; max-height: 150px; overflow: auto; border: 1px solid #eee; border-radius: 6px; }
  ul.classes li { display: flex; justify-content: space-between; padding: 7px 10px; border-bottom: 1px solid #f0f0f0; text-transform: capitalize; }
  ul.classes li:last-child { border-bottom: none; }
  .cmd { background: #f2f2f2; border: 1px solid #ddd; border-radius: 6px; padding: 10px 12px; font-family: monospace; font-size: 14px; margin: 8px 0 4px; }
  .status { font-weight: bold; margin: 10px 0; }
  pre#log { background: #111; color: #eee; border-radius: 8px; padding: 14px; height: 430px; overflow: auto; font-size: 13.5px; line-height: 1.45; white-space: pre-wrap; word-break: break-word; margin: 0; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>SatwaLens Studio</h1>
    <a href="/">&larr; Kembali ke deteksi</a>
  </header>
  <div class="grid">
    <section class="card">
      <h2>Tambah data training</h2>
      <form id="upForm">
        <label for="target">Kelas yang sudah ada</label>
        <select id="target" name="target"></select>
        <label for="newClass">Atau buat kelas baru</label>
        <input type="text" id="newClass" name="new_class" placeholder="contoh kalkun">
        <label for="files">Foto (boleh banyak, JPG/PNG/HEIC)</label>
        <input type="file" id="files" name="files" multiple accept="image/*,.heic,.heif">
        <button type="submit">Upload foto</button>
        <div class="msg" id="upMsg"></div>
      </form>
      <label>Jumlah data per kelas</label>
      <ul class="classes" id="classes"></ul>
    </section>

    <section class="card">
      <h2>Training model</h2>
      <div>Perintah yang dijalankan</div>
      <div class="cmd" id="cmd">python wkwk/train_satwa.py</div>
      <button id="trainBtn" type="button">Mulai training</button>
      <div class="status" id="status">Belum ada training berjalan.</div>
      <pre id="log">Log akan muncul di sini.</pre>
    </section>
  </div>
</div>
<script>
const targetSel = document.getElementById('target');
const classesEl = document.getElementById('classes');
const logEl = document.getElementById('log');
const statusEl = document.getElementById('status');
const btn = document.getElementById('trainBtn');
const cmdEl = document.getElementById('cmd');
const upMsg = document.getElementById('upMsg');

function esc(s){ return String(s).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])); }

async function refresh() {
  let d;
  try { d = await (await fetch('/studio/api/state')).json(); }
  catch(e) { return; }
  cmdEl.textContent = d.cmd || 'python wkwk/train_satwa.py';
  statusEl.textContent = d.running ? 'Training berjalan, tunggu sampai selesai...' : (d.started ? 'Training selesai atau idle.' : 'Belum ada training berjalan.');
  btn.disabled = !!d.running;
  btn.textContent = d.running ? 'Training berjalan...' : 'Mulai training';
  logEl.textContent = d.log || '';
  logEl.scrollTop = logEl.scrollHeight;
  const names = d.classes || [];
  targetSel.innerHTML = names.map(c => `<option value="${esc(c.name)}">${esc(c.name)} (${c.count})</option>`).join('');
  classesEl.innerHTML = names.map(c => `<li><span>${esc(c.name)}</span><span>${c.count}</span></li>`).join('');
}

const upForm = document.getElementById('upForm');
upForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  upMsg.textContent = 'Mengunggah...';
  const fd = new FormData(upForm);
  try {
    const r = await fetch('/studio/upload', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok || !d.ok) { upMsg.textContent = d.error || 'Gagal upload.'; return; }
    upMsg.textContent = d.saved + ' foto masuk ke kelas ' + d.class + '. Latih model agar aktif.';
    upForm.reset();
    refresh();
  } catch(err) { upMsg.textContent = 'Gagal upload.'; }
});

btn.addEventListener('click', async () => {
  btn.disabled = true;
  statusEl.textContent = 'Memulai training...';
  try {
    const r = await fetch('/studio/train', { method: 'POST' });
    const d = await r.json();
    if (!r.ok || !d.ok) { statusEl.textContent = d.error || 'Tidak bisa memulai.'; refresh(); return; }
  } catch(e) { statusEl.textContent = 'Gagal memulai training.'; }
  refresh();
});

refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>"""


@app.route("/studio")
def studio():
    return STUDIO_HTML


@app.route("/studio/api/state")
def studio_state():
    global model, CLASSES
    proc = TRAIN.get("proc")
    running = proc is not None and proc.poll() is None
    if proc is not None and proc.poll() is not None and not TRAIN.get("handled", True):
        TRAIN["handled"] = True
        if proc.returncode == 0:
            try:
                model = models.load_model(MODEL_PATH)
                if DATA_DIR.exists():
                    CLASSES = sorted([p.name for p in DATA_DIR.iterdir() if p.is_dir()])
                with open(TRAIN_LOG, "a", encoding="utf-8") as f:
                    f.write("\n[Studio] Training selesai. Model baru dimuat.\n")
            except Exception as e:
                with open(TRAIN_LOG, "a", encoding="utf-8") as f:
                    f.write(f"\n[Studio] Gagal memuat model baru: {e}\n")
    classes = []
    if DATA_DIR.exists():
        for p in sorted(DATA_DIR.iterdir()):
            if p.is_dir():
                classes.append({"name": p.name, "count": len([x for x in p.iterdir() if x.is_file()])})
    if not classes:
        classes = [{"name": c, "count": 0} for c in CLASSES]
    log = ""
    if TRAIN_LOG.exists():
        log = TRAIN_LOG.read_bytes()[-9000:].decode("utf-8", errors="replace")
    return jsonify({
        "running": running,
        "started": TRAIN.get("started", False),
        "cmd": TRAIN.get("cmd"),
        "classes": classes,
        "log": log,
    })


def _slug_class(value):
    value = (value or "").strip().lower()
    value = re.sub(r"[^a-z0-9_]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value


@app.route("/studio/upload", methods=["POST"])
def studio_upload():
    global CLASSES
    new_cls = _slug_class(request.form.get("new_class", ""))
    target = (request.form.get("target") or "").strip()
    if new_cls:
        cls = new_cls
    elif re.fullmatch(r"[a-z0-9_]+", target) and target in CLASSES:
        cls = target
    else:
        return jsonify({"ok": False, "error": "Kelas tidak valid."}), 400
    files = [f for f in request.files.getlist("files") if f and f.filename]
    if not files:
        return jsonify({"ok": False, "error": "Tidak ada file foto."}), 400
    target_dir = DATA_DIR / cls
    target_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for f in files:
        try:
            img = Image.open(f).convert("RGB")
        except Exception:
            continue
        img.save(target_dir / f"{uuid.uuid4().hex}.jpg", "JPEG", quality=92)
        saved += 1
    if DATA_DIR.exists():
        CLASSES = sorted([p.name for p in DATA_DIR.iterdir() if p.is_dir()])
    elif cls not in CLASSES:
        CLASSES.append(cls)
    if saved == 0:
        return jsonify({"ok": False, "error": "Tidak ada foto yang bisa dibaca."}), 400
    return jsonify({"ok": True, "saved": saved, "class": cls, "classes": CLASSES,
                    "note": "Latih model agar foto atau kelas baru aktif."})


@app.route("/studio/train", methods=["POST"])
def studio_train():
    proc = TRAIN.get("proc")
    if proc is not None and proc.poll() is None:
        return jsonify({"ok": False, "error": "Training sudah berjalan."}), 409
    TRAIN_LOG.parent.mkdir(parents=True, exist_ok=True)
    cmd_display = "python wkwk/train_satwa.py"
    with open(TRAIN_LOG, "w", encoding="utf-8") as f:
        f.write("$ " + cmd_display + "\n")
        f.write("cwd: " + str(ROOT) + "\n\n")
    logf = open(TRAIN_LOG, "ab")
    p = subprocess.Popen(
        [sys.executable, "-u", str(TRAIN_SCRIPT)],
        cwd=str(ROOT),
        stdout=logf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    TRAIN.update({"proc": p, "pid": p.pid, "cmd": cmd_display, "started": True, "handled": False})
    return jsonify({"ok": True, "pid": p.pid, "cmd": cmd_display})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)

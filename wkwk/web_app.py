import os
import re
import shutil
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
    "angsa": {"latin": "Anser anser", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "oviparous"},
    "burung_air": {"latin": "Aves (Anatidae/Rallidae/Ardeidae)", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "oviparous"},
    "iguana": {"latin": "Iguana iguana", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "oviparous"},
    "kalkun": {"latin": "Meleagris gallopavo", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "oviparous"},
    "merak": {"latin": "Pavo muticus", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "oviparous"},
    "merpati": {"latin": "Columba livia", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "oviparous"},
    "rusa": {"latin": "Rusa timorensis (Cervus timorensis)", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "viviparous"},
    "ular": {"latin": "Serpentes (subordo ular)", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "oviparous / viviparous"},
    "ayam": {"latin": "Gallus gallus domesticus", "habitat": "Taman Unesa Lidah Wetan", "reproduksi": "oviparous"},
}

app = Flask(__name__)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL_PATH = ROOT / "satwa7_model.h5"
BACKUP_PATH = ROOT / "satwa7_model.backup.h5"
DATA_DIR = ROOT / "satwa7"
UPLOAD_DIR = HERE / "uploads"
SAMPLES_DIR = HERE / "samples"
IMG_DIR = ROOT / "images"
CAND_DIR = ROOT / "candidates"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(parents=True, exist_ok=True)
CAND_DIR.mkdir(parents=True, exist_ok=True)

if not MODEL_PATH.exists():
    raise SystemExit(
        f"Model not found: {MODEL_PATH}\n"
        "Train first: python wkwk/train_satwa.py"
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
  <title>SatwaLens</title>
  <style>
    * { box-sizing: border-box; }
    body { font-family: sans-serif; margin: 0; background: #fff; color: #111; }
    .wrap { max-width: 980px; margin: 30px auto; padding: 0 18px; }
    header { text-align: center; }
    h1 { margin: 0 0 4px; }
    .sub { color: #555; margin: 0; }
    .grid { display: grid; grid-template-columns: 380px 1fr; gap: 26px; align-items: start; margin-top: 22px; }
    @media (max-width: 820px) { .grid { grid-template-columns: 1fr; } }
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
    /* ===== friendly modern theme ===== */
    body { background: linear-gradient(160deg,#eef4ff 0%,#f7fbff 45%,#eefbf4 100%) !important; color:#102033; }
    .wrap { max-width:1040px; }
    header h1 { font-size:40px; letter-spacing:.5px; background:linear-gradient(90deg,#1565c0,#00897b); -webkit-background-clip:text; background-clip:text; color:transparent; margin-bottom:6px; }
    .sub { color:#4a6076; font-size:17px; }
    nav a { background:#fff; border:1px solid #d7e3f0; border-radius:999px; padding:7px 16px; display:inline-block; box-shadow:0 2px 8px rgba(21,101,192,.08); text-decoration:none !important; color:#1565c0 !important; font-weight:700; }
    nav a:hover { background:#1565c0; color:#fff !important; }
    .right, .card { background:#fff !important; border:1px solid #e2eaf3 !important; border-radius:18px !important; box-shadow:0 12px 34px rgba(16,48,82,.10); }
    .shot { border:2px dashed #b9d2ef !important; border-radius:18px !important; background:#f6faff !important; }
    .sample { border:3px solid #d7e3f0 !important; border-radius:14px !important; box-shadow:0 3px 10px rgba(16,48,82,.10); }
    .sample:hover { border-color:#1565c0 !important; transform:translateY(-2px); }
    .badge { background:linear-gradient(90deg,#1565c0,#00897b) !important; border:none !important; border-radius:14px !important; font-size:24px; padding:13px 22px; box-shadow:0 8px 20px rgba(21,101,192,.28); }
    .probs li { border-bottom:1px solid #eef3f8 !important; padding:9px 2px; }
    .probs li.top { color:#0d47a1; }
    .card { background:linear-gradient(180deg,#fbfdff,#f3f8ff) !important; }
    input[type=file] { font-size:15px; }
    #preview, #lightbox img { border-radius:14px !important; }
    .loading { color:#1565c0; font-weight:700; font-size:16px; display:flex; align-items:center; justify-content:center; gap:12px; padding:26px; }
    .loading::before { content:""; width:22px; height:22px; border:3px solid #cfe0f5; border-top-color:#1565c0; border-radius:50%; animation:slspin .8s linear infinite; flex:0 0 auto; }
    @keyframes slspin { to { transform:rotate(360deg); } }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>SatwaLens</h1>
      <p class="sub">Upload photo or pick a sample.</p>
      <nav style="margin-top:12px; font-size:15px;">
        <a href="/studio" style="color:#111; font-weight:bold; text-decoration:none; margin:0 10px;">Studio</a>
        <a href="/log" style="color:#111; font-weight:bold; text-decoration:none; margin:0 10px;">Report</a>
        <a href="/setting" style="color:#111; font-weight:bold; text-decoration:none; margin:0 10px;">Setting</a>
      </nav>
    </header>

    <div class="grid">
      <section class="left">
        <div class="samples">
          <p>Samples</p>
          <div class="thumbs">
            <img class="sample" data-name="angsa.jpg" src="/samples/angsa.jpg" alt="angsa">
            <img class="sample" data-name="ayam.jpg" src="/samples/ayam.jpg" alt="ayam">
            <img class="sample" data-name="merak_betina.jpg" src="/samples/merak_betina.jpg" alt="merak">
          </div>
        </div>

        <input type="file" id="file" accept="image/*">

        <div class="shot" id="shot">
          <span class="shot-hint" id="shotHint">Choose a photo</span>
          <img id="preview" src="" alt="preview">
        </div>
      </section>

      <section class="right" id="result">
        <div class="placeholder">Prediction appears here.</div>
      </section>
    </div>
  </div>

  <div id="lightbox">
    <button id="lbClose" type="button" aria-label="Close">&times;</button>
    <img id="lbImg" src="" alt="preview">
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
        "<b>Latin</b><br>" + data.info.latin +
        "<br><br><b>Habitat</b><br>" + data.info.habitat +
        "<br><br><b>Reproduction</b><br>" + data.info.reproduksi;
      result.appendChild(info);
    }

    async function sendFile(file, url) {
      preview.src = url;
      preview.style.display = "block";
      result.innerHTML = '<div class="loading">Model membaca foto, tunggu sebentar…</div>';
      const fd = new FormData();
      fd.append("file", file);
      try {
        const res = await fetch("/predict", { method: "POST", body: fd });
        if (!res.ok) throw new Error("fail");
        render(await res.json());
      } catch (e) {
        result.innerHTML = '<div class="loading">Failed. Try another photo.</div>';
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
    const closeLb = () => lightbox.classList.remove("show");
    lbClose.addEventListener("click", closeLb);
    lightbox.addEventListener("click", (e) => { if (e.target === lightbox) closeLb(); });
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
FT_SCRIPT = HERE / "finetune_satwa.py"
TRAIN_LOG = ROOT / "training_ui.log"
TRAIN = {"proc": None, "pid": None, "cmd": "python wkwk/train_satwa.py", "started": False, "handled": True}


def _child_setup():
    # New process group (detach from Flask) + lower CPU priority so the web UI stays responsive while training.
    os.setsid()
    try:
        os.nice(10)
    except OSError:
        pass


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
  ul.classes { list-style: none; padding: 0; margin: 10px 0 0; max-height: 170px; overflow: auto; border: 1px solid #eee; border-radius: 6px; }
  ul.classes li { display: flex; justify-content: space-between; align-items: center; padding: 7px 10px; border-bottom: 1px solid #f0f0f0; text-transform: capitalize; }
  ul.classes li:last-child { border-bottom: none; }
  .del { border: none; background: #fff; color: #b00; font-size: 17px; cursor: pointer; padding: 0 2px; margin-left: 8px; width: auto; margin-top: 0; }
  .cmd { background: #f2f2f2; border: 1px solid #ddd; border-radius: 6px; padding: 10px 12px; font-family: monospace; font-size: 14px; margin: 8px 0 4px; }
  .status { font-weight: bold; margin: 10px 0; }
  pre#log { background: #111; color: #eee; border-radius: 0; padding: 14px; height: 430px; overflow: auto; font-size: 13.5px; line-height: 1.45; white-space: pre-wrap; word-break: break-word; margin: 0; }
  * { border-radius: 0 !important; }
  .card, .cmd, ul.classes, input, select { border-color: #000 !important; background-color: #fff !important; }
  button { background: #000 !important; color: #fff !important; border: 1px solid #000 !important; }
  button.ghost, .ghost, .del { background: #fff !important; color: #000 !important; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>SatwaLens Studio</h1>
    <a href="/">&larr; Detection</a>
  </header>
  <div class="grid">
    <section class="card">
      <h2>Add data</h2>
      <form id="upForm">
        <label for="target">Existing class</label>
        <select id="target" name="target"></select>
        <label for="newClass">Or new class</label>
        <input type="text" id="newClass" name="new_class" placeholder="e.g. turkey">
        <label for="files">Photos (multi, JPG/PNG/HEIC)</label>
        <input type="file" id="files" name="files" multiple accept="image/*,.heic,.heif">
        <button type="submit">Upload</button>
        <div class="msg" id="upMsg"></div>
      </form>
      <label>Class counts</label>
      <ul class="classes" id="classes"></ul>
    </section>

    <section class="card">
      <h2>Training</h2>
      <div>Command</div>
      <div class="cmd" id="cmd">python wkwk/train_satwa.py</div>
      <label for="threads">CPU threads</label>
      <select id="threads">
        <option value="1">1</option>
        <option value="2" selected>2 (default)</option>
        <option value="3">3</option>
        <option value="4">4</option>
      </select>
      <button id="trainBtn" type="button">Train</button>
      <div class="status" id="status">No training yet.</div>
      <pre id="log">Log appears here.</pre>
      <div id="modelActions"></div>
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

function esc(s){ return String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }

async function refresh() {
  let d;
  try { d = await (await fetch('/studio/api/state')).json(); }
  catch(e) { return; }
  cmdEl.textContent = d.cmd || 'python wkwk/train_satwa.py';
  statusEl.textContent = d.running ? 'Training... active model unchanged.' : (d.started ? 'Idle.' : 'No training yet.');
  btn.disabled = !!d.running;
  btn.textContent = d.running ? 'Training...' : 'Train';
  logEl.textContent = d.log || '';
  logEl.scrollTop = logEl.scrollHeight;
  const names = d.classes || [];
  targetSel.innerHTML = names.map(c => `<option value="${esc(c.name)}">${esc(c.name)} (${c.count})</option>`).join('');
  classesEl.innerHTML = names.map(c => `<li><span>${esc(c.name)}</span><span>${c.count}<button class="del" data-del="${esc(c.name)}" title="Delete">&times;</button></span></li>`).join('');

  const act = document.getElementById('modelActions');
  let html = '';
  const candName = d.candidate_name || '';
  const dismissed = candName && sessionStorage.getItem('keep_' + candName) === '1';
  if (d.candidate_ready && !dismissed) {
    html += '<div style="border:1px solid #000; padding:12px; margin:10px 0; text-align:left; background:#fff;">'
      + '<b>Trained model ready.</b><br><span style="font-size:13px;">' + esc(candName) + '</span><br>'
      + '<button type="button" data-act="promote" style="width:auto; margin-top:10px;">Use</button> '
      + '<button type="button" class="ghost" data-act="discard" style="width:auto; margin-top:10px;">Delete</button> '
      + '<button type="button" class="ghost" data-act="keep" data-name="' + esc(candName) + '" style="width:auto; margin-top:10px;">Keep for later</button>'
      + '</div>';
  }
  if (d.backup_exists) {
    html += '<button type="button" class="ghost" data-act="restore" style="width:auto; margin:6px 0 0;">Restore backup</button>';
  }
  act.innerHTML = html;
}

async function startTrain() {
  btn.disabled = true;
  statusEl.textContent = 'Starting...';
  const threads = parseInt(document.getElementById('threads').value || '2', 10);
  try {
    const r = await fetch('/studio/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ threads })
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok || d.ok === false) {
      statusEl.textContent = d.error || 'Cannot start.';
      btn.disabled = false;
      return;
    }
  } catch(e) {
    statusEl.textContent = 'Cannot start.';
    btn.disabled = false;
    return;
  }
  refresh();
}

const upForm = document.getElementById('upForm');
upForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  upMsg.textContent = 'Uploading...';
  const fd = new FormData(upForm);
  try {
    const r = await fetch('/studio/upload', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok || !d.ok) { upMsg.textContent = d.error || 'Upload failed.'; return; }
    upMsg.textContent = d.saved + ' photos added to ' + d.class + '. Train to activate.';
    upForm.reset();
    refresh();
  } catch(err) { upMsg.textContent = 'Upload failed.'; }
});

btn.addEventListener('click', startTrain);

classesEl.addEventListener('click', async (e) => {
  const b = e.target.closest('[data-del]');
  if (!b) return;
  const name = b.getAttribute('data-del');
  if (!confirm('Delete class "' + name + '" and all its photos? A new model trains automatically.')) return;
  try {
    const r = await fetch('/studio/delete_class', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name })
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok || d.ok === false) { alert(d.error || 'Delete failed.'); }
    else { alert(d.msg || 'Deleted. Training started.'); await startTrain(); }
  } catch(err) { alert('Delete failed.'); }
  refresh();
});

document.getElementById('modelActions').addEventListener('click', async (e) => {
  const b = e.target.closest('button[data-act]');
  if (!b) return;
  const a = b.getAttribute('data-act');
  if (a === 'keep') {
    const nm = b.getAttribute('data-name') || '';
    if (nm) sessionStorage.setItem('keep_' + nm, '1');
    refresh();
    return;
  }
  try {
    const r = await fetch('/studio/' + a, { method: 'POST' });
    const d = await r.json().catch(() => ({}));
    if (!r.ok || d.ok === false) { alert(d.error || 'Failed.'); }
    else { alert(d.msg || 'OK.'); }
  } catch (err) { alert('Server error.'); }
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


def _latest_candidate():
    if CAND_DIR.exists():
        # Hanya model final candidate_<hex>.h5; kecualikan cadangan tahap frozen (*.backup-*.h5).
        cands = [p for p in CAND_DIR.glob("candidate_*.h5") if ".backup" not in p.name]
        cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        if cands:
            return cands[0]
    return None


@app.route("/studio/api/state")
def studio_state():
    proc = TRAIN.get("proc")
    running = proc is not None and proc.poll() is None
    if proc is not None and proc.poll() is not None and not TRAIN.get("handled", True):
        TRAIN["handled"] = True
        ok = proc.returncode == 0
        cand = _latest_candidate()
        with open(TRAIN_LOG, "a", encoding="utf-8") as f:
            if ok and cand is not None:
                f.write("\n[Studio] Training finished. New candidate: "
                        + cand.name + ". Use 'Use now' to activate.\n")
            elif ok:
                f.write("\n[Studio] Training finished, but no model file found.\n")
            else:
                f.write("\n[Studio] Training failed or stopped. Active model unchanged.\n")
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
    cand = _latest_candidate()
    return jsonify({
        "running": running,
        "started": TRAIN.get("started", False),
        "cmd": TRAIN.get("cmd"),
        "classes": classes,
        "log": log,
        "candidate_ready": cand is not None,
        "candidate_name": cand.name if cand else "",
        "backup_exists": BACKUP_PATH.exists(),
        "model_mtime": MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else None,
        "model_size": MODEL_PATH.stat().st_size if MODEL_PATH.exists() else 0,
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
        return jsonify({"ok": False, "error": "Invalid class."}), 400
    files = [f for f in request.files.getlist("files") if f and f.filename]
    if not files:
        return jsonify({"ok": False, "error": "No photo files."}), 400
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
        return jsonify({"ok": False, "error": "No readable photos."}), 400
    return jsonify({"ok": True, "saved": saved, "class": cls, "classes": CLASSES,
                    "note": "Train to activate new data or class."})


@app.route("/studio/delete_class", methods=["POST"])
def studio_delete_class():
    proc = TRAIN.get("proc")
    if proc is not None and proc.poll() is None:
        return jsonify({"ok": False, "error": "Training running. Wait."}), 409
    d = request.get_json(silent=True) or {}
    name = _slug_class(d.get("name", ""))
    if not name or name in (".", "..") or "/" in name:
        return jsonify({"ok": False, "error": "Invalid class name."}), 400
    target = (DATA_DIR / name).resolve()
    if target.parent != DATA_DIR.resolve() or not target.is_dir():
        return jsonify({"ok": False, "error": "Class not found."}), 404
    try:
        shutil.rmtree(target)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500
    global CLASSES
    if DATA_DIR.exists():
        CLASSES = sorted([p.name for p in DATA_DIR.iterdir() if p.is_dir()])
    return jsonify({"ok": True, "msg": "Class deleted. Retraining started. Active model stays until you promote."})


@app.route("/studio/train", methods=["POST"])
def studio_train():
    proc = TRAIN.get("proc")
    if proc is not None and proc.poll() is None:
        return jsonify({"ok": False, "error": "Training already running."}), 409
    data = request.get_json(silent=True) or {}
    try:
        threads = int(data.get("threads", 2))
    except (TypeError, ValueError):
        threads = 2
    cpu = os.cpu_count() or 2
    threads = max(1, min(threads, 4, cpu))
    TRAIN_LOG.parent.mkdir(parents=True, exist_ok=True)
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    cmd_display = "train + fine-tune"
    cand = CAND_DIR / f"candidate_{uuid.uuid4().hex[:8]}.h5"
    env = os.environ.copy()
    env["SATWALENS_MODEL_OUT"] = str(cand)
    env["FT_INPUT"] = str(cand)
    for k in ("TF_NUM_INTRAOP_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[k] = str(threads)
    env["TF_NUM_INTEROP_THREADS"] = "1"
    with open(TRAIN_LOG, "w", encoding="utf-8") as f:
        f.write("$ " + cmd_display + "\n")
        f.write("cwd: " + str(ROOT) + "\n")
        f.write("threads: " + str(threads) + " (seed 42)\n")
        f.write("output model: " + str(cand) + " (not active until promoted)\n\n")
    logf = open(TRAIN_LOG, "ab")
    py = sys.executable
    chain = f'"{py}" -u "{TRAIN_SCRIPT}" && "{py}" -u "{FT_SCRIPT}"'
    p = subprocess.Popen(
        chain,
        cwd=str(ROOT),
        stdout=logf,
        stderr=subprocess.STDOUT,
        preexec_fn=_child_setup,
        env=env,
        shell=True,
        executable="/bin/bash",
    )
    TRAIN.update({"proc": p, "pid": p.pid, "cmd": cmd_display, "started": True,
                  "handled": False, "candidate": str(cand)})
    return jsonify({"ok": True, "pid": p.pid, "cmd": cmd_display,
                    "candidate": cand.name, "threads": threads})


LOG_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Report</title>
<style>
body{font-family:sans-serif;margin:0;background:#fff;color:#111;}
.wrap{max-width:1000px;margin:28px auto;padding:0 18px;}
header{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;}
h1{margin:0;font-size:24px;} a{color:#111;}
.bar{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-top:14px;}
button{font-size:15px;font-weight:bold;padding:11px 18px;border-radius:8px;border:1px solid #111;background:#111;color:#fff;cursor:pointer;}
button:disabled{background:#777;border-color:#777;cursor:wait;}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:18px;margin-top:18px;}
.card{border:1px solid #ddd;border-radius:10px;padding:14px;background:#fff;}
.card .title{font-weight:bold;margin:0 0 10px;font-size:16px;}
.card img{width:100%;border:1px solid #eee;border-radius:6px;display:block;cursor:zoom-in;}
a.dl{display:inline-block;font-weight:bold;text-decoration:none;border:1px solid #111;border-radius:6px;padding:8px 12px;color:#fff;background:#111;font-size:14px;margin-top:10px;}
#lightbox{display:none;position:fixed;inset:0;z-index:999;background:rgba(0,0,0,.88);align-items:center;justify-content:center;}
#lightbox.show{display:flex;}
#lightbox img{max-width:94%;max-height:90%;border-radius:8px;}
#lbClose{position:absolute;top:12px;right:22px;font-size:42px;line-height:1;color:#fff;background:none;border:none;cursor:pointer;}
* { border-radius: 0 !important; }
.card, .bar, input, select { border-color: #000 !important; background-color: #fff !important; }
button, a.dl { background: #000 !important; color: #fff !important; border: 1px solid #000 !important; }
#lightbox img { border-radius: 0 !important; }
</style></head><body>
<div class="wrap">
<header><h1>Report</h1><nav><a href="/">Detect</a> &middot; <a href="/studio">Studio</a></nav></header>
<div class="bar">
  <span style="color:#555;font-size:14px;">Validation and model report. Click a chart to zoom.</span>
  <button id="gen" type="button">Generate now</button>
</div>
<div class="grid" id="grid"></div>
</div>
<div id="lightbox"><button id="lbClose" type="button">&times;</button><img id="lbImg" src="" alt="zoom"></div>
<script>
const ITEMS = [
  { t: "Validation by Class", f: "validasi_per_kelas.png" },
  { t: "Model Report", f: "laporan_model.png" }
];
const grid = document.getElementById('grid');
function draw(t) {
  grid.innerHTML = ITEMS.map(it =>
    '<div class="card">'
    + '<p class="title">' + it.t + '</p>'
    + '<img src="/images/' + encodeURIComponent(it.f) + '?t=' + t + '" alt="' + it.t + '" '
    + 'onerror="this.closest(\'.card\').style.display=\'none\'">'
    + '<a class="dl" href="/images/' + encodeURIComponent(it.f) + '?dl=1">Download</a>'
    + '</div>'
  ).join('');
  grid.querySelectorAll('.card img').forEach(im => im.addEventListener('click', () => {
    document.getElementById('lbImg').src = im.src.split('?')[0];
    document.getElementById('lightbox').classList.add('show');
  }));
}
draw(Date.now());
const genBtn = document.getElementById('gen');
async function pollTrain() {
  try {
    const d = await (await fetch('/studio/api/state')).json();
    if (d.running) { genBtn.disabled = true; genBtn.textContent = 'Training running... wait'; }
    else { genBtn.disabled = false; genBtn.textContent = 'Generate now'; }
  } catch (e) {}
}
pollTrain(); setInterval(pollTrain, 3000);
const lb = document.getElementById('lightbox');
document.getElementById('lbClose').addEventListener('click', () => lb.classList.remove('show'));
lb.addEventListener('click', e => { if (e.target === lb) lb.classList.remove('show'); });

document.getElementById('gen').addEventListener('click', async (e) => {
  const b = e.target; b.disabled = true; b.textContent = 'Generating...';
  try {
    const r = await fetch('/log/generate', { method: 'POST' });
    const d = await r.json().catch(() => ({}));
    if (!r.ok || d.ok === false) { alert(d.error || 'Generate failed.'); }
    else { alert(d.msg || 'Report generated.'); draw(Date.now()); }
  } catch (err) { alert('Server error.'); }
  b.disabled = false; b.textContent = 'Generate now';
});
</script>
</body></html>"""


def _reload_active():
    global model, CLASSES
    model = models.load_model(MODEL_PATH)
    if DATA_DIR.exists():
        CLASSES = sorted([p.name for p in DATA_DIR.iterdir() if p.is_dir()])


@app.route("/log")
def log_page():
    return LOG_HTML


@app.route("/log/generate", methods=["POST"])
def log_generate():
    proc = TRAIN.get("proc")
    if proc is not None and proc.poll() is None:
        return jsonify({"ok": False, "error": "Training is running. Wait until it finishes, then Generate."}), 409
    try:
        env = os.environ.copy()
        env["TF_NUM_INTRAOP_THREADS"] = "2"
        env["TF_NUM_INTEROP_THREADS"] = "1"
        r = subprocess.run(
            [sys.executable, str(HERE / "evaluate_report.py")],
            cwd=str(ROOT), capture_output=True, text=True, timeout=900, env=env,
        )
        out = (r.stdout or "")[-1500:]
        err = (r.stderr or "")[-800:]
        if r.returncode != 0:
            return jsonify({"ok": False, "error": (err or out or "eval failed")[-800:]}), 500
        return jsonify({"ok": True, "msg": "Report generated.", "log": out[-400:]})
    except subprocess.TimeoutExpired:
        return jsonify({"ok": False, "error": "Timeout."}), 504
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/images/<path:filename>")
def serve_image(filename):
    return send_from_directory(IMG_DIR, filename, as_attachment=request.args.get("dl") == "1")


@app.route("/studio/promote", methods=["POST"])
def studio_promote():
    cand = _latest_candidate()
    if cand is None or not cand.exists():
        return jsonify({"ok": False, "error": "No finished candidate."}), 404
    try:
        if MODEL_PATH.exists():
            shutil.copy2(MODEL_PATH, BACKUP_PATH)
        os.replace(cand, MODEL_PATH)
        _reload_active()
        TRAIN["handled"] = True
        return jsonify({"ok": True, "msg": "New model active. Old model saved as backup."})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/studio/discard", methods=["POST"])
def studio_discard():
    cand = _latest_candidate()
    if cand is not None and cand.exists():
        try:
            cand.unlink()
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)}), 500
    return jsonify({"ok": True, "msg": "Candidate discarded. Active model unchanged."})


@app.route("/studio/restore", methods=["POST"])
def studio_restore():
    if not BACKUP_PATH.exists():
        return jsonify({"ok": False, "error": "No backup yet."}), 404
    try:
        shutil.copy2(BACKUP_PATH, MODEL_PATH)
        _reload_active()
        return jsonify({"ok": True, "msg": "Backup restored."})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


SETTING_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Model Settings</title>
<style>
*{box-sizing:border-box;border-radius:0 !important;}
body{font-family:sans-serif;margin:0;background:#fff;color:#000;}
.wrap{max-width:720px;margin:28px auto;padding:0 18px;}
header{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;border-bottom:2px solid #000;padding-bottom:10px;}
h1{margin:0;font-size:24px;} a{color:#000;font-weight:bold;text-decoration:none;margin-left:10px;}
.card{border:1px solid #000;padding:16px;margin-top:16px;background:#fff;}
h2{margin:0 0 10px;font-size:17px;}
.row{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;padding:8px 0;border-bottom:1px solid #000;}
.row:last-child{border-bottom:none;}
.muted{color:#000;font-size:13px;}
button{font-size:15px;font-weight:bold;padding:10px 16px;border:1px solid #000;background:#000;color:#fff;cursor:pointer;}
button.ghost{background:#fff;color:#000;}
button:disabled{background:#fff;color:#000;border-color:#000;cursor:wait;}
#warn{display:none;border:2px solid #000;padding:10px;margin-top:14px;font-weight:bold;}
.msg{margin-top:12px;font-size:14px;min-height:18px;}
code{font-family:monospace;}
</style></head><body>
<div class="wrap">
<header><h1>Model Settings</h1><nav><a href="/">Detect</a><a href="/studio">Studio</a><a href="/log">Report</a></nav></header>
<div id="warn">Training is running. Model actions are locked until it finishes.</div>

<div class="card">
  <h2>Active model</h2>
  <div class="row"><span><code>satwa7_model.h5</code><br><span class="muted" id="activeMeta">Served by the web app. Not overwritten during training.</span></span></div>
</div>

<div class="card">
  <h2>Trained candidate</h2>
  <div id="cand"><span class="muted">No finished candidate.</span></div>
</div>

<div class="card">
  <h2>Backup</h2>
  <div id="backup"><span class="muted">No backup yet.</span></div>
</div>

<div class="msg" id="msg"></div>
</div>
<script>
const $ = id => document.getElementById(id);
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
async function act(a){
  const msg=$('msg'); msg.textContent='Working...';
  try{
    const r=await fetch('/studio/'+a,{method:'POST'});
    const d=await r.json().catch(()=>({}));
    if(!r.ok||d.ok===false){msg.textContent=d.error||'Failed.';}
    else{msg.textContent=d.msg||'Done.'; sessionStorage.removeItem('keep_'+(window._cand||'')); refresh();}
  }catch(e){msg.textContent='Server error.';}
}
async function refresh(){
  let d; try{ d=await (await fetch('/studio/api/state')).json(); }catch(e){ return; }
  window._cand=d.candidate_name||'';
  const am=$('activeMeta'); if(am){ am.textContent = d.model_mtime ? ('Updated '+new Date(d.model_mtime*1000).toLocaleString()+' · '+(d.model_size/1e6).toFixed(1)+' MB') : 'No model file.'; }
  $('warn').style.display=d.running?'block':'none';
  const lock=d.running?'disabled':'';
  const kept=d.candidate_name && sessionStorage.getItem('keep_'+d.candidate_name)==='1';
  const cand=$('cand');
  if(d.candidate_ready && !kept){
    cand.innerHTML='<div class="row"><span><code>'+esc(d.candidate_name)+'</code></span>'
      +'<span><button data-a="promote" '+lock+'>Use</button> '
      +'<button class="ghost" data-a="discard" '+lock+'>Delete</button> '
      +'<button class="ghost" data-a="keep">Keep</button></span></div>';
  } else if(d.candidate_ready && kept){
    cand.innerHTML='<div class="row"><span><code>'+esc(d.candidate_name)+'</code> <span class="muted">(kept for later)</span></span>'
      +'<button class="ghost" data-a="discard" '+lock+'>Delete</button></div>';
  } else {
    cand.innerHTML='<span class="muted">No finished candidate.</span>';
  }
  const bk=$('backup');
  bk.innerHTML=d.backup_exists
    ? '<div class="row"><span><code>satwa7_model.backup.h5</code></span><button class="ghost" data-a="restore" '+lock+'>Restore</button></div>'
    : '<span class="muted">No backup yet.</span>';
  document.querySelectorAll('button[data-a]').forEach(b=>b.onclick=()=>{
    const a=b.getAttribute('data-a');
    if(a==='keep'){ sessionStorage.setItem('keep_'+window._cand,'1'); refresh(); }
    else { if(a==='discard' && !confirm('Delete this candidate file?')) return; act(a); }
  });
}
refresh(); setInterval(refresh,3000);
</script>
</body></html>"""

@app.route("/setting")
def setting_page():
    return SETTING_HTML


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)

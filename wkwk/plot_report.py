"""Buat plot laporan training dari CSV.

Sumber (di root repository, sejajar folder wkwk/):
- history_finetune_ft3_train_only.csv : kurva epoch fine-tune FT3 (train-only)
- metrik_validasi_per_kelas.csv       : recall validasi holdout per kelas

Output:
- training_curves.png
- validasi_per_kelas.png
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
CSV_DIR = ROOT / "csv"
IMG_DIR = ROOT / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


def baca_csv(nama):
    with open(CSV_DIR / nama, newline="") as f:
        return list(csv.DictReader(f))


def plot_history():
    rows = baca_csv("history_finetune_ft3_train_only.csv")
    ep = [int(r["epoch"]) for r in rows]
    acc = [float(r["train_accuracy"]) for r in rows]
    loss = [float(r["train_loss"]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.plot(ep, acc, "o-", color="#1565c0", linewidth=2)
    ax1.set_title("Akurasi latih — fine-tune FT3")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Akurasi")
    ax1.set_ylim(0.90, 1.0)
    ax1.grid(alpha=0.3)
    for x, y in zip(ep, acc):
        ax1.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=8)

    ax2.plot(ep, loss, "s-", color="#c62828", linewidth=2)
    ax2.set_title("Loss latih — fine-tune FT3")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.grid(alpha=0.3)
    for x, y in zip(ep, loss):
        ax2.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                     xytext=(0, 7), ha="center", fontsize=8)

    fig.suptitle("MobileNetV2 — fine-tune terbatas (lr 1e-5, 8 epoch)", fontsize=12)
    fig.tight_layout()
    out = IMG_DIR / "training_curves.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("OK", out)


def plot_validasi():
    rows = [r for r in baca_csv("metrik_validasi_per_kelas.csv")
            if r["kelas"].upper() != "TOTAL"]
    kelas = [r["kelas"] for r in rows]
    recall = [float(r["recall"]) * 100 for r in rows]
    benar = [int(r["benar"]) for r in rows]
    total = [int(r["total_validasi"]) for r in rows]

    total_benar = sum(benar)
    total_val = sum(total)
    overall = 100.0 * total_benar / total_val if total_val else 0.0

    warna = ["#2e7d32" if x >= 90 else "#f9a825" if x >= 75 else "#c62828"
             for x in recall]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.barh(kelas[::-1], recall[::-1], color=warna[::-1])
    ax.axvline(overall, color="#1565c0", linestyle="--", linewidth=1.5,
               label=f"Rata-rata validasi {overall:.0f}%")
    ax.set_xlim(0, 105)
    ax.set_xlabel("Recall / akurasi per kelas (%)")
    ax.set_title(f"Akurasi Validasi per Kelas — {total_benar}/{total_val} = {overall:.0f}%")

    for bar, b, t, r in zip(bars, benar[::-1], total[::-1], recall[::-1]):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{b}/{t}  ({r:.0f}%)", va="center", fontsize=9)

    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    out = IMG_DIR / "validasi_per_kelas.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("OK", out)


if __name__ == "__main__":
    plot_history()
    plot_validasi()

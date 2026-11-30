"""Vẽ hình bổ sung cho báo cáo, đọc số từ experiments/results/ (không train lại).

Chạy từ gốc repo:
    python scripts/report/make_figures.py
Ghi vào experiments/plots/report/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments" / "results"
OUT = ROOT / "experiments" / "plots" / "report"

BLUE, ORANGE = "#257de0", "#f47230"  # bảng màu phân loại, slot 1–2
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
})

RNN = [  # (thư mục kết quả, nhãn)
    ("lstm", "M1 LSTM (đề bài)"),
    ("bilstm", "M3 BiLSTM"),
    ("bilstm_glove_ft", "M4b BiLSTM + GloVe fine-tune"),
    ("bilstm_glove_frozen", "M4a BiLSTM + GloVe đóng băng"),
    ("gru", "M2 GRU (chọn theo val)"),
    ("bilstm_attention", "E1 BiLSTM + attention"),
]


def model_comparison() -> Path:
    rows = []
    for exp, label in RNN:
        s = json.loads((RES / exp / "test_summary.json").read_text(encoding="utf-8"))
        rows.append((label, s["accuracy"]["mean"] * 100, s["accuracy"]["std"] * 100, BLUE))
    b = json.loads((RES / "baseline" / "test_metrics.json").read_text(encoding="utf-8"))
    rows.append(("M0b TF-IDF + LR (baseline)", b["M0b_tfidf_lr"]["test"]["accuracy"] * 100, 0.0, ORANGE))

    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
    for i, (label, m, sd, c) in enumerate(rows):
        ax.errorbar(m, i, xerr=sd if sd else None, fmt="o", color=c, ms=8, capsize=4,
                    elinewidth=2, markeredgecolor="white", markeredgewidth=1.5)
        ax.text(m + max(sd, 0) + 0.12, i, f"{m:.2f}%".replace(".", ","), va="center", color=TEXT, fontsize=9)
    ax.axvline(85, color=MUTED, lw=1, ls="--")
    ax.text(85.05, len(rows) - 0.45, "chỉ tiêu M1: 85%", color=MUTED, fontsize=8)
    ax.axvline(88, color=MUTED, lw=1, ls=":")
    ax.text(88.05, len(rows) - 0.45, "chỉ tiêu M2: 88%", color=MUTED, fontsize=8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(84.5, 91.2)
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_xlabel("Test accuracy (%), mean ± std 3 seed; 25.000 review test")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(handles=[
        plt.Line2D([], [], marker="o", ls="", color=BLUE, ms=8, label="Mô hình RNN (3 seed)"),
        plt.Line2D([], [], marker="o", ls="", color=ORANGE, ms=8, label="Baseline TF-IDF + LR"),
    ], loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    path = OUT / "model_comparison_test.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def maxlen_pilot() -> Path:
    d = json.loads((RES / "pilot_decision.json").read_text(encoding="utf-8"))
    rows = sorted(d["rows"], key=lambda r: r["max_len"])
    x = [r["max_len"] for r in rows]
    y = [r["best_val_acc"] * 100 for r in rows]

    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=200)
    ax.plot(x, y, color=BLUE, lw=2, marker="o", ms=8, markeredgecolor="white", markeredgewidth=1.5)
    for xi, yi in zip(x, y):
        chosen = xi == d["chosen_max_len"]
        ax.annotate(f"{yi:.2f}%".replace(".", ",") + (" (chọn)" if chosen else ""), (xi, yi),
                    textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9,
                    color=TEXT, fontweight="bold" if chosen else "normal")
    ax.set_xticks(x)
    ax.set_xlabel("max_len (token)")
    ax.set_ylabel("Val accuracy (%)")
    ax.set_ylim(82.5, 87.2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Pilot LSTM, seed 42: chênh < 0,5 điểm thì chọn max_len nhỏ hơn", fontsize=9, color=MUTED)
    fig.tight_layout()
    path = OUT / "maxlen_pilot.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for p in (model_comparison(), maxlen_pilot()):
        print(p.relative_to(ROOT))


if __name__ == "__main__":
    main()

"""Seed'leri birleştirir: her deney/varyant için ortalama ± sapma tablosu ve kutu grafikleri,
ayrıca tüm deneylerin karşılaştırma tablosu.

Çalıştırma:
    python src/summarize.py                      (tüm deneyler)
    python src/summarize.py E03_cnn_damitmasiz   (yalnızca biri)
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, PROJECT_ROOT  # noqa: E402
from plots import CC, TR, INK, INK2, W1  # noqa: E402  (aynı görsel stil)

METRICS = ["macro_f1"] + [f"{c}_f1" for c in CLASSES] + ["normal_far", "binary_detection_rate", "binary_far"]


def collect(exp_dir):
    out = {}
    for var in sorted(p for p in exp_dir.iterdir() if p.is_dir()):
        runs = []
        for s in sorted(var.glob("seed*")):
            if s.name.endswith("_deneme") or not (s / "summary.json").exists():
                continue
            runs.append(json.loads((s / "summary.json").read_text(encoding="utf-8")))
        if runs:
            out[var.name] = runs
    return out


def main():
    root = PROJECT_ROOT / "results" / "runs"
    exps = [root / a for a in sys.argv[1:]] or sorted(p for p in root.iterdir() if p.is_dir())
    all_rows = []
    for exp in exps:
        data = collect(exp)
        for var, runs in data.items():
            M = {m: np.array([r["val"][m] for r in runs]) for m in METRICS}
            row = {"experiment": exp.name, "variant": var, "n_seeds": len(runs)}
            for m in METRICS:
                row[m] = f"{M[m].mean():.4f} ± {M[m].std(ddof=1) if len(runs) > 1 else 0:.4f}"
            row["n_params"] = runs[0].get("n_params")
            row["mean_minutes"] = round(np.mean([r["total_minutes"] for r in runs]), 1)
            all_rows.append(row)
            od = exp / var / "ozet"
            od.mkdir(parents=True, exist_ok=True)
            for old in list(od.glob("seed_dagilimi.png")) + list(od.glob("ozet.json")):
                old.unlink()
            (od / "summary.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
            fig, ax = plt.subplots(figsize=(W1 + 0.8, 2.4))
            vals = [M[f"{c}_f1"] for c in CLASSES] + [M["macro_f1"]]
            cols = [CC[c] for c in CLASSES] + ["#1a1a1a"]
            bp = ax.boxplot(vals, patch_artist=True, widths=0.5, medianprops=dict(color="white", lw=1.2),
                            whiskerprops=dict(color=INK2, lw=0.8), capprops=dict(color=INK2, lw=0.8), showfliers=False)
            for patch, col in zip(bp["boxes"], cols):
                patch.set_facecolor(col); patch.set_edgecolor(col)
            rng_ = np.random.default_rng(0)
            for i, v in enumerate(vals, start=1):
                ax.scatter(i + rng_.uniform(-0.12, 0.12, len(v)), v, s=9, color=INK, zorder=3, linewidths=0)
            ax.set_xticks(range(1, 6), [TR[c] for c in CLASSES] + ["Macro-F1"], rotation=20, ha="right")
            ax.set_ylabel("Validation F1"); ax.grid(axis="x", visible=False)
            ax.set_title(f"{exp.name} / {var} ({len(runs)} seeds)", loc="left")
            fig.tight_layout(pad=0.4)
            for ext in ("png", "pdf"):
                fig.savefig(od / f"seed_distribution.{ext}", bbox_inches="tight")
            plt.close(fig)
            print(f"{exp.name}/{var}: macro-F1 {row['macro_f1']}  ({len(runs)} seed)")
    if all_rows:
        kd = PROJECT_ROOT / "results" / "karsilastirma"
        kd.mkdir(parents=True, exist_ok=True)
        import csv
        with open(kd / "validation_table.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader(); w.writerows(all_rows)
        print(f"Karşılaştırma tablosu: {kd / 'validation_table.csv'}")


if __name__ == "__main__":
    main()

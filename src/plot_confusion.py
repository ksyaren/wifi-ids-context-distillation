"""Karışıklık matrisi şekli: hangi sınıf hangisiyle karıştı (satır = gerçek sınıf, sütun = tahmin, satır yüzdesi).

Her model için 5 seed'in karışıklık matrisleri toplanır (her seed aynı çerçeveleri gördüğü için toplam = ortalama
oranlar). Köşegen (doğru) mavi tonla, köşegen dışı (hata) turuncu tonla gösterilir; küçük hatalar da görünsün diye
renk yoğunluğu kök ölçekli, hücredeki sayı gerçek yüzde.

Çalıştırma:
    python src/plot_confusion.py --split val                  (doğrulama; test öncesi önizleme)
    python src/plot_confusion.py --split test                 (yalnızca test tamamlandıktan sonra)
    --models "CNN,DNN W4,TCN W8,Transformer W128"            (isteğe bağlı; varsayılan aşağıda)
    --frames all | sel                                        (tüm çerçeveler ya da seçim çerçeveleri; varsayılan all)

Çıktı: results/karsilastirma/figures/fig_confusion_<split>_<frames>.png/.pdf (doğrulama)
       results/final_test/figures/fig_confusion_test_<frames>.png/.pdf (test)
Yalnızca kayıtlı tahminleri okur; model çalıştırmaz, test sonuçlarını değiştirmez.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, PROJECT_ROOT  # noqa: E402
from compare_models import KAYIT, RUNS, plt, INK, INK2, W2  # noqa: E402
import matplotlib.colors as mcolors  # noqa: E402

NAMES = {"normal": "Normal", "flooding": "Flooding", "injection": "Injection", "impersonation": "Impersonation"}
DEFAULT = ["CNN", "DNN W4", "TCN W8", "Transformer W128"]
BLUE = mcolors.LinearSegmentedColormap.from_list("ok", ["#eef4fc", "#9ec5f4", "#3987e5", "#184f95"])
ORANGE = mcolors.LinearSegmentedColormap.from_list("err", ["#fdf1ea", "#f7b48c", "#f0601a", "#a53a08"])
SUB = {"CNN": "single frame", "DNN": "single frame", "LSTM": "single frame"}


def _types(meta, X, idx):
    cols = meta["feature_groups"]["type_subtype"]
    cats = np.array(meta["transforms"]["categories"]["type_subtype"])
    return cats[np.asarray(X[idx][:, cols]).argmax(1)].astype(np.int64)


def load_split(split):
    proc = PROJECT_ROOT / "data" / "processed"
    meta = json.loads((proc / "meta.json").read_text(encoding="utf-8"))
    Xtr = np.load(proc / "train" / "X.npy", mmap_mode="r")
    ytr = np.load(proc / "train" / "y.npy").astype(np.int64); sp = np.load(proc / "train" / "split.npy")
    seen = np.unique((ytr * 1000 + _types(meta, Xtr, np.arange(len(ytr))))[sp == 0])
    if split == "val":
        idx = np.flatnonzero(sp == 1); y = ytr[idx]; ts = _types(meta, Xtr, idx)
    else:
        lock = PROJECT_ROOT / "results" / "final_test" / "TEST_LOCK.json"
        if not lock.exists() or json.loads(lock.read_text(encoding="utf-8")).get("status") != "completed":
            sys.exit("Tamamlanmış test yok; test şekli ancak test bittikten sonra çizilir.")
        Xte = np.load(proc / "test" / "X.npy", mmap_mode="r")
        y = np.load(proc / "test" / "y.npy").astype(np.int64); idx = np.arange(len(y)); ts = _types(meta, Xte, idx)
    sel = np.isin(y * 1000 + ts, seen)
    return y, sel


def preds_of(rel, seed_dir, split):
    if split == "val":
        return np.load(seed_dir / "preds" / "val_best.npy").astype(np.float32)
    return np.load(PROJECT_ROOT / "results" / "final_test" / "preds" / rel / f"{seed_dir.name}.npy").astype(np.float32)


def confusion(y, pred, k=4):
    return np.bincount(y * k + pred, minlength=k * k).reshape(k, k)


def _fmt(v):
    if v == 0:
        return "0"
    if v < 0.1:
        return "<0.1"
    if v >= 99.95:
        return "100"
    return f"{v:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--models", default=",".join(DEFAULT))
    ap.add_argument("--frames", choices=["all", "sel"], default="all")
    args = ap.parse_args()
    y, sel = load_split(args.split)
    mask = sel if args.frames == "sel" else np.ones(len(y), bool)
    reg = {n: (f, W, rel) for n, f, W, kd, rel in KAYIT}
    models = [m.strip() for m in args.models.split(",") if m.strip() in reg]

    mats = {}
    for m in models:
        fam, W, rel = reg[m]
        seeds = sorted(s for s in (RUNS / rel).glob("seed*") if (s / "summary.json").exists() and not s.name.endswith("_deneme"))
        cm = sum(confusion(y[mask], preds_of(rel, s, args.split)[mask].argmax(1)) for s in seeds)
        mats[m] = (cm, len(seeds))

    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(W2, 2.05 + 0.05 * n), sharey=True)
    axes = np.atleast_1d(axes)
    norm = mcolors.PowerNorm(gamma=0.4, vmin=0, vmax=100)
    lab = [NAMES[c] for c in CLASSES]
    for ax, m in zip(axes, models):
        cm, ns = mats[m]
        pct = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
        for i in range(4):
            for j in range(4):
                v = pct[i, j]
                cmap = BLUE if i == j else ORANGE
                face = cmap(norm(v)) if v > 0 else "#f6f5f2"
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=face, edgecolor="white", lw=1.5))
                dark = norm(v) > 0.62
                ax.text(j, i, _fmt(v), ha="center", va="center", fontsize=7.2,
                        color="white" if dark else INK, fontweight="bold" if i == j else "normal")
        ax.set_xlim(-0.5, 3.5); ax.set_ylim(3.5, -0.5); ax.set_aspect("equal")
        ax.set_xticks(range(4)); ax.set_xticklabels(lab, rotation=35, ha="right", fontsize=6.8)
        ax.set_yticks(range(4)); ax.set_yticklabels(lab, fontsize=6.8)
        ax.tick_params(length=0); ax.grid(False)
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        fam, W, _ = reg[m]
        sub = "single frame" if W == 1 else f"{W}-frame window"
        ax.set_title(f"{m.split(' W')[0] if W > 1 else m}\n{sub}", fontsize=7.6, loc="center")
        ax.set_xlabel("Predicted", fontsize=7, color=INK2)
    axes[0].set_ylabel("True class", fontsize=7, color=INK2)
    where = {"val": "Validation", "test": "Test"}[args.split]
    frames = "all frames" if args.frames == "all" else "frames of forms seen in training"
    fig.suptitle(f"{where} confusion (% of each true class; {frames}; {mats[models[0]][1]} seeds pooled). "
                 "Blue = correct, orange = errors.", x=0.01, ha="left", fontsize=7.8, y=1.03)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    out = (PROJECT_ROOT / "results" / "karsilastirma" / "figures") if args.split == "val" else \
          (PROJECT_ROOT / "results" / "final_test" / "figures")
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_confusion_{args.split}_{args.frames}.{ext}", bbox_inches="tight", dpi=300)
    # sayılar da tablo olarak (şeklin erişilebilir karşılığı)
    rows = ["model,true_class," + ",".join(f"pred_{c}" for c in CLASSES) + ",n_frames_pooled"]
    for m in models:
        cm, _ = mats[m]
        for i, c in enumerate(CLASSES):
            rows.append(f"{m},{c}," + ",".join(str(int(v)) for v in cm[i]) + f",{int(cm[i].sum())}")
    (out / f"confusion_{args.split}_{args.frames}.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"Kaydedildi: {out / f'fig_confusion_{args.split}_{args.frames}.png'}")


if __name__ == "__main__":
    main()

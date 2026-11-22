"""Kuşkucu ezber/sızıntı testleri (her eğitim için; doğrulama setinde).

Çalıştırma:
    python src/check_memorization.py results/runs/E03_cnn_damitmasiz/ls01
    python src/check_memorization.py results/runs/E03_cnn_damitmasiz/ls01/seed0 results/runs/E01_agac/main

Testler:
  1. Birebir tekrar ezberi: doğrulama çerçeveleri, 36 sütunluk vektörü eğitim kısmında birebir görülmüş
     ve hiç görülmemiş diye ikiye ayrılır; sınıf bazında F1, tespit oranı ve kesinlik karşılaştırılır.
     Görülmemiş vektörlerde tespit oranı çöküyorsa model ezberliyordur.
  2. Zamansal komşuluk: doğrulama diliminin eğitim parçasına bitişik ilk %20'si ile kalan %80'i
     karşılaştırılır. İlk %20 belirgin şekilde daha iyiyse komşuluktan beslenen bir sızıntı vardır.

Her eğitim klasörüne memorization.json yazılır; özet konsola basılır (İngilizce tablo adlarıyla).
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, PROJECT_ROOT, write_json  # noqa: E402

_CACHE = {}


def _data(proc_dir):
    if proc_dir not in _CACHE:
        p = Path(proc_dir)
        p = p if p.is_absolute() else PROJECT_ROOT / p
        X = np.ascontiguousarray(np.load(p / "train" / "X.npy"))
        sp = np.load(p / "train" / "split.npy")
        seg = np.load(p / "train" / "segment.npy")
        v = X.view(np.dtype((np.void, X.dtype.itemsize * X.shape[1]))).ravel()
        seen_all = np.isin(v, np.unique(v[sp == 0]))
        _CACHE[proc_dir] = (seen_all, seg)
    return _CACHE[proc_dir]


def _per_class(y, p):
    out = {}
    for c, name in enumerate(CLASSES):
        t = y == c
        if not t.any():
            continue
        tp = int((t & (p == c)).sum()); fp = int((~t & (p == c)).sum()); fn = int((t & (p != c)).sum())
        out[name] = {"frames": int(t.sum()), "recall": tp / (tp + fn) if tp + fn else 0.0,
                     "precision": tp / (tp + fp) if tp + fp else 0.0,
                     "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0}
    return out


def check_run(run):
    cfg = json.loads((run / "config_used.json").read_text(encoding="utf-8"))
    seen_all, seg_all = _data(cfg["config"]["data"]["proc_dir"])
    vm = np.load(run / "val_meta.npz")
    idx, y = vm["idx"], vm["y"]
    p = np.load(run / "preds" / "val_best.npy").astype(np.float32).argmax(1)
    seen = seen_all[idx]
    seg = vm["segment"]
    pos = np.zeros(len(idx))
    for s in np.unique(seg):
        m = seg == s
        pos[m] = np.arange(m.sum()) / m.sum()
    res = {
        "seen_share": float(seen.mean()),
        "seen_share_by_class": {CLASSES[c]: float(seen[y == c].mean()) for c in range(len(CLASSES)) if (y == c).any()},
        "seen_vectors": _per_class(y[seen], p[seen]),
        "unseen_vectors": _per_class(y[~seen], p[~seen]),
        "slice_first20": _per_class(y[pos < 0.2], p[pos < 0.2]),
        "slice_rest80": _per_class(y[pos >= 0.2], p[pos >= 0.2]),
    }
    # bayraklar: görülmemişte tespit oranı belirgin düşük mü? ilk %20 belirgin iyi mi?
    flags = []
    for c in CLASSES:
        a, b = res["seen_vectors"].get(c), res["unseen_vectors"].get(c)
        if a and b and b["frames"] >= 100 and a["recall"] - b["recall"] > 0.10:
            flags.append(f"{c}: recall on unseen vectors {b['recall']:.3f} vs seen {a['recall']:.3f}")
        f, r = res["slice_first20"].get(c), res["slice_rest80"].get(c)
        if f and r and f["frames"] >= 100 and f["f1"] - r["f1"] > 0.05:
            flags.append(f"{c}: F1 near the training boundary {f['f1']:.3f} vs later {r['f1']:.3f}")
    res["flags"] = flags
    write_json(run / "memorization.json", res)
    return res


def main():
    targets = []
    for a in sys.argv[1:]:
        p = Path(a)
        p = p if p.is_absolute() else PROJECT_ROOT / p
        targets += [p] if (p / "summary.json").exists() else sorted(q for q in p.rglob("seed*") if (q / "summary.json").exists()
                                                                       and not q.name.endswith("_deneme"))
    if not targets:
        sys.exit("UYARI: verilen klasör(ler)de summary.json içeren seed klasörü bulunamadı: " + " ".join(sys.argv[1:]))
    for run in targets:
        r = check_run(run)
        name = str(run.relative_to(PROJECT_ROOT)) if str(run).startswith(str(PROJECT_ROOT)) else str(run)
        print(f"\n{name}  (seen vectors: {100 * r['seen_share']:.1f}%)")
        print(f"  {'class':14s} {'recall seen':>11s} {'recall unseen':>13s} {'F1 first20%':>11s} {'F1 rest80%':>10s}")
        for c in CLASSES:
            a, b = r["seen_vectors"].get(c, {}), r["unseen_vectors"].get(c, {})
            f, q = r["slice_first20"].get(c, {}), r["slice_rest80"].get(c, {})
            print(f"  {c:14s} {a.get('recall', float('nan')):11.3f} {b.get('recall', float('nan')):13.3f} "
                  f"{f.get('f1', float('nan')):11.3f} {q.get('f1', float('nan')):10.3f}")
        print("  UYARI: " + "; ".join(r["flags"]) if r["flags"] else "  Ezber/sızıntı belirtisi yok.")


if __name__ == "__main__":
    main()

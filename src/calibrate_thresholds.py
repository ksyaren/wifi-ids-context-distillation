"""Eşik kalibrasyonu (test öncesi, yalnızca doğrulama verisiyle): her model ve seed için tek bir P(Normal) çarpanı.

Neden: argmax kararı birincil ölçüt; ama damıtma ve sınıf ağırlıkları karar eşiğini kaydırabiliyor. Eşikten
etkilenen farkları ayırmak için ikincil ölçüt "doğrulamada seçilmiş eşikle" makro F1. Testte eşik ASLA testte
ayarlanmaz: bu dosyadaki çarpanlar test öncesinde dondurulur ve aynen uygulanır.

Kural (compare_models.py ile aynı): P(Normal) × exp(k), k ∈ {−3, −2.9, …, 5} (81 değer); doğrulamanın seçim
çerçevelerinde (eğitimde görülmeyen (sınıf, çerçeve türü) çiftleri hariç) makro F1'i en yüksek yapan k.
Eşitlikte |k| en küçük olan (argmax'a en yakın) seçilir.

Çalıştırma:  python src/calibrate_thresholds.py
Çıktı:       results/karsilastirma/threshold_calibration.json   (test setine dokunmaz)
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROJECT_ROOT, code_fingerprints, now  # noqa: E402
from compare_models import KAYIT, RUNS, OUT, _val_context  # noqa: E402

KS = np.round(np.linspace(-3, 5, 81), 3)


def macro_f1(y, pred, k=4):
    """sklearn f1_score(average='macro') ile aynı (yalnızca y'de bulunan sınıflar üzerinden değil, 4 sınıf)."""
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k).astype(np.float64)
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    d = 2 * tp + fp + fn
    return float(np.mean(np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), 0.0)))


def calibrate(p, y, sel):
    p = p.astype(np.float64)[sel]; y = y[sel].astype(np.int64)
    f = []
    for k in KS:
        q = p.copy(); q[:, 0] *= np.exp(k)
        f.append(macro_f1(y, q.argmax(1)))
    f = np.array(f)
    best = np.flatnonzero(np.isclose(f, f.max(), rtol=0, atol=1e-12))
    i = best[np.argmin(np.abs(KS[best]))]
    i0 = int(np.flatnonzero(KS == 0)[0])
    return float(KS[i]), float(f[i]), float(f[i0])


def main():
    ctx = _val_context()
    out = {"created": now(), "rule": "P(Normal) * exp(k); k in linspace(-3, 5, 81); maximise validation macro-F1 on "
           "selection frames; ties -> smallest |k|. Frozen before the test run; applied unchanged on test.",
           "code_sha256": code_fingerprints(), "models": {}}
    for name, fam, W, kd, rel in KAYIT:
        if fam.endswith("-E04"):
            continue
        seeds = sorted(s for s in (RUNS / rel).glob("seed*") if (s / "summary.json").exists() and not s.name.endswith("_deneme"))
        rows = {}
        for s in seeds:
            vm = np.load(s / "val_meta.npz"); idx = vm["idx"]
            pf = s / "preds" / "val_best.npy"
            p = np.load(pf)
            k, f_cal, f_arg = calibrate(p, ctx["y"][idx], ctx["sel"][idx])
            rows[s.name] = {"k": k, "multiplier": float(np.exp(k)), "val_sel_f1_argmax": f_arg, "val_sel_f1_calibrated": f_cal,
                            "val_best_sha256": hashlib.sha256(pf.read_bytes()).hexdigest()}
        out["models"][name] = {"folder": rel, "family": fam, "window": W, "kd": kd, "seeds": rows}
        print(f"{name:20s} " + "  ".join(f"{k}: k={v['k']:+.1f} ({v['val_sel_f1_argmax']:.4f}→{v['val_sel_f1_calibrated']:.4f})"
                                        for k, v in rows.items()))
    (OUT / "threshold_calibration.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Kaydedildi: {OUT / 'threshold_calibration.json'}")


if __name__ == "__main__":
    main()

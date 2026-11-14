"""
İşlenmiş veride sinyal ve kestirme (ezber) kontrolü.

Çalıştırma (preprocess.py'den sonra):
    python src/check_signal.py

Ne yapar:
  A. Hızlı ağaç modeli (HistGradientBoosting), tek çerçeve, tüm özellikler:
     kalan özellikler 4 sınıfı ayırabiliyor mu?
  B. Aynı model dbm_antsignal (sinyal gücü) OLMADAN: sinyal gücü kestirmesi var mı?
  C. Her özgün özellik TEK BAŞINA (küçük karar ağacı): tek bir özellik "fazla iyi"
     ayırıyorsa (doğrulama makro F1 > 0,90) şüpheli olarak işaretlenir.

Bunlar makale sonucu değil, yalnızca kontroldür. Model eğitimi yalnızca eğitim kısmında,
değerlendirme doğrulama ve test üzerinde yapılır. Sonuçlar results/00_veri/signal_report.txt dosyasına yazılır.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROC = PROJECT_ROOT / "data" / "processed"
REPORT = PROJECT_ROOT / "results" / "00_veri" / "signal_report.txt"
SEED = 0
SUSPICIOUS_F1 = 0.90

lines = []


def log(msg=""):
    print(msg, flush=True)
    lines.append(msg)


def scores(y, p, classes):
    f = f1_score(y, p, labels=list(range(len(classes))), average=None, zero_division=0)
    return {**{c: round(float(v), 3) for c, v in zip(classes, f)}, "makro": round(float(f.mean()), 3)}


def main():
    t0 = time.time()
    meta = json.loads((PROC / "meta.json").read_text(encoding="utf-8"))
    classes = meta["classes"]
    Xtr = np.load(PROC / "train" / "X.npy")
    ytr = np.load(PROC / "train" / "y.npy")
    sp = np.load(PROC / "train" / "split.npy")
    Xte = np.load(PROC / "test" / "X.npy")
    yte = np.load(PROC / "test" / "y.npy")
    fit, val = sp == 0, sp == 1
    sw = compute_sample_weight("balanced", ytr[fit])
    groups = meta["feature_groups"]
    all_cols = list(range(Xtr.shape[1]))

    log("SİNYAL VE KESTİRME KONTROLÜ")
    log(f"Eğitim kısmı {fit.sum():,}, doğrulama {val.sum():,}, test {len(yte):,} çerçeve; {Xtr.shape[1]} sütun")
    log("Not: Bunlar makale sonucu değil, yalnızca kontroldür.\n")

    rows = []
    for name, cols in [("A. Tüm özellikler", all_cols),
                       ("B. dbm_antsignal olmadan", [c for c in all_cols if c not in groups["dbm_antsignal"]])]:
        m = HistGradientBoostingClassifier(max_iter=150, random_state=SEED)
        m.fit(Xtr[fit][:, cols], ytr[fit], sample_weight=sw)
        for tag, X, y in [("doğrulama", Xtr[val], ytr[val]), ("test", Xte, yte)]:
            rows.append({"deney": name, "küme": tag, **scores(y, m.predict(X[:, cols]), classes)})
        log(f"[{time.time() - t0:5.0f} sn] {name} tamam")
    log("\nA–B. Hızlı ağaç modeli (tek çerçeve), F1:")
    log(pd.DataFrame(rows).set_index(["deney", "küme"]).to_string())

    log("\nC. Her özellik tek başına (karar ağacı, derinlik 4), F1:")
    rows = []
    for gname, cols in groups.items():
        t = DecisionTreeClassifier(max_depth=4, random_state=SEED)
        t.fit(Xtr[fit][:, cols], ytr[fit], sample_weight=sw)
        v = scores(ytr[val], t.predict(Xtr[val][:, cols]), classes)
        s = scores(yte, t.predict(Xte[:, cols]), classes)
        rows.append({"özellik": gname, "doğr_makro": v["makro"], "test_makro": s["makro"],
                     **{f"test_{c[:5]}": s[c] for c in classes},
                     "şüpheli": "EVET" if v["makro"] > SUSPICIOUS_F1 else ""})
    df = pd.DataFrame(rows).sort_values("doğr_makro", ascending=False).set_index("özellik")
    log(df.to_string())
    sus = df.index[df["şüpheli"] == "EVET"].tolist()
    log(f"\nTek başına doğrulama makro F1 > {SUSPICIOUS_F1} olan özellik: {sus if sus else 'yok'}")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nRapor: {REPORT}  ({time.time() - t0:.0f} sn)")


if __name__ == "__main__":
    main()

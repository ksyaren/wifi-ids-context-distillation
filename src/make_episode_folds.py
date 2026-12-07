"""E13 — görülmemiş saldırı epizotlarına genelleme: eğitim dosyasında epizot gruplarını iki katlamaya ayırır.

Neden: mevcut doğrulama kısmı, her segmentin son %15'lik dilimlerinden oluşuyor; aynı saldırı epizodunun bir
kısmı eğitimde, bir kısmı doğrulamada. Yani doğrulama "aynı epizodun devamına" genellemeyi ölçüyor. Bu betik
saldırı epizotlarını TAMAMEN dışarıda bırakan bir değerlendirme kurar (test dosyasına dokunmadan).

Kural (sonuçlara bakmadan, yalnızca etiket, epizot numarası ve zamandan):
  1. Her saldırı epizodunun zaman aralığı = [ilk çerçeve, son çerçeve] (eğitim dosyasının ortak zaman ekseni).
  2. Aralıkları 5 sn'lik pay ile birbirine değen/çakışan epizotlar tek GRUP olur (aynı anda süren saldırılar
     ayrılamaz).
  3. Gruplar iki katlamaya ayrılır (aşağıdaki sabit atama; her katlamada üç saldırı sınıfının da en az bir
     epizodu dışarıda kalır, Injection'ın 2 epizodu ikiye bölünür).
  4. Bir katlamada dışarıda kalan grupların [başlangıç − 5 sn, bitiş + 5 sn] aralığındaki BÜTÜN çerçeveler (normal
     dahil) eğitimden ve doğrulamadan çıkarılır ve "dışarıda tutulan" (kod 3) olur. Kalan eğitim/doğrulama
     ayrımı değişmez (kod 0/1). Model seçimi (en iyi epoch) yalnızca kalan doğrulama çerçeveleriyle yapılır.
Pencereler yalnızca geçmişe baktığı için, dışarıda tutulan aralığın başındaki pencereler eğitimde görülmüş
çerçeveleri GİRDİ olarak içerebilir; etiketleri değil — bu sahadaki durumla aynıdır.

Çalıştırma:  python src/make_episode_folds.py
Çıktı:       data/processed/train/split_E13_katlamaA.npy, split_E13_katlamaB.npy  (int8: 0 eğitim, 1 doğrulama, 3 dışarıda)
             results/E13_gorulmemis_epizot/folds.json (gruplar, aralıklar, sayımlar, SHA-256)
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, PROJECT_ROOT, now  # noqa: E402

MARGIN_S = 5.0
# grup → katlama (gruplar zaman sırasıyla numaralanır; atama aşağıda epizot adlarıyla doğrulanır)
FOLD_OF = {  # (sınıf, epizot) → katlama
    ("flooding", 0): "A", ("flooding", 1): "A", ("injection", 0): "A", ("impersonation", 1): "A",
    ("flooding", 5): "A", ("impersonation", 2): "A", ("flooding", 7): "A",
    ("flooding", 2): "B", ("impersonation", 0): "B", ("flooding", 3): "B", ("flooding", 4): "B",
    ("injection", 1): "B", ("flooding", 6): "B",
}


def main():
    d = PROJECT_ROOT / "data" / "processed" / "train"
    y = np.load(d / "y.npy"); ep = np.load(d / "episode.npy"); sp = np.load(d / "split.npy"); t = np.load(d / "time_epoch.npy")
    eps = []
    for c in range(1, len(CLASSES)):
        for e in np.unique(ep[y == c]):
            m = (y == c) & (ep == e)
            eps.append({"class": CLASSES[c], "episode": int(e), "start": float(t[m].min()), "end": float(t[m].max()),
                        "frames": int(m.sum())})
    eps.sort(key=lambda r: r["start"])
    # 2) çakışan/değen epizotları grupla
    groups = []
    for r in eps:
        if groups and r["start"] <= groups[-1]["end"] + MARGIN_S:
            g = groups[-1]; g["members"].append(r); g["end"] = max(g["end"], r["end"])
        else:
            groups.append({"start": r["start"], "end": r["end"], "members": [r]})
    for g in groups:
        folds = {FOLD_OF[(m["class"], m["episode"])] for m in g["members"]}
        assert len(folds) == 1, f"aynı gruptaki epizotlar farklı katlamaya atanmış: {g['members']}"
        g["fold"] = folds.pop()
    assert {(m["class"], m["episode"]) for g in groups for m in g["members"]} == set(FOLD_OF), "atama eksik/fazla"

    t0 = float(t.min())
    info = {"created": now(), "margin_s": MARGIN_S, "rule": __doc__.split("Kural")[1].split("Çalıştırma")[0].strip(),
            "groups": [{"fold": g["fold"], "start_s": round(g["start"] - t0, 2), "end_s": round(g["end"] - t0, 2),
                        "members": [f"{m['class']} ep{m['episode']} ({m['frames']} frames)" for m in g["members"]]}
                       for g in groups], "folds": {}}
    for fold in ("A", "B"):
        held = np.zeros(len(y), bool)
        for g in groups:
            if g["fold"] == fold:
                held |= (t >= g["start"] - MARGIN_S) & (t <= g["end"] + MARGIN_S)
        new = sp.astype(np.int8).copy(); new[held] = 3
        # kontroller: dışarıda tutulan epizotların HİÇBİR saldırı çerçevesi eğitim/doğrulamada kalmamalı
        for (c, e), f in FOLD_OF.items():
            m = (y == CLASSES.index(c)) & (ep == e)
            if f == fold:
                assert (new[m] == 3).all(), f"{c} ep{e} tamamen dışarıda değil"
            else:
                assert (new[m] != 3).any(), f"{c} ep{e} yanlışlıkla dışarıda"
        out = d / f"split_E13_katlama{fold}.npy"
        np.save(out, new)
        cnt = {CLASSES[c]: {k: int(((y == c) & (new == v)).sum()) for k, v in (("train", 0), ("val", 1), ("heldout", 3))}
               for c in range(len(CLASSES))}
        info["folds"][fold] = {"file": str(out.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                               "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
                               "heldout_seconds": round(float(sum(min(g["end"] + MARGIN_S, t.max()) - max(g["start"] - MARGIN_S, t.min())
                                                                  for g in groups if g["fold"] == fold)), 1),
                               "counts": cnt}
        print(f"\nKatlama {fold}: dışarıda tutulan gruplar: " +
              "; ".join("+".join(m.split(" (")[0] for m in G["members"]) for G in info["groups"] if G["fold"] == fold))
        print(f"  {'sınıf':14s} {'eğitim':>9s} {'doğrulama':>10s} {'dışarıda':>9s}")
        for c, v in cnt.items():
            print(f"  {c:14s} {v['train']:9,d} {v['val']:10,d} {v['heldout']:9,d}")
        print(f"  sha256 {info['folds'][fold]['sha256'][:16]}…")
    o = PROJECT_ROOT / "results" / "E13_gorulmemis_epizot"
    o.mkdir(parents=True, exist_ok=True)
    (o / "folds.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nKaydedildi: {o / 'folds.json'}")


if __name__ == "__main__":
    main()

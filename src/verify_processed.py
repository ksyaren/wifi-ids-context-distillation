"""
İşlenmiş verinin BAĞIMSIZ doğrulaması (eğitimden önce).

Çalıştırma:
    python src/verify_processed.py

preprocess.py'nin kendi kontrollerine güvenmez: ham dosyaları yeniden okur, her dönüşümü
meta.json'daki parametrelerle sıfırdan uygular ve data/processed/ içindeki dosyalarla
satır satır karşılaştırır. Hiçbir dosyayı değiştirmez; yalnızca results/00_veri/verify_report.txt yazar.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

lines, results = [], []


def log(m=""):
    print(m, flush=True)
    lines.append(m)


def check(name, ok, detail=""):
    results.append((name, bool(ok)))
    log(f"  [{'TAMAM' if ok else 'HATA '}] {name}" + (f" — {detail}" if detail else ""))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    root = Path(ap.parse_args().root)
    proc = root / "data" / "processed"
    meta = json.loads((proc / "meta.json").read_text(encoding="utf-8"))
    cfg = meta["config"]
    classes = meta["classes"]
    names = meta["feature_names"]
    src = meta["source_columns"]
    tf = meta["transforms"]

    log("İŞLENMİŞ VERİNİN BAĞIMSIZ DOĞRULAMASI")
    log(f"Proje: {root}")

    # ---- 1. dosyalar ve biçim ------------------------------------------------
    log("\n1. Dosyalar ve biçim")
    A = {}
    for part in ["train", "test"]:
        for k in ["X", "y", "split", "segment", "episode", "time_epoch"]:
            A[part, k] = np.load(proc / part / f"{k}.npy")
    nF = len(names)
    for part, n_exp in [("train", 1795575), ("test", 575643)]:
        shapes_ok = all(len(A[part, k]) == n_exp for k in ["X", "y", "split", "segment", "episode", "time_epoch"])
        check(f"{part}: tüm dosyalar {n_exp:,} satır", shapes_ok)
        check(f"{part}: X {nF} sütun, float32", A[part, "X"].shape[1] == nF and A[part, "X"].dtype == np.float32,
              f"{A[part, 'X'].shape}, {A[part, 'X'].dtype}")
        check(f"{part}: NaN / sonsuz yok", bool(np.isfinite(A[part, "X"]).all()))
    grp_cols = sorted(c for g in meta["feature_groups"].values() for c in g)
    check("meta.json: özellik grupları tüm sütunları bir kez kapsıyor", grp_cols == list(range(nF)))

    # ---- 2. ham veri değişmemiş mi ------------------------------------------
    log("\n2. Ham veri değişmemiş mi (SHA-256)")
    raw_paths = {"train": root / cfg["paths"]["train_file"], "test": root / cfg["paths"]["test_file"]}
    for part, key in [("train", "train_file"), ("test", "test_file")]:
        check(f"{part}: ham dosya ön işlemedeki dosyayla aynı",
              sha256(raw_paths[part]) == meta["input_sha256"][key])

    # ---- 3. ham dosyadan sıfırdan yeniden hesapla ve karşılaştır ------------
    log("\n3. Ham dosyadan sıfırdan yeniden hesaplama ve satır satır karşılaştırma")
    feats = [(v["file_col"], k, v["type"]) for k, v in src.items()]
    usecols = sorted([4, 155] + [f[0] for f in feats])
    colname = {4: "time_epoch", 155: "label", **{f[0]: f[1] for f in feats}}
    pre = {}
    for part in ["train", "test"]:
        df = pd.read_csv(raw_paths[part], header=None, usecols=[c - 1 for c in usecols], dtype=str,
                         keep_default_na=False, na_values=["?"])
        df.columns = [colname[c] for c in usecols]
        y_raw = df["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
        check(f"{part}: etiketler ham dosyayla birebir aynı (her satır)", bool(np.array_equal(y_raw, A[part, "y"])),
              f"{int((y_raw != A[part, 'y']).sum())} farklı")
        t_raw = df["time_epoch"].astype(float).to_numpy()
        check(f"{part}: zaman damgaları ham dosyayla aynı ve sıralı",
              bool(np.array_equal(t_raw, A[part, "time_epoch"]) and np.all(np.diff(t_raw) >= 0)))

        # dönüşümleri bağımsız uygula
        V = {}
        for no, name, kind in feats:
            s = df[name]
            if kind == "categorical_hex":
                v = s.map(lambda x: int(x, 16) if isinstance(x, str) else np.nan).astype(float)
            else:
                v = s.astype(float)
            v = v.fillna(tf["impute"][name]).to_numpy()
            if name in tf.get("binary_gt0", []):
                v = (v > 0).astype(float)
            if name in tf["log1p"]:
                v = np.log1p(v * tf.get("log_multiplier", {}).get(name, 1.0))
            V[name] = v
        pre[part] = V
        Xr = np.zeros((len(df), nF))
        for name, cols in meta["feature_groups"].items():
            kind = src[name]["type"]
            if kind in ("continuous", "continuous_log"):
                sc = tf["scale"][name]
                Xr[:, cols[0]] = (V[name] - sc["mean"]) / sc["std"]
            elif kind in ("binary", "binary_gt0"):
                Xr[:, cols[0]] = V[name]
            else:
                for k, c in enumerate(tf["categories"][name]):
                    Xr[:, cols[k]] = (V[name] == c)
        diff = np.abs(Xr - A[part, "X"].astype(np.float64))
        worst = np.unravel_index(diff.argmax(), diff.shape)
        check(f"{part}: X ham veriden bağımsız hesaplananla aynı (her hücre, tolerans 1e-4)",
              diff.max() < 1e-4, f"en büyük fark {diff.max():.2e} (satır {worst[0]}, sütun {names[worst[1]]})")
        # satır kayması kontrolü: bir satır kaydırılmış X ile fark büyük olmalı
        shifted = np.abs(Xr[1:] - A[part, "X"][:-1]).max()
        check(f"{part}: satır kayması yok (kaydırılmış karşılaştırma belirgin farklı)", shifted > 1.0,
              f"kaydırılmışta en büyük fark {shifted:.2f}")

    # ---- 4. bölme --------------------------------------------------------------
    log("\n4. Bölme, segment, epizot")
    n = len(A["train", "y"])
    nb, vf = cfg["split"]["n_blocks"], cfg["split"]["val_fraction"]
    sp = np.zeros(n, dtype=np.int8)
    seg = np.zeros(n, dtype=np.int32)
    st = (np.arange(nb + 1) * n) // nb
    for b in range(nb):
        s, e = st[b], st[b + 1]
        cut = s + int(round((e - s) * (1 - vf)))
        sp[cut:e] = 1
        seg[s:cut], seg[cut:e] = 2 * b, 2 * b + 1
    check("Bölme listesi kuraldan yeniden hesaplananla aynı", bool(np.array_equal(sp, A["train", "split"])))
    check("Segment numaraları yeniden hesaplananla aynı", bool(np.array_equal(seg, A["train", "segment"])))
    check("Test dosyasında bölme kodu hep 2, segment hep 0",
          bool((A["test", "split"] == 2).all() and (A["test", "segment"] == 0).all()))
    lens = np.bincount(seg)
    check("En kısa segment en büyük pencereden (128) uzun", lens.min() > 128,
          f"en kısa segment {lens.min():,} çerçeve")
    gap = cfg["episode"]["gap_seconds"]
    for part in ["train", "test"]:
        y, t = A[part, "y"], A[part, "time_epoch"]
        ep = np.full(len(y), -1, dtype=np.int32)
        for c in range(1, 4):
            idx = np.flatnonzero(y == c)
            ep[idx] = np.concatenate([[0], np.cumsum(np.diff(t[idx]) > gap)])
        check(f"{part}: epizot numaraları yeniden hesaplananla aynı", bool(np.array_equal(ep, A[part, "episode"])))
    tab = pd.DataFrame({"eğitim": np.bincount(A["train", "y"][sp == 0], minlength=4),
                        "doğrulama": np.bincount(A["train", "y"][sp == 1], minlength=4),
                        "test": np.bincount(A["test", "y"], minlength=4)}, index=classes)
    log(tab.to_string())
    val_slices = pd.crosstab(seg[sp == 1], A["train", "y"][sp == 1])
    log(f"  Saldırı içeren doğrulama dilimi sayısı: " +
        ", ".join(f"{classes[c]}={(val_slices.get(c, 0) > 0).sum()}" for c in range(1, 4)))

    # ---- 5. sızıntı: ayarlar yalnızca eğitim kısmından mı --------------------
    log("\n5. Sızıntı: ayarlar yalnızca eğitim kısmından mı öğrenilmiş?")
    fit = sp == 0
    V = pre["train"]
    for name, sc in tf["scale"].items():
        m, s = V[name][fit].mean(), V[name][fit].std()
        m_all = V[name].mean()
        m_te = pre["test"][name].mean()
        ok = abs(m - sc["mean"]) < 1e-9 * max(1, abs(m)) and abs(s - sc["std"]) < 1e-9 * max(1, s)
        check(f"Ölçekleyici {name}: eğitim kısmının istatistiği", ok,
              f"meta ort {sc['mean']:.6f} | eğitim kısmı {m:.6f} | tüm eğitim dosyası {m_all:.6f} | test {m_te:.6f}")
    med = float(np.nanmedian(pd.read_csv(raw_paths["train"], header=None, usecols=[60], dtype=str,
                                         keep_default_na=False, na_values=["?"])[60].astype(float).to_numpy()[fit]))
    check("dbm_antsignal doldurma değeri = eğitim kısmının medyanı", med == tf["impute"]["dbm_antsignal"], f"{med}")
    for name, cats in tf["categories"].items():
        tr_c = sorted(np.unique(V[name][fit]).astype(int).tolist())
        check(f"{name} kategorileri = eğitim kısmında görülenler", tr_c == cats, f"{len(cats)} kategori")
    n_c = np.bincount(A["train", "y"][fit], minlength=4)
    cw = fit.sum() / (4 * n_c)
    check("Sınıf ağırlıkları eğitim kısmından", np.allclose(cw, meta["class_weights"]),
          ", ".join(f"{c}={w:.3f}" for c, w in zip(classes, cw)))
    forbidden = {"time_epoch", "label", "class"} | {d["name"] for d in meta["dropped_columns"].values()}
    check("Girdi sütunlarında etiket/zaman/çıkarılan sütun yok",
          not any(nm.split("=")[0] in forbidden for nm in names))

    # ---- 6. değer aralıkları -------------------------------------------------
    log("\n6. Değer aralıkları ve yapı")
    for part in ["train", "test"]:
        X = A[part, "X"]
        for name, cols in meta["feature_groups"].items():
            if src[name]["type"] == "categorical_hex":
                s = X[:, cols].sum(1)
                if part == "train":
                    check(f"{part}: {name} one-hot her satırda tam 1 kategori", bool((s == 1).all()))
                else:
                    log(f"  {part}: {name} one-hot toplamı 1 olan satır %{100 * (s == 1).mean():.3f} "
                        f"(0 olan = eğitimde görülmeyen kategori: {(s == 0).sum():,})")
            if src[name]["type"] in ("binary", "binary_gt0"):
                if not set(np.unique(X[:, cols[0]])) <= {0.0, 1.0}:
                    check(f"{part}: {name} yalnızca 0/1", False)
    check("İkili sütunlar yalnızca 0/1 (eğitim ve test)", True)
    Xf = A["train", "X"][fit]
    const = [names[j] for j in range(nF) if Xf[:, j].min() == Xf[:, j].max()]
    check("Eğitim kısmında sabit (bilgi taşımayan) sütun yok", len(const) == 0, str(const) if const else "")
    rows = []
    cont = [n for n in tf["scale"]]
    for name in cont:
        j = meta["feature_groups"][name][0]
        r = {"özellik": name}
        for tag, X in [("eğitim", Xf), ("doğrulama", A["train", "X"][sp == 1]), ("test", A["test", "X"])]:
            r[f"{tag}_ort"] = round(float(X[:, j].mean()), 3)
            r[f"{tag}_min"] = round(float(X[:, j].min()), 2)
            r[f"{tag}_max"] = round(float(X[:, j].max()), 2)
        rows.append(r)
    mx = max(abs(r[k]) for r in rows for k in r if k.endswith(("_min", "_max")))
    check("Ölçeklenmiş sürekli sütunlarda aşırı uç değer yok (|z| < 10)", mx < 10, f"en büyük |z| = {mx}")
    log("  Ölçeklenmiş sürekli sütunlar (ortalama, min, max):")
    log(pd.DataFrame(rows).set_index("özellik").to_string())

    # ---- özet ----------------------------------------------------------------
    nfail = sum(1 for _, ok in results if not ok)
    log(f"\nÖZET: {len(results)} kontrolden {len(results) - nfail} TAMAM, {nfail} HATA")
    out = root / "results" / "00_veri" / "verify_report.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Rapor: {out}")
    if nfail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

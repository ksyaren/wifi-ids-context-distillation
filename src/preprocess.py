"""
AWID-CLS-R ön işleme (bağlamdan tek çerçeveye bilgi damıtma projesi)

Çalıştırma (proje klasöründe, .venv etkinken):
    python src/preprocess.py
    python src/preprocess.py --config configs/preprocess.yaml

Ne yapar (sırasıyla):
  1. Sütun denetimi: eğitim dosyasındaki 155 sütunun hepsi için boşluk oranı ve sabitlik
     hesaplanır; %50 kuralı + sabit sütun kuralı + çıkarma listesi uygulanır ve sonucun
     beklenen 14 özellikle birebir aynı olduğu doğrulanır.
  2. Okuma: yalnızca gereken sütunlar (14 özellik + frame.time_epoch + class).
  3. Temizlik: hex -> sayı, tip dönüşümü, zaman sırası kontrolü. SATIR SİLİNMEZ.
  4. Bölme: test = resmi test dosyası (dokunulmaz); doğrulama = zaman bloklu tabakalı bölme.
     Segment ve epizot numaraları verilir.
  5. Dönüşümler: eksik değer, log(1+x), ölçekleme, one-hot. Hepsi YALNIZCA eğitim kısmından öğrenilir.
  6. Kayıt: data/processed/ altına .npy dosyaları + meta.json.
  7. Kontroller: sızıntı ve kalite kontrolleri; biri tutmazsa kod hata verir.
     Her şey results/preprocess_report.txt dosyasına yazılır.
"""

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLASSES = ["normal", "flooding", "injection", "impersonation"]   # etiket sırası: 0, 1, 2, 3

# ---------------------------------------------------------------------------
# Kullanılacak 14 özellik: (dosyadaki sütun no [1'den başlar], Wireshark adı, kısa ad, tür)
#   continuous_log : log(1+x) + ölçekleme
#   continuous     : ölçekleme
#   binary         : 0/1 olarak kalır
#   binary_gt0     : değer > 0 ise 1, değilse 0 (sayaç türü alanlar; ham sayı modele verilmez)
#   categorical_hex: hex -> sayı, sonra one-hot
# ---------------------------------------------------------------------------
FEATURES = [
    (5,  "frame.time_delta",          "time_delta",    "continuous_log"),
    (8,  "frame.len",                 "frame_len",     "continuous_log"),
    (47, "radiotap.datarate",         "datarate",      "continuous_log"),
    (50, "radiotap.channel.type.cck", "cck",           "binary"),
    (61, "radiotap.dbm_antsignal",    "dbm_antsignal", "continuous"),
    (64, "wlan.fc.type_subtype",      "type_subtype",  "categorical_hex"),
    (68, "wlan.fc.ds",                "fc_ds",         "categorical_hex"),
    (69, "wlan.fc.frag",              "fc_frag",       "binary"),
    (70, "wlan.fc.retry",             "fc_retry",      "binary"),
    (71, "wlan.fc.pwrmgt",            "fc_pwrmgt",     "binary"),
    (72, "wlan.fc.moredata",          "fc_moredata",   "binary"),
    (73, "wlan.fc.protected",         "fc_protected",  "binary"),
    (75, "wlan.duration",             "duration",      "continuous_log"),
    # wlan.frag = parça numarası (0, 1, 2, ...). Eğitimde %99,96'sı 0, nadiren 1–12 → ölçeklenince
    # 114'e varan uç değerler oluşuyor (sinir ağları için kararsız). Anlamlı bilgi "ilk parça mı değil mi"
    # olduğu için 0/1 göstergeye çevrilir.
    (81, "wlan.frag",                 "wlan_frag",     "binary_gt0"),
]
# log(1+x) öncesi birim çevirme: time_delta saniye cinsinden çok küçük (ör. 0,0005) olduğu için
# log(1+x) onu neredeyse değiştirmez; mikrosaniyeye çevrilince çarpıklık gerçekten giderilir.
LOG_MULTIPLIER = {"time_delta": 1e6}

TIME_COL = (4, "frame.time_epoch")
LABEL_COL = (155, "class")

# %50 ve sabit sütun kurallarından sağ çıkan ama bilerek çıkarılan sütunlar ve gerekçeleri
DROPPED = {
    4:  "mutlak zaman (yalnızca sıralama için kullanılır)",
    7:  "mutlak zaman",
    38: "mutlak zaman (yakalama kartının sayacı)",
    76: "kimlik (MAC adresi)", 77: "kimlik (MAC adresi)", 78: "kimlik (MAC adresi)",
    79: "kimlik (MAC adresi)", 80: "kimlik (MAC adresi)",
    82: "gönderici başına sayaç (kimlik çıkarılınca anlamsız)",
    6:  "tekrar (= frame.time_delta)",
    9:  "tekrar (= frame.len)",
    51: "tekrar (= 1 - radiotap.channel.type.cck)",
    66: "tekrar (wlan.fc.type_subtype içinde)",
    67: "tekrar (wlan.fc.type_subtype içinde)",
    14: "yakalama düzeneği (yalnızca 780 çerçevede farklı, hepsi normal)",
    15: "yakalama düzeneği", 16: "yakalama düzeneği", 18: "yakalama düzeneği",
    20: "yakalama düzeneği", 26: "yakalama düzeneği", 29: "yakalama düzeneği",
    48: "yakalama düzeneği (%99,8 tek değer)",
}


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
class Report:
    """Konsola ve rapor dosyasına aynı anda yazar; kontrolleri toplar."""

    def __init__(self):
        self.lines = []
        self.checks = []
        self.t0 = time.time()

    def log(self, msg=""):
        print(msg, flush=True)
        self.lines.append(msg)

    def step(self, msg):
        self.log(f"\n[{time.time() - self.t0:6.1f} sn] === {msg} ===")

    def check(self, name, ok, detail=""):
        self.checks.append((name, bool(ok), detail))
        self.log(f"  [{'TAMAM' if ok else 'HATA '}] {name}" + (f" — {detail}" if detail else ""))

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def sha256(path, chunk=8 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def table(df):
    return df.to_string()


# ---------------------------------------------------------------------------
# 1. Sütun denetimi (yalnızca EĞİTİM dosyası)
# ---------------------------------------------------------------------------
def audit_columns(train_path, names, threshold, rep):
    n_cols = len(names)
    missing = np.zeros(n_cols, dtype=np.int64)
    values = [set() for _ in range(n_cols)]          # her sütundan en fazla 2 farklı değer
    n_rows = 0
    mism = {"time_delta_displayed != time_delta": 0, "cap_len != len": 0,
            "ofdm != 1 - cck": 0, "type_subtype != type*16 + subtype": 0}

    reader = pd.read_csv(train_path, header=None, dtype=str, keep_default_na=False,
                         chunksize=250_000)
    for chunk in reader:
        if chunk.shape[1] != n_cols:
            raise ValueError(f"Beklenen {n_cols} sütun, dosyada {chunk.shape[1]} var.")
        n_rows += len(chunk)
        q = chunk.eq("?")
        missing += q.sum().to_numpy()
        for j in range(n_cols):
            if len(values[j]) < 2:
                u = chunk.iloc[:, j][~q.iloc[:, j]].unique()
                for v in u[:2]:
                    values[j].add(v)
        # tekrar sütunlarının gerçekten tekrar olduğunu doğrula
        c = chunk
        mism["time_delta_displayed != time_delta"] += int((c[5] != c[4]).sum())
        mism["cap_len != len"] += int((c[8] != c[7]).sum())
        ok = (c[49] != "?") & (c[50] != "?")
        mism["ofdm != 1 - cck"] += int((c[50][ok].astype(int) != 1 - c[49][ok].astype(int)).sum())
        ts = c[63].map(lambda x: int(x, 16))
        mism["type_subtype != type*16 + subtype"] += int((ts != c[65].astype(int) * 16 + c[66].astype(int)).sum())

    rows = []
    survivors = []
    for j in range(n_cols):
        no = j + 1
        miss = missing[j] / n_rows
        const = len(values[j]) <= 1
        if no == LABEL_COL[0]:
            decision, reason = "ETİKET", "sınıf etiketi"
        elif miss >= threshold:
            decision, reason = "SİLİNDİ", f">= %{threshold * 100:.0f} boş"
        elif const:
            decision, reason = "SİLİNDİ", "sabit (tek değer)"
        else:
            survivors.append(no)
            if no in DROPPED:
                decision, reason = "SİLİNDİ", DROPPED[no]
            elif no in [f[0] for f in FEATURES]:
                decision, reason = "KULLANILIYOR", ""
            else:
                decision, reason = "?", "listede yok"
        rows.append((no, names[j], round(100 * miss, 2), "evet" if const else "hayır", decision, reason))
    audit = pd.DataFrame(rows, columns=["no", "sütun", "boş_%", "sabit", "karar", "gerekçe"]).set_index("no")
    return audit, survivors, mism, n_rows


# ---------------------------------------------------------------------------
# 2–3. Okuma ve temizlik
# ---------------------------------------------------------------------------
def read_file(path, rep):
    cols = [TIME_COL[0]] + [f[0] for f in FEATURES] + [LABEL_COL[0]]
    short = ["time_epoch"] + [f[2] for f in FEATURES] + ["label"]
    df = pd.read_csv(path, header=None, usecols=[c - 1 for c in cols], dtype=str,
                     keep_default_na=False, na_values=["?"])
    df.columns = short           # usecols dosyadaki sırayı korur; cols zaten artan sırada
    assert cols == sorted(cols)

    out = pd.DataFrame(index=df.index)
    out["time_epoch"] = pd.to_numeric(df["time_epoch"], errors="raise")
    for no, wname, name, kind in FEATURES:
        s = df[name]
        uniq = s.dropna().unique()
        try:
            if kind == "categorical_hex":
                mapping = {u: int(u, 16) for u in uniq}
            else:
                mapping = {u: float(u) for u in uniq}
        except ValueError as e:
            raise ValueError(f"{wname} sütununda sayıya çevrilemeyen değer: {e}")
        out[name] = s.map(mapping).astype("float64")
    labels = df["label"]
    unknown = set(labels.unique()) - set(CLASSES)
    if unknown:
        raise ValueError(f"Bilinmeyen etiket(ler): {unknown}")
    out["label"] = labels.map({c: i for i, c in enumerate(CLASSES)}).astype("int8")
    return out


# ---------------------------------------------------------------------------
# 4. Bölme, segment, epizot
# ---------------------------------------------------------------------------
def block_split(n, n_blocks, val_fraction):
    """Eğitim dosyası için: split (0 = eğitim, 1 = doğrulama) ve segment numarası."""
    split = np.zeros(n, dtype=np.int8)
    segment = np.zeros(n, dtype=np.int32)
    starts = (np.arange(n_blocks + 1) * n) // n_blocks
    blocks = []
    for b in range(n_blocks):
        s, e = starts[b], starts[b + 1]
        cut = s + int(round((e - s) * (1 - val_fraction)))
        split[cut:e] = 1
        segment[s:cut] = 2 * b
        segment[cut:e] = 2 * b + 1
        blocks.append((b, s, cut, e))
    return split, segment, blocks


def episodes(time_epoch, y, gap_seconds):
    """Her saldırı sınıfında, aynı sınıftan iki çerçeve arasında gap_seconds'tan uzun ara
    varsa yeni epizot başlar. Normal çerçeveler -1."""
    ep = np.full(len(y), -1, dtype=np.int32)
    for c in range(1, len(CLASSES)):
        idx = np.flatnonzero(y == c)
        if len(idx) == 0:
            continue
        new = np.diff(time_epoch[idx]) > gap_seconds
        ep[idx] = np.concatenate([[0], np.cumsum(new)])
    return ep


def episode_table(time_epoch, y, ep, split=None):
    rows = []
    t0 = time_epoch[0]
    for c in range(1, len(CLASSES)):
        for e in np.unique(ep[y == c]):
            m = (y == c) & (ep == e)
            r = {"sınıf": CLASSES[c], "epizot": int(e),
                 "başlangıç_dk": round((time_epoch[m].min() - t0) / 60, 1),
                 "bitiş_dk": round((time_epoch[m].max() - t0) / 60, 1),
                 "çerçeve": int(m.sum())}
            if split is not None:
                r["eğitim"] = int((m & (split == 0)).sum())
                r["doğrulama"] = int((m & (split == 1)).sum())
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/preprocess.yaml")
    args = ap.parse_args()

    cfg_path = (PROJECT_ROOT / args.config) if not Path(args.config).is_absolute() else Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    P = {k: PROJECT_ROOT / v for k, v in cfg["paths"].items()}
    out_dir = P["out_dir"]

    rep = Report()
    rep.log("AWID-CLS-R ÖN İŞLEME RAPORU")
    rep.log(f"Tarih: {datetime.now():%Y-%m-%d %H:%M}")
    rep.log(f"Python {platform.python_version()}, pandas {pd.__version__}, numpy {np.__version__}")
    rep.log(f"Ayar dosyası: {cfg_path}")
    rep.log(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))

    # ---- girdi dosyaları -------------------------------------------------
    rep.step("0. Girdi dosyaları")
    names = [l.strip() for l in P["column_names"].read_text(encoding="utf-8").splitlines() if l.strip()]
    rep.check("Sütun adları dosyasında 155 ad var", len(names) == 155, f"{len(names)} ad")
    for no, wname, _, _ in FEATURES + [(*TIME_COL, None, None), (*LABEL_COL, None, None)]:
        if names[no - 1] != wname:
            rep.check(f"Sütun {no} adı", False, f"beklenen {wname}, dosyada {names[no - 1]}")
            raise SystemExit(1)
    rep.check("Kullanılan sütunların adları beklenenle aynı", True)
    hashes = {}
    for k in ["train_file", "test_file"]:
        hashes[k] = sha256(P[k])
        rep.log(f"  {k}: {P[k].name}  {P[k].stat().st_size:,} bayt  SHA-256 {hashes[k]}")

    # ---- 1. sütun denetimi ------------------------------------------------
    rep.step("1. Sütun denetimi (yalnızca eğitim dosyası)")
    thr = cfg["selection"]["missing_threshold"]
    audit, survivors, mism, n_audit = audit_columns(P["train_file"], names, thr, rep)
    rep.log(f"  Okunan satır: {n_audit:,}")
    n_missing = (audit["karar"].eq("SİLİNDİ") & audit["gerekçe"].str.startswith(">=")).sum()
    n_const = (audit["gerekçe"] == "sabit (tek değer)").sum()
    rep.log(f"  %{thr * 100:.0f}+ boş sütun: {n_missing}   sabit sütun: {n_const}   kalan: {len(survivors)}")
    expected = set(DROPPED) | {f[0] for f in FEATURES}
    rep.check("Kurallardan kalan sütunlar = 14 özellik + gerekçeli çıkarma listesi",
              set(survivors) == expected,
              f"fazla: {sorted(set(survivors) - expected)}, eksik: {sorted(expected - set(survivors))}")
    for k, v in mism.items():
        rep.check(f"Tekrar sütunu doğrulaması: {k}", v == 0, f"{v} uyumsuz satır")
    rep.log("\n  Tüm sütunlar:")
    with pd.option_context("display.max_rows", 200, "display.width", 200):
        rep.log(table(audit))

    # ---- 2–3. okuma ve temizlik ------------------------------------------
    rep.step("2. Okuma ve temizlik (satır silinmez)")
    raw = {}
    for part, key in [("train", "train_file"), ("test", "test_file")]:
        df = read_file(P[key], rep)
        n0 = len(df)
        sorted_ok = bool(np.all(np.diff(df["time_epoch"].to_numpy()) >= 0))
        if not sorted_ok:
            df = df.sort_values("time_epoch", kind="mergesort").reset_index(drop=True)
        rep.check(f"{part}: zaman sırasında", sorted_ok,
                  "dosya zaten sıralı" if sorted_ok else "kararlı sıralama uygulandı")
        counts = {c: int((df["label"] == i).sum()) for i, c in enumerate(CLASSES)}
        exp = cfg["expected_counts"][part]
        rep.check(f"{part}: satır ve sınıf sayıları Tablo 4 ile aynı", counts == exp,
                  f"{n0:,} satır, {counts}")
        nan = df[[f[2] for f in FEATURES]].isna().sum()
        rep.log(f"  {part}: boş değer sayıları (dönüşüm öncesi): " +
                ", ".join(f"{k}={v:,}" for k, v in nan.items() if v > 0))
        for _, wname, name, kind in FEATURES:
            if kind == "binary":
                vals = set(np.unique(df[name].dropna()))
                if not vals <= {0.0, 1.0}:
                    rep.check(f"{part}: {name} yalnızca 0/1", False, str(vals))
                    raise SystemExit(1)
        rep.check(f"{part}: ikili sütunlar yalnızca 0/1", True)
        raw[part] = df

    tr, te = raw["train"], raw["test"]
    rate = len(tr) / (tr["time_epoch"].iloc[-1] - tr["time_epoch"].iloc[0])
    rep.log(f"  Eğitim süresi: {(tr['time_epoch'].iloc[-1] - tr['time_epoch'].iloc[0]) / 60:.1f} dk, "
            f"test süresi: {(te['time_epoch'].iloc[-1] - te['time_epoch'].iloc[0]) / 60:.1f} dk, "
            f"ortalama {rate:.0f} çerçeve/sn (W=16 ≈ {16 / rate * 1000:.0f} ms)")

    # ---- 4. bölme ---------------------------------------------------------
    rep.step("3. Bölme: zaman bloklu tabakalı doğrulama, segment ve epizot")
    nb, vf = cfg["split"]["n_blocks"], cfg["split"]["val_fraction"]
    split_tr, seg_tr, blocks = block_split(len(tr), nb, vf)
    split_te = np.full(len(te), 2, dtype=np.int8)
    seg_te = np.zeros(len(te), dtype=np.int32)
    y_tr, y_te = tr["label"].to_numpy(), te["label"].to_numpy()

    summ = pd.DataFrame({
        "eğitim": [int(((y_tr == i) & (split_tr == 0)).sum()) for i in range(4)],
        "doğrulama": [int(((y_tr == i) & (split_tr == 1)).sum()) for i in range(4)],
        "test": [int((y_te == i).sum()) for i in range(4)],
    }, index=CLASSES)
    summ["doğrulama_%"] = (100 * summ["doğrulama"] / (summ["eğitim"] + summ["doğrulama"])).round(1)
    rep.log(table(summ))
    rep.check("Doğrulamada 4 sınıfın hepsi var", bool((summ["doğrulama"] > 0).all()),
              ", ".join(f"{c}={v:,}" for c, v in summ["doğrulama"].items()))
    blk = pd.DataFrame([{"blok": b, "eğitim_başı": s, "doğrulama_başı": c, "bitiş": e,
                         **{CLASSES[i]: int((y_tr[s:e] == i).sum()) for i in range(4)}}
                        for b, s, c, e in blocks])
    rep.log("\n  Bloklar:\n" + table(blk.set_index("blok")))

    # segment kontrolleri: her segment kesintisiz ve tek bir bölmeye ait
    seg_ok = True
    for sid in np.unique(seg_tr):
        idx = np.flatnonzero(seg_tr == sid)
        if idx[-1] - idx[0] + 1 != len(idx) or len(np.unique(split_tr[idx])) != 1:
            seg_ok = False
    rep.check("Her segment kesintisiz ve tek bir bölmeye ait", seg_ok, f"{len(np.unique(seg_tr))} eğitim-dosyası segmenti + 1 test segmenti")

    gap = cfg["episode"]["gap_seconds"]
    ep_tr = episodes(tr["time_epoch"].to_numpy(), y_tr, gap)
    ep_te = episodes(te["time_epoch"].to_numpy(), y_te, gap)
    rep.log(f"\n  Epizotlar (aynı sınıfta > {gap} sn ara = yeni epizot)")
    rep.log("  Eğitim dosyası:\n" + table(episode_table(tr["time_epoch"].to_numpy(), y_tr, ep_tr, split_tr)))
    rep.log("  Test dosyası:\n" + table(episode_table(te["time_epoch"].to_numpy(), y_te, ep_te)))

    # ---- 5. dönüşümler (yalnızca eğitim kısmından öğrenilir) ---------------
    rep.step("4. Dönüşümler (hepsi yalnızca eğitim kısmından öğrenilir)")
    fit = split_tr == 0
    meta_tf = {"impute": {}, "log1p": [], "scale": {}, "categories": {}}

    # eksik değer: dbm_antsignal → eğitim kısmının medyanı (0 dBm gerçek dışı ve kestirme olur);
    # diğerleri → 0 ("?" = alan bu çerçeve türünde yok)
    impute = {}
    for _, _, name, kind in FEATURES:
        if name == "dbm_antsignal":
            impute[name] = float(np.nanmedian(tr.loc[fit, name]))
        else:
            impute[name] = 0.0
    meta_tf["impute"] = impute
    rep.log("  Eksik değer doldurma: " + ", ".join(f"{k}={v}" for k, v in impute.items() if v != 0) +
            " (diğerleri 0)")

    cont_names = [f[2] for f in FEATURES if f[3] in ("continuous", "continuous_log")]
    bin_names = [f[2] for f in FEATURES if f[3] in ("binary", "binary_gt0")]
    gt0_names = [f[2] for f in FEATURES if f[3] == "binary_gt0"]
    meta_tf["binary_gt0"] = gt0_names
    cat_names = [f[2] for f in FEATURES if f[3] == "categorical_hex"]
    log_names = [f[2] for f in FEATURES if f[3] == "continuous_log"]
    meta_tf["log1p"] = log_names
    meta_tf["log_multiplier"] = LOG_MULTIPLIER

    # kategoriler yalnızca eğitim kısmından
    for name in cat_names:
        cats = sorted(int(v) for v in np.unique(tr.loc[fit, name].fillna(impute[name])))
        meta_tf["categories"][name] = cats

    def transform(df):
        d = df.copy()
        for _, _, name, _ in FEATURES:
            d[name] = d[name].fillna(impute[name])
        for name in gt0_names:
            d[name] = (d[name] > 0).astype("float64")
        for name in log_names:
            if (d[name] < 0).any():
                raise ValueError(f"{name} negatif değer içeriyor, log(1+x) uygulanamaz")
            d[name] = np.log1p(d[name] * LOG_MULTIPLIER.get(name, 1.0))
        return d

    tr_t, te_t = transform(tr), transform(te)

    # ölçekleme (yalnızca eğitim kısmı)
    for name in cont_names:
        m = float(tr_t.loc[fit, name].mean())
        s = float(tr_t.loc[fit, name].std(ddof=0))
        if s == 0:
            raise ValueError(f"{name}: eğitim kısmında sapma 0")
        meta_tf["scale"][name] = {"mean": m, "std": s}
    rep.log("  Ölçekleyici (eğitim kısmı): " +
            ", ".join(f"{k}: ort={v['mean']:.4f}, sapma={v['std']:.4f}" for k, v in meta_tf["scale"].items()))

    feature_names = list(cont_names) + list(bin_names)
    groups = {n: [i] for i, n in enumerate(feature_names)}
    for name in cat_names:
        start = len(feature_names)
        feature_names += [f"{name}={c:#04x}" for c in meta_tf["categories"][name]]
        groups[name] = list(range(start, len(feature_names)))

    def to_matrix(d, part):
        X = np.zeros((len(d), len(feature_names)), dtype=np.float32)
        for i, name in enumerate(cont_names):
            sc = meta_tf["scale"][name]
            X[:, i] = ((d[name].to_numpy() - sc["mean"]) / sc["std"]).astype(np.float32)
        for j, name in enumerate(bin_names):
            X[:, len(cont_names) + j] = d[name].to_numpy()
        for name in cat_names:
            vals = d[name].to_numpy().astype(np.int64)
            cats = meta_tf["categories"][name]
            for k, c in enumerate(cats):
                X[:, groups[name][k]] = (vals == c)
            unseen = ~np.isin(vals, cats)
            if unseen.any():
                u, cnt = np.unique(vals[unseen], return_counts=True)
                rep.log(f"  {part}: {name} içinde eğitimde görülmeyen kategori → tümü 0: " +
                        ", ".join(f"{a:#04x}={b:,}" for a, b in zip(u, cnt)))
        return X

    X_tr = to_matrix(tr_t, "eğitim dosyası (doğrulama dahil)")
    X_te = to_matrix(te_t, "test")
    rep.log(f"  Özellik sayısı (one-hot sonrası): {len(feature_names)}")
    rep.log("  Özellikler: " + ", ".join(feature_names))

    # sınıf ağırlıkları (eğitim kısmı): N / (K * n_c)
    n_c = np.array([int(((y_tr == i) & fit).sum()) for i in range(4)])
    cw = (fit.sum() / (4 * n_c)).tolist()
    rep.log("  Sınıf ağırlıkları (eğitim kısmı): " + ", ".join(f"{c}={w:.3f}" for c, w in zip(CLASSES, cw)))

    # ---- 6. kontroller ----------------------------------------------------
    rep.step("5. Sızıntı ve kalite kontrolleri")
    rep.check("Satır kaybı yok", len(X_tr) == len(tr) == n_audit and len(X_te) == len(te),
              f"eğitim {len(X_tr):,}, test {len(X_te):,}")
    rep.check("Özellik matrisinde NaN/sonsuz yok",
              bool(np.isfinite(X_tr).all() and np.isfinite(X_te).all()))
    forbidden = {"class", "label", "time_epoch"} | {names[n - 1] for n in DROPPED}
    leak = [f for f in feature_names if f.split("=")[0] in forbidden]
    rep.check("Girdide etiket, zaman veya çıkarılan sütun yok", len(leak) == 0, str(leak) if leak else "")
    ci = list(range(len(cont_names)))
    m_fit = X_tr[fit][:, ci].mean(0)
    s_fit = X_tr[fit][:, ci].std(0)
    rep.check("Ölçekleyici yalnızca eğitim kısmından (eğitim kısmında ort≈0, sapma≈1)",
              bool(np.all(np.abs(m_fit) < 1e-3) and np.all(np.abs(s_fit - 1) < 1e-3)))
    rep.log("  Bilgi: ölçeklenmiş sütunların ortalaması — doğrulama: " +
            ", ".join(f"{n}={v:.3f}" for n, v in zip(cont_names, X_tr[~fit][:, ci].mean(0))) +
            " | test: " + ", ".join(f"{n}={v:.3f}" for n, v in zip(cont_names, X_te[:, ci].mean(0))))
    rep.check("Eğitim kısmı ile doğrulama aynı segmentte değil",
              len(set(seg_tr[split_tr == 0]) & set(seg_tr[split_tr == 1])) == 0)

    # ---- 7. kayıt ---------------------------------------------------------
    rep.step("6. Kayıt")
    for part, X, y, sp, sg, ep, t in [("train", X_tr, y_tr, split_tr, seg_tr, ep_tr, tr["time_epoch"].to_numpy()),
                                      ("test", X_te, y_te, split_te, seg_te, ep_te, te["time_epoch"].to_numpy())]:
        d = out_dir / part
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "X.npy", X)
        np.save(d / "y.npy", y)
        np.save(d / "split.npy", sp)
        np.save(d / "segment.npy", sg)
        np.save(d / "episode.npy", ep)
        np.save(d / "time_epoch.npy", t)          # yalnızca analiz için; modele GİRMEZ
        rep.log(f"  {d}: X {X.shape}, y, split, segment, episode, time_epoch")

    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "classes": CLASSES,
        "split_codes": {"0": "eğitim", "1": "doğrulama", "2": "test"},
        "feature_names": feature_names,
        "feature_groups": groups,              # özgün özellik → X içindeki sütun numaraları (ablasyon için)
        "ablation": {"dbm_antsignal": groups["dbm_antsignal"]},
        "source_columns": {f[2]: {"file_col": f[0], "wireshark": f[1], "type": f[3]} for f in FEATURES},
        "dropped_columns": {str(k): {"name": names[k - 1], "reason": v} for k, v in DROPPED.items()},
        "transforms": meta_tf,
        "class_weights": cw,
        "train_class_counts": dict(zip(CLASSES, n_c.tolist())),
        "config": cfg,
        "input_sha256": hashes,
        "notes": "Pencereler diske yazılmaz; eğitim sırasında segment sınırını geçmeyecek şekilde kurulur.",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    rep.log(f"  {out_dir / 'meta.json'}")

    # ---- özet -------------------------------------------------------------
    failed = [c for c in rep.checks if not c[1]]
    rep.step("ÖZET")
    rep.log(f"  {len(rep.checks)} kontrolden {len(rep.checks) - len(failed)} tanesi TAMAM, {len(failed)} HATA")
    for name, _, detail in failed:
        rep.log(f"  HATA: {name} — {detail}")
    rep.save(P["report"])
    print(f"\nRapor: {P['report']}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

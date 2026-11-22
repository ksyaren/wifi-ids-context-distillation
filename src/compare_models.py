"""Modeller arası karşılaştırma şekilleri (makale için, İngilizce, IEEE tek/çift sütun).

Çalıştırma:
    python src/compare_models.py            # doğrulama sonuçları (test kullanılmaz)

Ne yapar:
  1. Aşağıdaki KAYIT listesindeki her (mimari, pencere, damıtma) için mevcut tüm seed'lerin doğrulama
     tahminlerinden ölçütleri hesaplar: seçim makro F1 (argmax ve doğrulamada seçilen tek P(Normal)
     çarpanıyla), ikili ROC-AUC/AP, saldırı altında yanlış alarm, normal deauth hataları.
     Seçim çerçeveleri = eğitim kısmında görülmeyen (sınıf, çerçeve türü) çiftleri hariç (train.py kuralı).
  2. results/karsilastirma/metrics_val.csv  (seed bazında) ve metrics_val_summary.csv (ortalama ± std)
  3. Şekiller (PNG + PDF): results/karsilastirma/figures/
       fig_accuracy_vs_params   başarı–parametre, bütçe çizgisi, 0,99 hedefi, Pareto sınırı
       fig_window_curve         pencere boyutuna göre başarı (mimari başına bir çizgi)
       fig_false_alarm_attack   saldırı sırasında normal trafikte yanlış alarm
       fig_distillation_effect  damıtmanın etkisi (argmax / eşik ayarlı / AP), üç mimari
Eksik deneyler (henüz eğitilmemiş) sessizce atlanır.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROJECT_ROOT  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score  # noqa: E402

RUNS = PROJECT_ROOT / "results" / "runs"
OUT = PROJECT_ROOT / "results" / "karsilastirma"
CACHE = OUT / "cache"   # seed başına ölçüt önbelleği
CACHE_VERSION = 1
BUDGET = 154_819          # Sadia ve ark. CNN parametre sayısı (hafif model bütçesi, ön kayıt)

# ---------------------------------------------------------------- kayıt: ad, aile, pencere, damıtma, klasör
KAYIT = [
    # tek çerçeve
    ("Tree (HGB)",            "Tree",        1,   False, "E01_agac/main"),
    ("CNN",                   "CNN",         1,   False, "E03_cnn_damitmasiz/ls01"),
    ("CNN + KD",              "CNN",         1,   True,  "E06_cnn_damitmali/E05b_T4_a09"),
    ("DNN",                   "DNN",         1,   False, "E08_dnn/tek_damitmasiz"),
    ("DNN + KD",              "DNN",         1,   True,  "E08_dnn/tek_E05b_T4_a09"),
    ("LSTM",                  "LSTM",        1,   False, "E10_LSTM_tekcerceve/LSTM_tekcerceve_damitmasiz"),
    ("LSTM + KD",             "LSTM",        1,   True,  "E10_LSTM_tekcerceve/LSTM_tekcerceve_damitmali_E05b_T4_a09"),
    # kısa geçmiş — TCN
    ("TCN W4",                "TCN",         4,   False, "E09a_TCN_pencere_izgarasi/TCN_pencere04_damitmasiz"),
    ("TCN W8",                "TCN",         8,   False, "E09a_TCN_pencere_izgarasi/TCN_pencere08_damitmasiz"),
    ("TCN W16",               "TCN",         16,  False, "E07_tcn16/damitmasiz"),
    ("TCN W16 + KD",          "TCN",         16,  True,  "E07_tcn16/E05b_T4_a09"),
    ("TCN W32",               "TCN",         32,  False, "E09a_TCN_pencere_izgarasi/TCN_pencere32_damitmasiz"),
    ("TCN W64",               "TCN",         64,  False, "E09a_TCN_pencere_izgarasi/TCN_pencere64_damitmasiz"),
    # kısa geçmiş — LSTM
    ("LSTM W4",               "LSTM",        4,   False, "E09b_LSTM_pencere_izgarasi/LSTM_pencere04_damitmasiz"),
    ("LSTM W16",              "LSTM",        16,  False, "E09b_LSTM_pencere_izgarasi/LSTM_pencere16_damitmasiz"),
    ("LSTM W64",              "LSTM",        64,  False, "E09b_LSTM_pencere_izgarasi/LSTM_pencere64_damitmasiz"),
    # kısa geçmiş — DNN
    ("DNN W4",                "DNN",         4,   False, "E09c_DNN_pencere_izgarasi/DNN_pencere04_damitmasiz"),
    ("DNN W8",                "DNN",         8,   False, "E09c_DNN_pencere_izgarasi/DNN_pencere08_damitmasiz"),
    ("DNN W16",               "DNN",         16,  False, "E08_dnn/w16_damitmasiz"),
    # bağlam modeli (Transformer, ~550k) — son ayarlar (ls 0, yeni seçim kuralı, 5 seed): E11 + E05b
    ("Transformer W16",       "Transformer", 16,  False, "E11_Transformer_pencere_kontrolu/Transformer_pencere16_ls0"),
    ("Transformer W64",       "Transformer", 64,  False, "E11_Transformer_pencere_kontrolu/Transformer_pencere64_ls0"),
    ("Transformer W128",      "Transformer", 128, False, "E05b_baglam_ls0/W128"),
    # keşif (E04: eski seçim kuralı, ls 0,1, 1–3 seed) — yalnızca tabloda; ön kayıt gereği şekillere girmez
    ("Transformer W4 (E04)",  "Transformer-E04", 4,  False, "E04_baglam/W004"),
    ("Transformer W8 (E04)",  "Transformer-E04", 8,  False, "E04_baglam/W008"),
    ("Transformer W16 (E04)", "Transformer-E04", 16, False, "E04_baglam/W016"),
    ("Transformer W32 (E04)", "Transformer-E04", 32, False, "E04_baglam/W032"),
    ("Transformer W64 (E04)", "Transformer-E04", 64, False, "E04_baglam/W064"),
]

# renkler: ana aileler doğrulanmış kategorik paletin ilk üç yuvası (tüm çiftler geçerli); referanslar nötr
INK, INK2, GRID = "#1a1a1a", "#5f5e5a", "#e6e5e1"
STYLE = {   # aile: (renk, işaret)
    "TCN":         ("#1a5fd8", "o"),
    "LSTM":        ("#f0601a", "s"),
    "DNN":         ("#0a9c6a", "^"),
    "CNN":         ("#5f5e5a", "D"),
    "Transformer": ("#1a1a1a", "*"),
    "Tree":        ("#9a988f", "P"),
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.size": 3, "ytick.major.size": 3, "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
W1, W2 = 3.5, 7.16   # IEEE tek / çift sütun (inç)


# ---------------------------------------------------------------- doğrulama verisi
def _val_context():
    proc = PROJECT_ROOT / "data" / "processed"
    meta = json.loads((proc / "meta.json").read_text(encoding="utf-8"))
    cols = meta["feature_groups"]["type_subtype"]
    cats = np.array(meta["transforms"]["categories"]["type_subtype"])
    X = np.load(proc / "train" / "X.npy", mmap_mode="r")
    y = np.load(proc / "train" / "y.npy"); sp = np.load(proc / "train" / "split.npy")
    ts = cats[np.asarray(X[:, cols]).argmax(1)].astype(np.int64)
    pair = y.astype(np.int64) * 1000 + ts
    sel_full = np.isin(pair, np.unique(pair[sp == 0]))
    return {"y": y, "ts": ts, "sel": sel_full}


def _metrics(p, y, ts, sel, t):
    p = p.astype(np.float64)
    pred = p.argmax(1); n = y == 0; att = y > 0
    b = np.floor(t).astype(np.int64); ub, inv = np.unique(b, return_inverse=True)
    hb = np.zeros(len(ub), bool); hb[inv[att]] = True; under = hb[inv]
    ks = np.linspace(-3, 5, 81); f = []
    for k in ks:
        q = p.copy(); q[:, 0] *= np.exp(k); f.append(f1_score(y[sel], q[sel].argmax(1), average="macro"))
    return {
        "sel_f1": f1_score(y[sel], pred[sel], average="macro"),
        "sel_f1_cal": max(f),
        "macro_f1_all": f1_score(y, pred, average="macro"),
        "auc_attack": roc_auc_score(att[sel], 1 - p[sel, 0]),
        "ap_attack": average_precision_score(att[sel], 1 - p[sel, 0]),
        "far_under_attack": (pred[n & under] > 0).mean(),
        "far_calm": (pred[n & ~under] > 0).mean(),
        "deauth_fa": int((pred[n & (ts == 0x0C)] > 0).sum()),
        "missed_attacks": int(((pred == 0) & att & sel).sum()),
    }


def collect():
    ctx = None   # doğrulama bağlamı yalnızca önbellekte olmayan bir eğitim varsa yüklenir
    rows = []
    for name, fam, W, kd, rel in KAYIT:
        d = RUNS / rel
        seeds = sorted(s for s in d.glob("seed*") if (s / "summary.json").exists() and not s.name.endswith("_deneme"))
        for s in seeds:
            summ = json.loads((s / "summary.json").read_text(encoding="utf-8"))
            pf = s / "preds" / "val_best.npy"
            # önbellek: ölçütler tahmin dosyası değişmedikçe yeniden hesaplanmaz (uzun süren tekrarları kısaltır)
            ck = CACHE / (rel.replace("/", "__") + f"__{s.name}.json")
            key = f"{pf.stat().st_size}_{int(pf.stat().st_mtime)}_{CACHE_VERSION}"
            m = None
            if ck.exists():
                c = json.loads(ck.read_text(encoding="utf-8"))
                m = c["metrics"] if c.get("key") == key else None
            if m is None:
                if ctx is None:
                    ctx = _val_context()
                vm = np.load(s / "val_meta.npz")
                idx = vm["idx"]
                m = _metrics(np.load(pf), ctx["y"][idx], ctx["ts"][idx], ctx["sel"][idx], vm["time_epoch"])
                m = {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in m.items()}
                ck.parent.mkdir(parents=True, exist_ok=True)
                ck.write_text(json.dumps({"key": key, "metrics": m}, indent=1), encoding="utf-8")
            rows.append({"model": name, "family": fam, "window": W, "kd": kd, "folder": rel, "seed": s.name,
                         "params": summ.get("n_params") or "", **m})
        print(f"  {name:20s} {len(seeds)} seed")
    return rows


def summarize(rows):
    out = []
    keys = ["sel_f1", "sel_f1_cal", "macro_f1_all", "auc_attack", "ap_attack", "far_under_attack", "far_calm",
            "deauth_fa", "missed_attacks"]
    for name, fam, W, kd, rel in KAYIT:
        r = [x for x in rows if x["model"] == name]
        if not r:
            continue
        o = {"model": name, "family": fam, "window": W, "kd": kd, "n_seeds": len(r), "params": r[0]["params"]}
        for k in keys:
            a = np.array([x[k] for x in r], float)
            o[k] = a.mean(); o[k + "_std"] = a.std(ddof=1) if len(a) > 1 else 0.0
        out.append(o)
    return out


def _save(fig, name):
    d = OUT / "figures"; d.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"{name}.{ext}")
    plt.close(fig)


# ---------------------------------------------------------------- şekiller
def selected_windows(S):
    """Ön kayıtlı pencere kuralı (kural 2): her mimari için, 5 seed ortalama seçim F1'i en iyi pencereyle
    farkı ikisinin seed std'lerinin büyüğünden küçük olan EN KÜÇÜK pencere. Yalnızca damıtmasız, W > 1."""
    out = {}
    for fam in ("TCN", "LSTM", "DNN", "Transformer"):
        F = sorted([s for s in S if s["family"] == fam and not s["kd"] and s["window"] > 1], key=lambda s: s["window"])
        if not F:
            continue
        best = max(F, key=lambda s: s["sel_f1"])
        ok = [s for s in F if best["sel_f1"] - s["sel_f1"] < max(s["sel_f1_std"], best["sel_f1_std"])]
        out[fam] = ok[0]["window"]
    return out


def fig_accuracy_vs_params(S):
    sel = selected_windows(S)
    fig, ax = plt.subplots(figsize=(W2, 3.6))
    pts = [s for s in S if not s["kd"] and s["params"] != "" and s["family"] in STYLE and s["family"] != "Tree"]
    tree = [s for s in S if s["family"] == "Tree"]
    if tree:   # ağaç modelinin parametre sayısı sinir ağlarıyla karşılaştırılamaz → yatay referans çizgisi
        ax.axhline(tree[0]["sel_f1"], color=STYLE["Tree"][0], lw=1.0, ls=(0, (6, 2)), zorder=1)
        ax.text(9e5, tree[0]["sel_f1"] + 0.0008, f"Tree (HGB), single frame: {tree[0]['sel_f1']:.3f}", fontsize=6.5,
                color=INK2, ha="right", va="bottom")
    # seçilen pencere etiketlerinin konumu (üst üste binmesin diye elle)
    OFF = {"TCN": (-7, 7, "right"), "DNN": (-7, -8, "right"), "LSTM": (7, -12, "left")}
    for fam, (c, mk) in STYLE.items():
        F = [s for s in pts if s["family"] == fam]
        if fam == "Tree" or not F:
            continue
        ms = 7 if mk != "*" else 11
        if fam == "Transformer":   # hepsi 5 seed, aynı ayarlar; aynı boyutta olduklarından etiketler dikey kaydırılır
            for i, t in enumerate(sorted(F, key=lambda s: s["window"])):
                ax.errorbar(t["params"], t["sel_f1"], yerr=t["sel_f1_std"], fmt=mk, ms=ms - 2, color=c, mec="white",
                            mew=0.8, elinewidth=0.9, capsize=0, label=fam if i == 0 else None, zorder=4)
                ax.annotate(f"W{t['window']}", (t["params"], t["sel_f1"]), xytext=(8, (-6, 0, 6)[i % 3]),
                            textcoords="offset points", fontsize=6.5, color=INK2, va="center")
            continue
        labelled = False
        for s in F:
            is_main = s["window"] == 1 or s["window"] == sel.get(fam)
            if not is_main:   # aynı mimarinin diğer pencereleri: içi boş, etiketsiz (ayrıntı pencere eğrisinde)
                ax.plot(s["params"], s["sel_f1"], mk, ms=ms - 2.5, mfc="white", mec=c, mew=0.9, alpha=0.8, zorder=3)
                continue
            ax.errorbar(s["params"], s["sel_f1"], yerr=s["sel_f1_std"], fmt=mk, ms=ms, color=c, mec="white", mew=0.8,
                        elinewidth=0.9, capsize=0, label=None if labelled else fam, zorder=4)
            labelled = True
            if s["window"] == 1:
                ax.annotate("W1", (s["params"], s["sel_f1"]), xytext=(6, 5), textcoords="offset points", fontsize=6.5,
                            color=INK2, va="center")
            else:
                dx, dy, ha = OFF.get(fam, (6, 5, "left"))
                ax.annotate(f"{fam} W{s['window']}", (s["params"], s["sel_f1"]), xytext=(dx, dy), textcoords="offset points",
                            fontsize=6.5, color=c, ha=ha, va="center", fontweight="bold")
    # Pareto sınırı (daha az parametre ve daha yüksek başarı)
    P = sorted(pts, key=lambda s: (s["params"], -s["sel_f1"])); front = []; best = -1
    for s in P:
        if s["sel_f1"] > best:
            front.append(s); best = s["sel_f1"]
    if len(front) > 1:
        fx = [front[0]["params"]]; fy = [front[0]["sel_f1"]]
        for a, b in zip(front, front[1:]):
            fx += [b["params"], b["params"]]; fy += [a["sel_f1"], b["sel_f1"]]
        ax.plot(fx, fy, color=INK2, lw=0.9, ls=(0, (1, 1.5)), zorder=2, label="Pareto front")
    ax.axvline(BUDGET, color=INK2, lw=0.8, ls="--", zorder=1)
    ax.text(BUDGET * 1.04, 0.9995, "Lightweight budget\n(base-paper CNN size)", fontsize=6.5, color=INK2, va="top")
    ax.axhline(0.99, color=INK2, lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.text(1.2e4, 0.9905, "Target 0.99", fontsize=6.5, color=INK2, va="bottom")
    ax.text(0.02, 0.03, "Filled: single frame (W1) and the window chosen by the pre-registered rule; hollow: other windows",
            transform=ax.transAxes, fontsize=6.2, color=INK2, ha="left", va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(1.0e4, 9e5); ax.set_ylim(0.945, 1.0)
    ax.set_xlabel("Model parameters (log scale)")
    ax.set_ylabel("Validation macro-F1 (selection frames)")
    ax.set_title("Detection performance vs. model size (mean ± std over 5 seeds)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=7, handletextpad=0.3, columnspacing=1.2)
    _save(fig, "fig_accuracy_vs_params")


def fig_window_curve(S):
    sel = selected_windows(S)
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    for fam in ("TCN", "LSTM", "DNN", "Transformer"):
        c, mk = STYLE[fam]
        F = sorted([s for s in S if s["family"] == fam and not s["kd"] and s["window"] > 1], key=lambda s: s["window"])
        base = {"TCN": "CNN", "LSTM": "LSTM", "DNN": "DNN"}.get(fam)
        b1 = [s for s in S if s["family"] == base and s["window"] == 1 and not s["kd"]] if base else []
        if not F:
            continue
        x = [s["window"] for s in F]; y = [s["sel_f1"] for s in F]; e = [s["sel_f1_std"] for s in F]
        if fam == "Transformer":
            ax.errorbar(x, y, yerr=e, fmt=mk + "--", color=c, ms=7, lw=1.2, mec="white", mew=0.6, elinewidth=0.8,
                        capsize=0, label="Transformer (~540k)", zorder=3)
            continue
        ax.errorbar(x, y, yerr=e, fmt=mk + "-", color=c, ms=5, lw=1.5, mec="white", mew=0.6,
                    elinewidth=0.8, capsize=0, label=fam, zorder=3)
        if fam in sel and fam != "Transformer":   # ön kayıtlı kuralla seçilen pencere: halka
            s = [s for s in F if s["window"] == sel[fam]][0]
            ax.plot(s["window"], s["sel_f1"], "o", ms=10, mfc="none", mec=c, mew=1.1, zorder=4)
        if b1:
            ax.plot([1, x[0]], [b1[0]["sel_f1"], y[0]], color=c, lw=1.0, ls=(0, (1, 1.5)), zorder=2)
            ax.plot([1], [b1[0]["sel_f1"]], mk, color=c, ms=5, mec="white", mew=0.6, zorder=3)
    ax.plot([], [], "o", ms=8, mfc="none", mec=INK2, mew=1.1, label="Selected window")
    ax.set_xscale("log", base=2); ax.set_xticks([1, 4, 8, 16, 32, 64, 128]); ax.set_xticklabels(["1", "4", "8", "16", "32", "64", "128"])
    ax.set_xlabel("Window (frames; 1 = single frame)")
    ax.set_ylabel("Validation macro-F1 (selection)")
    ax.set_ylim(0.945, 1.0)
    ax.set_title("How much frame history is needed?", loc="left")
    ax.legend(loc="lower right", fontsize=6.3)
    _save(fig, "fig_window_curve")


def fig_false_alarm(S):
    sel = selected_windows(S)   # tek çerçeve + her mimarinin seçilen penceresi + W128 bağlam modeli
    pick = [s for s in S if not s["kd"] and (s["window"] == 1 or sel.get(s["family"]) == s["window"]
                                             or s["model"] == "Transformer W128")]
    pick = sorted(pick, key=lambda s: s["far_under_attack"])
    fig, ax = plt.subplots(figsize=(W1, 0.25 * len(pick) + 0.7))
    y = np.arange(len(pick))
    for i, s in enumerate(pick):
        c, _ = STYLE[s["family"]]
        ax.barh(i, 100 * s["far_under_attack"], xerr=100 * s["far_under_attack_std"], color=c, height=0.62,
                edgecolor="white", linewidth=1, error_kw={"elinewidth": 0.8, "ecolor": INK2})
        ax.text(100 * (s["far_under_attack"] + s["far_under_attack_std"]) + 0.04, i, f"{100 * s['far_under_attack']:.2f}%",
                va="center", fontsize=6.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([s["model"] for s in pick])
    ax.set_xlabel("False alarms on normal frames during attacks (%)")
    ax.set_title("False alarms while an attack is ongoing", loc="left")
    ax.grid(axis="y", visible=False)
    _save(fig, "fig_false_alarm_attack")


def fig_distillation(S, rows):
    pairs = [("CNN", "CNN + KD"), ("DNN", "DNN + KD"), ("LSTM", "LSTM + KD"), ("TCN W16", "TCN W16 + KD")]
    metr = [("sel_f1", "Macro-F1 (argmax)"), ("sel_f1_cal", "Macro-F1 (tuned threshold)"), ("ap_attack", "AP (attack vs normal)")]
    avail = [(a, b) for a, b in pairs if any(r["model"] == a for r in rows) and any(r["model"] == b for r in rows)]
    if not avail:
        return
    fig, axes = plt.subplots(1, len(metr), figsize=(W2, 0.42 * len(avail) + 0.9), sharey=True)
    for ax, (k, lab) in zip(axes, metr):
        for i, (a, b) in enumerate(avail):
            A = np.array([r[k] for r in rows if r["model"] == a]); B = np.array([r[k] for r in rows if r["model"] == b])
            d = 100 * (B.mean() - A.mean()); se = 100 * np.sqrt(A.var(ddof=1) / len(A) + B.var(ddof=1) / len(B))
            c = STYLE[a.split()[0]][0]
            ax.errorbar(d, i, xerr=1.96 * se, fmt="o", color=c, ms=6, mec="white", mew=0.8, elinewidth=1.0, capsize=0)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(lab, loc="left"); ax.set_xlabel("Distilled − not distilled (points)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(avail))); axes[0].set_yticklabels([a for a, _ in avail]); axes[0].invert_yaxis()
    fig.suptitle("Effect of distillation (mean difference × 100, 95% CI over seeds)", x=0.01, y=1.04, ha="left", fontsize=8.5)
    _save(fig, "fig_distillation_effect")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Ölçütler hesaplanıyor (doğrulama):")
    rows = collect()
    S = summarize(rows)
    with open(OUT / "metrics_val.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(OUT / "metrics_val_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(S[0].keys())); w.writeheader(); w.writerows(S)
    fig_accuracy_vs_params(S); fig_window_curve(S); fig_false_alarm(S); fig_distillation(S, rows)
    print(f"Kaydedildi: {OUT / 'figures'}")


if __name__ == "__main__":
    main()

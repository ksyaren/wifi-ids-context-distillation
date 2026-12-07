"""E13 — görülmemiş saldırı epizotlarında değerlendirme (eğitim dosyası içinde; test dosyasına dokunmaz).

Her katlamada (A, B) dışarıda tutulan epizot grupları + çevresindeki normal trafik (kod 3) üzerinde, o katlamanın
modelleri (5 seed) değerlendirilir. Ağaç modeli kaydedilmediği için burada katlamanın eğitim kısmıyla run_tree.py
ile aynı kuralla eğitilir (ağaç sayısı katlamanın doğrulama kısmında, makro F1'e göre, 10'arlı adımlarla).

Çalıştırma (Colab'den E13 klasörü indirildikten sonra, bilgisayarda):
    python src/evaluate_heldout_episodes.py
Çıktı: results/E13_gorulmemis_epizot/
    preds/<varyant>/seedK.npy            dışarıda tutulan çerçevelerde olasılıklar (git'e girmez)
    heldout_metrics_by_run.csv           model × katlama × seed
    heldout_metrics_by_seed.csv          model × seed (iki katlamanın ortalaması — hipotez testinin birimi)
    heldout_hypotheses.json / .md        ön kayıtlı karşılaştırmalar (Welch), doğrulama → görülmemiş epizot farkı
Ön kayıt: docs/test_preregistration.md, bölüm 8.
"""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, PROJECT_ROOT, load_config, now, set_seed, write_json  # noqa: E402
from data import ProcessedData  # noqa: E402
from evaluate_test import _holm, _write_csv, metrics, predict_nn  # noqa: E402
from metrics import frame_metrics  # noqa: E402

OUT = PROJECT_ROOT / "results" / "E13_gorulmemis_epizot"
RUNS = PROJECT_ROOT / "results" / "runs" / "E13_gorulmemis_epizot"
FOLDS = ("A", "B")
SEEDS = (0, 1, 2, 3, 4)
# (ad, varyant öneki; None = ağaç)
MODELS = [("Tree (HGB)", None), ("CNN", "CNN_tekcerceve"), ("TCN W8", "TCN_pencere08"),
          ("DNN", "DNN_tekcerceve"), ("DNN W4", "DNN_pencere04"), ("LSTM", "LSTM_tekcerceve"), ("LSTM W64", "LSTM_pencere64")]
PRIMARY = "sel_macro_f1"
HYP = [  # ön kayıt bölüm 8
    ("H5a", "Unseen episodes: short history vs single frame (TCN/CNN)", "TCN W8", "CNN", "A>B", PRIMARY),
    ("H5b", "Unseen episodes: short history vs single frame (DNN)", "DNN W4", "DNN", "A>B", PRIMARY),
    ("H5c", "Unseen episodes: short history vs single frame (LSTM)", "LSTM W64", "LSTM", "A>B", PRIMARY),
    ("H6a", "Unseen episodes: false alarms under attack (TCN/CNN)", "TCN W8", "CNN", "A<B", "far_under_attack"),
    ("H6b", "Unseen episodes: false alarms under attack (DNN)", "DNN W4", "DNN", "A<B", "far_under_attack"),
    ("H6c", "Unseen episodes: false alarms under attack (LSTM)", "LSTM W64", "LSTM", "A<B", "far_under_attack"),
    ("H5d", "Unseen episodes: best lightweight windowed model vs tree", "TCN W8", "Tree (HGB)", "A>B", PRIMARY),
]
EXCLUSION_FLAG = 0.10


class FoldContext:
    """evaluate_test.metrics() ile aynı arayüz: dışarıda tutulan çerçeveler (kod 3)."""

    def __init__(self, fold, device):
        cfg = load_config(PROJECT_ROOT / "configs" / f"E13_CNN_tekcerceve_katlama{fold}.yaml")
        sp = np.load(PROJECT_ROOT / cfg["data"]["split_override"])
        self.data = ProcessedData("data/processed", "train", device=device)
        self.data.split = sp
        d = self.data
        self.idx = np.flatnonzero(sp == 3)
        meta = d.meta
        cols = meta["feature_groups"]["type_subtype"]
        cats = np.array(meta["transforms"]["categories"]["type_subtype"])
        ts = cats[d.X[:, torch.as_tensor(cols, device=d.X.device)].argmax(1).cpu().numpy()].astype(np.int64)
        seen = np.unique((d.y * 1000 + ts)[sp == 0])         # bu katlamanın EĞİTİM kısmında görülen çiftler
        self.y, self.ts = d.y[self.idx], ts[self.idx]
        self.sel = np.isin(self.y * 1000 + self.ts, seen)
        self.time, self.segment, self.episode = d.time_epoch[self.idx], d.segment[self.idx], d.episode[self.idx]
        self.split = sp


def tree_predict(ctx, seed):
    """run_tree.py ile aynı kural, katlamanın eğitim/doğrulama kısmıyla."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.utils.class_weight import compute_sample_weight
    M = load_config(PROJECT_ROOT / "configs" / "E01_agac.yaml")["model"]
    X = ctx.data.X.cpu().numpy(); y = ctx.data.y; sp = ctx.split
    fit, val = sp == 0, sp == 1
    sw = compute_sample_weight("balanced", y[fit])

    def make(n):
        return HistGradientBoostingClassifier(max_iter=n, learning_rate=M.get("learning_rate", 0.1),
                                              max_leaf_nodes=M.get("max_leaf_nodes", 31), l2_regularization=M.get("l2", 1.0),
                                              early_stopping=False, random_state=seed)
    set_seed(seed)
    m = make(M.get("max_iter", 200)); m.fit(X[fit], y[fit], sample_weight=sw)
    every = M.get("eval_every", 10); best, best_f = None, -1
    for it, pv in enumerate(m.staged_predict_proba(X[val]), start=1):
        if it % every == 0 or it == m.n_iter_:
            f = frame_metrics(y[val], pv)["macro_f1"]
            if f > best_f:
                best, best_f = it, f
    if best < m.n_iter_:
        set_seed(seed); m = make(best); m.fit(X[fit], y[fit], sample_weight=sw)
    return m.predict_proba(X[ctx.idx]).astype(np.float16), {"best_iter": best, "val_macro_f1": best_f}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for fold in FOLDS:
        ctx = FoldContext(fold, device)
        share = {c: float((~ctx.sel[ctx.y == i]).mean()) for i, c in enumerate(CLASSES) if (ctx.y == i).any()}
        print(f"\nKatlama {fold}: dışarıda tutulan {len(ctx.idx):,} çerçeve; eğitimde görülmeyen biçim payı: " +
              ", ".join(f"{c} %{100 * v:.1f}" for c, v in share.items()))
        for name, var in MODELS:
            for s in SEEDS:
                f = OUT / "preds" / (var or "Tree") / f"katlama{fold}" / f"seed{s}.npy"
                t0 = time.time(); extra = {}
                if f.exists():
                    p = np.load(f)
                elif var is None:
                    p, extra = tree_predict(ctx, s)
                else:
                    rd = RUNS / f"{var}_katlama{fold}" / f"seed{s}"
                    if not (rd / "summary.json").exists():
                        print(f"  EKSİK: {rd}"); continue
                    p = predict_nn(rd, ctx, device)
                f.parent.mkdir(parents=True, exist_ok=True); np.save(f, p)
                m = metrics(ctx, p, 0.0)
                val_sel = None
                if var is not None:
                    summ = json.loads((RUNS / f"{var}_katlama{fold}" / f"seed{s}" / "summary.json").read_text(encoding="utf-8"))
                    val_sel = summ["selection"]["val_selection"]["macro_f1"]
                rows.append({"model": name, "fold": fold, "seed": s, "val_sel_macro_f1_same_episodes": val_sel,
                             **{k: v for k, v in m.items() if not k.endswith("_calibrated") and k != "threshold_k"},
                             **{f"excluded_share_{c}": v for c, v in share.items()}, **extra})
                print(f"  {name:11s} seed {s}: seçim F1 {m['sel_macro_f1']:.4f} | tüm çerçeveler {m['macro_f1_all']:.4f} | "
                      f"saldırı altında YA %{100 * m['far_under_attack']:.2f} ({time.time() - t0:.0f} s)")
        del ctx
        if device.type == "cuda":
            torch.cuda.empty_cache()
    _write_csv(OUT / "heldout_metrics_by_run.csv", rows)

    # seed başına iki katlamanın ortalaması (hipotez testinin birimi)
    keys = list(dict.fromkeys(k for r in rows for k, v in r.items()
                              if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "seed"))
    per_seed = []
    for name, _ in MODELS:
        for s in SEEDS:
            r = [x for x in rows if x["model"] == name and x["seed"] == s]
            if len(r) == len(FOLDS):
                per_seed.append({"model": name, "seed": s, **{k: float(np.mean([x[k] for x in r]))
                                                              for k in keys if all(x.get(k) is not None for x in r)}})
    _write_csv(OUT / "heldout_metrics_by_seed.csv", per_seed)

    from scipy import stats
    g = lambda m, c: np.array([x[c] for x in per_seed if x["model"] == m and c in x], float)  # noqa: E731
    excl = {fold: {c: rows[[i for i, x in enumerate(rows) if x["fold"] == fold][0]][f"excluded_share_{c}"]
                   for c in CLASSES if f"excluded_share_{c}" in rows[0]} for fold in FOLDS}
    flagged = any(v > EXCLUSION_FLAG for d in excl.values() for v in d.values())
    res = {"created": now(), "primary_metric": PRIMARY, "unit": "per seed, mean of folds A and B",
           "excluded_share_by_fold": excl, "exclusion_safeguard_active": flagged, "hypotheses": [], "generalisation_gap": []}
    for hid, desc, A, B, direction, metric in HYP:
        a, b = g(A, metric), g(B, metric)
        if len(a) < 2 or len(b) < 2:
            continue
        d = a.mean() - b.mean(); p = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
        ok = (d > 0 if direction == "A>B" else d < 0) and p < 0.05
        alt = g(A, "macro_f1_all").mean() - g(B, "macro_f1_all").mean() if metric == PRIMARY else None
        same_all = "n/a" if alt is None else ("yes" if (alt > 0) == (direction == "A>B") else "no")
        res["hypotheses"].append({"id": hid, "description": desc, "A": A, "B": B, "metric": metric, "expected": direction,
                                  "mean_A": a.mean(), "std_A": a.std(ddof=1), "mean_B": b.mean(), "std_B": b.std(ddof=1),
                                  "diff": d, "p_welch": p, "supported": bool(ok), "also_on_all_frames": same_all,
                                  "supported_final": bool(ok and (not flagged or metric != PRIMARY or same_all == "yes"))})
    for h, ph in zip(res["hypotheses"], _holm([h["p_welch"] if np.isfinite(h["p_welch"]) else 1.0 for h in res["hypotheses"]])):
        h["p_holm"] = ph
    for name, var in MODELS:
        v = g(name, "val_sel_macro_f1_same_episodes"); t = g(name, PRIMARY)
        if len(t):
            res["generalisation_gap"].append({"model": name, "validation_same_episodes": float(v.mean()) if len(v) else None,
                                              "unseen_episodes": float(t.mean()), "unseen_std": float(t.std(ddof=1)),
                                              "drop": float(v.mean() - t.mean()) if len(v) else None})
    write_json(OUT / "heldout_hypotheses.json", res)
    L = ["# E13 — unseen attack episodes (generated)", "", f"Primary metric `{PRIMARY}`; unit = seed (mean of folds A, B); Welch t-test.", "",
         "| ID | Comparison | A | B | Diff | p (Welch) | p (Holm) | Same sign on all frames | Supported |", "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {h['id']} | {h['description']} | {h['mean_A']:.4f} ± {h['std_A']:.4f} | {h['mean_B']:.4f} ± {h['std_B']:.4f} | "
          f"{h['diff']:+.4f} | {h['p_welch']:.3g} | {h['p_holm']:.3g} | {h['also_on_all_frames']} | {'yes' if h['supported_final'] else 'no'} |"
          for h in res["hypotheses"]]
    L += ["", "Excluded share (unseen class/subtype pairs) by fold: " + "; ".join(
        f"{f}: " + ", ".join(f"{c} {100 * v:.1f}%" for c, v in d.items()) for f, d in excl.items()) +
        (" — **safeguard active**." if flagged else " — safeguard not triggered."), "",
        "## Same-episode validation → unseen episodes", "", "| Model | Validation (same episodes) | Unseen episodes | Drop |", "|---|---|---|---|"]
    L += [f"| {x['model']} | {x['validation_same_episodes']:.4f} | {x['unseen_episodes']:.4f} ± {x['unseen_std']:.4f} | {x['drop']:+.4f} |"
          if x["validation_same_episodes"] is not None else f"| {x['model']} | – | {x['unseen_episodes']:.4f} | – |"
          for x in res["generalisation_gap"]]
    (OUT / "heldout_hypotheses.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n" + "\n".join(L))


if __name__ == "__main__":
    main()

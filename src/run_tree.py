"""E01: ağaç modeli (HistGradientBoosting) referansı. Tek çerçeve, damıtmasız.

Çalıştırma:
    python src/run_tree.py --config configs/E01_agac.yaml --seeds 0 1 2 3 4

Sinir ağlarıyla aynı klasör yapısını ve aynı raporu üretir (epoch eğrileri hariç).
Test setine dokunmaz.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CLASSES, PROJECT_ROOT, append_registry, code_fingerprints, env_info, load_config,  # noqa: E402
                    now, set_seed, sha256_file, write_json)
from metrics import frame_metrics, slice_metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--max_rows", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    proc = PROJECT_ROOT / cfg["data"]["proc_dir"]
    import json
    meta = json.loads((proc / "meta.json").read_text(encoding="utf-8"))
    A = {k: np.load(proc / "train" / f"{k}.npy") for k in ["X", "y", "split", "segment", "episode", "time_epoch"]}
    if args.max_rows:
        A = {k: v[: args.max_rows] for k, v in A.items()}
    fit, val = A["split"] == 0, A["split"] == 1
    idx_va = np.flatnonzero(val)
    Xtr, ytr, Xva, yva = A["X"][fit], A["y"][fit], A["X"][val], A["y"][val]
    sw = compute_sample_weight("balanced", ytr)

    for seed in args.seeds:
        set_seed(seed)
        out = PROJECT_ROOT / "results" / "runs" / f"{cfg['exp_id']}_{cfg['name']}" / cfg.get("variant", "main") / f"seed{seed}"
        if args.max_rows:
            out = out.parent / f"{out.name}_deneme"
        (out / "preds").mkdir(parents=True, exist_ok=True)
        (out / "plots").mkdir(exist_ok=True)
        t0 = time.time()
        M = cfg["model"]

        def make(n_iter):
            return HistGradientBoostingClassifier(max_iter=n_iter, learning_rate=M.get("learning_rate", 0.1),
                                                  max_leaf_nodes=M.get("max_leaf_nodes", 31),
                                                  l2_regularization=M.get("l2", 1.0), early_stopping=False,
                                                  random_state=seed)
        # Ağaç sayısı, sinir ağlarındaki erken durdurma gibi DOĞRULAMA makro F1'e göre seçilir
        # (her 'eval_every' ağaçta bir ölçülür). Ardından seçilen sayıyla yeniden eğitilir (aynı seed → aynı ağaçlar).
        m = make(M.get("max_iter", 200))
        m.fit(Xtr, ytr, sample_weight=sw)
        every = M.get("eval_every", 10)
        curve = []
        for it, pv in enumerate(m.staged_predict_proba(Xva), start=1):
            if it % every == 0 or it == m.n_iter_:
                curve.append({"iteration": it, "val_macro_f1": frame_metrics(yva, pv)["macro_f1"]})
        best_it = max(curve, key=lambda r: r["val_macro_f1"])["iteration"]
        _write(out / "iterations.csv", curve)
        if best_it < m.n_iter_:
            m = make(best_it)
            m.fit(Xtr, ytr, sample_weight=sw)
        prob = m.predict_proba(Xva).astype(np.float32)
        mv = frame_metrics(yva, prob)
        np.save(out / "preds" / "val_best.npy", prob.astype(np.float16))
        np.savez(out / "val_meta.npz", idx=idx_va, y=yva, segment=A["segment"][val], episode=A["episode"][val],
                 time_epoch=A["time_epoch"][val])
        sl = slice_metrics(yva, prob.argmax(1), A["segment"][val], A["episode"][val], A["time_epoch"][val])
        _write(out / "slices.csv", sl)
        rng = np.random.default_rng(seed)
        imp = []
        for g, cols in meta["feature_groups"].items():
            Xp = Xva.copy()
            Xp[:, cols] = Xva[rng.permutation(len(Xva))][:, cols]
            mp = frame_metrics(yva, m.predict_proba(Xp))
            r = {"feature": g, "macro_f1_drop": mv["macro_f1"] - mp["macro_f1"]}
            r.update({f"{c}_f1_drop": mv[f"{c}_f1"] - mp[f"{c}_f1"] for c in CLASSES})
            imp.append(r)
        _write(out / "importance.csv", sorted(imp, key=lambda r: -r["macro_f1_drop"]))
        sub = np.random.default_rng(12345).choice(len(Xtr), size=min(200_000, len(Xtr)), replace=False)
        mtr = frame_metrics(ytr[sub], m.predict_proba(Xtr[sub]))
        t1 = time.perf_counter(); m.predict_proba(Xva[:20000]); us = (time.perf_counter() - t1) / 20000 * 1e6
        write_json(out / "config_used.json", {"config": cfg, "seed": seed, "config_file": args.config, "started": now(),
                                              "env": env_info(), "code_sha256": code_fingerprints(),
                                              "meta_sha256": sha256_file(proc / "meta.json"), "input_sha256": meta["input_sha256"],
                                              "n_train": int(fit.sum()), "n_val": int(val.sum()), "max_rows_debug": args.max_rows})
        summ = {"exp_id": cfg["exp_id"], "name": cfg["name"], "variant": cfg.get("variant", "main"), "seed": seed,
                "finished": now(), "total_minutes": (time.time() - t0) / 60, "best_epoch": best_it,
                "epochs_run": M.get("max_iter", 200),
                "n_params": int(sum(p.get_n_leaf_nodes() for est in m._predictors for p in est)),
                "model_size_kb": None, "inference": {"us_per_frame_batch20000": us, "device": "cpu"},
                "val": mv, "trainsub_at_best": {k: v for k, v in mtr.items() if k != "confusion"},
                "slices_detected": {c: f"{sum(r['detected'] for r in sl if r['class'] == c)}/{sum(1 for r in sl if r['class'] == c)}"
                                    for c in CLASSES[1:]}, "last_frame_only_ablation": None, "debug_max_rows": args.max_rows}
        write_json(out / "summary.json", summ)
        if not args.max_rows:
            append_registry({"exp_id": cfg["exp_id"], "name": cfg["name"], "variant": cfg.get("variant", "main"), "seed": seed,
                             "date": now(), "model": "hgb", "best_epoch": best_it, "epochs_run": M.get("max_iter", 200),
                             "val_macro_f1": round(mv["macro_f1"], 4), **{f"val_{c}_f1": round(mv[f"{c}_f1"], 4) for c in CLASSES},
                             "val_normal_far": round(mv["normal_far"], 5), "val_binary_far": round(mv["binary_far"], 5),
                             "trainsub_macro_f1": round(mtr["macro_f1"], 4), "n_params": summ["n_params"],
                             "minutes": round(summ["total_minutes"], 1), "folder": str(out.relative_to(PROJECT_ROOT))})
        print(f"seed {seed}: en iyi ağaç sayısı {best_it} | doğrulama makro F1 {mv['macro_f1']:.4f} | " +
              " ".join(f"{c[:5]}={mv[f'{c}_f1']:.3f}" for c in CLASSES) + f" | {summ['total_minutes']:.1f} dk")
        try:
            from plots import make_report
            make_report(out)
        except Exception as e:
            print(f"UYARI: rapor üretilemedi ({e})")


def _write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()

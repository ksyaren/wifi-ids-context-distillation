"""Tek seferlik test değerlendirmesi (ön kayda bağlı) ve öncesindeki doğrulama provası.

Kullanım (proje klasöründe, bilgisayarda):
    1) python src/evaluate_test.py --rehearsal     PROVA: aynı kod yolu DOĞRULAMA verisinde çalışır; her model ve
                                                    seed'in tahminleri eğitimde kaydedilen val_best.npy ile
                                                    karşılaştırılır. Test dosyası OKUNMAZ.
    2) python src/evaluate_test.py --test          TEST: yalnızca prova geçtiyse, kod/ön kayıt/eşik dosyası git'te
                                                    commit edilmiş ve değişmemişse çalışır. Bir kez çalışır; yarıda
                                                    kalırsa aynı komut kaldığı yerden sürer (kod değişmemişse).
    3) python src/evaluate_test.py --summarize     Kayıtlı test tahminlerinden tabloları ve ön kayıtlı hipotez
                                                    testlerini yeniden üretir (çıkarım yapmaz).
    Kod denemesi: --max_rows 20000 (sonuçlar *_deneme klasörüne, kilit yok).

Ön kayıt: docs/test_preregistration.md. Eşikler: results/karsilastirma/threshold_calibration.json (dondurulmuş).
Çıktı: results/final_test/
    TEST_LOCK.json                  ne zaman, hangi kod/ön kayıt/eşik dosyasıyla çalıştığı (git commit dahil)
    rehearsal_report.json           prova sonucu (seed başına uyum)
    preds/<klasör>/seedK.npy        test olasılıkları (float16; git'e girmez)
    test_metrics_by_seed.csv        seed başına bütün ölçütler
    test_metrics_summary.csv        model başına ortalama ± std
    test_hypotheses.json / .md      ön kayıtlı karşılaştırmalar (Welch), doğrulama → test farkı
"""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, PROJECT_ROOT, code_fingerprints, env_info, load_config, now, sha256_file, write_json  # noqa: E402
from compare_models import KAYIT  # noqa: E402
from data import ProcessedData, batch_iterator  # noqa: E402
from metrics import frame_metrics, slice_metrics  # noqa: E402
from models import build_model  # noqa: E402

RUNS = PROJECT_ROOT / "results" / "runs"
PREREG = PROJECT_ROOT / "docs" / "test_preregistration.md"
CALIB = PROJECT_ROOT / "results" / "karsilastirma" / "threshold_calibration.json"
CTX_TYPES = ("context", "tcn", "dnn_win", "lstm_win")
DBM_COLS = [3]   # meta.json → feature_groups["dbm_antsignal"]; aşağıda meta ile doğrulanır
# Kilitte izlenen dosyalar: bunlardan biri provadan sonra değişirse test çalışmaz
LOCKED_CODE = ["evaluate_test.py", "models.py", "data.py", "metrics.py", "common.py", "run_tree.py"]
# compare_models.py yalnızca model listesi (KAYIT) için kullanılır; dosyanın kendisi değil, listenin özeti kilitlenir
# (testten önce şekil kodunda yapılan değişiklik provayı geçersiz kılmasın diye).
# İşlenmiş test dosyalarının beklenen SHA-256 özetleri (14 Kasım ön işleme; ön kayıtta da yazılı)
EXPECTED_TEST_SHA256 = {
    "X.npy": "0489dae47fd9e9a13610fdf15c04525c0e28b400ac27ccaac98fb0a505139a3b",
    "y.npy": "8581fba40ccaa0f965ff36764cea9cbb68741c17a058dd0be2900198045ad2e2",
    "segment.npy": "7b86fd54b851c55dd24f4e9c868eca6a7cb70be782a52cae2063386b596e2961",
    "episode.npy": "debc6c2aaa0c18c68c61a3ced4ac6cb835847071aaba40ad47a0da6165c05682",
    "time_epoch.npy": "cb16c951acdac8eb357f122c02856711a47e2fe3448db1bc1266618320ef672e",
}
BOOT_BLOCK_S, BOOT_N, BOOT_SEED = 10.0, 2000, 0   # blok bootstrap: 10 sn'lik bloklar, 2000 yeniden örnekleme
EXCLUSION_FLAG = 0.10   # bir sınıfın test çerçevelerinin > %10'u seçim dışında kalırsa sonuç tüm çerçevelerde de tutmalı
REHEARSAL_MIN_AGREEMENT = 0.9995     # argmax uyumu (AMP/ekran kartı farkı küçük sapma yapabilir)
REHEARSAL_MAX_F1_DIFF = 0.0005       # doğrulama seçim F1 farkı

# ------------------------------------------------------------------ ön kayıtlı model listesi
MODELS = [(name, fam, W, kd, rel) for name, fam, W, kd, rel in KAYIT if not fam.endswith("-E04")]

# ön kayıtlı karşılaştırmalar: (kimlik, açıklama, A, B, beklenen yön "A>B" ya da "A<B", ölçüt)
H_PRIMARY_METRIC = "sel_macro_f1"
HYPOTHESES = [
    ("H1a", "Short history vs single frame (TCN/CNN)", "TCN W8", "CNN", "A>B", H_PRIMARY_METRIC),
    ("H1b", "Short history vs single frame (DNN)", "DNN W4", "DNN", "A>B", H_PRIMARY_METRIC),
    ("H1c", "Short history vs single frame (LSTM)", "LSTM W64", "LSTM", "A>B", H_PRIMARY_METRIC),
    ("H2a", "False alarms under attack, windowed vs single frame (TCN/CNN)", "TCN W8", "CNN", "A<B", "far_under_attack"),
    ("H2b", "False alarms under attack, windowed vs single frame (DNN)", "DNN W4", "DNN", "A<B", "far_under_attack"),
    ("H2c", "False alarms under attack, windowed vs single frame (LSTM)", "LSTM W64", "LSTM", "A<B", "far_under_attack"),
    ("H3a", "Longer history in the large model (Transformer W128 vs W16)", "Transformer W128", "Transformer W16", "A>B", H_PRIMARY_METRIC),
    ("H3b", "Capacity at equal window (Transformer W16 vs TCN W16)", "Transformer W16", "TCN W16", "A>B", H_PRIMARY_METRIC),
    ("H4a", "Best lightweight windowed model vs tree reference", "TCN W8", "Tree (HGB)", "A>B", H_PRIMARY_METRIC),
]
KD_PAIRS = [("CNN + KD", "CNN"), ("DNN + KD", "DNN"), ("LSTM + KD", "LSTM"), ("TCN W16 + KD", "TCN W16")]
KD_METRICS = [H_PRIMARY_METRIC, "sel_macro_f1_calibrated", "ap_attack_sel", "auc_attack_sel"]
LIGHTWEIGHT = ["TCN W8", "DNN W4", "LSTM W64"]      # ön kayıtlı kuralla seçilen pencereler (keşif sıralaması)


# ------------------------------------------------------------------ yardımcılar
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_hashes():
    h = {f: sha(PROJECT_ROOT / "src" / f) for f in LOCKED_CODE}
    h["model_list"] = hashlib.sha256(json.dumps(MODELS, ensure_ascii=False).encode()).hexdigest()
    return h


def git(*a):
    try:
        r = subprocess.run(["git", *a], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=30)
        return r.returncode, r.stdout.strip()
    except Exception as e:      # git yoksa
        return 1, str(e)


def seeds_of(rel):
    return sorted(s for s in (RUNS / rel).glob("seed*") if (s / "summary.json").exists() and not s.name.endswith("_deneme"))


class Context:
    """Bir veri kısmı (doğrulama ya da test) için etiketler, çerçeve türleri, seçim maskesi ve zaman."""

    def __init__(self, part, device, max_rows=None):
        self.part = part
        self.data = ProcessedData("data/processed", "train" if part == "val" else "test", device=device, max_rows=max_rows)
        d = self.data
        self.idx = d.indices(1) if part == "val" else np.arange(d.n)
        meta = d.meta
        cols = meta["feature_groups"]["type_subtype"]
        cats = np.array(meta["transforms"]["categories"]["type_subtype"])
        ts = cats[d.X[:, torch.as_tensor(cols, device=d.X.device)].argmax(1).cpu().numpy()].astype(np.int64)
        # eğitim kısmında görülen (sınıf, çerçeve türü) çiftleri — her zaman EĞİTİM dosyasının eğitim kısmından
        tr = np.load(PROJECT_ROOT / "data" / "processed" / "train" / "y.npy").astype(np.int64)
        trs = np.load(PROJECT_ROOT / "data" / "processed" / "train" / "split.npy")
        Xtr = np.load(PROJECT_ROOT / "data" / "processed" / "train" / "X.npy", mmap_mode="r")
        if max_rows:
            tr, trs, Xtr = tr[:max_rows], trs[:max_rows], Xtr[:max_rows]
        ts_tr = cats[np.asarray(Xtr[:, cols]).argmax(1)].astype(np.int64)
        seen_pairs = np.unique((tr * 1000 + ts_tr)[trs == 0])
        self.y = d.y[self.idx]
        self.ts = ts[self.idx]
        self.sel = np.isin(self.y * 1000 + self.ts, seen_pairs)
        self.time = d.time_epoch[self.idx]
        self.segment = d.segment[self.idx]
        self.episode = d.episode[self.idx]
        self.unseen_pairs = sorted({(CLASSES[int(c)], hex(int(t))) for c, t in zip(self.y[~self.sel], self.ts[~self.sel])})


# ------------------------------------------------------------------ çıkarım
class signal_strength_removed:
    """Ön kayıtlı dayanıklılık analizi (ikincil): sinyal gücü sütunu (dbm_antsignal) bütün test çerçevelerinde
    eğitim ortalamasına (standartlaştırılmış uzayda 0) sabitlenir; model yeniden eğitilmez. Modelin bu
    ortama/cihaza özgü özelliğe ne kadar dayandığını ölçer (veri planındaki kestirme riski)."""

    def __init__(self, ctx):
        self.ctx = ctx

    def __enter__(self):
        d = self.ctx.data
        assert d.meta["feature_groups"].get("dbm_antsignal", DBM_COLS) == DBM_COLS, "dbm sütunu beklenen yerde değil"
        self.orig = d.X
        X = d.X.clone(); X[:, DBM_COLS] = 0.0
        d.X = X

    def __exit__(self, *a):
        self.ctx.data.X = self.orig


@torch.no_grad()
def predict_nn(run_dir, ctx, device):
    cfg = json.loads((run_dir / "config_used.json").read_text(encoding="utf-8"))["config"]
    data = ctx.data
    model = build_model(cfg, data.n_features).to(device)
    model.load_state_dict(torch.load(run_dir / "checkpoints" / "best.pt", map_location=device))
    model.eval()
    is_ctx = cfg["model"]["type"] in CTX_TYPES
    W = cfg["model"].get("window", 1)
    T = cfg["train"]
    bs = max(128, int(T.get("eval_batch_tokens", 131072)) // W) if is_ctx else 8192   # train.py ile aynı
    use_amp = bool(T.get("amp", True)) and device.type == "cuda"                      # train.py ile aynı
    outs = []
    for b in batch_iterator(ctx.idx, bs, shuffle=False, device=device):
        inp = data.windows(b, W) if is_ctx else (data.frames(b),)
        with torch.autocast(device.type, enabled=use_amp):
            outs.append(model(*inp).float())
    prob = torch.softmax(torch.cat(outs), 1).cpu().numpy()
    del model
    return prob.astype(np.float16)


def predict_tree(run_dir, ctx_val, ctx_out):
    """Ağaç modeli kaydedilmemişti: run_tree.py ile birebir aynı ayar ve seed'le yeniden eğitilir
    (HistGradientBoosting, alt örnekleme yok → aynı seed aynı ağaçları verir). Doğrulama tahminlerinin
    kayıtlı val_best.npy ile uyumu her seferinde kontrol edilir."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.utils.class_weight import compute_sample_weight
    from common import set_seed
    cu = json.loads((run_dir / "config_used.json").read_text(encoding="utf-8"))
    cfg, seed = cu["config"], int(cu["seed"])
    summ = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    M = cfg["model"]
    d = ctx_val.data
    X = d.X.cpu().numpy()
    fit = d.split == 0
    Xtr, ytr = X[fit], d.y[fit]
    set_seed(seed)
    m = HistGradientBoostingClassifier(max_iter=int(summ["best_epoch"]), learning_rate=M.get("learning_rate", 0.1),
                                       max_leaf_nodes=M.get("max_leaf_nodes", 31), l2_regularization=M.get("l2", 1.0),
                                       early_stopping=False, random_state=seed)
    m.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
    pv = m.predict_proba(X[ctx_val.idx]).astype(np.float16)
    if ctx_out is ctx_val:
        return pv, pv, None
    Xo = ctx_out.data.X.cpu().numpy()[ctx_out.idx]
    po = m.predict_proba(Xo).astype(np.float16)
    Xo = Xo.copy(); Xo[:, DBM_COLS] = 0.0
    return pv, po, m.predict_proba(Xo).astype(np.float16)


def agreement(run_dir, prob_val, ctx_val):
    ref = np.load(run_dir / "preds" / "val_best.npy")
    vm = np.load(run_dir / "val_meta.npz")
    assert np.array_equal(vm["idx"], ctx_val.idx), "doğrulama çerçeve sırası eğitimdekiyle aynı değil"
    a = float((ref.argmax(1) == prob_val.argmax(1)).mean())
    f_ref = frame_metrics(ctx_val.y[ctx_val.sel], ref[ctx_val.sel].astype(np.float32))["macro_f1"]
    f_new = frame_metrics(ctx_val.y[ctx_val.sel], prob_val[ctx_val.sel].astype(np.float32))["macro_f1"]
    return {"argmax_agreement": a, "sel_f1_saved": f_ref, "sel_f1_now": f_new,
            "max_abs_prob_diff": float(np.abs(ref.astype(np.float32) - prob_val.astype(np.float32)).max()),
            "passed": bool(a >= REHEARSAL_MIN_AGREEMENT and abs(f_ref - f_new) <= REHEARSAL_MAX_F1_DIFF)}


# ------------------------------------------------------------------ ölçütler
def _bin_auc_ap(y_att, score):
    from sklearn.metrics import average_precision_score, roc_auc_score
    return float(roc_auc_score(y_att, score)), float(average_precision_score(y_att, score))


def _det_at_far(y_att, score, far):
    s_norm = np.sort(score[~y_att])
    thr = s_norm[min(len(s_norm) - 1, int(np.ceil((1 - far) * len(s_norm))))]
    return float((score[y_att] > thr).mean())


def metrics(ctx, prob, k):
    p = prob.astype(np.float32)
    y, sel = ctx.y, ctx.sel
    pc = p.astype(np.float64).copy(); pc[:, 0] *= np.exp(k)
    pred = p.argmax(1)
    m_all = frame_metrics(y, p)
    m_sel = frame_metrics(y[sel], p[sel])
    score = 1 - p[:, 0]; att = y > 0; n = ~att
    b = np.floor(ctx.time).astype(np.int64); ub, inv = np.unique(b, return_inverse=True)
    hb = np.zeros(len(ub), bool); hb[inv[att]] = True; under = hb[inv]
    auc_s, ap_s = _bin_auc_ap(att[sel], score[sel])
    auc_a, ap_a = _bin_auc_ap(att, score)
    sl = slice_metrics(y, pred, ctx.segment, ctx.episode, ctx.time)
    out = {
        "macro_f1_all": m_all["macro_f1"], "sel_macro_f1": m_sel["macro_f1"],
        "macro_f1_all_calibrated": frame_metrics(y, pc)["macro_f1"],
        "sel_macro_f1_calibrated": frame_metrics(y[sel], pc[sel])["macro_f1"],
        "accuracy_all": m_all["accuracy"],
        "binary_detection_rate": m_all["binary_detection_rate"], "binary_far": m_all["binary_far"],
        "auc_attack_sel": auc_s, "ap_attack_sel": ap_s, "auc_attack_all": auc_a, "ap_attack_all": ap_a,
        "det_at_1pct_far": _det_at_far(att, score, 0.01), "det_at_01pct_far": _det_at_far(att, score, 0.001),
        "far_under_attack": float((pred[n & under] > 0).mean()) if (n & under).any() else float("nan"),
        "far_calm": float((pred[n & ~under] > 0).mean()) if (n & ~under).any() else float("nan"),
        "deauth_false_alarms": int((pred[n & (ctx.ts == 0x0C)] > 0).sum()),
        "missed_attacks_sel": int(((pred == 0) & att & sel).sum()),
        "unseen_form_frames": int((~sel).sum()),
        "unseen_form_flagged_as_attack": float((pred[~sel] > 0).mean()) if (~sel).any() else float("nan"),
        "threshold_k": k,
    }
    for c in CLASSES:
        for q in ("precision", "recall", "f1"):
            out[f"all_{c}_{q}"] = m_all[f"{c}_{q}"]
            out[f"sel_{c}_{q}"] = m_sel[f"{c}_{q}"]
    for c in CLASSES[1:]:
        r = [s for s in sl if s["class"] == c]
        out[f"episodes_{c}_detected"] = f"{sum(s['detected'] for s in r)}/{len(r)}"
        dl = [s["delay_ms"] for s in r if s["delay_ms"] is not None]
        out[f"episodes_{c}_median_delay_ms"] = float(np.median(dl)) if dl else float("nan")
    out["confusion_all"] = json.dumps(m_all["confusion"])
    return out


# ------------------------------------------------------------------ özet ve hipotezler
NUM_SKIP = {"model", "family", "window", "kd", "folder", "seed", "params", "threshold_k", "confusion_all"}


def summarize(rows, out_dir):
    _write_csv(out_dir / "test_metrics_by_seed.csv", rows)
    summ = []
    for name, fam, W, kd, rel in MODELS:
        r = [x for x in rows if x["model"] == name]
        if not r:
            continue
        o = {"model": name, "family": fam, "window": W, "kd": kd, "n_seeds": len(r), "params": r[0]["params"]}
        for key, v in r[0].items():
            if key in NUM_SKIP or isinstance(v, str):
                continue
            a = np.array([x[key] for x in r], float)
            o[key] = float(np.mean(a)); o[key + "_std"] = float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
        summ.append(o)
    _write_csv(out_dir / "test_metrics_summary.csv", summ)
    return summ


def _holm(ps):
    """Holm–Bonferroni düzeltilmiş p değerleri (aynı sırada)."""
    ps = np.asarray(ps, float); m = len(ps); order = np.argsort(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj.tolist()


def _block_stats(ctx, prob, metric):
    """Her 10 sn'lik blok için toplanabilir sayımlar: seçim çerçevelerinde 4×4 karışıklık ya da
    saldırı altındaki normal çerçeve sayısı ve bunlardaki yanlış alarm."""
    blk = np.floor((ctx.time - ctx.time.min()) / BOOT_BLOCK_S).astype(np.int64)
    nb = int(blk.max()) + 1
    pred = prob.astype(np.float32).argmax(1)
    if metric == "sel_macro_f1":
        m = ctx.sel
        return np.bincount(blk[m] * 16 + ctx.y[m] * 4 + pred[m], minlength=nb * 16).reshape(nb, 16).astype(np.float64)
    att = ctx.y > 0; n = ~att
    b = np.floor(ctx.time).astype(np.int64); ub, inv = np.unique(b, return_inverse=True)
    hb = np.zeros(len(ub), bool); hb[inv[att]] = True; under = hb[inv] & n
    return np.stack([np.bincount(blk[under], minlength=nb), np.bincount(blk[under & (pred > 0)], minlength=nb)], 1).astype(np.float64)


def _metric_from(counts, metric):
    """counts: (R, nb_features) — her yeniden örnekleme için toplanmış sayımlar."""
    if metric == "sel_macro_f1":
        cm = counts.reshape(-1, 4, 4); tp = np.diagonal(cm, axis1=1, axis2=2)
        fp = cm.sum(1) - tp; fn = cm.sum(2) - tp; d = 2 * tp + fp + fn
        return np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), 0.0).mean(1)
    return counts[:, 1] / np.maximum(counts[:, 0], 1)


def bootstrap_hypotheses(ctx, preds):
    """Ön kayıtlı ikincil belirsizlik ölçüsü: test verisinin örneklem belirsizliği (seed'ler arası değil).
    Zaman blokları (10 sn) yerine koyarak yeniden örneklenir; her örneklemde her modelin 5 seed'inin ölçütü
    hesaplanıp ortalanır, A − B farkının %95 yüzdelik aralığı verilir."""
    rng = np.random.default_rng(BOOT_SEED)
    nb = int(np.floor((ctx.time.max() - ctx.time.min()) / BOOT_BLOCK_S)) + 1
    W = rng.multinomial(nb, np.full(nb, 1.0 / nb), size=BOOT_N).astype(np.float64)   # (R, nb) blok tekrar sayıları
    out = {}
    for hid, desc, A, B, direction, metric in HYPOTHESES:
        if A not in preds or B not in preds:
            continue
        def model_dist(name):
            vals = []
            for p in preds[name]:
                st = _block_stats(ctx, p, metric)                 # (nb, k)
                vals.append(_metric_from(W @ st, metric))         # (R,)
            return np.mean(vals, 0)
        d = model_dist(A) - model_dist(B)
        lo, hi = np.percentile(d, [2.5, 97.5])
        out[hid] = {"ci95_low": float(lo), "ci95_high": float(hi),
                    "share_in_expected_direction": float(np.mean(d > 0) if direction == "A>B" else np.mean(d < 0)),
                    "block_seconds": BOOT_BLOCK_S, "resamples": BOOT_N}
    return out


def hypotheses(rows, out_dir, val_rows=None, ctx=None, preds=None):
    from scipy import stats
    g = lambda m, c: np.array([x[c] for x in rows if x["model"] == m], float)  # noqa: E731
    res = {"created": now(), "primary_metric": H_PRIMARY_METRIC, "alpha": 0.05,
           "rule": "supported if mean difference has the expected sign AND Welch two-sided p < 0.05 (5 seeds per model); "
                   "if more than 10% of any class lies outside the selection rule, a primary-metric hypothesis also needs the "
                   "same sign on all frames ('supported_final'). Holm-adjusted p and a 10-s block-bootstrap 95% CI of the "
                   "difference (test-sampling uncertainty) are reported alongside; they do not change the decision.",
           "hypotheses": [], "distillation": [], "lightweight_ranking": [], "val_to_test": []}
    for hid, desc, A, B, direction, metric in HYPOTHESES:
        a, b = g(A, metric), g(B, metric)
        if len(a) < 2 or len(b) < 2:
            continue
        d = a.mean() - b.mean(); p = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
        ok = (d > 0 if direction == "A>B" else d < 0) and p < 0.05
        res["hypotheses"].append({"id": hid, "description": desc, "A": A, "B": B, "metric": metric, "expected": direction,
                                  "mean_A": a.mean(), "std_A": a.std(ddof=1), "mean_B": b.mean(), "std_B": b.std(ddof=1),
                                  "diff": d, "p_welch": p, "supported": bool(ok),
                                  "also_on_all_frames": _also(g, A, B, direction, metric)})
    # Holm düzeltmesi (9 hipotezin hepsi bir aile) — bilgi amaçlı; karar kuralı ön kayıttaki gibi
    for h, ph in zip(res["hypotheses"], _holm([h["p_welch"] for h in res["hypotheses"]])):
        h["p_holm"] = ph
    # dışlama güvencesi: bir sınıfın > %10'u seçim dışındaysa, seçim çerçevelerindeki sonuç tüm çerçevelerde de tutmalı
    if ctx is not None:
        share = {c: float((~ctx.sel[ctx.y == i]).mean()) for i, c in enumerate(CLASSES) if (ctx.y == i).any()}
        res["excluded_share_by_class"] = share
        flagged = any(v > EXCLUSION_FLAG for v in share.values())
        res["exclusion_safeguard_active"] = flagged
        for h in res["hypotheses"]:
            h["supported_final"] = bool(h["supported"] and (not flagged or h["metric"] != H_PRIMARY_METRIC
                                                             or h["also_on_all_frames"] == "yes"))
    if ctx is not None and preds:
        B = bootstrap_hypotheses(ctx, preds)
        for h in res["hypotheses"]:
            h.update({f"boot_{k}": v for k, v in B.get(h["id"], {}).items()})
    for A, B in KD_PAIRS:
        for metric in KD_METRICS:
            a, b = g(A, metric), g(B, metric)
            if len(a) < 2 or len(b) < 2:
                continue
            res["distillation"].append({"with_kd": A, "without": B, "metric": metric, "diff": a.mean() - b.mean(),
                                        "p_welch": float(stats.ttest_ind(a, b, equal_var=False).pvalue)})
    for m in LIGHTWEIGHT:
        a = g(m, H_PRIMARY_METRIC)
        if len(a):
            res["lightweight_ranking"].append({"model": m, "mean": a.mean(), "std": a.std(ddof=1) if len(a) > 1 else 0.0})
    for name, *_ in MODELS:
        a, b = g(name, H_PRIMARY_METRIC), g(name, "nosignal_sel_macro_f1") if any("nosignal_sel_macro_f1" in x for x in rows) else []
        if len(a) and len(b):
            res.setdefault("signal_strength_removed", []).append({
                "model": name, "test": a.mean(), "test_no_signal": b.mean(), "drop": a.mean() - b.mean(),
                "impersonation_f1": g(name, "sel_impersonation_f1").mean(),
                "impersonation_f1_no_signal": g(name, "nosignal_sel_impersonation_f1").mean()})
    if val_rows:
        for name, *_ in MODELS:
            t = g(name, H_PRIMARY_METRIC)
            v = np.array([x["sel_f1"] for x in val_rows if x["model"] == name], float)
            if len(t) and len(v):
                res["val_to_test"].append({"model": name, "val": v.mean(), "test": t.mean(), "drop": v.mean() - t.mean(),
                                           "flag_drop_over_0.02": bool(v.mean() - t.mean() > 0.02)})
    write_json(out_dir / "test_hypotheses.json", res)
    lines = ["# Pre-registered test comparisons (generated)", "", f"Primary metric: `{H_PRIMARY_METRIC}` (mean ± std over 5 seeds, Welch t-test)", "",
             "| ID | Comparison | A | B | Diff (A−B) | p (Welch) | p (Holm) | Block-bootstrap 95% CI | Same sign on all frames | Supported |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for h in res["hypotheses"]:
        ci = f"[{h['boot_ci95_low']:+.4f}, {h['boot_ci95_high']:+.4f}]" if "boot_ci95_low" in h else "–"
        sup = h.get("supported_final", h["supported"])
        lines.append(f"| {h['id']} | {h['description']} | {h['mean_A']:.4f} ± {h['std_A']:.4f} | {h['mean_B']:.4f} ± {h['std_B']:.4f} | "
                     f"{h['diff']:+.4f} | {h['p_welch']:.3g} | {h.get('p_holm', float('nan')):.3g} | {ci} | {h['also_on_all_frames']} | "
                     f"{'yes' if sup else 'no'} |")
    if "excluded_share_by_class" in res:
        lines += ["", "Share of test frames outside the selection rule (unseen class/frame-subtype pairs): " +
                  ", ".join(f"{c} {100 * v:.1f}%" for c, v in res["excluded_share_by_class"].items()) +
                  (" — **safeguard active** (>10% for a class): a primary-metric hypothesis counts as supported only if the "
                   "sign also holds on all frames." if res["exclusion_safeguard_active"] else " — safeguard not triggered.")]
    lines += ["", "## Distillation (secondary)", "", "| With KD | Without | Metric | Diff | p |", "|---|---|---|---|---|"]
    lines += [f"| {x['with_kd']} | {x['without']} | {x['metric']} | {x['diff']:+.5f} | {x['p_welch']:.3g} |" for x in res["distillation"]]
    lines += ["", "## Validation → test (primary metric)", "", "| Model | Validation | Test | Drop | > 0.02 |", "|---|---|---|---|---|"]
    lines += [f"| {x['model']} | {x['val']:.4f} | {x['test']:.4f} | {x['drop']:+.4f} | {'FLAG' if x['flag_drop_over_0.02'] else ''} |"
              for x in res["val_to_test"]]
    lines += ["", "## Signal strength removed (secondary robustness; no retraining)", "",
              "| Model | Test | Without signal strength | Drop | Impersonation F1 | Without signal strength |", "|---|---|---|---|---|---|"]
    lines += [f"| {x['model']} | {x['test']:.4f} | {x['test_no_signal']:.4f} | {x['drop']:+.4f} | {x['impersonation_f1']:.4f} | "
              f"{x['impersonation_f1_no_signal']:.4f} |" for x in res.get("signal_strength_removed", [])]
    (out_dir / "test_hypotheses.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return res


def _also(g, A, B, direction, metric):
    alt = {"sel_macro_f1": "macro_f1_all"}.get(metric)
    if not alt:
        return "n/a"
    d = g(A, alt).mean() - g(B, alt).mean()
    return "yes" if (d > 0 if direction == "A>B" else d < 0) else "no"


def _write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


# ------------------------------------------------------------------ ana akış
def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--rehearsal", action="store_true")
    g.add_argument("--test", action="store_true")
    g.add_argument("--summarize", action="store_true")
    ap.add_argument("--max_rows", type=int, default=None, help="yalnızca kod denemesi")
    ap.add_argument("--models", default=None, help="virgülle model adları (yalnızca prova/deneme için)")
    args = ap.parse_args()

    out_dir = PROJECT_ROOT / "results" / ("final_test_deneme" if args.max_rows else "final_test")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = MODELS if not args.models else [m for m in MODELS if m[0] in args.models.split(",")]
    calib = json.loads(CALIB.read_text(encoding="utf-8"))
    lock_p = out_dir / "TEST_LOCK.json"

    # ---------------- prova: doğrulamada aynı kod yolu
    if args.rehearsal:
        if lock_p.exists() and not args.max_rows:
            sys.exit("Test zaten başlatılmış/tamamlanmış; prova artık yalnızca bilgi amaçlı olamaz. Durdu.")
        ctx_val = Context("val", device, args.max_rows)
        rep = {"created": now(), "device": str(device), "env": env_info(), "code_sha256": code_hashes(),
               "calibration_sha256": sha(CALIB), "thresholds": {"min_argmax_agreement": REHEARSAL_MIN_AGREEMENT,
                                                                 "max_sel_f1_diff": REHEARSAL_MAX_F1_DIFF}, "runs": {}}
        all_ok = True
        for name, fam, W, kd, rel in models:
            for s in seeds_of(rel):
                t0 = time.time()
                if fam == "Tree":
                    pv, _, _ = predict_tree(s, ctx_val, ctx_val)
                else:
                    pv = predict_nn(s, ctx_val, device)
                if args.max_rows:
                    print(f"  {name:20s} {s.name}: deneme ({len(pv)} çerçeve, {time.time() - t0:.1f} s)")
                    continue
                a = agreement(s, pv, ctx_val)
                k = calib["models"][name]["seeds"][s.name]["k"]
                a["val_metrics_with_frozen_k"] = {kk: v for kk, v in metrics(ctx_val, pv, k).items()
                                                  if kk in ("sel_macro_f1", "sel_macro_f1_calibrated", "far_under_attack")}
                a["seconds"] = round(time.time() - t0, 1)
                rep["runs"][f"{rel}/{s.name}"] = a
                all_ok &= a["passed"]
                print(f"  {name:20s} {s.name}: uyum {a['argmax_agreement']:.6f} | seçim F1 kayıtlı {a['sel_f1_saved']:.5f} "
                      f"şimdi {a['sel_f1_now']:.5f} | {'TAMAM' if a['passed'] else 'BAŞARISIZ'} ({a['seconds']} s)")
        rep["passed"] = bool(all_ok) and not args.max_rows and len(models) == len(MODELS)
        write_json(out_dir / "rehearsal_report.json", rep)
        print("\nPROVA " + ("GEÇTİ — test için hazır (ön kayıt ve kodu commit et, sonra --test)." if rep["passed"]
                            else "GEÇMEDİ ya da eksik (tüm modeller çalıştırılmalı) — test YAPILMAZ."))
        return

    # ---------------- test
    if args.test:
        if args.models:
            sys.exit("--test tüm ön kayıtlı modellerle çalışır; --models kullanılamaz.")
        reh = out_dir / "rehearsal_report.json"
        if not args.max_rows:
            if not reh.exists():
                sys.exit("Önce --rehearsal çalıştırılmalı.")
            R = json.loads(reh.read_text(encoding="utf-8"))
            if not R.get("passed"):
                sys.exit("Prova geçmemiş; test yapılmaz.")
            if R["code_sha256"] != code_hashes() or R["calibration_sha256"] != sha(CALIB):
                sys.exit("Provadan sonra kod ya da eşik dosyası değişmiş; provayı yeniden çalıştır.")
            if not PREREG.exists():
                sys.exit("Ön kayıt belgesi yok: docs/test_preregistration.md")
            tracked = ["docs/test_preregistration.md", "results/karsilastirma/threshold_calibration.json"] + \
                      [f"src/{f}" for f in LOCKED_CODE]
            rc, _ = git("diff", "--quiet", "HEAD", "--", *tracked)
            rc2, untracked = git("ls-files", "--others", "--exclude-standard", "--", *tracked)
            if rc != 0 or untracked:
                sys.exit("Ön kayıt / kod / eşik dosyası git'te commit edilmemiş ya da değişmiş. Önce commit + push et.")
            bad = {f: h for f, h in EXPECTED_TEST_SHA256.items()
                   if sha(PROJECT_ROOT / "data" / "processed" / "test" / f) != h}
            if bad:
                sys.exit(f"İşlenmiş test dosyaları beklenenden farklı: {list(bad)}. Test yapılmaz.")
            _, head = git("rev-parse", "HEAD")
            info = {"code_sha256": code_hashes(), "calibration_sha256": sha(CALIB), "prereg_sha256": sha(PREREG),
                    "test_data_sha256": EXPECTED_TEST_SHA256, "git_head": head}
            if lock_p.exists():
                L = json.loads(lock_p.read_text(encoding="utf-8"))
                if L.get("status") == "completed":
                    sys.exit("Test zaten TAMAMLANMIŞ (tek kullanım). Tabloları yeniden üretmek için: --summarize")
                if {k: L[k] for k in info if k != "git_head"} != {k: info[k] for k in info if k != "git_head"}:
                    sys.exit("Yarım kalan test farklı kod/ön kayıt/eşikle başlatılmış; devam edilemez.")
                print(f"Yarım kalan test sürdürülüyor (başlangıç {L['started']}).")
            else:
                write_json(lock_p, {"status": "running", "started": now(), "device": str(device), "env": env_info(), **info})
        ctx_val = Context("val", device, args.max_rows)
        ctx_test = Context("test", device, args.max_rows)
        print(f"Test: {len(ctx_test.idx):,} çerçeve; eğitimde görülmeyen (sınıf, tür) çiftleri: {ctx_test.unseen_pairs} "
              f"({int((~ctx_test.sel).sum()):,} çerçeve)")
        pred_dir = out_dir / "preds"
        for name, fam, W, kd, rel in models:
            for s in seeds_of(rel):
                f = pred_dir / rel / f"{s.name}.npy"
                f_nd = out_dir / "preds_no_signal_strength" / rel / f"{s.name}.npy"
                if f.exists() and f_nd.exists():
                    continue
                t0 = time.time()
                if fam == "Tree":
                    pv, pt, pnd = predict_tree(s, ctx_val, ctx_test)
                    if not args.max_rows:
                        a = agreement(s, pv, ctx_val)
                        if not a["passed"]:
                            sys.exit(f"Ağaç {s.name} yeniden eğitimde doğrulama tahminlerini tutturamadı: {a}")
                else:
                    pt = predict_nn(s, ctx_test, device)
                    with signal_strength_removed(ctx_test):
                        pnd = predict_nn(s, ctx_test, device)
                f.parent.mkdir(parents=True, exist_ok=True); f_nd.parent.mkdir(parents=True, exist_ok=True)
                np.save(f, pt); np.save(f_nd, pnd)
                print(f"  {name:20s} {s.name}: {time.time() - t0:.1f} s")
        if not args.max_rows:
            L = json.loads(lock_p.read_text(encoding="utf-8"))
            L.update({"status": "completed", "finished": now(), "test_frames": int(len(ctx_test.idx)),
                      "unseen_pairs_in_test": ctx_test.unseen_pairs})
            write_json(lock_p, L)
        args.summarize = True

    # ---------------- özet (yalnızca kayıtlı tahminlerden)
    if args.summarize:
        if not args.max_rows and not (lock_p.exists() and json.loads(lock_p.read_text(encoding="utf-8"))["status"] == "completed"):
            sys.exit("Tamamlanmış bir test yok.")
        ctx_test = Context("test", torch.device("cpu"), args.max_rows)
        rows = []
        preds_by_model = {}
        for name, fam, W, kd, rel in models:
            for s in seeds_of(rel):
                f = out_dir / "preds" / rel / f"{s.name}.npy"
                if not f.exists():
                    continue
                preds_by_model.setdefault(name, []).append(np.load(f))
                summ = json.loads((s / "summary.json").read_text(encoding="utf-8"))
                k = calib["models"][name]["seeds"][s.name]["k"]
                row = {"model": name, "family": fam, "window": W, "kd": kd, "folder": rel, "seed": s.name,
                       "params": summ.get("n_params"), **metrics(ctx_test, np.load(f), k)}
                f_nd = out_dir / "preds_no_signal_strength" / rel / f"{s.name}.npy"
                if f_nd.exists():
                    m_nd = metrics(ctx_test, np.load(f_nd), k)
                    for key in ["sel_macro_f1", "macro_f1_all", "far_under_attack", "binary_far"] + \
                               [f"sel_{c}_f1" for c in CLASSES]:
                        row[f"nosignal_{key}"] = m_nd[key]
                rows.append(row)
        summarize(rows, out_dir)
        vfile = PROJECT_ROOT / "results" / "karsilastirma" / "metrics_val.csv"
        val_rows = list(csv.DictReader(open(vfile, encoding="utf-8"))) if vfile.exists() else None
        H = hypotheses(rows, out_dir, val_rows, ctx=ctx_test, preds=preds_by_model)
        print("\n" + (out_dir / "test_hypotheses.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

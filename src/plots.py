"""Bir eğitim klasöründeki kayıtlardan grafikler ve tek sayfalık rapor.html üretir.
Grafik ve tablo metinleri İNGİLİZCEDİR (bildiride doğrudan kullanılmak üzere).

Çalıştırma (her zaman yeniden çalıştırılabilir; modeli yeniden eğitmez):
    python src/plots.py results/runs/E03_cnn_damitmasiz/ls0/seed0
    python src/plots.py --all          (results/runs altındaki tüm eğitimler)
"""

import base64
import csv
import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, PROJECT_ROOT  # noqa: E402

# ---- Görsel stil (bildiriye uygun) ------------------------------------------
# Sınıf renkleri sabit (renk sınıfı izler, sırayı değil); renk körlüğü denetiminden geçmiş palet.
CC = {"normal": "#2a78d6", "flooding": "#eb6834", "injection": "#1baf7a", "impersonation": "#6250d6"}
TR = {"normal": "Normal", "flooding": "Flooding", "injection": "Injection", "impersonation": "Impersonation"}  # görünen sınıf adları
INK, INK2, GRID = "#1a1a1a", "#5f5e5a", "#e6e5e1"
C_TRAIN, C_VAL = "#2a78d6", "#e34948"          # eğitim mavi, doğrulama kırmızı
W1, W2 = 3.5, 7.16                              # IEEE tek / çift sütun genişliği (inç)

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 300, "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.labelsize": 9, "axes.titlesize": 9, "axes.titleweight": "normal", "legend.fontsize": 7.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": "#8a8984", "axes.linewidth": 0.8,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6, "lines.markersize": 3,
    "legend.frameon": False, "legend.handlelength": 1.8, "legend.columnspacing": 1.2,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def _legend_top(ax, ncol=3, handles=None, labels=None):
    """Açıklama kutusu grafiğin üstünde, veriyi kapatmadan."""
    kw = dict(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, borderaxespad=0.3)
    if handles is not None:
        return ax.legend(handles, labels, **kw)
    return ax.legend(**kw)


def _mark_best(ax, best):
    ax.axvline(best, color=INK2, lw=0.8, ls=(0, (2, 2)), zorder=1)
    ax.annotate("best", xy=(best, 1), xycoords=("data", "axes fraction"), xytext=(3, -3),
                textcoords="offset points", fontsize=7, color=INK2, va="top",
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))


def _read_csv(p):
    if not Path(p).exists() or Path(p).stat().st_size == 0:
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _col(rows, k):
    return np.array([float(r[k]) if r.get(k, "") not in ("", None) else np.nan for r in rows])


def _fig_to_b64(fig, path):
    from matplotlib.ticker import MaxNLocator
    for a in fig.axes:
        if a.get_xlabel() == "Epoch":
            a.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout(pad=0.4)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(Path(path).with_suffix(".pdf"), bbox_inches="tight")   # bildiri için vektör
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def make_report(run_dir):
    run = Path(run_dir)
    if not run.is_absolute():
        run = PROJECT_ROOT / run
    P = run / "plots"
    P.mkdir(exist_ok=True)
    for old in list(P.glob("*.png")) + list(P.glob("*.pdf")):
        old.unlink()
    summ = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    cfgu = json.loads((run / "config_used.json").read_text(encoding="utf-8"))
    vm = np.load(run / "val_meta.npz")
    y = vm["y"]
    prob = np.load(run / "preds" / "val_best.npy").astype(np.float32)
    pred = prob.argmax(1)
    ep = _read_csv(run / "epochs.csv")
    st = _read_csv(run / "steps.csv")
    imp = _read_csv(run / "importance.csv")
    sl = _read_csv(run / "slices.csv")
    figs = []   # (başlık, açıklama, base64)

    def add(title, note, fig, fname):
        figs.append((title, note, _fig_to_b64(fig, P / fname)))

    # 1–4: epoch ve adım eğrileri (yalnızca sinir ağları)
    if ep:
        e = _col(ep, "epoch")
        best = summ["best_epoch"]
        mk = dict(marker="o", ms=2.5)
        fig, axes = plt.subplots(1, 2, figsize=(W2, 2.5))
        ax = axes[0]
        ax.plot(e, _col(ep, "train_loss"), color=C_TRAIN, ls="--", lw=1.2, label="Train (mean)")
        ax.plot(e, _col(ep, "trainsub_loss"), color=C_TRAIN, label="Train subset", **mk)
        ax.plot(e, _col(ep, "val_loss"), color=C_VAL, label="Validation", **mk)
        _mark_best(ax, best)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title("(a) Class-weighted CE", loc="left")
        ax.legend(loc="center right", fontsize=7)
        ax = axes[1]
        ax.plot(e, _col(ep, "val_loss_unweighted"), color=C_VAL, **mk)
        _mark_best(ax, best)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title("(b) Unweighted CE, validation", loc="left")
        add("1. Learning curves", "(a) Class-weighted loss used for training; (b) unweighted validation loss. "
            "The weighted validation loss is dominated by a few confidently misclassified minority-class frames, "
            "each up-weighted ~36×; compare with (b) and the F1 curves before concluding overfitting.",
            fig, "01_learning_curves.png")
        if np.nanmax(np.abs(_col(ep, "train_kd"))) > 0:
            fig, ax = plt.subplots(figsize=(W1, 2.4))
            ax.plot(e, _col(ep, "train_ce"), color=C_TRAIN, label="Cross-entropy (ground truth)", **mk)
            ax.plot(e, _col(ep, "train_kd"), color=C_VAL, label="KL (context model)", **mk)
            ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); _legend_top(ax, 2)
            add("1b. Distillation loss components", "The two terms of the total training loss.", fig, "01b_loss_components.png")

        fig, ax = plt.subplots(figsize=(W2, 2.7))
        for c in CLASSES:
            ax.plot(e, _col(ep, f"val_{c}_f1"), color=CC[c], label=TR[c], **mk)
        ax.plot(e, _col(ep, "val_macro_f1"), color=INK, lw=1.8, label="Macro-F1 (validation)")
        ax.plot(e, _col(ep, "trainsub_macro_f1"), color=INK2, lw=1.2, ls="--", label="Macro-F1 (train subset)")
        _mark_best(ax, best)
        lo = np.nanmin([np.nanmin(_col(ep, f"val_{c}_f1")) for c in CLASSES])
        ax.set_ylim(max(0, np.floor(lo * 20) / 20 - 0.05), 1.005)
        ax.set_xlabel("Epoch"); ax.set_ylabel("F1"); _legend_top(ax, 6)
        add("2. Per-class F1", "Validation F1 per class and macro-F1 per epoch; the dashed line is macro-F1 on a fixed training subset. "
            "A large and growing gap between the two macro-F1 curves indicates overfitting.", fig, "02_per_class_f1.png")

        fig, axes = plt.subplots(1, 2, figsize=(W2, 2.4))
        has_sel = "val_sel_macro_f1" in ep[0] and str(ep[0]["val_sel_macro_f1"]) != ""
        axes[0].plot(e, _col(ep, "val_macro_f1"), color=INK, label="All validation frames", **mk)
        if has_sel:
            axes[0].plot(e, _col(ep, "val_sel_macro_f1"), color=INK2, ls="--", lw=1.2,
                         label="Selection metric (unseen forms excluded)", **mk)
            axes[0].legend(loc="lower right", fontsize=7)
        _mark_best(axes[0], best)
        axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Macro-F1"); axes[0].set_title("(a) Validation macro-F1", loc="left")
        axes[1].plot(e, 100 * _col(ep, "val_normal_far"), color=CC["normal"], label="Normal → attack (multi-class)", **mk)
        axes[1].plot(e, 100 * _col(ep, "val_binary_far"), color=INK2, ls="--", lw=1.2, label="Binary")
        _mark_best(axes[1], best)
        axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("False alarm rate (%)"); axes[1].legend(loc="center right")
        axes[1].set_title("(b) False alarm rate", loc="left")
        add("3. Macro-F1 and false alarm rate", "False alarm rate: share of truly normal frames classified as an attack. "
            + ("The best epoch is chosen with the dashed selection metric: macro-F1 on validation frames whose "
               "(class, frame subtype) pair also occurs in the training part." if has_sel else ""),
            fig, "03_macro_f1_false_alarm.png")
    if st:
        s_ = _col(st, "step")
        fig, axes = plt.subplots(1, 3, figsize=(W2, 2.1))
        axes[0].plot(s_, _col(st, "loss"), color=C_TRAIN, lw=0.8); axes[0].set_title("(a) Training loss", loc="left")
        axes[0].set_yscale("log")
        axes[1].plot(s_, _col(st, "lr"), color=INK, lw=1.2); axes[1].set_title("(b) Learning rate", loc="left")
        axes[1].set_yscale("log")
        axes[2].plot(s_, _col(st, "grad_norm"), color=INK2, lw=0.8); axes[2].set_title("(c) Gradient norm", loc="left")
        for a_ in axes:
            a_.set_xlabel("Step")
        add("4. Step-level curves", "Logged every 50 steps. Learning rate: warm-up, then halved on validation plateaus. "
            "Gradient norm before clipping (clip = 1.0).", fig, "04_step_curves.png")

    # 5: karışıklık matrisi
    k = len(CLASSES)
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    rown = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(W2, 3.0))
    names_ = [TR[c] for c in CLASSES]
    for a_, M, ttl, fmt in [(axes[0], cm, "(a) Counts", "{:,}"), (axes[1], rown * 100, "(b) Row-normalised (%)", "{:.1f}")]:
        a_.imshow(rown, cmap="Blues", vmin=0, vmax=1)
        a_.grid(False)
        for sp in a_.spines.values():
            sp.set_visible(False)
        for i in range(k):
            for j in range(k):
                a_.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=7.5,
                        color="white" if rown[i, j] > 0.55 else INK)
        a_.set_xticks(range(k), names_, rotation=25, ha="right")
        a_.set_yticks(range(k), names_)
        a_.tick_params(length=0)
        a_.set_xlabel("Predicted"); a_.set_ylabel("True"); a_.set_title(ttl, loc="left")
    add("5. Confusion matrix (best model, validation)", "Which class is confused with which; the diagonal holds correct predictions.",
        fig, "05_confusion_matrix.png")

    # 6: sınıf bazında P/R/F1 (gruplu çubuk: sınıf rengi, metrik doku/ton ile değil konumla ayrılır)
    V = summ["val"]
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.3), sharey=True)
    for a_, (mk_, ttl) in zip(axes, [("precision", "(a) Precision"), ("recall", "(b) Recall"), ("f1", "(c) F1")]):
        vals = [V[f"{c}_{mk_}"] for c in CLASSES]
        a_.bar(range(k), vals, color=[CC[c] for c in CLASSES], width=0.62, edgecolor="white", linewidth=1.5)
        for i, v in enumerate(vals):
            a_.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=7, color=INK)
        a_.set_xticks(range(k), names_, rotation=25, ha="right"); a_.set_ylim(0, 1.12)
        a_.set_title(ttl, loc="left"); a_.grid(axis="x", visible=False)
    axes[0].set_ylabel("Score")
    add("6. Per-class performance", "Precision, recall and F1 of the best model on the validation set.", fig, "06_per_class_performance.png")

    # 7: PR ve ROC
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.8))
    for i, c in enumerate(CLASSES):
        yt = (y == i).astype(int)
        if yt.sum() == 0:
            continue
        pr, rc, _ = precision_recall_curve(yt, prob[:, i])
        axes[0].plot(rc, pr, color=CC[c], lw=1.4, label=f"{TR[c]} (AP {average_precision_score(yt, prob[:, i]):.3f})")
        fpr, tpr, _ = roc_curve(yt, prob[:, i])
        axes[1].plot(fpr, tpr, color=CC[c], lw=1.4, label=f"{TR[c]} (AUC {roc_auc_score(yt, prob[:, i]):.4f})")
    axes[0].set_xlabel("Recall"); axes[0].set_ylabel("Precision"); axes[0].set_title("(a) Precision–recall", loc="left")
    axes[1].set_xscale("log"); axes[1].set_xlim(1e-5, 1)
    axes[1].set_xlabel("False positive rate (log)"); axes[1].set_ylabel("True positive rate"); axes[1].set_title("(b) ROC", loc="left")
    for a_ in axes:
        a_.legend(loc="lower left" if a_ is axes[0] else "lower right", fontsize=7)
    add("7. Precision–recall and ROC curves", "One-vs-rest per class. Precision–recall is more informative under class imbalance; "
        "the ROC x-axis is logarithmic to show the low false-positive region.", fig, "07_pr_roc.png")

    # 8: güven dağılımları
    fig, axes = plt.subplots(1, k, figsize=(W2, 1.9), sharey=True)
    for i, c in enumerate(CLASSES):
        m = y == i
        axes[i].hist(prob[m, i], bins=30, range=(0, 1), color=CC[c], edgecolor="white", linewidth=0.4)
        axes[i].set_yscale("log"); axes[i].set_title(TR[c], loc="left")
        axes[i].set_xlabel("P(true class)"); axes[i].grid(axis="x", visible=False)
    axes[0].set_ylabel("Frames")
    add("8. Confidence distributions", "Probability assigned to the true class, per true class (log-scale counts). "
        "Mass near 1 is good; mass near 0 marks confidently missed frames.", fig, "08_confidence.png")

    # 9: kalibrasyon
    conf = prob.max(1)
    correct = pred == y
    bins = np.linspace(0, 1, 11)
    bi = np.clip(np.digitize(conf, bins) - 1, 0, 9)
    acc = np.array([correct[bi == b_].mean() if (bi == b_).any() else np.nan for b_ in range(10)])
    cnt = np.array([(bi == b_).sum() for b_ in range(10)])
    centers = (bins[:-1] + bins[1:]) / 2
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.4))
    axes[0].plot([0, 1], [0, 1], color="#b8b7b2", lw=1, ls=(0, (3, 2)))
    axes[0].plot(centers, acc, "o-", color=C_VAL, ms=4)
    axes[0].set_xlim(0, 1); axes[0].set_ylim(0, 1.02)
    axes[0].set_xlabel("Confidence"); axes[0].set_ylabel("Accuracy"); axes[0].set_title("(a) Reliability diagram", loc="left")
    axes[1].bar(centers, cnt, width=0.085, color=C_VAL, edgecolor="white", linewidth=1)
    axes[1].set_yscale("log"); axes[1].set_xlim(0, 1); axes[1].set_xlabel("Confidence"); axes[1].set_ylabel("Frames")
    axes[1].set_title("(b) Frames per confidence bin", loc="left"); axes[1].grid(axis="x", visible=False)
    add("9. Calibration", "Confidence = maximum predicted probability. Points on the diagonal mean well-calibrated confidence.",
        fig, "09_calibration.png")

    # 10: zaman çizelgesi (doğrulama dilimleri art arda)
    nbin = 600
    edges = np.linspace(0, len(y), nbin + 1).astype(int)
    p_att = 1 - prob[:, 0]
    true_frac = np.zeros((k, nbin)); pmax = np.zeros(nbin); pmean = np.zeros(nbin)
    for b_ in range(nbin):
        s0, e0 = edges[b_], edges[b_ + 1]
        for i in range(k):
            true_frac[i, b_] = (y[s0:e0] == i).mean()
        pmax[b_] = p_att[s0:e0].max(); pmean[b_] = p_att[s0:e0].mean()
    seg = vm["segment"]
    seg_bounds = np.flatnonzero(np.diff(seg) != 0) + 1
    fig, axes = plt.subplots(2, 1, figsize=(W2, 3.2), sharex=True, gridspec_kw={"height_ratios": [1, 1.3], "hspace": 0.15})
    bottom = np.zeros(nbin)
    for i, c in enumerate(CLASSES[1:], start=1):
        axes[0].bar(np.arange(nbin), true_frac[i], bottom=bottom, width=1.0, color=CC[c], label=TR[c], linewidth=0)
        bottom += true_frac[i]
    axes[0].set_ylabel("True attack\nshare"); _legend_top(axes[0], 3)
    axes[1].fill_between(np.arange(nbin), 0, bottom, color="#d9d8d3", step="mid", label="True attack share", linewidth=0)
    axes[1].plot(pmax, color=INK2, lw=0.6, label="Max P(attack) in bin")
    axes[1].plot(pmean, color=C_VAL, lw=1.2, label="Mean P(attack) in bin")
    axes[1].set_ylabel("Probability"); axes[1].set_ylim(0, 1.02)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3)
    for a_ in axes:
        a_.grid(axis="x", visible=False)
        for sb in seg_bounds:
            a_.axvline(sb / len(y) * nbin, color="#cfcec9", lw=0.6)
    axes[1].set_xlabel(f"Validation frames in time order (bins of ≈{len(y) // nbin:,} frames; vertical lines = slice boundaries)")
    add("10. Timeline", "Top: true attacks. Bottom: predicted attack probability; the mean line should follow the grey true share. "
        "Peaks where there is no attack are false alarms.", fig, "10_timeline.png")

    # 11: saldırı dilimleri
    if sl:
        lab = [f"{TR[r['class']][:3]}·e{r['episode']}\ns{r['segment']}" for r in sl]
        rec = [float(r["recall"]) for r in sl]
        fig, ax = plt.subplots(figsize=(W2, 2.4))
        ax.bar(range(len(sl)), rec, color=[CC[r["class"]] for r in sl], width=0.7, edgecolor="white", linewidth=1.5)
        for i, r in enumerate(sl):
            ax.text(i, rec[i] + 0.02, f"{int(r['frames']):,}", ha="center", fontsize=6.5, color=INK2)
        ax.set_xticks(range(len(sl)), lab, fontsize=6.5); ax.set_ylim(0, 1.15); ax.set_ylabel("Recall within slice")
        ax.grid(axis="x", visible=False)
        from matplotlib.patches import Patch
        present = [c for c in CLASSES[1:] if any(r["class"] == c for r in sl)]
        _legend_top(ax, 3, [Patch(color=CC[c]) for c in present], [TR[c] for c in present])
        add("11. Attack slices", "Recall within each attack episode's portion of a validation slice (label: e = episode, s = slice; "
            "number above bar = frames). Full-episode metrics are computed on the test set.", fig, "11_attack_slices.png")

    # 12: özellik önemi
    if imp:
        names = [r["feature"] for r in imp][::-1]
        drops = [float(r["macro_f1_drop"]) for r in imp][::-1]
        fig, ax = plt.subplots(figsize=(W1 + 0.8, 0.18 * len(names) + 0.8))
        ax.barh(names, drops, color=INK2, height=0.65, edgecolor="white", linewidth=1)
        ax.set_xlabel("Drop in validation macro-F1"); ax.grid(axis="y", visible=False)
        ax.axvline(0, color="#8a8984", lw=0.8)
        add("12. Feature importance", "Permutation importance: drop in validation macro-F1 when one feature is randomly shuffled. "
            "Per-class drops are in the table below.", fig, "12_feature_importance.png")

    # ---- HTML ----------------------------------------------------------------
    try:
        op = _operating_section(cfgu, vm, y, prob)
    except Exception as e:  # analiz bölümü raporu durdurmasın
        print(f"UYARI: çalışma noktası bölümü üretilemedi ({e})")
        op = None
    html = _html(run, summ, cfgu, figs, imp, sl, _errors_table(cfgu, vm, y, prob), _confusion_section(cfgu, vm, y, prob), op)
    (run / "rapor.html").write_text(html, encoding="utf-8")
    return run / "rapor.html"


FRAME_TYPES = {0x00: "Assoc. request", 0x01: "Assoc. response", 0x02: "Reassoc. request", 0x03: "Reassoc. response",
               0x04: "Probe request", 0x05: "Probe response", 0x08: "Beacon", 0x0a: "Disassociation",
               0x0b: "Authentication", 0x0c: "Deauthentication", 0x0d: "Action", 0x18: "Block Ack request",
               0x19: "Block Ack", 0x1a: "PS-Poll", 0x1b: "RTS", 0x1c: "CTS", 0x1d: "ACK", 0x20: "Data",
               0x24: "Null", 0x28: "QoS data", 0x2c: "QoS null"}


def _confusion_section(cfgu, vm, y, prob):
    """Karışıklık analizi (İngilizce): sayı + satır yüzdesi tablosu ve çerçeve türüne göre ana karışıklıklar."""
    pred = prob.argmax(1)
    k = len(CLASSES)
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    rows = []
    for i, c in enumerate(CLASSES):
        r = {"True \\ Predicted": TR[c]}
        for j, d in enumerate(CLASSES):
            r[TR[d]] = f"{cm[i, j]:,} ({100 * cm[i, j] / max(cm[i].sum(), 1):.2f}%)"
        r["Total"] = f"{cm[i].sum():,}"
        rows.append(r)
    # çerçeve türü
    ts = None
    try:
        proc = Path(cfgu["config"]["data"]["proc_dir"])
        proc = proc if proc.is_absolute() else PROJECT_ROOT / proc
        meta = json.loads((proc / "meta.json").read_text(encoding="utf-8"))
        X = np.load(proc / "train" / "X.npy", mmap_mode="r")
        cols = meta["feature_groups"]["type_subtype"]
        cats = np.array(meta["transforms"]["categories"]["type_subtype"])
        ts = cats[np.asarray(X[vm["idx"]][:, cols]).argmax(1)]
    except Exception:
        pass
    main = []
    for i in range(k):
        for j in range(k):
            if i == j or cm[i, j] == 0:
                continue
            m = (y == i) & (pred == j)
            r = {"True class": TR[CLASSES[i]], "Predicted as": TR[CLASSES[j]], "Frames": int(cm[i, j]),
                 "Share of true class": f"{100 * cm[i, j] / cm[i].sum():.2f}%"}
            if ts is not None:
                u, cnt = np.unique(ts[m], return_counts=True)
                o = np.argsort(-cnt)[:4]
                r["Frame types (count)"] = ", ".join(f"{FRAME_TYPES.get(int(u[a]), hex(int(u[a])))} ({cnt[a]:,})" for a in o)
            main.append(r)
    main.sort(key=lambda r: -r["Frames"])
    # sınıf × çerçeve türü tespit oranı (saldırı sınıfları)
    per_type = []
    if ts is not None:
        for i in range(1, k):
            u, cnt = np.unique(ts[y == i], return_counts=True)
            for a, n in sorted(zip(u, cnt), key=lambda z: -z[1]):
                m = (y == i) & (ts == a)
                per_type.append({"Class": TR[CLASSES[i]], "Frame type": FRAME_TYPES.get(int(a), hex(int(a))),
                                 "Frames": int(n), "Recall": f"{(pred[m] == i).mean():.3f}",
                                 "Flagged as any attack": f"{(pred[m] != 0).mean():.3f}"})
    return rows, main, per_type


def _errors_table(cfgu, vm, y, prob, n=25):
    """En emin olunan hatalar (most confident errors): ölçeklenmiş değerler ham birimlere geri çevrilir."""
    try:
        proc = Path(cfgu["config"]["data"]["proc_dir"])
        proc = proc if proc.is_absolute() else PROJECT_ROOT / proc
        meta = json.loads((proc / "meta.json").read_text(encoding="utf-8"))
        X = np.load(proc / "train" / "X.npy", mmap_mode="r")
    except Exception:
        return []
    pred = prob.argmax(1)
    wrong = np.flatnonzero(pred != y)
    order = wrong[np.argsort(-prob[wrong, pred[wrong]])][:n]
    tf, groups, src = meta["transforms"], meta["feature_groups"], meta["source_columns"]
    rows = []
    for j in order:
        x = np.asarray(X[vm["idx"][j]], dtype=np.float64)
        r = {"frame": int(vm["idx"][j]), "true": TR[CLASSES[y[j]]], "predicted": TR[CLASSES[pred[j]]],
             "confidence": f"{prob[j, pred[j]]:.3f}"}
        for name, cols in groups.items():
            kind = src[name]["type"]
            if kind in ("continuous", "continuous_log"):
                v = x[cols[0]] * tf["scale"][name]["std"] + tf["scale"][name]["mean"]
                if name in tf["log1p"]:
                    v = np.expm1(v) / tf.get("log_multiplier", {}).get(name, 1.0)
                r[name] = f"{(0.0 if abs(v) < 1e-9 else v):.6g}"
            elif kind == "categorical_hex":
                cats = tf["categories"][name]
                h = x[cols].argmax() if x[cols].max() > 0 else None
                r[name] = f"{cats[h]:#04x}" if h is not None else "?"
            else:
                r[name] = int(x[cols[0]])
        rows.append(r)
    return rows


def _operating_section(cfgu, vm, y, prob):
    """Çalışma noktası analizi (İngilizce): dönem bazında yanlış alarm, eşikten bağımsız ölçütler, eşik ayarı.
    Hepsi doğrulama tahminlerinden; seçim çerçeveleri = eğitimde görülmeyen (sınıf, çerçeve türü) çiftleri hariç."""
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    k = len(CLASSES)
    p = np.asarray(prob, dtype=np.float64)
    pred = p.argmax(1)
    # seçim maskesi: kayıtlıysa onu kullan, değilse aynı kuralı yeniden hesapla
    if "selection_mask" in vm.files:
        sel = vm["selection_mask"].astype(bool)
    else:
        try:
            proc = Path(cfgu["config"]["data"]["proc_dir"])
            proc = proc if proc.is_absolute() else PROJECT_ROOT / proc
            meta = json.loads((proc / "meta.json").read_text(encoding="utf-8"))
            cols = meta["feature_groups"]["type_subtype"]
            cats = np.array(meta["transforms"]["categories"]["type_subtype"])
            X = np.load(proc / "train" / "X.npy", mmap_mode="r")
            yy = np.load(proc / "train" / "y.npy"); sp = np.load(proc / "train" / "split.npy")
            ts = cats[np.asarray(X[:, cols]).argmax(1)].astype(np.int64)
            pair = yy.astype(np.int64) * 1000 + ts
            sel = np.isin(pair[vm["idx"]], np.unique(pair[sp == 0]))
        except Exception:
            sel = np.ones(len(y), dtype=bool)
    # dönemler: 1 sn'lik kutuda saldırı çerçevesi var mı
    b = np.floor(vm["time_epoch"]).astype(np.int64)
    ub, inv = np.unique(b, return_inverse=True)
    n = y == 0
    periods = []
    def _bin_has(mask):
        h = np.zeros(len(ub), dtype=bool); h[inv[mask]] = True; return h[inv]
    under_any = _bin_has(y > 0)
    for name, m in [("No attack in the same second", n & ~under_any), ("Any attack in the same second", n & under_any)] + \
                   [(f"{TR[CLASSES[i]]} in the same second", n & _bin_has(y == i)) for i in range(1, k)]:
        if m.any():
            periods.append({"Period (normal frames)": name, "Frames": int(m.sum()),
                            "False alarm rate": f"{100 * (pred[m] > 0).mean():.3f}%",
                            "Most frequent wrong class": TR[CLASSES[int(np.bincount(pred[m][pred[m] > 0], minlength=k).argmax())]]
                            if (pred[m] > 0).any() else "-"})
    # eşikten bağımsız ölçütler
    ti = []
    att = y > 0
    ti.append({"Task": "Attack vs normal (score = 1 − P(Normal))",
               "ROC-AUC": f"{roc_auc_score(att[sel], 1 - p[sel, 0]):.5f}",
               "Average precision": f"{average_precision_score(att[sel], 1 - p[sel, 0]):.4f}"})
    for i in range(k):
        t = (y == i)[sel]
        if t.any() and (~t).any():
            ti.append({"Task": f"{TR[CLASSES[i]]} vs rest", "ROC-AUC": f"{roc_auc_score(t, p[sel, i]):.5f}",
                       "Average precision": f"{average_precision_score(t, p[sel, i]):.4f}"})
    sc = 1 - p[:, 0]
    nu = n & under_any
    if nu.any() and (att & sel).any():
        for far in (0.01, 0.001):
            thr = np.quantile(sc[nu], 1 - far)
            ti.append({"Task": f"Attack detection rate at {100 * far:g}% false alarms during attacks",
                       "ROC-AUC": "", "Average precision": f"{(sc[att & sel] > thr).mean():.4f}"})
    # karar eşiği: P(Normal) tek bir çarpanla ölçeklenir (doğrulamada seçilir)
    ks = np.linspace(-3, 5, 81)
    f = []
    for kk in ks:
        q = p.copy(); q[:, 0] *= np.exp(kk)
        f.append(f1_score(y[sel], q[sel].argmax(1), average="macro"))
    kb = ks[int(np.argmax(f))]
    thr_rows = [{"Decision rule": "Argmax (as trained)", "Macro-F1 (selection frames)": f"{f1_score(y[sel], pred[sel], average='macro'):.4f}"},
                {"Decision rule": f"P(Normal) × e^{kb:+.1f} (best single factor on validation)", "Macro-F1 (selection frames)": f"{max(f):.4f}"}]
    return periods, ti, thr_rows


def _table(rows):
    if not rows:
        return "<p class='muted'>No records.</p>"
    keys = list(rows[0].keys())
    h = "<table><thead><tr>" + "".join(f"<th{' style=text-align:left' if 'types' in k else ''}>{k}</th>" for k in keys) + "</tr></thead><tbody>"
    for r in rows:
        h += "<tr>" + "".join(f"<td{' style=text-align:left' if 'types' in k else ''}>{_fmt(r[k])}</td>" for k in keys) + "</tr>"
    return h + "</tbody></table>"


def _fmt(v):
    if isinstance(v, bool) or v is None or v == "":
        return "" if v is None else str(v)
    if isinstance(v, int) or (isinstance(v, str) and v.lstrip("-").isdigit()):
        return f"{int(v):,}"
    if isinstance(v, str) and "." in v and len(v.split(".")[-1]) > 4:   # bilerek ayrıntılı biçimlenmiş (ör. ROC-AUC 5 basamak)
        return v
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if f == 0:
        return "0"
    return f"{f:,.0f}" if abs(f) >= 1000 else f"{f:.4f}"


def _html(run, summ, cfgu, figs, imp, sl, errs, conf=None, op=None):
    V = summ["val"]
    cfg = cfgu["config"]
    rows = [{"Class": TR[c], "Precision": V[f"{c}_precision"], "Recall": V[f"{c}_recall"], "F1": V[f"{c}_f1"],
             "False alarm rate": V[f"{c}_far"], "Frames": V[f"{c}_support"]} for c in CLASSES]
    key = [("Macro-F1 (validation)", f"{V['macro_f1']:.4f}"), ("Accuracy", f"{V['accuracy']:.4f}"),
           ("Binary detection rate", f"{V['binary_detection_rate']:.4f}"), ("Binary false alarm", f"{100 * V['binary_far']:.3f}%"),
           ("Best epoch / iteration", f"{summ['best_epoch']} / {summ['epochs_run']}"), ("Parameters", f"{summ['n_params']:,}"),
           ("Run time", f"{summ['total_minutes']:.1f} min")]
    tsub = summ.get("trainsub_at_best") or {}
    if tsub:
        key.append(("Macro-F1 (training subset)", f"{tsub.get('macro_f1', float('nan')):.4f}"))
    inf = summ.get("inference") or {}
    extra = ""
    sel = summ.get("selection") or {}
    if sel:
        key.insert(1, ("Macro-F1 (selection metric)", f"{sel['val_selection']['macro_f1']:.4f}"))
        pa = ", ".join(f"{TR.get(c, c)} / {FRAME_TYPES.get(int(t, 16), t)}" for c, t in sel.get("unseen_form_pairs", [])) or "none"
        pr = ", ".join(f"{TR[c]} {n:,}" for c, n in sel.get("unseen_form_predicted_as", {}).items() if n)
        extra += ("<h2>Model selection</h2><p>Rule: " + sel["rule"] + f". Validation frames used for selection: "
                  f"{sel['n_selection_frames']:,}; excluded attack forms never seen in training: <b>{pa}</b> "
                  f"({sel['n_unseen_form_frames']:,} frames). All tables above use every validation frame. "
                  + (f"How the excluded frames were classified: {pr}." if pr else "") + "</p>")
    if summ.get("last_frame_only_ablation"):
        lo = summ["last_frame_only_ablation"]
        extra += ("<h2>Context usage: last frame only</h2><p>Validation macro-F1 with all previous frames in the window zeroed: "
                 f"<b>{lo['macro_f1']:.4f}</b> (full window: {V['macro_f1']:.4f}). A large gap means the model really uses context.</p>")
    css = """
    :root{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--line:#e4e3df;--card:#ffffff}
    @media (prefers-color-scheme: dark){:root{--bg:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--line:#3a3936;--card:#232321}
      img{background:#fff;border-radius:6px}}
    body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
    main{max-width:1100px;margin:0 auto;padding:24px 16px 64px}
    h1{font-size:22px;margin:0 0 4px} h2{font-size:17px;margin:32px 0 8px;border-bottom:1px solid var(--line);padding-bottom:4px}
    .muted{color:var(--ink2)} .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin:16px 0}
    .kpi{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
    .kpi b{display:block;font-size:20px;font-variant-numeric:tabular-nums} .kpi span{color:var(--ink2);font-size:12px}
    table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums;display:block;overflow-x:auto}
    th,td{border-bottom:1px solid var(--line);padding:4px 8px;text-align:right;white-space:nowrap} th:first-child,td:first-child{text-align:left}
    figure{margin:18px 0;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px}
    figure img{max-width:100%;height:auto;display:block} figcaption{color:var(--ink2);font-size:13px;margin-top:6px}
    code{font-size:12px}
    """
    h = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>{summ['exp_id']} {summ['name']} {summ['variant']} seed{summ['seed']}</title><style>{css}</style></head><body><main>",
         f"<h1>{summ['exp_id']} — {summ['name']} ({summ['variant']}), seed {summ['seed']}</h1>",
         f"<p class='muted'>{cfg.get('description_en', '')}<br>Finished: {summ['finished']} · Device: {inf.get('device', '')} · "
         f"Folder: <code>{run.relative_to(PROJECT_ROOT) if str(run).startswith(str(PROJECT_ROOT)) else run}</code></p>",
         "<p class='muted'><b>All numbers are on the validation set.</b> The test set is not used at this stage.</p>",
         "<div class='kpis'>" + "".join(f"<div class='kpi'><span>{a}</span><b>{b}</b></div>" for a, b in key) + "</div>",
         "<h2>Per-class results (best model)</h2>", _table(rows), extra]
    if conf is not None:
        cm_rows, main, per_type = conf
        h += ["<h2>Confusion analysis</h2>",
              "<p class='muted'>Rows: true class; columns: predicted class (row percentages in parentheses).</p>", _table(cm_rows),
              "<h3>Main confusions (largest first)</h3>",
              "<p class='muted'>Each row is one type of error, with the 802.11 frame types that make it up.</p>", _table(main)]
        if per_type:
            h += ["<h3>Attack detection by frame type</h3>",
                  "<p class='muted'>Recall: predicted as the correct attack class. Flagged as any attack: predicted as any attack class "
                  "(the attack is noticed even if its type is wrong).</p>", _table(per_type)]
    if op is not None:
        periods, ti, thr_rows = op
        h += ["<h2>Operating point and threshold-independent metrics</h2>",
              "<p class='muted'>False alarms on normal frames, split by whether an attack frame occurs in the same second. "
              "Threshold-independent metrics and the threshold analysis use the selection frames (attack forms never seen in "
              "training excluded). The threshold factor is chosen on validation and is only a diagnostic here.</p>",
              _table(periods), _table(ti), _table(thr_rows)]
    for title, note, b64 in figs:
        h.append(f"<figure><img alt='{title}' src='data:image/png;base64,{b64}'><figcaption><b>{title}.</b> {note}</figcaption></figure>")
    if imp:
        h += ["<h2>Feature importance (per-class F1 drop)</h2>", _table(imp)]
    if sl:
        h += ["<h2>Attack slices</h2><p class='muted'>Delay: from the first attack frame in the slice to the first correct alarm.</p>", _table(sl)]
    h += ["<h2>25 most confident errors</h2><p class='muted'>Values in raw units (scaling inverted).</p>", _table(errs)]
    h += ["<h2>Configuration</h2><pre style='white-space:pre-wrap;font-size:12px'>" + json.dumps(cfg, ensure_ascii=False, indent=2) + "</pre>",
          f"<h2>Environment</h2><pre style='font-size:12px'>{json.dumps(cfgu.get('env', {}), ensure_ascii=False, indent=2)}</pre>",
          f"<p class='muted'>Inference time: {json.dumps(inf, ensure_ascii=False)}</p>",
          "</main></body></html>"]
    return "\n".join(h)


if __name__ == "__main__":
    if sys.argv[1:] == ["--all"]:
        runs = sorted(p.parent for p in (PROJECT_ROOT / "results" / "runs").glob("*/*/seed*/summary.json")
                      if not p.parent.name.endswith("_deneme"))
        for r in runs:
            make_report(r)
            print(r.relative_to(PROJECT_ROOT))
        print(f"{len(runs)} rapor yeniden üretildi.")
    else:
        print(make_report(sys.argv[1]))

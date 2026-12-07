"""Sinir ağı eğitimi (tek çerçeve modelleri ve bağlam modeli; isteğe bağlı damıtma).

Çalıştırma:
    python src/train.py --config configs/E03_cnn_damitmasiz_ls0.yaml --seed 0
    python src/train.py --config ... --seed 0 --resume      (yarıda kalan eğitimi sürdür)

Kurallar:
  * Yalnızca eğitim kısmıyla (split = 0) eğitilir; doğrulama (split = 1) erken durdurma ve
    ölçüm içindir. Test dosyasına bu betikte HİÇ dokunulmaz.
  * Her epoch'ta doğrulamadaki her çerçevenin olasılıkları, model ve ölçütler kaydedilir.
  * Grafikler ve rapor.html eğitim sonunda kayıtlardan üretilir (src/plots.py).

Çıktı klasörü: results/runs/<exp_id>_<name>/<variant>/seed<n>/
"""

import argparse
import hashlib
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CLASSES, PROJECT_ROOT, append_registry, code_fingerprints, env_info, load_config,  # noqa: E402
                    now, set_seed, sha256_file, write_json)
from data import ProcessedData, batch_iterator  # noqa: E402
from metrics import frame_metrics, slice_metrics  # noqa: E402
from models import build_model, param_table  # noqa: E402


# ---------------------------------------------------------------------------
def run_dir_for(cfg, seed):
    return PROJECT_ROOT / "results" / "runs" / f"{cfg['exp_id']}_{cfg['name']}" / cfg.get("variant", "main") / f"seed{seed}"


def make_optimizer(model, lr, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # bias, normalizasyon ve konum gömmesine weight decay uygulanmaz
        if p.ndim < 2 or "norm" in n.lower() or n.endswith(".pos") or n == "pos":
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd},
                              {"params": no_decay, "weight_decay": 0.0}], lr=lr)


def make_scheduler(opt, warmup_steps, total_steps, kind="plateau"):
    """Adım bazında çarpan. 'cosine': ısınma + kosinüs azalma (tüm epoch'lara yayılır).
    'plateau': ısınma + sabit; asıl azaltma epoch sonunda başarıya göre (PlateauLR) yapılır."""
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        if kind == "cosine":
            prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
            return 0.5 * (1 + math.cos(math.pi * prog))
        return 1.0
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


class PlateauLR:
    """Doğrulama makro F1 'patience' epoch iyileşmezse öğrenme oranını 'factor' ile çarpar.
    Isınma çarpanıyla birlikte çalışır: grupların temel öğrenme oranını (initial_lr) değiştirir."""

    def __init__(self, opt, sched, factor=0.5, patience=2, min_lr=1e-5, min_delta=1e-4):
        self.opt, self.sched = opt, sched
        self.factor, self.patience, self.min_lr, self.min_delta = factor, patience, min_lr, min_delta
        self.best, self.bad, self.n_reduced = -1.0, 0, 0

    def step(self, metric):
        if metric > self.best + self.min_delta:
            self.best, self.bad = metric, 0
            return False
        self.bad += 1
        if self.bad >= self.patience:
            self.bad = 0
            changed = False
            for i, g in enumerate(self.opt.param_groups):
                new = max(self.sched.base_lrs[i] * self.factor, self.min_lr)
                if new < self.sched.base_lrs[i]:
                    self.sched.base_lrs[i] = new
                    g["lr"] = new * self.sched.lr_lambdas[i](self.sched.last_epoch)
                    changed = True
            self.n_reduced += int(changed)
            return changed
        return False

    def state_dict(self):
        return {"best": self.best, "bad": self.bad, "n_reduced": self.n_reduced}

    def load_state_dict(self, d):
        self.best, self.bad, self.n_reduced = d["best"], d["bad"], d["n_reduced"]


class CsvLog:
    def __init__(self, path, resume=False):
        self.path = path
        self.keys = None
        if resume and path.exists():
            with open(path, newline="", encoding="utf-8") as f:
                r = csv.reader(f)
                self.keys = next(r, None)

    def write(self, row):
        new = self.keys is None
        if new:
            self.keys = list(row.keys())
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.keys, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max_rows", type=int, default=None, help="yalnızca kod denemesi için")
    ap.add_argument("--epochs", type=int, default=None, help="yalnızca kod denemesi için")
    ap.add_argument("--no_report", action="store_true")
    ap.add_argument("--benchmark", action="store_true",
                    help="hız ölçümü: birkaç yüz adım eğitip epoch süresini tahmin eder, hiçbir şey kaydetmez")
    args = ap.parse_args()

    cfg = load_config(args.config)
    T = cfg["train"]
    if args.epochs:
        T["epochs"] = args.epochs
    seed = args.seed
    out = run_dir_for(cfg, seed)
    if args.max_rows:
        out = out.parent / f"{out.name}_deneme"
    if (out / "summary.json").exists() and not args.benchmark:
        print(f"Bu eğitim zaten tamamlanmış: {out}\n(Yeniden çalıştırmak için bu klasörü sil.)")
        return

    set_seed(seed, deterministic=T.get("deterministic", True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(T.get("amp", True)) and device.type == "cuda"
    t_start = time.time()

    data = ProcessedData(cfg["data"]["proc_dir"], "train", device=device, max_rows=args.max_rows)
    meta = data.meta
    so = cfg["data"].get("split_override")
    if so:
        # E13 (görülmemiş epizot): bazı saldırı epizotlarının zaman aralıkları eğitimden ve doğrulamadan çıkarılmış
        # bölme dosyası (0 eğitim, 1 doğrulama, 3 dışarıda tutulan). Dosyanın SHA-256'sı ayarla eşleşmeli.
        sp_path = PROJECT_ROOT / so
        h = hashlib.sha256(sp_path.read_bytes()).hexdigest()
        assert h == cfg["data"].get("split_override_sha256"), f"bölme dosyası beklenenden farklı: {so}"
        sp_new = np.load(sp_path)
        if args.max_rows:
            sp_new = sp_new[: args.max_rows]
        assert len(sp_new) == data.n, "bölme dosyası veriyle aynı uzunlukta değil"
        data.split = sp_new
        print(f"Bölme dosyası: {so} (eğitim {int((sp_new == 0).sum()):,}, doğrulama {int((sp_new == 1).sum()):,}, "
              f"dışarıda {int((sp_new == 3).sum()):,})")
    idx_tr, idx_va = data.indices(0), data.indices(1)
    is_ctx = cfg["model"]["type"] in ("context", "tcn", "dnn_win", "lstm_win")   # pencere girdisi alan modeller
    W = cfg["model"].get("window", 1)
    # Değerlendirme batch'i: pencereli modelde dikkat belleği W² ile büyüdüğü için W'ye göre küçültülür
    EVAL_BS = max(128, int(T.get("eval_batch_tokens", 131072)) // W) if is_ctx else 8192

    # Eğitimde kullanılacak etiketler (E02: karıştırılmış etiket testi → yalnızca eğitim kısmı karıştırılır)
    y_used = data.y_t.clone()
    if T.get("shuffle_labels", False):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(idx_tr)
        y_np = data.y.copy()
        y_np[idx_tr] = data.y[perm]
        y_used = torch.from_numpy(y_np).to(device)

    # Model seçimi (en iyi epoch, erken durdurma, öğrenme oranı azaltma) için doğrulama maskesi.
    # "selection_exclude_unseen_forms": doğrulamada olup eğitim kısmında HİÇ görülmeyen (sınıf, çerçeve alt türü)
    # çiftlerine ait çerçeveler seçim ölçütünden çıkarılır. Kural yalnızca etiket ve çerçeve türüne bakar,
    # tahminlere bakmaz. Bu çerçeveler raporlarda ayrıca ölçülmeye devam eder (summary.json → selection).
    ts_cols = torch.as_tensor(meta["feature_groups"]["type_subtype"], device=device)
    ts_cats = np.array(meta["transforms"]["categories"]["type_subtype"])
    ts_all = ts_cats[data.X[:, ts_cols].argmax(1).cpu().numpy()].astype(np.int64)
    pair = data.y * 1000 + ts_all
    unseen_pair = ~np.isin(pair[idx_va], np.unique(pair[idx_tr]))
    sel_rule = bool(T.get("selection_exclude_unseen_forms", False))
    sel_mask = ~unseen_pair if sel_rule else np.ones(len(idx_va), dtype=bool)
    excluded_pairs = sorted({(CLASSES[int(c)], hex(int(t))) for c, t in zip(data.y[idx_va][unseen_pair], ts_all[idx_va][unseen_pair])})

    cw = torch.tensor(meta["class_weights"], dtype=torch.float32, device=device) if T.get("class_weights", True) else None

    # Damıtma: bağlam modelinin eğitim dosyasındaki her çerçeve için logitleri
    D = cfg.get("distill")
    teacher = None
    if D:
        tp = Path(D["soft_labels"])
        tp = tp if tp.is_absolute() else PROJECT_ROOT / tp
        teacher = torch.from_numpy(np.load(tp).astype(np.float32))
        if args.max_rows:
            teacher = teacher[: args.max_rows]
        assert len(teacher) == data.n, "yumuşak etiket sayısı veriyle uyuşmuyor"
        teacher = teacher.to(device)
        Tk, alpha = float(D["temperature"]), float(D["alpha"])
        # Öğretmen terimine de sınıf ağırlığı (gerçek sınıfın ağırlığı) uygulanır; aksi halde α büyüdükçe
        # dengesiz veri önlemi devre dışı kalır ve damıtmanın etkisi sınıf ağırlığının kaybından ayırt edilemez.
        kd_weighted = bool(D.get("class_weighted", True)) and cw is not None

    def inputs(idx):
        return data.windows(idx, W) if is_ctx else (data.frames(idx),)

    model = build_model(cfg, data.n_features).to(device)
    opt = make_optimizer(model, T["lr"], T["weight_decay"])
    steps_per_epoch = math.ceil(len(idx_tr) / T["batch_size"])
    total_steps = T["epochs"] * steps_per_epoch
    warmup = max(1, int(T.get("warmup_epochs", 0.1) * steps_per_epoch))
    lr_kind = T.get("lr_schedule", "plateau")
    sched = make_scheduler(opt, warmup, total_steps, lr_kind)
    plateau = PlateauLR(opt, sched, T.get("plateau_factor", 0.5), T.get("plateau_patience", 2),
                        T.get("min_lr", 1e-5), T.get("min_delta", 1e-4)) if lr_kind == "plateau" else None
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    eps = float(T.get("label_smoothing", 0.0))
    if eps > 0:
        # DİKKAT: PyTorch'un CrossEntropyLoss(weight=..., label_smoothing=...) birleşimi, yumuşatma payını da
        # sınıf ağırlıklarıyla çarpar; ağırlıklar çok farklı olduğunda (0,27 vs ~10) normal çerçevelerde bile
        # olasılık kütlesi saldırı sınıflarına itilir (ilk denemede P(normal) ≤ 0,31 çıktı). Bu yüzden
        # standart tanım elle uygulanır: hedef = (1-ε)·one-hot + ε/K, örnek ağırlığı = gerçek sınıfın ağırlığı.
        def ce(logits, y):
            logp = F.log_softmax(logits, 1)
            k = logits.shape[1]
            target = torch.full_like(logp, eps / k)
            target.scatter_(1, y.unsqueeze(1), 1 - eps + eps / k)
            per = -(target * logp).sum(1)
            if cw is None:
                return per.mean()
            w = cw[y]
            return (w * per).sum() / w.sum()
    else:
        ce = nn.CrossEntropyLoss(weight=cw)

    # Eğitim–doğrulama farkını izlemek için sabit bir eğitim alt örneği
    rng_sub = np.random.default_rng(12345)
    idx_sub = np.sort(rng_sub.choice(idx_tr, size=min(T.get("train_eval_subset", 200_000), len(idx_tr)), replace=False))

    start_epoch, best, best_epoch, bad = 1, -1.0, 0, 0
    resume_file = out / "checkpoints" / "last_full.pt"
    if args.resume and resume_file.exists():
        ck = torch.load(resume_file, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        if plateau is not None and "plateau" in ck:
            plateau.load_state_dict(ck["plateau"])
        start_epoch, best, best_epoch, bad = ck["epoch"] + 1, ck["best"], ck["best_epoch"], ck["bad"]
        torch.set_rng_state(ck["rng_cpu"].cpu())
        print(f"Kaldığı yerden devam: epoch {start_epoch}")

    if args.benchmark:
        _benchmark(model, opt, sched, scaler, ce, inputs, y_used, idx_tr, idx_va, T, device, use_amp,
                   steps_per_epoch, EVAL_BS, W if is_ctx else None)
        return
    for sub in ["preds", "checkpoints", "plots"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    # ---- kimlik kaydı -------------------------------------------------------
    rows, n_params = param_table(model)
    with open(out / "model.txt", "w", encoding="utf-8") as f:
        f.write(str(model) + "\n\nParametreler:\n")
        for n, s, k in rows:
            f.write(f"  {n:45s} {str(s):20s} {k:>10,}\n")
        f.write(f"\nToplam: {n_params:,}\n")
    write_json(out / "config_used.json", {
        "config": cfg, "seed": seed, "config_file": args.config, "started": now(), "device": str(device),
        "amp": use_amp, "env": env_info(), "code_sha256": code_fingerprints(),
        "meta_sha256": sha256_file(data.dir / "meta.json"), "input_sha256": meta["input_sha256"],
        "n_train": int(len(idx_tr)), "n_val": int(len(idx_va)), "steps_per_epoch": steps_per_epoch,
        "warmup_steps": warmup, "n_params": n_params, "max_rows_debug": args.max_rows,
        "soft_labels_sha256": sha256_file(tp) if D else None,
    })
    np.savez(out / "val_meta.npz", idx=idx_va, y=data.y[idx_va], segment=data.segment[idx_va],
             episode=data.episode[idx_va], time_epoch=data.time_epoch[idx_va],
             unseen_form=unseen_pair, selection_mask=sel_mask)

    steps_log = CsvLog(out / "steps.csv", resume=args.resume)
    epochs_log = CsvLog(out / "epochs.csv", resume=args.resume)

    # ---- tahmin yardımcıları -----------------------------------------------
    @torch.no_grad()
    def predict(idx_np, bs=None):
        bs = bs or EVAL_BS
        model.eval()
        outs = []
        for b in batch_iterator(idx_np, bs, shuffle=False, device=device):
            with torch.autocast(device.type, enabled=use_amp):
                outs.append(model(*inputs(b)).float())
        return torch.cat(outs)

    def eval_set(idx_np, labels_t):
        logits = predict(idx_np)
        yt = labels_t[torch.as_tensor(idx_np, device=device)]
        loss_w = F.cross_entropy(logits, yt, weight=cw).item()
        loss_u = F.cross_entropy(logits, yt).item()
        prob = torch.softmax(logits, 1).cpu().numpy()
        m = frame_metrics(yt.cpu().numpy(), prob)
        return prob, loss_w, loss_u, m

    print(f"Çıktı: {out}\nCihaz: {device} | AMP: {use_amp} | parametre: {n_params:,} | "
          f"eğitim {len(idx_tr):,}, doğrulama {len(idx_va):,} | {steps_per_epoch} adım/epoch")

    gstep = (start_epoch - 1) * steps_per_epoch
    epoch = start_epoch - 1
    for epoch in range(start_epoch, T["epochs"] + 1):
        model.train()
        t0 = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        gen = torch.Generator().manual_seed(seed * 1000 + epoch)
        sums = {"loss": 0.0, "ce": 0.0, "kd": 0.0}
        nb = 0
        tb = time.time()
        for b in batch_iterator(idx_tr, T["batch_size"], shuffle=True, generator=gen, device=device):
            with torch.autocast(device.type, enabled=use_amp):
                logits = model(*inputs(b))
            logits = logits.float()
            l_ce = ce(logits, y_used[b])
            if teacher is not None:
                q_t = F.softmax(teacher[b] / Tk, 1)
                kl = (q_t * (torch.log(q_t.clamp_min(1e-12)) - F.log_softmax(logits / Tk, 1))).sum(1)
                if kd_weighted:
                    w_kd = cw[y_used[b]]
                    l_kd = (w_kd * kl).sum() / w_kd.sum() * Tk * Tk
                else:
                    l_kd = kl.mean() * Tk * Tk
                loss = alpha * l_kd + (1 - alpha) * l_ce
            else:
                l_kd = torch.zeros((), device=device)
                loss = l_ce
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), T.get("grad_clip", 1.0))
            scaler.step(opt)
            scaler.update()
            sched.step()
            gstep += 1
            nb += 1
            sums["loss"] += loss.item(); sums["ce"] += l_ce.item(); sums["kd"] += l_kd.item()
            if gstep % T.get("log_every", 50) == 0:
                steps_log.write({"epoch": epoch, "step": gstep, "loss": loss.item(), "ce": l_ce.item(),
                                 "kd": l_kd.item(), "lr": opt.param_groups[0]["lr"],
                                 "grad_norm": float(gnorm), "sec_per_batch": (time.time() - tb) / T.get("log_every", 50)})
                tb = time.time()
        train_sec = time.time() - t0

        # ---- epoch sonu ölçümleri --------------------------------------------
        prob_va, vl_w, vl_u, mv = eval_set(idx_va, data.y_t)
        msel = frame_metrics(data.y[idx_va][sel_mask], prob_va[sel_mask])
        sel_f1 = msel["macro_f1"]
        _, sl_w, _, ms = eval_set(idx_sub, y_used)
        np.save(out / "preds" / f"val_e{epoch:02d}.npy", prob_va.astype(np.float16))
        torch.save(model.state_dict(), out / "checkpoints" / f"epoch_{epoch:02d}.pt")
        row = {"epoch": epoch, "time": now(), "lr_end": opt.param_groups[0]["lr"],
               "lr_reductions": plateau.n_reduced if plateau is not None else 0,
               "train_loss": sums["loss"] / nb, "train_ce": sums["ce"] / nb, "train_kd": sums["kd"] / nb,
               "trainsub_loss": sl_w, "val_loss": vl_w, "val_loss_unweighted": vl_u,
               "train_sec": train_sec, "epoch_sec": time.time() - t0,
               "gpu_peak_mb": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0}
        row.update({f"val_{k}": v for k, v in mv.items() if k != "confusion"})
        row.update({f"trainsub_{k}": v for k, v in ms.items() if k != "confusion"})
        row["val_sel_macro_f1"] = sel_f1
        row.update({f"val_sel_{c}_f1": msel[f"{c}_f1"] for c in CLASSES})
        row["val_unseen_form_pred_normal"] = int((prob_va[unseen_pair].argmax(1) == 0).sum())
        if teacher is not None:
            with torch.no_grad():
                st = predict(idx_sub).argmax(1)
                tt = teacher[torch.as_tensor(idx_sub, device=device)].argmax(1)
                row["teacher_agreement_trainsub"] = (st == tt).float().mean().item()
        epochs_log.write(row)
        with open(out / "confusion_by_epoch.jsonl", "a", encoding="utf-8") as f:
            f.write(f'{{"epoch": {epoch}, "val": {mv["confusion"]}}}\n')

        lr_reduced = plateau.step(sel_f1) if plateau is not None else False
        improved = sel_f1 > best + T.get("min_delta", 1e-4)
        if improved:
            best, best_epoch, bad = sel_f1, epoch, 0
            torch.save(model.state_dict(), out / "checkpoints" / "best.pt")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "best_epoch": best_epoch,
                    "bad": bad, "rng_cpu": torch.get_rng_state(),
                    "plateau": plateau.state_dict() if plateau is not None else None}, resume_file)
        f1s = " ".join(f"{c[:5]}={mv[f'{c}_f1']:.3f}" for c in CLASSES)
        print(f"epoch {epoch:2d} | {row['epoch_sec']:5.0f} sn | eğitim kaybı {row['train_loss']:.4f} | "
              f"doğr. kaybı {vl_w:.4f} | doğr. makro F1 {mv['macro_f1']:.4f} ({f1s}) | "
              f"eğitim-alt makro F1 {ms['macro_f1']:.4f}"
              + (f" | seçim F1 {sel_f1:.4f}" if sel_rule else "") + ("  *en iyi*" if improved else ""))
        if lr_reduced:
            print(f"         öğrenme oranı düşürüldü → {opt.param_groups[0]['lr']:.2e} (sonraki epoch'tan itibaren)")
        if bad >= T.get("patience", 5):
            print(f"Erken durdurma: {T.get('patience', 5)} epoch boyunca iyileşme yok"
                  + (" (seçim ölçütü: görülmemiş biçimler hariç makro F1)." if sel_rule else "."))
            break

    # ---- en iyi modelle son ölçümler ---------------------------------------
    model.load_state_dict(torch.load(out / "checkpoints" / "best.pt", map_location=device))
    prob_va, vl_w, vl_u, mv = eval_set(idx_va, data.y_t)
    np.save(out / "preds" / "val_best.npy", prob_va.astype(np.float16))
    msel = frame_metrics(data.y[idx_va][sel_mask], prob_va[sel_mask])
    pred = prob_va.argmax(1)
    sl = slice_metrics(data.y[idx_va], pred, data.segment[idx_va], data.episode[idx_va], data.time_epoch[idx_va])
    _write_rows(out / "slices.csv", sl)

    # Özellik önemi (permutation importance): her özgün özellik doğrulamada karıştırılır
    imp = []
    X_orig = data.X
    g = torch.Generator().manual_seed(seed)
    va_t = torch.as_tensor(idx_va, device=device)
    for gname, cols in meta["feature_groups"].items():
        Xp = X_orig.clone()
        perm = va_t[torch.randperm(len(va_t), generator=g).to(device)]
        cols_t = torch.as_tensor(cols, device=device)
        Xp[va_t.unsqueeze(1), cols_t] = X_orig[perm.unsqueeze(1), cols_t]
        data.X = Xp
        m_p = frame_metrics(data.y[idx_va], torch.softmax(predict(idx_va), 1).cpu().numpy())
        data.X = X_orig
        del Xp
        r = {"feature": gname, "macro_f1_drop": mv["macro_f1"] - m_p["macro_f1"]}
        r.update({f"{c}_f1_drop": mv[f"{c}_f1"] - m_p[f"{c}_f1"] for c in CLASSES})
        imp.append(r)
    _write_rows(out / "importance.csv", sorted(imp, key=lambda r: -r["macro_f1_drop"]))

    # Bağlam modeli: "yalnızca son çerçeve" ablasyonu (önceki çerçeveler sıfırlanır)
    last_only = None
    if is_ctx:
        @torch.no_grad()
        def predict_last_only(idx_np, bs=None):
            bs = bs or EVAL_BS
            model.eval()
            outs = []
            for b in batch_iterator(idx_np, bs, shuffle=False, device=device):
                xw, valid = data.windows(b, W)
                valid = torch.zeros_like(valid); valid[:, -1] = True
                xw = xw * valid.unsqueeze(-1).to(xw.dtype)
                with torch.autocast(device.type, enabled=use_amp):
                    outs.append(model(xw, valid).float())
            return torch.cat(outs)
        last_only = frame_metrics(data.y[idx_va], torch.softmax(predict_last_only(idx_va), 1).cpu().numpy())
        last_only = {k: v for k, v in last_only.items() if k != "confusion"}
        # eğitim kısmındaki başarı (ezber kontrolü → çapraz tahmin kararı)

    # Çıkarım süresi (çerçeve başına)
    timing = _inference_timing(model, inputs, idx_va, device, use_amp)
    size_kb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024

    _, trl_w, _, mtr = eval_set(idx_sub, y_used)
    summary = {
        "exp_id": cfg["exp_id"], "name": cfg["name"], "variant": cfg.get("variant", "main"), "seed": seed,
        "finished": now(), "total_minutes": (time.time() - t_start) / 60, "best_epoch": best_epoch,
        "epochs_run": epoch, "n_params": n_params, "model_size_kb": size_kb, "inference": timing,
        "val": {k: v for k, v in mv.items()}, "val_loss": vl_w,
        "trainsub_at_best": {k: v for k, v in mtr.items() if k != "confusion"},
        "slices_detected": {c: f"{sum(r['detected'] for r in sl if r['class'] == c)}/{sum(1 for r in sl if r['class'] == c)}"
                            for c in CLASSES[1:]},
        "last_frame_only_ablation": last_only,
        "selection": {
            "rule": ("macro-F1 on validation excluding (class, frame subtype) pairs never seen in the training part"
                     if sel_rule else "macro-F1 on all validation frames"),
            "exclude_unseen_forms": sel_rule,
            "unseen_form_pairs": [list(p) for p in excluded_pairs],
            "n_unseen_form_frames": int(unseen_pair.sum()),
            "n_selection_frames": int(sel_mask.sum()),
            "val_selection": {k: v for k, v in msel.items() if k != "confusion"},
            "unseen_form_predicted_as": {c: int((pred[unseen_pair] == i).sum()) for i, c in enumerate(CLASSES)},
        },
        "debug_max_rows": args.max_rows,
    }
    write_json(out / "summary.json", summary)
    if not args.max_rows:
        reg = {"exp_id": cfg["exp_id"], "name": cfg["name"], "variant": cfg.get("variant", "main"), "seed": seed,
               "date": now(), "model": cfg["model"]["type"], "best_epoch": best_epoch, "epochs_run": epoch,
               "val_macro_f1": round(mv["macro_f1"], 4), "val_sel_macro_f1": round(msel["macro_f1"], 4),
               "selection_rule": "excl_unseen_forms" if sel_rule else "all_val",
               "teacher": Path(D["soft_labels"]).parent.name if D else "", "T": D["temperature"] if D else "",
               "alpha": D["alpha"] if D else "",
               **{f"val_{c}_f1": round(mv[f"{c}_f1"], 4) for c in CLASSES},
               "val_normal_far": round(mv["normal_far"], 5) if "normal_far" in mv else "",
               "val_binary_far": round(mv["binary_far"], 5),
               "trainsub_macro_f1": round(mtr["macro_f1"], 4), "n_params": n_params,
               "minutes": round(summary["total_minutes"], 1), "folder": str(out.relative_to(PROJECT_ROOT))}
        append_registry(reg)
    print(f"\nBitti. En iyi epoch {best_epoch}, doğrulama makro F1 {mv['macro_f1']:.4f}"
          f" (seçim F1 {msel['macro_f1']:.4f}; görülmemiş biçim çerçeveleri {int(unseen_pair.sum())}). "
          f"Süre {summary['total_minutes']:.1f} dk.\nKlasör: {out}")

    if not args.no_report:
        try:
            from plots import make_report
            make_report(out)
            print(f"Rapor: {out / 'rapor.html'}")
        except Exception as e:  # rapor hatası eğitimi geçersiz kılmaz
            print(f"UYARI: rapor üretilemedi ({e}). Sonra 'python src/plots.py {out}' ile tekrar deneyin.")


def _benchmark(model, opt, sched, scaler, ce, inputs, y_used, idx_tr, idx_va, T, device, use_amp,
               steps_per_epoch, eval_bs, W, n_steps=200):
    """Hız ölçümü: n_steps eğitim adımı + doğrulamanın bir kısmında tahmin; epoch ve eğitim süresini tahmin eder."""
    model.train()
    gen = torch.Generator().manual_seed(0)
    it = batch_iterator(idx_tr, T["batch_size"], shuffle=True, generator=gen, device=device)
    for i, b in enumerate(it):            # ısınma (ilk adımlar yavaştır)
        if i == 20:
            break
        with torch.autocast(device.type, enabled=use_amp):
            loss = ce(model(*inputs(b)).float(), y_used[b])
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    if device.type == "cuda":
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for i, b in enumerate(it):
        if i == n_steps:
            break
        with torch.autocast(device.type, enabled=use_amp):
            loss = ce(model(*inputs(b)).float(), y_used[b])
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
    if device.type == "cuda":
        torch.cuda.synchronize()
    per_step = (time.time() - t0) / n_steps
    model.eval()
    n_eval = min(len(idx_va), eval_bs * 10)
    t0 = time.time()
    with torch.no_grad():
        for b in batch_iterator(idx_va[:n_eval], eval_bs, shuffle=False, device=device):
            with torch.autocast(device.type, enabled=use_amp):
                model(*inputs(b))
    if device.type == "cuda":
        torch.cuda.synchronize()
    per_eval_frame = (time.time() - t0) / n_eval
    epoch_train = per_step * steps_per_epoch
    epoch_eval = per_eval_frame * (len(idx_va) + T.get("train_eval_subset", 200_000))
    ep = epoch_train + epoch_eval
    mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0
    print(f"\nHIZ ÖLÇÜMÜ ({'W=' + str(W) if W else 'tek çerçeve'}, {device}, AMP {use_amp})")
    print(f"  eğitim adımı: {per_step * 1000:.1f} ms  → eğitim kısmı ~{epoch_train / 60:.1f} dk/epoch")
    print(f"  değerlendirme: ~{epoch_eval / 60:.1f} dk/epoch (doğrulama + eğitim alt örneği)")
    print(f"  TOPLAM ~{ep / 60:.1f} dk/epoch | en yüksek GPU belleği {mem:.0f} MB")
    print(f"  Tahmini eğitim süresi: 15 epoch ≈ {15 * ep / 3600:.1f} sa, 25 epoch ≈ {25 * ep / 3600:.1f} sa, 40 epoch ≈ {40 * ep / 3600:.1f} sa")


def _write_rows(path, rows):
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def _inference_timing(model, inputs, idx_va, device, use_amp):
    model.eval()
    res = {}
    for bs, n_batches in [(1, 300), (1024, 20)]:
        idx = torch.as_tensor(idx_va[: bs * n_batches], device=device)
        batches = [idx[i:i + bs] for i in range(0, len(idx), bs)]
        for b in batches[:5]:   # ısınma
            model(*inputs(b))
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for b in batches:
            with torch.autocast(device.type, enabled=use_amp):
                model(*inputs(b))
        if device.type == "cuda":
            torch.cuda.synchronize()
        res[f"us_per_frame_batch{bs}"] = (time.perf_counter() - t) / len(idx) * 1e6
    res["device"] = str(device)
    return res


if __name__ == "__main__":
    main()

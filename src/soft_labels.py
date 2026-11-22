"""Öğretmenin cevapları (yumuşak etiketler): eğitilmiş bağlam modellerinin eğitim dosyasındaki
HER çerçeve için logitleri (float32). Damıtma (E06) bu dosyayı kullanır.

Çalıştırma:
    python src/soft_labels.py E05b_baglam_ls0/W128
    python src/soft_labels.py E05_baglam_son/W128

Ne yapar:
  1. Verilen deneyin tüm seed'lerini (seed0..4) best.pt'den yükler, eğitim dosyasının tüm çerçevelerinde
     (eğitim kısmı + doğrulama) logit üretir. Test dosyasına HİÇ dokunulmaz.
  2. Doğruluk kontrolü: her seed'in doğrulama tahminleri, eğitim sırasında kaydedilen val_best.npy ile
     karşılaştırılır (model doğru yüklendi mi?).
  3. Seed'lerin logit ortalamasını öğretmen olarak kaydeder.
  4. Ön kayıttaki kontrol: sınıf bazında, T = 2, 4, 8'de öğretmen cevaplarının ortalama entropisi
     eğitim kısmında ve doğrulamada (görülmemiş biçimler hariç) karşılaştırılır. Herhangi bir sınıfta
     eğitim entropisi doğrulamanın yarısından azsa UYARI verilir (→ çapraz tahmin gerekir).

Çıktı: results/teacher/<deney>_<varyant>/
    logits_seed<k>.npy   (N, 4) float32
    logits_mean.npy      (N, 4) float32  — öğretmen
    report.json          kontroller ve özet
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, PROJECT_ROOT, code_fingerprints, now, write_json  # noqa: E402
from data import ProcessedData, batch_iterator  # noqa: E402
from metrics import frame_metrics  # noqa: E402
from models import build_model  # noqa: E402

TEMPS = (1, 2, 4, 8)


def entropy(logits, T):
    z = logits / T
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    return -(p * np.log(np.clip(p, 1e-30, 1))).sum(1)


@torch.no_grad()
def run_logits(model, data, W, idx_all, bs, device, use_amp):
    model.eval()
    out = np.empty((len(idx_all), len(CLASSES)), dtype=np.float32)
    pos = 0
    for b in batch_iterator(idx_all, bs, shuffle=False, device=device):
        xw, valid = data.windows(b, W)
        with torch.autocast(device.type, enabled=use_amp):
            lg = model(xw, valid)
        lg = lg.float().cpu().numpy()
        out[pos:pos + len(lg)] = lg
        pos += len(lg)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="ör. E05b_baglam_ls0/W128 (results/runs altında)")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--max_rows", type=int, default=None, help="yalnızca kod denemesi için")
    args = ap.parse_args()

    base = PROJECT_ROOT / "results" / "runs" / args.run
    seeds = [int(s) for s in args.seeds.split(",")]
    out_dir = PROJECT_ROOT / "results" / "teacher" / args.run.replace("/", "_").replace("\\", "_")
    if args.max_rows:
        out_dir = out_dir.parent / (out_dir.name + "_deneme")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    cfg0 = json.loads((base / f"seed{seeds[0]}" / "config_used.json").read_text(encoding="utf-8"))["config"]
    data = ProcessedData(cfg0["data"]["proc_dir"], "train", device=device, max_rows=args.max_rows)
    idx_all = np.arange(data.n)
    sp = data.split
    W = cfg0["model"]["window"]
    bs = max(128, int(cfg0["train"].get("eval_batch_tokens", 131072)) // W)
    print(f"Öğretmen: {args.run} | seed'ler {seeds} | çerçeve {data.n:,} (eğitim {int((sp == 0).sum()):,}, "
          f"doğrulama {int((sp == 1).sum()):,}) | W={W} | cihaz {device}")

    # görülmemiş biçim maskesi (train.py ile aynı kural)
    ts_cols = torch.as_tensor(data.meta["feature_groups"]["type_subtype"], device=device)
    ts_cats = np.array(data.meta["transforms"]["categories"]["type_subtype"])
    ts_all = ts_cats[data.X[:, ts_cols].argmax(1).cpu().numpy()].astype(np.int64)
    pair = data.y * 1000 + ts_all
    unseen = ~np.isin(pair, np.unique(pair[sp == 0]))
    va_sel = (sp == 1) & ~unseen

    report = {"teacher": args.run, "created": now(), "seeds": {}, "device": str(device),
              "code_sha256": code_fingerprints(), "n_frames": int(data.n)}
    all_logits = []
    for s in seeds:
        d = base / f"seed{s}"
        cfg = json.loads((d / "config_used.json").read_text(encoding="utf-8"))["config"]
        assert cfg["model"] == cfg0["model"], "seed'lerin model ayarları farklı"
        model = build_model(cfg, data.n_features).to(device)
        model.load_state_dict(torch.load(d / "checkpoints" / "best.pt", map_location=device))
        t0 = time.time()
        lg = run_logits(model, data, W, idx_all, bs, device, use_amp)
        np.save(out_dir / f"logits_seed{s}.npy", lg)
        all_logits.append(lg)
        # doğru yüklendi mi: kaydedilmiş doğrulama tahminleriyle karşılaştır
        info = {"minutes": (time.time() - t0) / 60}
        if not args.max_rows:
            vm = np.load(d / "val_meta.npz")
            ref = np.load(d / "preds" / "val_best.npy").astype(np.float32)
            pv = lg[vm["idx"]].argmax(1)
            info["val_argmax_agreement_with_saved"] = float((pv == ref.argmax(1)).mean())
        m_tr = frame_metrics(data.y[sp == 0], torch.softmax(torch.from_numpy(lg[sp == 0]), 1).numpy())
        m_va = frame_metrics(data.y[va_sel], torch.softmax(torch.from_numpy(lg[va_sel]), 1).numpy())
        info["train_macro_f1"], info["val_sel_macro_f1"] = m_tr["macro_f1"], m_va["macro_f1"]
        report["seeds"][s] = info
        print(f"  seed {s}: {info['minutes']:.1f} dk | eğitim makro F1 {m_tr['macro_f1']:.4f} | doğrulama seçim F1 "
              f"{m_va['macro_f1']:.4f}" + (f" | kayıtlı tahminlerle uyum {info['val_argmax_agreement_with_saved']:.5f}"
                                          if "val_argmax_agreement_with_saved" in info else ""))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    mean = np.mean(all_logits, 0).astype(np.float32)
    np.save(out_dir / "logits_mean.npy", mean)
    pm = torch.softmax(torch.from_numpy(mean), 1).numpy()
    report["mean_train_macro_f1"] = frame_metrics(data.y[sp == 0], pm[sp == 0])["macro_f1"]
    report["mean_val_sel_macro_f1"] = frame_metrics(data.y[va_sel], pm[va_sel])["macro_f1"]
    report["mean_train_label_agreement"] = float((pm[sp == 0].argmax(1) == data.y[sp == 0]).mean())

    # ön kayıt kontrolü: eğitim vs doğrulama entropisi (sınıf bazında)
    ent = {}
    flags = []
    for T in TEMPS:
        e = entropy(mean, T)
        ent[T] = {}
        for i, c in enumerate(CLASSES):
            tr, va = e[(sp == 0) & (data.y == i)], e[va_sel & (data.y == i)]
            if len(tr) == 0 or len(va) == 0:
                continue
            r = float(tr.mean() / va.mean()) if va.mean() > 0 else float("nan")
            ent[T][c] = {"train": float(tr.mean()), "val": float(va.mean()), "ratio_train_over_val": r}
            if T in (2, 4, 8) and r < 0.5:
                flags.append(f"T={T} {c}: train entropy {tr.mean():.4f} < 0.5 × val {va.mean():.4f}")
    if not any(ent[T] for T in TEMPS):
        flags.append("no class could be compared (no training or validation frames)")
    report["entropy_by_class"] = ent
    # hedef dışı olasılık yapısı (T=4, doğru tahmin edilen eğitim çerçeveleri)
    z = mean / 4
    p4 = np.exp(z - z.max(1, keepdims=True)); p4 /= p4.sum(1, keepdims=True)
    struct = {}
    for i, c in enumerate(CLASSES):
        m = (sp == 0) & (data.y == i) & (pm.argmax(1) == i)
        if m.any():
            struct[c] = {CLASSES[j]: float(p4[m, j].mean()) for j in range(len(CLASSES))}
    report["non_target_T4_train"] = struct
    report["flags"] = flags
    report["out_of_fold_needed"] = bool(flags)
    write_json(out_dir / "report.json", report)

    print(f"\nÖğretmen (seed ortalaması): eğitim makro F1 {report['mean_train_macro_f1']:.4f}, "
          f"doğrulama seçim F1 {report['mean_val_sel_macro_f1']:.4f}")
    print("Ortalama entropi (nat), eğitim / doğrulama:")
    for T in TEMPS:
        print(f"  T={T}: " + " | ".join(f"{c[:5]} {v['train']:.4f}/{v['val']:.4f} (×{v['ratio_train_over_val']:.2f})"
                                        for c, v in ent[T].items()))
    print("T=4'te hedef dışı olasılıklar (eğitim, doğru tahminler):")
    for c, v in struct.items():
        print(f"  {c:13s} " + " ".join(f"{k[:5]}={x:.4f}" for k, x in v.items()))
    print("\n" + ("UYARI: " + "; ".join(flags) + "\n→ ön kayda göre çapraz tahmin (out-of-fold) gerekir."
                  if flags else "Kontrol geçti: öğretmen eğitim verisinde belirgin biçimde daha emin değil."))
    print(f"Kaydedildi: {out_dir}")


if __name__ == "__main__":
    main()

"""Kontrollü hız ölçümü: makaledeki bütün sinir ağı modelleri AYNI bilgisayarda, aynı koşullarda.

Eğitim sırasında kaydedilen süreler farklı ekran kartlarında (RTX 3050, L4, A100) ölçüldü → karşılaştırılamaz.
Bu betik her mimarinin seed 0 modelini (best.pt) yükler ve yalnızca modelin hesaplama süresini ölçer.

Çalıştırma (proje klasöründe, bilgisayarda; başka ağır iş açık olmasın, dizüstüyse prize takılı olsun):
    python src/benchmark_speed.py              (CPU 1 çekirdek + varsa ekran kartı)
    python src/benchmark_speed.py --quick      (kod denemesi: çok az tekrar)

Ölçülenler (her model, her cihaz):
  - Akış gecikmesi: her yeni çerçevede tek karar (batch = 1). Girdi = o çerçeve + geçmiş W-1 çerçeve,
    doğrulama verisinden gerçek pencereler. Isınmadan sonra çağrı başına süre → medyan ve %95'lik dilim (µs).
  - Toplu işlem hızı: 1024 çerçevelik batch'lerle saniyede çerçeve.
  - Her ölçüm 3 tur, modeller her turda karışık sırayla (ısı/frekans kaymasını dağıtmak için); turların medyanı.
  - Sayısal hassasiyet her yerde float32 (AMP yok) → cihazlar arası adil.
Ölçülmeyen: pencere tamponunu doldurma maliyeti (tüm modellerde aynı, ihmal edilebilir), veri okuma.
Damıtmalı modeller damıtmasızlarla aynı mimaride → hızları aynı, ayrıca ölçülmez.
Ağaç modeli kaydedilmediği için burada yok; kendi CPU ölçümü (run_tree.py) ayrıca raporlanır.

Çıktı: results/karsilastirma/speed_benchmark.csv ve speed_benchmark_env.json. Test setine dokunulmaz.
"""

import argparse
import csv
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROJECT_ROOT, now  # noqa: E402
from data import ProcessedData  # noqa: E402
from models import build_model  # noqa: E402

RUNS = PROJECT_ROOT / "results" / "runs"
OUT = PROJECT_ROOT / "results" / "karsilastirma"
CTX_TYPES = ("context", "tcn", "dnn_win", "lstm_win")

# (ad, aile, pencere, klasör) — compare_models.py KAYIT listesinin damıtmasız, ana şekillerdeki modelleri
MODELLER = [
    ("CNN",              "CNN",         1,   "E03_cnn_damitmasiz/ls01"),
    ("DNN",              "DNN",         1,   "E08_dnn/tek_damitmasiz"),
    ("LSTM",             "LSTM",        1,   "E10_LSTM_tekcerceve/LSTM_tekcerceve_damitmasiz"),
    ("TCN W4",           "TCN",         4,   "E09a_TCN_pencere_izgarasi/TCN_pencere04_damitmasiz"),
    ("TCN W8",           "TCN",         8,   "E09a_TCN_pencere_izgarasi/TCN_pencere08_damitmasiz"),
    ("TCN W16",          "TCN",         16,  "E07_tcn16/damitmasiz"),
    ("TCN W32",          "TCN",         32,  "E09a_TCN_pencere_izgarasi/TCN_pencere32_damitmasiz"),
    ("TCN W64",          "TCN",         64,  "E09a_TCN_pencere_izgarasi/TCN_pencere64_damitmasiz"),
    ("LSTM W4",          "LSTM",        4,   "E09b_LSTM_pencere_izgarasi/LSTM_pencere04_damitmasiz"),
    ("LSTM W16",         "LSTM",        16,  "E09b_LSTM_pencere_izgarasi/LSTM_pencere16_damitmasiz"),
    ("LSTM W64",         "LSTM",        64,  "E09b_LSTM_pencere_izgarasi/LSTM_pencere64_damitmasiz"),
    ("DNN W4",           "DNN",         4,   "E09c_DNN_pencere_izgarasi/DNN_pencere04_damitmasiz"),
    ("DNN W8",           "DNN",         8,   "E09c_DNN_pencere_izgarasi/DNN_pencere08_damitmasiz"),
    ("DNN W16",          "DNN",         16,  "E08_dnn/w16_damitmasiz"),
    ("Transformer W16",  "Transformer", 16,  "E11_Transformer_pencere_kontrolu/Transformer_pencere16_ls0"),
    ("Transformer W64",  "Transformer", 64,  "E11_Transformer_pencere_kontrolu/Transformer_pencere64_ls0"),
    ("Transformer W128", "Transformer", 128, "E05b_baglam_ls0/W128"),
]


def load(rel, n_features, device):
    d = RUNS / rel / "seed0"
    cfg = json.loads((d / "config_used.json").read_text(encoding="utf-8"))["config"]
    model = build_model(cfg, n_features)
    model.load_state_dict(torch.load(d / "checkpoints" / "best.pt", map_location="cpu"))
    model = model.to(device).float().eval()
    n_params = sum(p.numel() for p in model.parameters())
    size_kb = sum(p.numel() * p.element_size() for p in model.state_dict().values()) / 1024
    return model, cfg, n_params, size_kb


def make_inputs(data, cfg, idx, device):
    """Doğrulama çerçevelerinden gerçek girdiler (CPU'da kurulur, sonra cihaza)."""
    t = torch.as_tensor(idx, dtype=torch.long)
    if cfg["model"]["type"] in CTX_TYPES:
        xw, valid = data.windows(t, cfg["model"]["window"])
        return (xw.to(device), valid.to(device))
    return (data.frames(t).to(device),)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def latency(model, inp, device, n_warm, n_rep):
    """batch = 1: her çağrı ayrı ölçülür (akışta her yeni çerçeve için bir karar)."""
    n = inp[0].shape[0]
    one = [tuple(a[i:i + 1] for a in inp) for i in range(n)]
    for i in range(n_warm):
        model(*one[i % n])
    _sync(device)
    ts = []
    for i in range(n_rep):
        x = one[i % n]
        t0 = time.perf_counter()
        model(*x)
        _sync(device)
        ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    return statistics.median(ts), ts[int(0.95 * (len(ts) - 1))]


@torch.inference_mode()
def throughput(model, inp, device, bs, n_batches):
    n = inp[0].shape[0]
    batches = [tuple(a[s:s + bs] for a in inp) for s in range(0, n - bs + 1, bs)][:n_batches]
    for b in batches[:2]:
        model(*b)
    _sync(device)
    t0 = time.perf_counter()
    for b in batches:
        model(*b)
    _sync(device)
    return len(batches) * bs / (time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="kod denemesi: çok az tekrar, sonuç kaydedilmez")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--no_gpu", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    data = ProcessedData("data/processed", "train", device="cpu")
    va = data.indices(1)
    n_frames = 1024 * (4 if args.quick else 16)
    start = int(rng.integers(0, len(va) - n_frames))
    idx = va[start:start + n_frames]          # ardışık doğrulama çerçeveleri (gerçek pencereler)

    devices = [("cpu", 1)]
    if torch.cuda.is_available() and not args.no_gpu:
        devices.append(("cuda", None))
    W_, R_ = (20, 100) if args.quick else (200, 2000)      # gecikme: ısınma, tekrar
    NB = {"cpu": 4 if args.quick else 12, "cuda": 4 if args.quick else 16}
    rounds = 1 if args.quick else args.rounds

    avail = [m for m in MODELLER if (RUNS / m[3] / "seed0" / "checkpoints" / "best.pt").exists()]
    missing = [m[0] for m in MODELLER if m not in avail]
    if missing:
        print("UYARI: modeli bulunamadı, atlanıyor:", ", ".join(missing))

    rows = []
    for dev_name, threads in devices:
        device = torch.device(dev_name)
        if threads:
            torch.set_num_threads(threads)
        label = f"{dev_name} ({threads} thread)" if threads else torch.cuda.get_device_name(0)
        print(f"\n=== {label} ===")
        loaded = {}
        for name, fam, W, rel in avail:
            model, cfg, n_params, size_kb = load(rel, data.n_features, device)
            loaded[name] = (model, make_inputs(data, cfg, idx, device), n_params, size_kb, fam, W)
        res = {name: {"lat_med": [], "lat_p95": [], "thr": []} for name in loaded}
        for r in range(rounds):
            order = list(loaded)
            rng.shuffle(order)
            for name in order:
                model, inp, *_ = loaded[name]
                med, p95 = latency(model, inp, device, W_, R_)
                thr = throughput(model, inp, device, 1024, NB[dev_name])
                res[name]["lat_med"].append(med); res[name]["lat_p95"].append(p95); res[name]["thr"].append(thr)
            print(f"  tur {r + 1}/{rounds} bitti")
        for name, (model, inp, n_params, size_kb, fam, W) in loaded.items():
            row = {"model": name, "family": fam, "window": W, "params": n_params, "size_kb": round(size_kb, 1),
                   "device": label, "latency_median_us": round(statistics.median(res[name]["lat_med"]), 1),
                   "latency_p95_us": round(statistics.median(res[name]["lat_p95"]), 1),
                   "throughput_frames_per_s": round(statistics.median(res[name]["thr"])),
                   "latency_round_spread_pct": round(100 * (max(res[name]["lat_med"]) - min(res[name]["lat_med"]))
                                                     / statistics.median(res[name]["lat_med"]), 1)}
            rows.append(row)
            print(f"  {name:17s} {n_params:>7d} param | gecikme medyan {row['latency_median_us']:8.1f} µs "
                  f"(p95 {row['latency_p95_us']:8.1f}) | {row['throughput_frames_per_s']:>10,d} çerçeve/s "
                  f"| turlar arası fark %{row['latency_round_spread_pct']}")
        del loaded
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.quick:
        print("\n--quick: sonuç kaydedilmedi.")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "speed_benchmark.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    env = {"created": now(), "python": platform.python_version(), "torch": torch.__version__,
           "platform": platform.platform(), "processor": platform.processor(),
           "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "rounds": rounds, "latency_warmup": W_, "latency_repeats": R_, "throughput_batch": 1024,
           "n_input_frames": n_frames, "precision": "float32", "models_seed": 0}
    (OUT / "speed_benchmark_env.json").write_text(json.dumps(env, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nKaydedildi: {OUT / 'speed_benchmark.csv'}")


if __name__ == "__main__":
    main()

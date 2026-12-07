"""Hesaplama karmaşıklığı: her model için TEK BİR KARAR (bir yeni çerçeve) başına kayan nokta işlemi (FLOP),
parametre sayısı, model boyutu ve tutulması gereken girdi tamponu; kontrollü hız ölçümüyle birleştirilir.

FLOP = çarpma ve toplama ayrı sayılır (1 çarp-topla = 2 FLOP). Ölçüm torch.utils.flop_counter ile, batch = 1:
  - Transformer'da PyTorch'un hızlı yolu kapatılır ki dikkat ve doğrusal katmanlar sayılabilsin
    (sayım analitik formülle birebir aynı: girdi + L·(W·2(4d² + 2d·ff) + 4W²d) + çıkış).
  - LSTM sayaçta görünmediği için analitik: adım başına 2·4h(in + h), adım sayısı T (tek çerçeve LSTM'de T = 36
    özellik, girdi 1; pencereli LSTM'de T = W, girdi 37).
Sıralama: her karar tüm pencereyi yeniden işler (akışta önbellek yok; makaledeki gecikme ölçümüyle aynı koşul).
Asimptotik: DNN-W O(W·F·h), TCN O(W·C²·k·L), LSTM-W O(W·h·(F+h)), Transformer O(L·(W·d² + W²·d)).

Çalıştırma:  python src/complexity.py
Çıktı:       results/karsilastirma/complexity.csv  (speed_benchmark.csv varsa gecikme ve hız sütunları eklenir)
"""

import csv
import json
import sys
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import build_model  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "karsilastirma"
CTX = ("context", "tcn", "dnn_win", "lstm_win")
F = 36


def model_list():
    src = (ROOT / "src" / "benchmark_speed.py").read_text(encoding="utf-8")
    ns = {}
    exec(src[src.index("MODELLER = ["):src.index("]\n\n\ndef load") + 1], ns)   # aynı model listesi
    return ns["MODELLER"]


def lstm_flops(cfg, W):
    t = cfg["model"]["type"]
    if t == "lstm":                       # tek çerçeve: 36 özellik dizi gibi, girdi 1, h = 64
        h, inp, T = cfg["model"].get("hidden", 64), 1, F
    else:                                 # pencere: W adım, girdi 36 + geçerlilik, h = 128
        h, inp, T = cfg["model"].get("hidden", 128), F + 1, W
    return T * 2 * 4 * h * (inp + h) + 2 * h * 4


def main():
    torch.backends.mha.set_fastpath_enabled(False)
    rows = []
    speed = {}
    sp = OUT / "speed_benchmark.csv"
    if sp.exists():
        for r in csv.DictReader(open(sp, encoding="utf-8")):
            speed[(r["model"], "cpu" if r["device"].startswith("cpu") else "gpu")] = r
    for name, fam, W, rel in model_list():
        cf = ROOT / "results" / "runs" / rel / "seed0" / "config_used.json"
        cfg = json.loads(cf.read_text(encoding="utf-8"))["config"]
        m = build_model(cfg, F).eval()
        t = cfg["model"]["type"]
        x = (torch.zeros(1, W, F), torch.ones(1, W, dtype=torch.bool)) if t in CTX else (torch.zeros(1, F),)
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            m(*x)
        flops = fc.get_total_flops()
        if t in ("lstm", "lstm_win"):
            flops = lstm_flops(cfg, W)
        n_params = sum(p.numel() for p in m.parameters())
        row = {"model": name, "family": fam, "window": W, "params": n_params,
               "size_kb_fp32": round(n_params * 4 / 1024, 1), "flops_per_decision": int(flops),
               "mflops_per_decision": round(flops / 1e6, 3), "input_buffer_floats": W * F}
        c, g = speed.get((name, "cpu")), speed.get((name, "gpu"))
        if c:
            row["cpu1_latency_median_us"] = float(c["latency_median_us"])
            row["cpu1_throughput_fps"] = int(c["throughput_frames_per_s"])
            row["realtime_margin_at_499fps"] = round(int(c["throughput_frames_per_s"]) / 499, 1)
        if g:
            row["gpu_throughput_fps"] = int(g["throughput_frames_per_s"])
        rows.append(row)
        print(f"{name:18s} {n_params:>8,d} param  {flops / 1e6:9.3f} MFLOP/karar  tampon {W * F:5d}"
              + (f"  CPU {row['cpu1_latency_median_us']:7.1f} µs, {row['cpu1_throughput_fps']:>8,d} çerçeve/s"
                 f" (gerçek zaman payı ×{row['realtime_margin_at_499fps']})" if c else ""))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "complexity.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows)
    print(f"Kaydedildi: {OUT / 'complexity.csv'}")


if __name__ == "__main__":
    main()

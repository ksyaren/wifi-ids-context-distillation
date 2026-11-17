# Wi-Fi Tabanlı WSN'lerde Bağlamdan Tek Çerçeveye Bilgi Damıtma

Biruni Üniversitesi, Bilgisayar Mühendisliği Yüksek Lisans — *Wireless Ad Hoc Sensor Networks* dersi projesi (Güz 2026–27).

**Amaç:** AWID2 (AWID-CLS-R) veri setinde 802.11 saldırı tespiti. Ardışık çerçeve penceresini gören bir **bağlam modelinin** (Transformer) olasılık çıktıları, yalnızca tek çerçeveyi gören hafif **tek çerçeve modellerine** (CNN, DNN, LSTM) bilgi damıtmasıyla aktarılır. Sahada yalnızca tek çerçeve modeli çalışır.

**Temel makale:** H. Sadia ve ark., "Intrusion Detection System for Wireless Sensor Networks: A Machine Learning Based Approach," *IEEE Access*, 12, 52565–52582, 2024. DOI: 10.1109/ACCESS.2024.3380014

**Veri seti:** C. Kolias, G. Kambourakis, A. Stavrou, S. Gritzalis, "Intrusion Detection in 802.11 Networks: Empirical Evaluation of Threats and a Public Dataset," *IEEE Communications Surveys & Tutorials*, 18(1), 2016. Veri bu depoda **yoktur**; https://icsdweb.aegean.gr/awid/download adresinden izinle alınır ve `data/original raw/` altına konur.

## Kurulum (Windows, VS Code)

```
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Çalıştırma sırası

| Adım | Komut | Çıktı |
|---|---|---|
| Ön işleme | `python src/preprocess.py` | `data/processed/`, `results/00_veri/preprocess_report.txt` |
| Bağımsız doğrulama | `python src/verify_processed.py` | `results/00_veri/verify_report.txt` |
| Sinyal/kestirme kontrolü | `python src/check_signal.py` | `results/00_veri/signal_report.txt` |
| E01 ağaç modeli (5 seed) | `.\scripts\run_E01.ps1` | `results/runs/E01_agac/` |
| E02 karıştırılmış etiket | `.\scripts\run_E02.ps1` | `results/runs/E02_karisik_etiket/` |
| E03 damıtmasız CNN (2 varyant × 5 seed) | `.\scripts\run_E03.ps1` | `results/runs/E03_cnn_damitmasiz/` |
| Tek eğitim | `python src/train.py --config configs/<dosya>.yaml --seed 0` | `results/runs/<deney>/<varyant>/seed0/` |
| Yarıda kalanı sürdür | aynı komut + `--resume` | |
| Raporu yeniden üret | `python src/plots.py <eğitim klasörü>` | `rapor.html`, `plots/` |
| Seed özetleri | `python src/summarize.py` | `ozet/`, `results/karsilastirma/` |

## Klasörler

```
configs/    deney ayarları (bir deney = bir ayar dosyası)
data/       original raw (dokunulmaz), raw (yedek), processed, soft_labels   [git dışında]
src/        kod
scripts/    toplu / gece çalıştırmaları
results/    00_veri, runs/Exx_ad/seed<n>, deneyler.csv, karsilastirma, final_test
docs/       deney_gunlugu.md, sekiller, ders_raporu, makale, sunum
notebooks/  yalnızca keşif
```

## Deneyler

| No | Deney |
|---|---|
| E00 | Ön işleme ve sinyal kontrolü (tamam) |
| E01 | Ağaç modeli (referans) |
| E02 | Karıştırılmış etiket testi |
| E03 | CNN damıtmasız |
| E04 | Bağlam modeli, pencere denemesi |
| E05 | Bağlam modeli son hali + yumuşak etiketler |
| E06 | CNN damıtmalı, T/α denemesi |
| E07 | CNN damıtmalı son hali (ana sonuç) |
| E08–E09 | DNN(3) damıtmasız / damıtmalı |
| E10–E11 | LSTM damıtmasız / damıtmalı |
| E12 | Sinyal gücü olmadan |
| E13 | Görülmemiş epizot |
| E99 | Final test (bir kez) |

## Kurallar

- Satır silinmez; her ayar yalnızca eğitim kısmından öğrenilir; test yalnızca en sonda bir kez kullanılır.
- Doğrulama: zaman bloklu tabakalı bölme (20 blok × son %15); pencereler segment sınırını geçmez.
- Her son model 5 seed; sonuçlar ortalama ± sapma.

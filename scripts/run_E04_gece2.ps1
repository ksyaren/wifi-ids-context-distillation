# E04 bağlam modeli, 2. gece: uzun pencereler
foreach ($w in @("W064", "W128")) {
  python src/train.py --config "configs/E04_baglam_$w.yaml" --seed 0 --resume
}
python src/summarize.py E04_baglam
python src/check_memorization.py results/runs/E04_baglam

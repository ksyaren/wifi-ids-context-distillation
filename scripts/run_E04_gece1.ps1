# E04 bağlam modeli, 1. gece: kısa pencereler (tamamlananlar atlanır; yarıda kalan --resume ile sürer)
foreach ($w in @("W004", "W008", "W016", "W032")) {
  python src/train.py --config "configs/E04_baglam_$w.yaml" --seed 0 --resume
}
python src/summarize.py E04_baglam
python src/check_memorization.py results/runs/E04_baglam

# E03: damıtmasız CNN, iki varyant (etiket yumuşatmasız / 0,1) x 5 seed
foreach ($v in @("ls0", "ls01")) {
  foreach ($s in 0..4) {
    python src/train.py --config "configs/E03_cnn_damitmasiz_$v.yaml" --seed $s
  }
}
python src/summarize.py E03_cnn_damitmasiz

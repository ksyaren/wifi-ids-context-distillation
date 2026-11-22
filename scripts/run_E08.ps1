# E08: DNN — tek çerçeve damıtmasız, tek çerçeve damıtmalı (E05b, T=4, α=0,9), 16 çerçeve damıtmasız; 5'er seed (15 eğitim)
foreach ($varyant in @("tek_damitmasiz", "tek_E05b_T4_a09", "w16_damitmasiz")) {
  foreach ($seed in 0..4) {
    $cfg = "configs/E08_dnn_$($varyant).yaml"
    if (-not (Test-Path $cfg)) { Write-Host "HATA: $cfg bulunamadı"; exit 1 }
    python src/train.py --config $cfg --seed $seed --resume
  }
}
python src/summarize.py
python src/check_memorization.py results/runs/E08_dnn

# E07: 16 çerçevelik hafif zamansal CNN — damıtmasız ve E05b'den damıtmalı, 5'er seed (10 eğitim)
# Önce: results/teacher/E05b_baglam_ls0_W128/logits_mean.npy (run_ogretmen.ps1)
foreach ($varyant in @("damitmasiz", "E05b_T4_a09")) {
  foreach ($seed in 0..4) {
    $cfg = "configs/E07_tcn16_$($varyant).yaml"
    if (-not (Test-Path $cfg)) { Write-Host "HATA: $cfg bulunamadı"; exit 1 }
    python src/train.py --config $cfg --seed $seed --resume
  }
}
python src/summarize.py
python src/check_memorization.py results/runs/E07_tcn16

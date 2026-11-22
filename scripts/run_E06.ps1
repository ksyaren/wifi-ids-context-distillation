# E06: damıtmalı CNN — 2 öğretmen (E05b ana, E05 karşılaştırma) x T {2,4,8} x α {0,5; 0,9} x 5 seed = 60 eğitim (~3 saat)
# Önce: .\scripts\run_ogretmen.ps1 (results/teacher/...logits_mean.npy)
# Not: PowerShell değişken adlarında büyük/küçük harf ayrımı yapmaz ($t ile $T aynıdır) → farklı adlar kullanılıyor.
foreach ($ogretmen in @("E05b", "E05")) {
  foreach ($sicaklik in @(2, 4, 8)) {
    foreach ($alfa in @("05", "09")) {
      foreach ($seed in 0..4) {
        $cfg = "configs/E06_$($ogretmen)_T$($sicaklik)_a$($alfa).yaml"
        if (-not (Test-Path $cfg)) { Write-Host "HATA: $cfg bulunamadı"; exit 1 }
        python src/train.py --config $cfg --seed $seed --resume
      }
    }
  }
}
python src/summarize.py
python src/check_memorization.py results/runs/E06_cnn_damitmali

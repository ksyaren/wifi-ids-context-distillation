# Deney Günlüğü

Her deney için: tarih, amaç, ayarlar, sonuç, gözlem, karar.

---

## E00 — Ön işleme ve veri doğrulaması (13–14 Kasım 2026)

**Amaç:** Sadia ve ark. (2024) ön işlemesindeki eksikleri kapatmak; sızıntısız, satır kaybı olmayan, sırası korunmuş veri hazırlamak.

**Yapılanlar:**
- Resmi AWID dosyaları indirildi; SHA-256 Kaggle kopyasıyla aynı.
- 155 sütun denetlendi: 72 sütun %50+ boş, 46 sabit; kalan 35'ten 21'i gerekçeyle çıkarıldı (mutlak zaman, MAC, wlan.seq, tekrar, yakalama düzeneği) → 14 özellik (one-hot sonrası 36 sütun).
- Doğrulama: zaman bloklu tabakalı bölme (20 blok × son %15). "Son %15" yöntemi hiç Injection içermediği için reddedildi.
- `preprocess.py` 20/20, bağımsız `verify_processed.py` 38/38 kontrol TAMAM.

**Bulunan ve düzeltilen sorunlar:**
- time_delta saniye cinsinden log(1+x)'e duyarsızdı → mikrosaniyeye çevrildi.
- Eksik dbm'yi 0 ile doldurmak kestirme yaratırdı (eksikler hepsi normal) → eğitim medyanı (−25 dBm).
- wlan_frag ölçeklenince z = 114 → 0/1 göstergeye çevrildi.

**Sinyal kontrolü (ağaç modeli, tek çerçeve, test makro F1):** 0,908; dbm olmadan 0,798. Tek başına "fazla iyi" ayıran özellik yok.

**Bulgular:**
- Saldırı çerçevelerinin normal çerçeveyle başlık bilgileri birebir aynı olma oranı: Injection %69, Flooding %46, Impersonation %29 → bağlam gerekli.
- Eğitim–test kayması: Impersonation ve parçalanma (eğitimde parçalı çerçevelerin hepsi Injection, testte çoğu Impersonation/Normal).
- Sinyal gücü testte Impersonation için kestirme gibi davranıyor; test Impersonation sonucu kararsız (0,84–0,88; dbm yok 0,38–0,57).

**Karar:** Veri eğitime hazır. Sıradaki: E01, E02, E03.

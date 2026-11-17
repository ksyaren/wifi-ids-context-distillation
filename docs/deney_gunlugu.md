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

---

## E01 — Ağaç modeli (referans) (14 Kasım 2026)

**Amaç:** Basit, güçlü bir tek çerçeve referansı; sinir ağlarının aşması gereken çıta.

**Ayarlar:** HistGradientBoosting, 31 yaprak, öğrenme oranı 0,1, L2 = 1,0, en fazla 200 ağaç; ağaç sayısı doğrulama makro F1'e göre seçilir (her 10 ağaçta ölçüm). Sınıf dengeli ağırlık. 5 seed.

**İlk deneme (geçersiz, silindi):** L2 = 0 iken seed 2–4'te ~100. ağaçtan sonra sayısal çöküş (eğitim ve doğrulama makro F1 0,94 → 0,40). Ezber değil, aşırı uç olasılıklardan kaynaklanan kararsızlık. L2 = 1,0 + doğrulamaya göre ağaç seçimiyle giderildi.

**Sonuç (doğrulama):** makro F1 **0,9411 ± 0,0006** (5 seed; seçilen ağaç sayısı 140–200).

| Sınıf | Kesinlik | Tespit oranı | F1 | Yanlış alarm oranı |
|---|---|---|---|---|
| Normal | 0,999 | 0,995 | 0,997 | 0,65% |
| Flooding | 0,914 | 0,812 | 0,860 | 0,28% |
| Injection | 1,000 | 1,000 | 1,000 | 0,00% |
| Impersonation | 0,832 | 0,999 | 0,908 | 0,76% |

İkili: tespit oranı 0,9935, yanlış alarm 0,46%. (seed 0)

**Gözlemler:**
- Kararlı: 5 seed arasında sapma 0,0006.
- Eğitim alt örneği makro F1 0,973, doğrulama 0,941 → fark ~0,03 (Flooding 0,926 → 0,860; Impersonation 0,970 → 0,908). Ölçülü; ağır ezber belirtisi yok.
- En büyük hata: Flooding çerçevelerinin %17'si (1.572) Impersonation sanılıyor. Segment 29'daki Flooding epizot 4 diliminin (1.558 çerçeve, ~42. dk) **tamamı** kaçırılıyor (hepsi Impersonation tahmini). Aynı dakikada Impersonation epizot 1 de var → iki saldırı aynı anda; tek çerçeve ayıramıyor. **Bağlamın çözmesini beklediğimiz durum.**
- Özellik önemi: frame_len (0,34) ve fc_ds (0,31) baskın; Injection = sabit uzunluklu tekrar paketleri, Impersonation = AP'den gelen çerçeve (fc_ds) → davranışla uyumlu. dbm_antsignal doğrulamada küçük (0,04).
- Saldırı dilimleri: Flooding 6/7, Injection 5/5, Impersonation 2/2 fark edildi.

**Karar:** Geçerli referans. Sinir ağlarının hedefi: makro F1 ≈ 0,94; özellikle Flooding (0,86) ve Impersonation kesinliği (0,83).

---

## E02 — Karıştırılmış etiket testi (14 Kasım 2026)

**Amaç:** Eğitim hattında sızıntı var mı? Eğitim etiketleri rastgele karıştırılır; model hiçbir şey öğrenemiyorsa sızıntı yoktur.

**Sonuç:** Eğitim ve doğrulama kaybı 10 epoch boyunca ln(4) = 1,386'da kaldı (öğrenme yok). Makro F1 0,236 = "her şeye normal de" düzeyi. **Sızıntı yok. ✓**

---

## E03 — Damıtmasız CNN (14 Kasım 2026)

**Ayarlar:** Sadia ölçeğinde uyarlanmış CNN (73.156 parametre), AdamW (lr 1e-3, wd 0,01), ısınma + başarıya göre öğrenme oranı azaltma (2 epoch, ×0,5), erken durdurma 8 epoch, en fazla 100 epoch, batch 1024, sınıf ağırlıklı çapraz entropi, AMP, RTX 3050. 5 seed. Epoch ~7–8 sn, eğitim başına ~3 dk.

### ls0 (etiket yumuşatma yok)

**Sonuç (doğrulama, 5 seed):** makro F1 **0,9159 ± 0,0016**

| Sınıf | F1 (ort ± sapma) |
|---|---|
| Normal | 0,9939 ± 0,0004 |
| Flooding | 0,7958 ± 0,0062 |
| Injection | 0,9988 ± 0,0004 |
| Impersonation | 0,8752 ± 0,0031 |

Normal yanlış alarm %1,37 ± 0,28; ikili tespit 0,987, ikili yanlış alarm %1,07.

**Gözlemler:**
- Kararlı (sapma 0,0016). Öğrenme oranı 3–7 kez düşürüldü; eğitimler 13–35 epoch'ta erken durdu (en iyi epoch 5–27).
- Eğitim alt örneği makro F1 ~0,945, doğrulama ~0,916 → fark ~0,03 (E01 ile aynı düzey), epoch'lar boyunca sabit → ağır ezber yok.
- Sınıf ağırlıklı doğrulama kaybı epoch'larla yükseliyor (~0,32 → ~0,6) ama ağırlıksız kayıp ~0,09–0,10'da kalıyor ve F1 artıyor → model az sayıdaki azınlık hatasında **aşırı emin** (ağırlık ~36× büyütüyor); kalibrasyon sorunu, eğitim verisini ezberleme değil.
- Karışıklık (seed 0): Flooding'in 1.795'i Impersonation, 402'si Normal sanılıyor; Normal'in 1.438'i Flooding, 1.085'i Impersonation sanılıyor.
- **CNN, ağaç modelinden (E01: 0,941) daha zayıf**: özellikle Flooding (0,80 vs 0,86) ve Normal yanlış alarm (%1,37 vs %0,65). Olası neden: Sadia mimarisi tek çerçevenin özellik listesini bir dizi gibi evriştiriyor ve MaxPool(4) ile komşu ama ilgisiz özellikleri (ör. one-hot sütunları) karıştırıyor; tablo verisinde ağaç modelleri genellikle güçlüdür. Ana karşılaştırma (damıtmasız vs damıtmalı CNN) bundan etkilenmez; ağaç modeli referans satırı olarak raporlanır.
- Özellik önemi (seed 0): type_subtype (0,35), datarate, frame_len, dbm_antsignal, time_delta.
- Çıkarım: GPU'da batch 1024 ile çerçeve başına ~0,7 µs.

### ls01 (etiket yumuşatma 0,1) — İLK DENEME GEÇERSİZ, yeniden çalıştırılacak

PyTorch'un `CrossEntropyLoss(weight=..., label_smoothing=...)` birleşimi yumuşatma payını da sınıf ağırlıklarıyla çarpıyor. Ağırlıklar çok farklı olduğu için (0,27 vs ~10) normal çerçevelerde bile olasılık kütlesi saldırı sınıflarına itildi: P(normal) hiçbir çerçevede 0,31'i geçmedi, ikili yanlış alarm %100 çıktı. Kayıp standart tanımla elle yazıldı (hedef = (1−ε)·one-hot + ε/K, ağırlık = gerçek sınıfın ağırlığı); birim testte ε=0 iken PyTorch'la aynı, ε=0,1'de normal çerçeve için en iyi P(normal) = 0,925. Eski ls01 sonuçları silindi.

### Doğrulama kaybının yükselmesi neden? (15 Kasım 2026 analizi)

ls0 seed 4'te sınıf ağırlıklı doğrulama kaybı 0,38 → 0,66'ya çıkarken doğrulama makro F1 0,84 → 0,92'ye yükseldi ve toplam yanlış tahmin 13.269 → 4.520'ye indi. Kaydedilmiş epoch tahminlerinden ölçüldü:
- Ağırlıklı doğrulama kaybının **%78–92'si tek bir dilimden** geliyor: segment 29'daki Flooding epizot 4 dilimi (1.558 çerçeve, doğrulamanın %0,6'sı). Model bu çerçevelerin hepsini Impersonation sanıyor ve epoch'lar ilerledikçe daha emin oluyor (doğru sınıf olasılığı 0,002 → ~0); her çerçeve ×9,74 ağırlıkla sayılıyor.
- Bu dilim çıkarılınca ağırlıklı kayıp **0,086 → 0,054'e düşüyor** (sağlıklı). Ağırlıksız kayıp ~0,10 civarında sabit.
- **Neden:** Bu dilimin 1.558 çerçevesinin tamamı **Probe Response (tür 0x05, ~530 bayt)**. Eğitim kısmındaki hiçbir Flooding çerçevesi Probe Response değil (eğitimdeki Flooding: deauth 0x0c, disassoc 0x0a, assoc request 0x00, auth 0x0b, beacon 0x08). Eğitimde Probe Response yalnızca Impersonation'da var (553 çerçeve). Aynı epizotun eğitimdeki kısmı (39,2–39,9. dk) assoc/auth/deauth taşkını; doğrulamadaki son ~10 saniye (40,5–40,7. dk) **Probe Response taşkını** — saldırı aracı biçim değiştirmiş.
- **Sonuç:** Ezber değil; doğrulamada eğitimde hiç görülmemiş bir saldırı biçimi var. Tek çerçeve modeli bunu yalnızca türüne bakarak Impersonation sanıyor. Model seçimi makro F1 ile yapıldığı için seçim etkilenmiyor. Bağlam modeli için iyi bir sınav: taşkın, çerçeve sıklığı örüntüsünden fark edilebilir mi?
- Grafiklere ağırlıksız doğrulama kaybı paneli eklendi.

### Grafik dili (15 Kasım 2026)
Bütün grafik ve tablo metinleri **İngilizceye** çevrildi (bildiride doğrudan kullanılacak). Stil bildiriye uygun hale getirildi: IEEE sütun genişliği (3,5" / 7,16"), başlıksız, panel harfleri (a)/(b), açıklamalar veriyi kapatmıyor, renk körlüğü denetiminden geçmiş palet (Normal mavi, Flooding turuncu, Injection yeşil, Impersonation mor; eğitim mavi, doğrulama kırmızı), her grafiğin 300 dpi PNG ve vektör PDF kopyası. Raporlar modeli yeniden eğitmeden `python src/plots.py --all` ile yeniden üretildi.

### E03 ls0 — ayrıntılı hata analizi (17 Kasım 2026, 5 seed, doğrulama)

| | CNN (ls0) | Ağaç (E01) |
|---|---|---|
| Doğruluk | 0,9825 ± 0,0006 | 0,9893 ± 0,0002 |
| Makro F1 | 0,9159 ± 0,0016 | 0,9411 ± 0,0006 |
| İkili tespit oranı | 0,9866 ± 0,0027 | 0,9928 ± 0,0007 |
| İkili yanlış alarm | %1,07 ± 0,06 | %0,46 ± 0,02 |

Sınıf bazında (CNN): Normal P 0,998 R 0,989 F1 0,994; Flooding P 0,822 R 0,772 F1 0,796; Injection P 0,998 R 1,000 F1 0,999; Impersonation P 0,780 R 0,997 F1 0,875.

Karışıklık (satır %): Flooding → Impersonation %18,8, → Normal %4,0; Normal → Flooding %0,64, → Impersonation %0,42; Impersonation ve Injection neredeyse kusursuz.

Hataların çerçeve türü (5 seed ortalaması):
- Flooding → Impersonation (1.754): ProbeResp 1.557 (görülmemiş Probe Response taşkını), Beacon 198.
- Normal → Flooding (1.542): **Deauth 1.428** — tek başına normal deauth ile taşkın deauth'u ayırt edilemiyor (bağlam gerekli).
- Flooding → Normal (372): Deauth 266, Beacon 105 — aynı belirsizliğin ters yönü.
- Normal → Impersonation (1.003): Data 623, ProbeResp 298.
- Flooding türe göre tespit: Disassoc 1,00; Deauth 0,93; Beacon 0,50; ProbeResp 0,00.

Saldırı dilimleri: 14 dilimin 13'ü her seed'de fark edildi; fark edilmeyen tek dilim Probe Response taşkını (ama %99,9'una "saldırı" alarmı veriliyor, türü yanlış). Fark edilen dilimlerde ilk çerçeve hemen yakalanıyor (gecikme 0 ms; tam epizot gecikmesi testte ölçülecek).

Güven: yanlışlarda ort. güven 0,84; 4.768 hatanın 1.696'sı %99'dan emin → aşırı güven.

Özellik önemi (makro F1 düşüşü): type_subtype 0,35 (Flooding için 0,70), datarate 0,14, frame_len 0,13, dbm 0,12, fc_protected 0,11, time_delta 0,11 (Flooding için 0,29), duration 0,10, fc_retry 0,08 (Flooding için 0,26), fc_ds 0,07.

Ezber: eğitim alt örneği–doğrulama farkı 0,023–0,031; en iyi epoch 5–27; öğrenme oranı 3–7 kez düşürüldü.

Maliyet: 73.156 parametre, 286 KB, GPU'da batch 1024 ile 0,71 µs/çerçeve (tek çerçeve 765 µs; GPU başlatma yükü).

### Saldırı altında başarı düşüşü (17 Kasım 2026, doğrulama, 5 seed ort.)
Doğrulama zamanı 1 sn'lik kutulara bölündü; içinde en az bir saldırı çerçevesi olan kutu "saldırı altında".

| Dönem | Çerçeve | Doğruluk (CNN / Ağaç) | Normale yanlış alarm (CNN / Ağaç) | Saldırı fark edildi (CNN / Ağaç) |
|---|---|---|---|---|
| Saldırısız | 149.203 | 0,9979 / 0,9999 | %0,21 / %0,01 | — |
| Saldırı altında (tümü) | 120.137 | 0,9633 / 0,9761 | %2,44 / %1,19 | 0,986 / 0,993 |
| Flooding altında | 53.910 | 0,9548 / 0,9663 | %0,70 / %0,11 | 0,960 / 0,979 |
| Injection altında | 51.921 | 0,9631 / 0,9800 | **%4,45 / %2,42** | 1,000 / 1,000 |
| Impersonation altında | 14.306 | 0,9963 / 0,9991 | %0,54 / %0,05 | 0,999 / 0,999 |

- Saldırı başlayınca CNN doğruluğu 0,998 → 0,963 (−3,5 puan); normale yanlış alarm ~12 kat artıyor (%0,21 → %2,44).
- En büyük düşüş Injection dönemlerinde: o sırada ağdaki **gerçek (normal etiketli) deauth çerçeveleri** (seed 0'da 1.216) Flooding sanılıyor; ayrıca 546 normal veri çerçevesi Impersonation sanılıyor. Saldırı ağı bozduğu için meşru deauth'lar artıyor ve tek çerçeve modeli bunları taşkından ayıramıyor.
- Saldırısız dönemdeki az sayıdaki yanlış alarm çoğunlukla Probe Response / Data / Beacon → Impersonation.

---

## E03 — Yeniden eğitim ve ls0/ls01 karşılaştırması (17 Kasım 2026)

E03 baştan eğitildi (10 eğitim, tek kod sürümü: train.py 91e445f3…). Kontroller:
- **Tekrarlanabilirlik:** ls0'ın 5 seed'i ilk eğitimle aynı (makro F1 farkı ≤ 5·10⁻⁷; yalnızca GPU yuvarlaması).
- Bütün eğitimler NaN'sız, erken durdurmayla bitti (en iyi epoch 5–27); ls01'de P(normal) medyanı ~0,925 (kayıp düzeltmesi doğru çalışıyor).
- Bütün raporlar İngilizce, karışıklık analizi bölümüyle yeniden üretildi; eski Türkçe dosya kalmadı; deneyler.csv'de tekrar eden satır yok.

| | ls0 | ls01 |
|---|---|---|
| Makro F1 | 0,9159 ± 0,0016 | **0,9172 ± 0,0020** |
| Flooding F1 | 0,7958 | 0,8000 |
| Impersonation F1 | 0,8752 | 0,8756 |
| İkili tespit / yanlış alarm | 0,9866 / %1,07 | 0,9889 / %1,09 |
| %99'dan emin hata (ort.) | 1.289 | **0** |
| Hatalarda ort. güven | 0,844 | 0,785 |
| ECE (kalibrasyon hatası) | **0,011** | 0,069 |

**Gözlem:** Fark küçük (≈1 standart sapma), anlamlı bir üstünlük değil. Etiket yumuşatma aşırı emin hataları tamamen ortadan kaldırıyor, ama doğru tahminlerde de güveni ~0,92'de tutuyor; bu yüzden ECE yükseliyor (az güvenli kalibrasyon).

**Karar:** Önceden belirlenen kural (doğrulama makro F1'i yüksek olan) gereği **ls01 damıtmasız karşılaştırma noktası** olarak seçildi. Böylece damıtmalı model, "yumuşak hedef" etkisini zaten içeren güçlü rakiple kıyaslanacak. İki varyant da raporlanacak. DNN ve LSTM damıtmasız modelleri yalnızca ls01 ile eğitilecek.

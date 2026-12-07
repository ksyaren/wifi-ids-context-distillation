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

### E03 öğrenme eğrileri incelemesi (17 Kasım 2026)
- **ls0:** Ağırlıksız doğrulama kaybı erken (epoch 4–12) en düşük değerine iniyor, sonra %10–25 yükseliyor (ör. seed 4: 0,083 → 0,102), makro F1 ise az da olsa artmaya devam ediyor (seed 1: 0,901 → 0,916). Eğitim–doğrulama F1 farkı da hafifçe açılıyor (0,012–0,027 → 0,022–0,031). → **Olasılık düzeyinde hafif aşırı uyum (aşırı güven) belirtisi**; karar düzeyinde (F1) zarar yok. Ağırlıklı kaybın yükselmesinin ~%90'ı Probe Response dilimi (önceki analiz).
- **ls01:** Ağırlıksız kaybın en düşük olduğu epoch, en iyi F1 epoch'uyla aynı ya da çok yakın; ağırlıklı doğrulama kaybı yükselmiyor (0,29–0,32 → 0,28–0,30). → **Sağlıklı eğriler.** ls01'i karşılaştırma noktası seçmek için ek gerekçe.

### Kuşkucu ezber testleri (17 Kasım 2026; CNN ls01 ve ağaç, 5 seed, doğrulama)

**1. Birebir tekrar ezberi.** Doğrulama çerçevelerinin %76'sının 36 sütunluk vektörü eğitim kısmında birebir görülmüş; time_delta hariç tutulunca bu oran %98,5 (802.11 başlıkları çok tekrarlı; alan özelliği, sızıntı değil — aynı vektör farklı etiketlerle de geçiyor).
| CNN ls01, F1 | Normal | Flooding | Injection | Impersonation |
|---|---|---|---|---|
| Görülmüş vektörler | 0,996 | 0,795 | 1,000 | 0,980 |
| Görülmemiş vektörler | 0,990 | 0,803 | 0,992 | **0,506** |
Impersonation'daki düşüş ezber DEĞİL: görülmemiş Impersonation çerçevelerinde **tespit oranı 0,982** (ağaçta 0,994). Düşüş kesinlikten geliyor: "görülmemiş" kümede yanlış Impersonation tahminlerinin 1.801'i Probe Response taşkını (Flooding), 605'i normal. Normal, Flooding ve Injection'da görülmüş/görülmemiş farkı yok → model yeni vektörlere genelleşiyor.

**2. Zamansal komşuluk.** Doğrulama diliminin eğitim parçasına bitişik ilk %20'si, kalan %80'den daha iyi DEĞİL, daha kötü (CNN Flooding 0,737 vs 0,817; Impersonation 0,841 vs 0,887). Komşuluktan beslenen bir sızıntı olsaydı tersi görülürdü.

**Sonuç:** Ezber/sızıntı kanıtı yok. Güvenilmeyecek kısım: dağılım içi ölçüm olması (aynı kayıt, aynı epizotların parçaları) ve görülmemiş saldırı biçiminde (Probe Response) çöküş. Gerçek genelleme E12, E13 ve final testte ölçülecek.
- **Ek (kalıcı betik `check_memorization.py` ile):** F1'de görünmeyen bir fark tespit oranında çıktı: ls01'de Flooding tespit oranı görülmüş vektörlerde 0,90–0,95, görülmemişlerde 0,69–0,71 (betik uyarı verdi). Görülmemiş 6.565 Flooding çerçevesinin 1.558'i Probe Response taşkını (tespit 0). Bu dilim hariç tutulunca görülmemiş vektörlerde tespit oranı **0,91–0,93** → görülmüşlerle aynı düzey. Fark ezberden değil, görülmemiş saldırı biçiminden. (Ders: tek bir ölçüte, F1'e bakmak yetmiyor; tespit oranı ve kesinlik ayrı incelenmeli.)

---

## E04 hazırlığı (17 Kasım 2026)
- Bağlam modeli ayarları: `configs/base_baglam.yaml` (pre-LN Transformer d64, 4 başlık, 2 katman; AdamW lr 5e-4, batch 512, ısınma 1 epoch, plateau azaltma, erken durdurma 6, en fazla 40 epoch, etiket yumuşatma 0,1). Pencereler: `E04_baglam_W004 … W128`. **Tam veri** kullanılacak (alt örnekleme yok; küçük pencere yanlılığı riski olmasın diye).
- Önceden belirlenen başarı ölçütleri: (1) doğrulama makro F1 en iyi tek çerçeve modelini (ağaç 0,941) ≥ ~0,01 geçmeli; (2) normal deauth → Flooding hataları (~1.400) ve saldırı altında yanlış alarm (%2,4) belirgin azalmalı; (3) "yalnızca son çerçeve" ablasyonunda belirgin düşüş (bağlam gerçekten kullanılıyor). Bonus: Probe Response taşkını fark ediliyor mu. Eşitlik kuralı: en iyi iki pencere farkı seed sapmasından (~0,005) küçükse en iyisi ek seed ile doğrulanır.
- Yeni: `train.py --benchmark` (hız ölçümü), pencereli değerlendirmede batch = 131072 / W, `src/check_memorization.py`, `notebooks/colab_egitim.ipynb`, `scripts/run_E04_*.ps1`.
- **Karar (17 Kasım):** Bağlam modeli büyütüldü: d_model 128, 8 başlık, 4 katman, ileri besleme 256 (~540–550 bin parametre; önce ~70 bin). Gerekçe: bağlam modeli sahaya çıkmıyor, yalnızca eğitimde yumuşak etiket üretiyor → boyutu saha maliyetini etkilemez; ayrıca küçük model büyük pencereleri haksız yere kötü gösterebilirdi (kullanıcı önerisi). Bilinen risk: bağlam modeli ile tek çerçeve modeli arasındaki kapasite farkı damıtmayı zorlaştırabilir → E06'da sıcaklık ayarı. CPU'da hız ~4 kat düştü; GPU ölçümü bekleniyor.

### 2026-11-17 — E04 Colab başlangıcı, devam (resume) hatası düzeltildi
- E04 Colab Pro'da L4 GPU ile başlatıldı. İlk denemede eğitim çıktısı defterde görünmüyordu (subprocess.run çıktıyı Colab hücresine aktarmıyor); eğitim hücresi Popen ile satır satır yazdıracak şekilde değiştirildi.
- Durdurup `--resume` ile yeniden başlatınca hata: `torch.set_rng_state` CPU ByteTensor bekliyor, kontrol noktası `map_location=cuda` ile yüklendiği için RNG durumu GPU'ya taşınmıştı. Düzeltme: `ck["rng_cpu"].cpu()`. Model/optimizer/öğrenme oranı durumu etkilenmiyor; yalnızca devam eden eğitimin rastgelelik durumu doğru geri yükleniyor. Yeni `src/train.py` md5: e4e0f7ab94ee19071cf85bb4b3a24fc7.
- `check_memorization.py` iç içe klasörleri (E04_baglam/Wxxx/seed0) bulmuyordu ve hiçbir şey bulamayınca sessizce bitiyordu. `rglob` ile alt klasörler taranıyor, eğitim bulunamazsa uyarı veriliyor. Colab'da test, pencere klasörleri tek tek verilerek çalıştırıldı (sonuç aynı).

---

## E04 — Pencere denemesi sonuçları (17 Kasım 2026, Colab L4, seed 0, doğrulama)

**Bütünlük:** 6 pencere de eksiksiz (rapor, tahminler, kontrol noktaları, memorization.json). Hepsi aynı kod (train.py sha256 b94b091d…) ve aynı girdi ile. `deneyler.csv`'ye 6 satır eklendi (16 → 22, eski satırlar değişmedi); `validation_table.csv` bilgisayarda tüm deneylerle yeniden üretildi. W004 epoch 11'den sonra yarıda kesilip devam ettirildi: `steps.csv`'de yarım kalan epoch 12'den 44 yinelenen adım silindi (son yazılan korundu, 1832 → 1788 satır); `config_used.json`'daki başlama zamanı ve `summary.json`'daki süre (15,4 dk) yalnızca devam eden kısmı kapsıyor (gerçek toplam ~25 dk).

| Model | Makro F1 | Makro F1 (Probe Resp. dilimi hariç) | İkili tespit | Saldırı altında yanlış alarm | Normal deauth → saldırı | Probe Resp. flood → Normal | Son çerçeve ablasyonu makro F1 |
|---|---|---|---|---|---|---|---|
| Ağaç (5 seed ort.) | 0,9411 | 0,9797 | 0,9928 | %1,19 | 687 | 0 | — |
| CNN ls01 (5 seed ort.) | 0,9172 | 0,9527 | 0,9876 | %2,30 | 1.317 | 1 | — |
| W004 | 0,9512 | 0,9918 | 0,9977 | %0,14 | 68 | 1 | 0,870 |
| W008 | 0,9544 | 0,9931 | 0,9913 | %0,22 | 129 | 176 | 0,812 |
| W016 | 0,9548 | 0,9955 | **0,9995** | %0,11 | 84 | 8 | 0,857 |
| W032 | 0,9698 | 0,9932 | 0,9432 | %0,14 | 84 | 1.555 | 0,650 |
| W064 | 0,9696 | 0,9927 | 0,9413 | %0,19 | 155 | 1.558 | 0,805 |
| W128 | **0,9733** | **0,9972** | 0,9453 | %0,18 | 82 | 1.516 | 0,737 |

(Saldırı altında = 1 sn'lik kutuda en az bir saldırı çerçevesi; 91.844 normal çerçeve. Probe Response dilimi = segment 29, Flooding epizot 4, 1.558 çerçeve, eğitimde hiç görülmeyen biçim.)

**Kritik bulgu — makro F1'deki W032+ sıçraması yanıltıcı:** W016 → W032 arasındaki ~0,015'lik makro F1 artışının neredeyse tamamı Probe Response dilimiden geliyor. Kısa pencereler (≤16) bu taşkını Impersonation sanıyor (yanlış tür ama alarm var); uzun pencereler (≥32) Normal sanıyor (**hiç alarm yok**). Makro F1 ikincisini ödüllendiriyor çünkü Impersonation kesinliği artıyor, Flooding recall'u ise iki durumda da aynı. Sonuç: W≥32'de ikili tespit 0,9995 → ~0,945'e düşüyor. Epoch bazında: W128'de dilim hemen her epoch'ta Normal; W032'de yalnızca epoch 1 ve 3'te (W032'nin "en iyi" epoch'u 3 tam bu sıçrama, sonraki epoch'larda ~0,95); W064'te epoch 1–6 Normal, 7–8'de geri dönüyor. Yani doğrulama makro F1'iyle erken durdurma, bu dilimi sessizce kaçıran epoch'u seçmeye eğilimli. Dilim hariç tutulunca sıralama: W128 0,9972 > W016 0,9955 > W032/W008 ~0,993 > W064 0,9927 > W004 0,9918.

**Önceden belirlenen ölçütler:**
1. Ağacı ≥ ~0,01 geçmek: **sağlandı**, dilim hariç bile (W004 0,9918 vs ağaç 0,9797; W128 0,9972).
2. Deauth karışıklığı ve saldırı altında yanlış alarm: **güçlü biçimde sağlandı.** Normal deauth → Flooding: CNN 1.317 → 68–155 (~10–19× az). Saldırı altında yanlış alarm: CNN %2,30 → %0,11–0,22 (~10–20× az); ağaç %1,19.
3. Son çerçeve ablasyonu: **sağlandı**, tüm pencerelerde belirgin düşüş (0,95–0,97 → 0,65–0,87). Not: model bu girdiyle eğitilmediği için düşüşün bir kısmı dağılım dışı girdiden de olabilir.
4. Bonus (Probe Response taşkını): **sağlanmadı.** Hiçbir pencere Flooding demiyor; uzun pencereler daha kötü (sessizce kaçırıyor).

**Ezber:** check_memorization her pencerede Flooding için uyarı verdi (görülmemiş vektörlerde recall ~0,74 vs görülmüş ~1,00). Görülmemiş 6.565 Flooding çerçevesinin 1.558'i Probe Response dilimi; dilim hariç görülmemiş recall: W004 0,959, W008 0,975, W016 0,981, W032 0,971, W064 0,973, W128 0,998 (görülmüş 0,99–1,00). Fark < 0,03 → **ezber değil, tek bir görülmemiş saldırı biçimi.** Diğer sınıflarda görülmüş/görülmemiş farkı yok.

**Hız (L4, batch 1024):** W016 4,2 µs/çerçeve, W128 38,7 µs/çerçeve (~9×). Eğitim: W016 16 dk, W128 44 dk.

**Ön kayıttan sapma (açıkça):** Seçim ölçütü (doğrulama makro F1) tek bir görülmemiş dilimin tür etiketine aşırı duyarlı çıktı. Karar: seçimde birincil ölçüt **Probe Response dilimi hariç makro F1**, eşlik eden zorunlu raporlar **ikili tespit oranı** ve **saldırı altında yanlış alarm**; ön kayıtlı makro F1 de raporlanmaya devam eder. Eşitlik kuralı her iki ölçüte göre de devrede (makro F1: W128–W032 = 0,0035; dilim hariç: W128–W016 = 0,0017; ikisi de < 0,005). Bu yüzden W016, W032, W128 için seed 1 ve 2 eğitilecek; pencere kararı 3 seed ortalamasıyla verilecek. Bu kural, ek seed sonuçları görülmeden önce yazıldı.

### E04 eşitlik kuralı: W016 / W032 / W128 için seed 1–2 (17 Kasım 2026, Colab L4)
Dosyalar eksiksiz; `deneyler.csv` 22 → 28 satır (eski satırlar değişmedi). Ezber testi: tüm seed'lerde yalnız Flooding uyarısı (görülmemiş vektör recall 0,72–0,76); Probe Response dilimi hariç 0,94–1,00 → ezber değil.

| Pencere (3 seed) | Makro F1 | Makro F1 (Probe hariç) | İkili tespit | Tespit (Probe hariç) | Saldırı altında yanlış alarm | Normal deauth → saldırı | Son çerçeve ablasyonu |
|---|---|---|---|---|---|---|---|
| W016 | 0,9603 ± 0,0048 | 0,9917 ± 0,0052 | 0,969 ± 0,028 | 0,9985 | %0,26 ± 0,20 | 153 (84/83/293) | 0,849 |
| W032 | 0,9640 ± 0,0099 | 0,9924 ± 0,0038 | 0,961 ± 0,023 | 0,9993 | %0,30 ± 0,25 | 83 | 0,736 |
| W128 | **0,9715 ± 0,0037** | **0,9951 ± 0,0039** | 0,944 ± 0,003 | 0,9984 | **%0,17 ± 0,01** | **82 (82/82/82)** | 0,771 |

**Önceki yorumun düzeltilmesi:** "Kısa pencere Probe Response taşkınında alarm verir, uzun pencere sessizce kaçırır" genellemesi seed 0'a dayanıyordu ve **yanlış**. W016 seed 1'de 973, seed 2'de 1.487 çerçeveyi Normal sanıyor. Dilimin Impersonation ↔ Normal arasında gidip gelmesi pencereye değil seed'e ve epoch'a bağlı; W128 yalnızca daha tutarlı biçimde Normal diyor (her seed'de ~1.540).

**Asıl sorun — model seçimi:** Doğrulama makro F1'iyle erken durdurma, Probe Response diliminin Normal'e kaydığı epoch'u seçmeye eğilimli (dilim Normal → Impersonation kesinliği yükselir → makro F1 artar). Bu yüzden seçilen epoch'lar çok erken ve rastgele: W016 s2 epoch 1, W032 s2 epoch 1, W128 s2 epoch 2. Örn. W128 s2'de seçilen epoch 2 (Probe hariç 0,991) iken epoch 5–8 0,997–0,998. Dilim hariç F1'e göre (aynı kayıtlı epoch tahminlerinden, sonradan) en iyi epoch: W016 0,9955/0,994/0,995; W032 0,9954/0,997/0,992; W128 0,9973/0,998/0,998.

**Nesnel hariç tutma kuralı:** "Doğrulamada olup eğitim kısmında hiç görülmeyen (sınıf, çerçeve alt türü) çifti" kuralı tahminlere bakmadan yalnızca etiket ve çerçeve türünden hesaplandı ve tam olarak Probe Response dilimini veriyor: (flooding, 0x05) = 1.558 çerçeve, başka çift yok.

**Pencere kararı: W128.** Gerekçe: (1) Probe hariç makro F1'de 3 seed ortalaması en yüksek (0,9951) ve sonradan en iyi epoch'a göre her seed'de diğerlerinden yüksek (≥0,9973); (2) saldırı altında yanlış alarm en düşük ve seed'ler arasında en kararlı (%0,17 ± 0,01, diğerleri ±0,20–0,25); (3) deauth hatası her seed'de 82. Farklar küçük (~0,003) ama üç ölçütte de aynı yönde ve W128 en kararlısı. Bedeli: ~9× yavaş çıkarım (bağlam modeli yalnızca yumuşak etiket üretiminde kullanılacağı için kabul edilebilir) ve Probe Response taşkınını tutarlı biçimde kaçırması (tüm modellerde görülmemiş biçim sorunu; makalede sınırlama olarak raporlanacak).

**E05 öncesi değişiklik (ön kayıttan sapma, sonuçlar görülmeden yazıldı):** Erken durdurma ve en iyi epoch seçimi, yukarıdaki nesnel kuralla belirlenen doğrulama çerçeveleri hariç tutularak makro F1 ile yapılacak; tüm ölçümler (hariç tutmasız makro F1, ikili tespit, Probe dilimi davranışı) raporlanmaya devam edecek. E03 CNN ve ileride damıtılmış CNN de karşılaştırmanın adil olması için aynı seçim kuralıyla değerlendirilecek.

### Seçim kuralı koda eklendi; E03 yeniden eğitimi ve E05 hazırlığı (17 Kasım 2026)
- `src/train.py` (md5 2e5c6048…): `train.selection_exclude_unseen_forms: true` iken en iyi epoch, erken durdurma ve öğrenme oranı azaltma, doğrulamada olup eğitim kısmında hiç görülmeyen (sınıf, çerçeve alt türü) çiftleri hariç makro F1 ile yapılır. Hariç tutulan çerçeveler `val_meta.npz` içinde (`unseen_form`, `selection_mask`) saklanır; `epochs.csv`'ye `val_sel_macro_f1`, sınıf bazında seçim F1 ve `val_unseen_form_pred_normal` eklendi; `summary.json → selection` kuralı, hariç tutulan çiftleri ve bu çerçevelerin nasıl sınıflandırıldığını içerir; `deneyler.csv`'ye `val_sel_macro_f1` ve `selection_rule` sütunları. Tam veride kural yalnızca (Flooding, 0x05) = 1.558 çerçeveyi buluyor (kodla doğrulandı). Kod denemesi (CPU, küçük veri) CNN ve bağlam modelinde sorunsuz.
- `src/plots.py` (md5 bf9881f4…): rapora "Model selection" bölümü ve makro F1 grafiğine seçim ölçütü eğrisi.
- `configs/base_tek_cerceve.yaml` (md5 01e05250…): kural açık (tüm sinir ağı deneyleri devralır). `configs/E05_baglam_son.yaml`: W128.
- Eski E03 sonuçları silinmedi, `results/arsiv/E03_cnn_damitmasiz_eski_secim/` altına taşındı; satırları `results/arsiv/deneyler_E03_eski_secim.csv`'de. E03 (ls0, ls01 × 5 seed) yeni kodla yeniden eğitilecek; beklenti: kayıtlı epoch tahminlerinden hesaplandığı üzere aynı epoch'lar ve aynı sonuçlar (kodun doğru çalıştığının kontrolü).
- E05: W128 × 5 seed, Colab L4 (`AWID_guncelleme_E05.zip` + `notebooks/colab_egitim.ipynb`). E03 kontrolü geçmeden başlatılmayacak.

### E03 yeni seçim kuralıyla yeniden eğitildi — kod kontrolü geçti (17 Kasım 2026, RTX 3050)
Eski (arşiv) ve yeni sonuçlar seed seed karşılaştırıldı:
- 10 eğitimin 9'unda en iyi epoch ve toplam epoch sayısı birebir aynı; 8'inde doğrulama tahminleri bit düzeyinde aynı (deterministik eğitim). ls0 seed 4: aynı epoch, 269.340 tahminin 37'si farklı (GPU'nun küçük sayısal farkı; makro F1 0,9180 → 0,9181).
- ls01 seed 3: en iyi epoch 12 → 10. Bu, kayıtlı epoch tahminlerinden önceden hesaplanan sonuçla aynı (iki epoch'un seçim F1'i eşit, 0,9493; yeni kural ilk ulaşılanı tutuyor). Makro F1 0,9146 → 0,9141.
- Özet: ls0 0,9159 ± 0,0017 (eski 0,9159 ± 0,0016), ls01 0,9171 ± 0,0022 (eski 0,9172 ± 0,0020). Seçim F1: ls0 0,9511 ± 0,0018, ls01 0,9527 ± 0,0025.
- Hariç tutulan çerçeveler her eğitimde 1.558, yalnızca (Flooding, 0x05); CNN bunların ~1.557'sini Impersonation sanıyor (beklendiği gibi).
- Ezber testi uyarıları öncekiyle aynı (Flooding görülmemiş vektör recall ~0,70 vs ~0,92; Probe Response dilimi kaynaklı, daha önce gösterildi).
→ Yeni kod beklendiği gibi çalışıyor; E05 (Colab) sürdürülüyor.

---

## E05 — Son bağlam modeli (W128, 5 seed, yeni seçim kuralı; Colab L4, 17 Kasım 2026)

**Bütünlük:** 5 seed eksiksiz; hepsi yeni kodla (train.py sha256 988763d8…, seçim kuralı açık, W=128). Seed 0 bir kez koptu ve `--resume` ile sürdü (epoch 7→8); `steps.csv`'deki 42 yinelenen adım temizlendi (876 → 834). `deneyler.csv` 28 → 33 satır (eski satırlar değişmedi).

**Doğrulama sonuçları (5 seed ort. ± std; "seçim" = görülmemiş biçim olan Probe Response dilimi hariç):**

| Ölçüt | Ağaç | CNN ls01 | Bağlam W128 (E05) |
|---|---|---|---|
| Makro F1 (tüm doğrulama) | 0,9411 ± 0,0006 | 0,9171 ± 0,0022 | 0,9688 ± 0,0068 |
| **Seçim makro F1** | 0,9797 ± 0,0006 | 0,9527 ± 0,0025 | **0,9971 ± 0,0008** |
| F1 Normal / Flooding / Injection / Impersonation (seçim) | 0,997 / 0,943 / 1,000 / 0,978 | 0,994 / 0,877 / 0,999 / 0,940 | 1,000 / 0,993 / 1,000 / 0,996 |
| Kaçırılan saldırı çerçevesi (seçim) | 202 | 384 | **18** |
| Yanlış tür (saldırı ama başka saldırı sanılan) | 15 | 262 | 6 |
| Saldırı altında yanlış alarm | %1,19 | %2,25 | **%0,16** |
| Sakin dönemde yanlış alarm | %0,01 | %0,19 | %0,01 |
| Normal deauth → saldırı | 687 | 1.250 | **82 ± 1** |
| İkili tespit (tümü) | 0,993 | 0,986 | 0,959 ± 0,023 |
| Probe Response taşkını → Normal / Impersonation | 0 / 1.558 | 1 / 1.557 | 1.125 ± 625 / 433 ± 625 |

- **Seed kararlılığı:** seed'ler arası seçim çerçevelerinde tahmin uyuşmazlığı %0,035 (CNN %0,38). 5 seed olasılık ortalaması: seçim F1 0,9976.
- **Ezber:** eğitim alt örneği makro F1 0,993–0,997, doğrulama seçim F1 0,996–0,998 → fark yok. Flooding recall görülmüş vektörlerde 1,000, görülmemiş (Probe hariç) 0,998.
- **Bağlam kullanımı:** yalnızca son çerçeve ablasyonu makro F1 0,44–0,84 (tam pencere ~0,97).
- **Hız:** bağlam modeli 38 µs/çerçeve, CNN 0,8 µs/çerçeve (batch 1024, L4 vs RTX 3050 — farklı GPU, kaba karşılaştırma); CNN 286 KB.
- **Sınırlama:** Doğrulamada Probe hariç yalnızca 13 saldırı epizodu var; her model hepsini ilk çerçevede yakalıyor → epizot düzeyi ölçüt ayırt edici değil. Genelleme iddiası için E13 (görülmemiş epizot) gerekli.
- **Önceden belirlenen ölçütler:** (1) ağacı geçmek ✅ (+0,017 seçim F1); (2) deauth ✅ (15× az), saldırı altında yanlış alarm ✅ (14× az); (3) son çerçeve ablasyonu ✅; bonus (Probe Response) ❌ — çoğu seed'de sessizce Normal.

### Kritik bulgu: etiket yumuşatmalı bağlam modeli damıtma için bilgi taşımıyor
Doğru tahmin edilen doğrulama çerçevelerinde E05'in olasılıkları: gerçek sınıf ~0,927, diğer üç sınıf **her biri ~0,024** (en büyük/en küçük oranı medyan 1,01–1,02). Yani hedef dışı sınıflar arasındaki benzerlik bilgisi ("karanlık bilgi") tamamen silinmiş; sıcaklık (T) bunu geri getiremez (logit farkları ~0,01). Bu, etiket yumuşatmanın bilinen etkisi (Müller, Kornblith, Hinton 2019, "When does label smoothing help?": yumuşatmalı öğretmenlerden damıtılan öğrenciler daha kötü). Karşılaştırma: CNN ls0'da aynı oran 12–27.000 (Flooding → Normal 0,022, Injection ~0). E05'in yumuşak etiketleri pratikte "etiket yumuşatma 0,1" ile aynı olurdu → damıtmalı CNN ≈ CNN ls01; deney anlamsızlaşır.
**Öneri (karar kullanıcıyla):** damıtma kaynağı olarak etiket yumuşatmasız bir bağlam modeli (E05b: W128, ls 0, aynı seçim kuralı) eğitilmesi; E05 (ls01) raporlanan bağlam modeli olarak kalır. E06'da iki öğretmen karşılaştırması ön kayda alınabilir.

### E05b ön kaydı — etiket yumuşatmasız bağlam modeli (18 Kasım 2026, sonuçlar görülmeden yazıldı)
- **Ayar:** `configs/E05b_baglam_ls0.yaml` (md5 c30b2ba4…): E05 ile tamamen aynı (W128, aynı mimari, aynı seçim kuralı, 5 seed), yalnızca `label_smoothing: 0.0`. Kod değişmedi (train.py md5 2e5c6048…). Colab L4, `AWID_guncelleme_E05b.zip`.
- **Rol:** Damıtma için yumuşak etiket kaynağı. E05 (ls 0,1) makalede raporlanan bağlam modeli olarak kalır.
- **E05b'den beklenen kontroller:** (1) seçim F1 E05'e yakın (~0,99+); (2) eğitim alt örneği ile doğrulama arasında belirgin fark yok — fark çıkarsa (ör. > 0,01) yumuşak etiketler çapraz tahminle (out-of-fold) üretilecek; (3) hedef dışı olasılıklarda yapı var (en büyük/en küçük oranı ≫ 1).
- **E06 ön kaydı (iki öğretmen karşılaştırması):** CNN ls01 mimarisi ve ayarlarıyla damıtma; öğretmen = E05 (ls 0,1) ve E05b (ls 0). T ve α yalnızca doğrulamada, önceden belirlenecek küçük bir ızgarada seçilir. Birincil ölçüt seçim makro F1; ikincil: saldırı altında yanlış alarm, normal deauth hataları. Hipotez: E05'ten damıtma ≈ CNN ls01 (karanlık bilgi yok); E05b'den damıtma ≥ CNN ls01. İki sonuç da raporlanacak.

---

## E05b — Etiket yumuşatmasız bağlam modeli (W128, 5 seed; Colab L4, 18 Kasım 2026) — inceleme 20 Kasım

**Bütünlük:** 5 seed eksiksiz, yinelenen kayıt yok; hepsi aynı kod (train.py sha256 988763d8…), ls 0, seçim kuralı açık, W128. `deneyler.csv` 33 → 38. Ezber testi seed 3–4 için bilgisayarda çalıştırıldı.

| Ölçüt (5 seed ort.) | CNN ls01 | E05 (ls 0,1) | **E05b (ls 0)** |
|---|---|---|---|
| Seçim makro F1 | 0,9527 | 0,9971 ± 0,0008 | **0,9978 ± 0,0007** |
| Flooding / Impersonation F1 (seçim) | 0,877 / 0,940 | 0,993 / 0,996 | 0,994 / 0,997 |
| Kaçırılan saldırı çerçevesi (seçim) | 384 | 18 | **4,6** |
| Saldırı altında yanlış alarm | %2,25 | %0,16 | **%0,13** |
| Normal deauth → saldırı | 1.250 | 82 | **75** |
| Kalibrasyon hatası ECE (seçim) | 0,072 | 0,071 | **0,0004** |
| İkili tespit (tümü) | 0,986 | 0,959 | 0,957 |
| Probe Response → Normal / Impersonation / Injection | 1 / 1.557 / 0 | 1.125 / 433 / 0 | 1.195 / 303 / 60 |

- **Ezber yok:** eğitim alt örneği 0,9925–0,9982, doğrulama seçim F1 0,9970–0,9984 (fark < 0,01 → ön kayda göre çapraz tahmin gerekmiyor). Flooding görülmüş 0,9996 / görülmemiş (Probe hariç) 0,9992. check_memorization uyarısı yalnızca Probe dilimi kaynaklı (0,76 vs 1,00).
- **Kalibrasyon:** doğrulama seçim çerçevelerinde ağırlıksız CE epoch'larla azalıyor (ör. seed 0: 0,005 → 0,002) → bilinen veride aşırı güven artmıyor. Doğrulama kaybındaki artışın tamamı Probe dilimi (CE 4 → 15; emin biçimde yanlış).
- **Bağlam kullanımı:** son çerçeve ablasyonu 0,53–0,86.
- **Seed kararlılığı:** uyuşmazlık %0,034; 5 seed ortalaması seçim F1 0,9983, saldırı altında yanlış alarm %0,11.
- **Dikkat:** seed 1'in en iyi epoch'u 1, seed 3'ün 2. Seçim F1 ~0,997–0,998'de doymuş; epoch'lar arası farklar 0,001 düzeyinde → erken durdurma bu noktada gürültüye duyarlı. Doğrulama başarısı etkilenmiyor ama yumuşak etiketlerin tek bir seed'e bağlı olmaması için öğretmen olarak 5 seed ortalaması kullanılmalı.
- **Karanlık bilgi (ön kayıt ölçütü 3): VAR.** Doğru tahminlerde hedef dışı olasılıklar sınıfa göre anlamlı biçimde farklı: Flooding → Normal ~2e-4–1e-3, Injection ~1e-6 (≈100–1000×); Impersonation → Normal ≫ Flooding/Injection; Injection → Normal ≫ diğerleri. E05'te bu oran 1,01'di. Büyüklükler çok küçük; T=4'te ortalama entropi 0,60, T=8'de 1,15 nat (T=1: 0,002) → damıtmada T ≥ 4 gerekli.
- **Ölçüm sınırı:** kayıtlı doğrulama olasılıkları float16 (1'e yakın değerler ve ~1e-7 altı yuvarlanıyor). Yumuşak etiketler bu dosyalardan değil, modellerden float32 logit olarak yeniden üretilecek.

**Karar ve E06 ön kaydına ek (sonuçlar görülmeden):**
1. Yumuşak etiketler: E05b'nin 5 seed'inin **logit ortalaması** (float32), eğitim dosyasının tüm çerçeveleri için; karşılaştırma öğretmeni E05 için de aynı yöntem.
2. Üretim sırasında eğitim ve doğrulama çerçevelerinde, sınıf bazında, seçilen T'de ortalama entropi karşılaştırılacak. Herhangi bir sınıfta eğitim entropisi doğrulamanın yarısından azsa (öğretmen eğitim verisinde belirgin biçimde daha emin) yumuşak etiketler çapraz tahminle üretilecek.
3. T ızgarası {2, 4, 8}, α ızgarası {0,5, 0,9}; seçim doğrulama seçim F1 ile (öğrenci CNN ls01 ayarlarıyla, ls 0,1).

### Öğretmen cevaplarının üretimi hazırlandı (20 Kasım 2026)
- `src/soft_labels.py` (md5 c54a5013…): E05b ve E05'in 5'er seed'ini best.pt'den yükleyip eğitim dosyasının tüm çerçevelerinde (eğitim + doğrulama; test yok) float32 logit üretir; seed başına ve seed ortalaması (öğretmen) olarak `results/teacher/<deney>_W128/` altına kaydeder.
- Kontroller: (1) her seed'in doğrulama tahminleri eğitimde kaydedilen val_best.npy ile karşılaştırılır (model doğru yüklendi mi); (2) ön kayıttaki entropi kuralı (T = 2, 4, 8; herhangi bir sınıfta eğitim entropisi < 0,5 × doğrulama → çapraz tahmin); (3) T=4'te hedef dışı olasılık yapısı. `report.json`'a yazılır.
- Kod denemesi (CPU, küçük veri) sorunsuz. Çalıştırma: `.\scripts\run_ogretmen.ps1` (bilgisayarda, RTX 3050).

### Öğretmen cevapları üretildi ve kontrolden geçti (20 Kasım 2026, RTX 3050)
- `run_ogretmen.ps1`: E05b ve E05, 5'er seed, 1.795.575 çerçeve; model başına ~3 dk. Her seed'in yeniden üretilen doğrulama tahminleri kayıtlı val_best.npy ile **%100 aynı** (model doğru yüklendi). Logitler sonlu (E05b −7,8…10,9; E05 −1,4…3,0 — etiket yumuşatma logitleri sıkıştırıyor).
- Öğretmen (5 seed logit ortalaması): E05b eğitim makro F1 0,9972 / doğrulama seçim F1 0,9983; E05 0,9946 / 0,9976.
- **Ön kayıt entropi kontrolü geçti (her iki öğretmen):** T = 2, 4, 8'de sınıf bazında eğitim/doğrulama entropi oranı 0,95–1,09 (eşik 0,5). Öğretmen eğitim çerçevelerinde doğrulamadakinden daha emin değil → **çapraz tahmin gerekmiyor.**
- **Hedef dışı yapı (T=4, eğitim, doğru tahminler):** E05b — Flooding: Normal 0,077 / Injection 0,033 / Impersonation 0,035; Injection: Normal 0,060 / diğerleri ~0,028; Impersonation: Normal 0,050 / diğerleri ~0,036 → saldırı sınıfları en çok Normal'e benziyor (anlamlı yapı). E05 — tüm hedef dışı sınıflar 0,182 (yapı yok; beklendiği gibi).
- Öğretmenin etiketle uyuşmadığı eğitim çerçeveleri: E05b 891 (%0,06), çoğu normal etiketli deauth (0x0c) → Flooding (489) ve 0x00 → Flooding (157). Saldırı sınıflarında öğretmen etiketlerle neredeyse tamamen uyumlu (3 hata). Not: damıtma bu çerçevelerde öğrenciyi etiketten hafifçe uzaklaştırır; α < 1 ve gerçek etiket terimi korunuyor.

### E06 hazırlığı (20 Kasım 2026)
- `src/train.py` (md5 0499f387…): damıtmada öğretmen terimi (KL × T²) de sınıf ağırlıklı (gerçek sınıfın ağırlığı; `distill.class_weighted: true`). Gerekçe: aksi halde α = 0,9'da kaybın %90'ı ağırlıksız olur, dengesiz veri önlemi devre dışı kalır ve damıtmanın etkisi bundan ayırt edilemez. Ağırlıksız hali eski formülle birim testte birebir aynı. `deneyler.csv`'ye teacher / T / alpha sütunları. Damıtmasız kod yolu değişmedi (E03 ls01 karşılaştırma noktası geçerli).
- 12 ayar: `configs/E06_{E05b,E05}_T{2,4,8}_a{05,09}.yaml` (CNN ls01 ayarlarını devralır). `scripts/run_E06.ps1`: 12 × 5 seed = 60 eğitim (~3 sa).
- **Seçim kuralı (ön kayıt):** her öğretmen için en iyi (T, α) = 5 seed ortalama doğrulama seçim F1'i en yüksek olan; ilk iki arasındaki fark seed std’sinden küçükse **saldırı altında yanlış alarmı daha düşük olan** seçilir. Ana karşılaştırma: seçilen E05b-damıtmalı CNN vs CNN ls01 (5 seed, ort. ± std); ikincil: E05-damıtmalı CNN. Test seti yalnızca bu seçimden ve ön kayıt belgesinden sonra.
- `run_E06.ps1` düzeltmesi: PowerShell değişken adları büyük/küçük harfe duyarsız olduğu için `$t` (öğretmen) ile `$T` (sıcaklık) aynı değişkendi → ayar adı `E06_2_T2_a05.yaml` oluştu, hiçbir eğitim başlamadı. Değişkenler `$ogretmen/$sicaklik/$alfa` yapıldı; ayar dosyası yoksa betik durur.

---

## E06 — Damıtmalı CNN sonuçları (20 Kasım 2026, RTX 3050, 60 eğitim)

**Bütünlük:** 60/60 eğitim tamam; hepsi aynı kod (train.py sha256 86f5b7d8…), her ayar dosyası doğru öğretmen / T / α ile (öğretmen dosyası sha: E05b e511862d…, E05 bdbc92fb…), ls 0,1, seçim kuralı açık, öğretmen terimi sınıf ağırlıklı. Yinelenen kayıt yok.

**Izgara (5 seed ort. ± std, doğrulama seçim makro F1 / saldırı altında yanlış alarm / normal deauth → saldırı):**

| Ayar | Seçim F1 | Saldırı altında YA | Deauth |
|---|---|---|---|
| CNN ls01 (damıtmasız) | 0,9527 ± 0,0025 | %2,25 | 1.250 |
| E05b T2 α0,5 / α0,9 | 0,9537 / 0,9553 | %2,26 / %2,09 | 1.298 / 1.162 |
| E05b T4 α0,5 / **α0,9** | 0,9571 / **0,9596 ± 0,0008** | %1,83 / **%1,65** | 901 / **842** |
| E05b T8 α0,5 / α0,9 | 0,9571 / 0,9582 ± 0,0039 | %1,82 / %1,68 | 944 / 835 |
| E05 T2 α0,5 / **α0,9** | 0,9495 / **0,9509 ± 0,0025** | %2,67 / %2,43 | 1.597 / 1.332 |
| E05 T4 α0,5 / α0,9 | 0,9502 / 0,9494 | %2,59 / %2,60 | 1.522 / 1.528 |
| E05 T8 α0,5 / α0,9 | 0,9500 / 0,9492 | %2,52 / %2,60 | 1.453 / 1.505 |

**Ön kayıtlı seçim:** E05b → T4 α0,9 (ikinci T8 α0,9, fark 0,0014; eşitlik kuralına göre de yanlış alarmı düşük olan T4 α0,9). E05 → T2 α0,9 (ikinci T4 α0,5, fark 0,0007 < std; yanlış alarmı düşük olan T2 α0,9).

**Ön kayıtlı birincil sonuç (argmax kararı):**
- E05b-damıtmalı CNN vs CNN ls01: seçim F1 **+0,0070** (0,9596 ± 0,0008 vs 0,9527 ± 0,0025; Welch p = 0,002; 5 damıtmalı seed'in en kötüsü, 5 damıtmasızın en iyisinden yüksek → MWU p = 0,008). Saldırı altında yanlış alarm %2,25 → %1,65 (p = 0,001); normal deauth hatası 1.250 → 842; Flooding F1 0,877 → 0,895; Impersonation 0,940 → 0,949. Seed std'si 3 kat küçük.
- E05-damıtmalı (kontrol) vs CNN ls01: −0,0018 (p = 0,29) → fark yok. E05b'nin 6 ayarının hepsi ls01'den iyi, E05'in 6 ayarının hepsi ls01'den kötü ya da eşit. Ön kayıttaki hipotez (E05 ≈ ls01, E05b ≥ ls01) argmax düzeyinde doğrulandı.
- Bedel: kaçırılan saldırı çerçevesi 384 → 503 (+%31, p = 0,056); çoğu Flooding deauth (313 → 391) ve Flooding beacon (59 → 96) → Normal. Seed başına 679 çerçeve düzeldi (417'si normal deauth), 167 bozuldu (89'u Flooding deauth → Normal).
- Ezber yok: eğitim alt örneği 0,9583, doğrulama 0,9596. check_memorization uyarısı CNN ls01 ile aynı desen (Probe dilimi). Probe Response taşkını: öğrenciler öğretmenin aksine yine Impersonation diyor (alarm veriyor).

### Şüpheci kontrol — kazancın mekanizması: karar eşiği kayması
1. **Eşikten bağımsız ölçütler iyileşmedi:** ikili saldırı/normal ROC-AUC ls01 0,99945 → damıtmalı 0,99861; AP(saldırı) 0,9950 → 0,9928; Impersonation AP 0,994 → 0,962. Sabit yanlış alarmda (saldırı altında %1) saldırı tespiti: ls01 0,9672, damıtmalı 0,9669, E05 kontrol 0,9685 → **aynı.**
2. **Yalnızca eşik kaydırma aynı sonucu veriyor:** ls01'in P(Normal)'i tek bir sabitle (log-bias 0,69) çarpılıp saldırı altında yanlış alarmı %1,65'e getirilince seçim F1 0,9596 ± 0,0010, kaçırılan 526 — damıtmalı modelle birebir aynı. E05 kontrolü de aynı işlemle 0,9604.
3. **En iyi eşikte (doğrulamada seçilen, tüm modellere aynı işlem):** CNN ls01 0,9704, ls0 0,9706, E05 kontrol 0,9700, **E05b-damıtmalı 0,9652** → damıtmalı model en iyi eşikte daha kötü. Tüm CNN'lerde en iyi eşik P(Normal) × e^(2,8–3,9) ≈ 17–50 kat → sınıf ağırlıklı kayıp tek çerçeve CNN'ini saldırı sınıflarına doğru fazla kaydırıyor; argmax kararı kalibre değil.
**Yorum:** Damıtmanın argmax düzeyindeki kazancı, öğretmenden aktarılan ayırt edici bilgiden değil, öğrencinin karar noktasının Normal'e doğru kaymasından geliyor. Tek çerçevede bağlam bilgisi geri kazanılamıyor (öğretmen 0,998 – öğrenci 0,960 farkının ~%15'i kapandı ve o da eşik etkisi). Karar: bu bulgu olduğu gibi raporlanacak; kullanıcıyla yön konuşulacak (eşik kalibrasyonunu tüm modeller için ön kayda almak önerisi).

---

## E07 ön kaydı — 16 çerçevelik hafif zamansal model ve uzun bağlamdan damıtma (20 Kasım 2026, sonuçlar görülmeden)
**Durum:** Hocaya danışılıyor (21 Kasım). Onaylanmazsa E07 kodu ve sonuçları kaldırılır, makale E06 bulguları üzerine (A yolu) kurulur. Mevcut deneylerin hiçbiri değişmedi.

**Gerekçe:** E06'da tek çerçeveye damıtmanın argmax kazancı yalnızca eşik kaymasıydı (eşikten bağımsız ölçütlerde iyileşme yok); bağlam modelinin kullandığı bilgi tek çerçevede yok. E04'e göre bilginin çoğu kısa geçmişte (16 çerçevelik bağlam modeli seçim F1 0,9955; 128 çerçeve 0,998). Sadia ve ark.'ndaki "çerçeveler bağımsız sınıflandırılıyor" boşluğunu doğrudan hedefler.

**Model (`src/models.py` TemporalCNN, md5 c91c4dd5…; `train.py` md5 18a73788… — yalnızca pencere girdisi alan model türlerine "tcn" eklendi):** girdi = mevcut çerçeve + önceki 15 çerçeve (yalnızca geçmiş, aynı segment; bağlam modeliyle aynı `data.windows` kuralı), + geçerlilik kanalı. Zaman ekseninde nedensel genişletilmiş 1B evrişim (96 kanal, çekirdek 3, genişleme 1/2/4, alıcı alan 15), son konum + geçerli konum ortalaması → Dense(64) → 4 sınıf. **78.852 parametre** (tek çerçeve CNN 73.156 → kapasite eşit tutuldu). Maskeli konumlara gürültü verildiğinde çıktı değişmiyor (birim test). Kod denemesi (CPU, küçük veri) her iki ayarda sorunsuz.
**Eğitim:** CNN ls01 ile tamamen aynı ayarlar (AdamW lr 1e-3, batch 1024, ls 0,1, sınıf ağırlıkları, seçim kuralı, erken durdurma 8).
**Deneyler:** E07a `E07_tcn16_damitmasiz` (5 seed); E07b `E07_tcn16_E05b_T4_a09` (E05b öğretmeni, T=4, α=0,9, sınıf ağırlıklı öğretmen terimi — E06'dan sabit, yeni arama YOK) (5 seed). `scripts/run_E07.ps1`.
**Değerlendirme (ön kayıt):**
1. Birincil: E07b vs E07a — seçim makro F1 (argmax) **ve** eşikten bağımsız ölçütler (sınıf bazında ROC-AUC, AP; ikili saldırı AP) **ve** doğrulamada seçilen tek bias ile eşik ayarlı seçim F1. Damıtmanın katkısı yalnızca argmax ile birlikte en az bir eşikten bağımsız ya da eşik ayarlı ölçütte de aynı yönde ve anlamlı (Welch p < 0,05) iyileşme varsa kabul edilir; yalnızca argmax iyileşirse "eşik etkisi" olarak raporlanır.
2. İkincil: E07a vs CNN ls01 (kısa geçmişin katkısı); E07a/E07b vs E05b (kalan fark); saldırı altında yanlış alarm, normal deauth hataları, kaçırılan saldırı, Probe Response davranışı; parametre sayısı ve çıkarım süresi.
3. Sınırlama önceden kabul: 128 çerçeve ile 16 çerçeve arasındaki fark dar olabilir (E04 W16 0,9955); sonuç ne çıkarsa çıksın raporlanır.
**Durma tarihi:** 25 Kasım.

- Not (21 Kasım 00:25): E07 sonuçları, kullanıcının isteğiyle danışmanın görüşü alınmadan önce incelendi. Deney tasarımı ve başarı kuralı yukarıda sonuçlardan önce yazılmıştı; değiştirilmedi.

## E07 sonuçları (21 Kasım 2026, RTX 3050, 10 eğitim)
**Bütünlük:** 10/10; hepsi aynı kod (train.py sha256 55822874…, models.py b91c8f43…), TCN W=16, 78.852 parametre; E07b'de T=4, α=0,9. Yinelenen kayıt yok. Eğitim başına 4–9 dk, 16–28 epoch.

| (doğrulama, 5 seed ort.) | Ağaç | CNN ls01 | CNN damıtmalı (E06) | **TCN16 (E07a)** | TCN16 damıtmalı (E07b) | Transformer W16 (E04, 3 seed) | Öğretmen W128 (E05b) |
|---|---|---|---|---|---|---|---|
| Parametre | — | 73k | 73k | **79k** | 79k | 537k | 552k |
| Seçim F1 (argmax) | 0,9797 | 0,9527 | 0,9596 | **0,9917 ± 0,0007** | 0,9913 ± 0,0003 | 0,9917 ± 0,0052 | 0,9978 |
| Seçim F1 (ayarlı eşik) | 0,9869 | 0,9704 | 0,9657 | **0,9929** | 0,9919 | 0,9935 | 0,9982 |
| AP saldırı / Flooding | 0,9988 / 0,992 | 0,9950 / 0,965 | 0,9928 / 0,963 | 0,9981 / 0,991 | **0,9995** / 0,991 | 0,9987 / 0,989 | 0,9996 / 0,997 |
| Tespit (saldırı altı YA %1'de) | 0,9912 | 0,9672 | 0,9669 | **0,9999** | 0,9998 | 0,9994 | 1,0000 |
| F1 Flooding / Impersonation | 0,943 / 0,978 | 0,877 / 0,940 | 0,895 / 0,949 | **0,982 / 0,986** | 0,980 / 0,985 | 0,979 / 0,989 | 0,994 / 0,997 |
| Saldırı altında YA | %1,19 | %2,25 | %1,65 | **%0,15** | %0,15 | %0,26 | %0,13 |
| Normal deauth → saldırı | 687 | 1.250 | 842 | **84** | 82 | 153 | 75 |
| Kaçırılan saldırı (seçim) | 202 | 384 | 503 | **17** | 31 | 40 | 5 |
| Probe Response → Normal | 0 | 1 | 1 | 198 ± 264 | 28 ± 38 | 823 | 1.195 |

**E07a (kısa geçmiş) vs CNN ls01:** seçim F1 +0,039, eşik ayarlı +0,022, AP(Flooding) +0,026, sabit yanlış alarmda tespit +0,033, saldırı altında yanlış alarm −%93, deauth hatası 1.250 → 84 (hepsi p < 0,001, MWU p = 0,008). Eşikten bağımsız ölçütlerde de iyileşme → gerçek ayırt etme kazancı, eşik etkisi değil. Ağacı da geçiyor (+0,012 argmax, +0,006 ayarlı). 7 kat büyük 16 çerçevelik Transformer'la aynı düzeyde ve çok daha kararlı (std 0,0007 vs 0,0052).

**E07b (damıtma) vs E07a — ön kayıtlı birincil karşılaştırma:** argmax seçim F1 −0,0004 (p = 0,31), eşik ayarlı −0,0009 (p = 0,017, damıtmalı daha kötü), ROC-AUC fark yok, AP(saldırı) +0,0014 (p = 0,002), sınıf AP'leri fark yok, saldırı altında YA fark yok, deauth −1,6. **Ön kayıtlı kurala göre damıtmanın katkısı kabul edilmez** (argmax'ta iyileşme yok). İkincil gözlem: damıtma görülmemiş Probe Response taşkınını daha sık alarm olarak işaretletiyor (Normal 198 → 28, ikili tespit 0,992 → 0,998) — ön kayıtta birincil değil, keşif bulgusu.
**Öğretmene kalan fark:** seçim F1 −0,0065 (p < 0,001); damıtma bu farkı kapatmadı.
**Ezber:** eğitim alt örneği 0,9952 / doğrulama 0,9917 (fark 0,0035). Uyarılar yalnızca Probe dilimi; Probe hariç görülmemiş Flooding vektörlerinde recall 0,963 (görülmüş 1,000; fark < 0,10 eşiği, ama öğretmenden (0,999) ve ağaçtan (0,989) düşük → raporlanacak).
**Bağlam kullanımı:** son çerçeve ablasyonu 0,74–0,81.
**Hız notu:** çıkarım ölçümleri masaüstünde gürültülü (aynı TCN modeli 8,1 ve 2,2 µs/çerçeve); öğretmen L4'te ölçüldü. Makale için tek GPU'da kontrollü bir hız ölçümü yapılacak.
**Yorum:** Kazancın kaynağı damıtma değil, hafif modelin kısa geçmişi görmesi. 79k parametreli 16 çerçevelik model, tek çerçeve CNN'inin bütün zayıflıklarını kapatıyor ve öğretmenin saldırı altındaki yanlış alarm düzeyine iniyor. Uzun bağlamdan damıtma, ne tek çerçeve ne de 16 çerçeve modelinde ayırt etme gücünü anlamlı biçimde artırmadı.

### E07 şüpheci kontroller (21 Kasım 2026)
1. **Pencere ezberi imkânsız:** doğrulamadaki 16 çerçevelik pencerelerin %0,0'ı eğitim kısmında birebir var (tek çerçeve vektörlerinde bu oran %76,1). Tüm doğrulama başarısı hiç görülmemiş pencereler üzerinde. Görülmemiş pencerelerde recall TCN16: Normal 0,999, Flooding 0,976, Injection 1,000, Impersonation 0,999.
2. **Girdi örtüşmesi yok:** hiçbir doğrulama çerçevesinin penceresine eğitim kısmından çerçeve girmiyor (0 / 269.340).
3. **"Komşu saldırıysa ben de saldırıyım" kestirmesi yok:** geçmiş 15 çerçevesinin ≥%90'ı saldırı olan normal çerçevelerde (n = 503) TCN16 yanlış alarmı %0,99 (komşu kopyalasaydı ~%100 olurdu; öğretmen de %0,99). Geçmiş 15 çerçevesinde hiç saldırı olmayan saldırı çerçeveleri (saldırı başlangıcı, n = 699) %99,8 yakalanıyor → model saldırıyı komşu etiketinden değil, içerikten tanıyor.
4. Sınırlama: doğrulama, eğitimle aynı kayıttan (13 saldırı epizodu, Probe hariç); testte (farklı kayıt, belgelenmiş kayma) başarının düşmesi bekleniyor.

---

## E08 ön kaydı — DNN: tek çerçeve damıtmasız / tek çerçeve damıtmalı / 16 çerçeve (21 Kasım 2026, sonuçlar görülmeden)
- **Amaç:** (1) Sadia'nın DNN'inin düzeltilmiş protokoldeki karşılığı; (2) damıtmanın etkisizliği CNN'e özgü mü (genellik); (3) kısa geçmişin kazancı mimariden bağımsız mı.
- **Modeller (`src/models.py` md5 5bab8359…, `train.py` md5 63c4e314… — yalnızca pencere girdili türlere "dnn_win" eklendi):** DNN3 (256-128-64, ReLU, dropout 0,2; Sadia ayrıntı vermediği için kendi tasarımımız) — tek çerçeve 50.884 parametre. DNNWindow: aynı gizli katmanlar, girdi = 16 çerçevelik pencere (yalnızca geçmiş, aynı segment) + geçerlilik kanalı düzleştirilmiş → 193.220 parametre (ilk katman büyüdüğü için; tek çerçeve DNN'in 3,8 katı, bağlam modelinin ~1/3'ü). Maskeli konumlar çıktıyı etkilemiyor (birim test).
- **Ayarlar:** CNN ls01 ile aynı eğitim ayarları. Damıtmalı: E05b, T=4, α=0,9, sınıf ağırlıklı (E06'dan sabit, yeni arama yok).
- **Deneyler:** `E08_dnn_{tek_damitmasiz, tek_E05b_T4_a09, w16_damitmasiz}`, 5'er seed (15 eğitim), `scripts/run_E08.ps1`.
- **Değerlendirme:** E06/E07 ile aynı kural — damıtmanın katkısı yalnızca argmax ile birlikte eşikten bağımsız ya da eşik ayarlı ölçütte de anlamlı iyileşme varsa kabul. 16 çerçeve DNN vs tek çerçeve DNN: argmax, eşik ayarlı, AP/ROC-AUC, saldırı altında yanlış alarm, deauth. Parametre farkı sınırlama olarak raporlanacak.

### Rapor güncellemesi (21 Kasım 2026)
- `src/plots.py` (md5 38e4554c…): her eğitim raporuna "Operating point and threshold-independent metrics" bölümü eklendi: (1) normal çerçevelerde yanlış alarm, aynı saniyede saldırı olmayan / olan dönemler ve saldırı türüne göre; (2) seçim çerçevelerinde ikili (saldırı/normal) ve sınıf bazında ROC-AUC (5 basamak) ve ortalama kesinlik; (3) saldırı altında %1 ve %0,1 yanlış alarmda saldırı tespit oranı; (4) argmax ile doğrulamada seçilen tek P(Normal) çarpanıyla makro F1 (yalnızca teşhis). Eski eğitimlerde seçim maskesi kayıtlı değilse aynı kural yeniden hesaplanır. E07 seed 0 raporunda değerler analiz betiğiyle aynı (argmax 0,9917, ayarlı 0,9930). Eğitimi etkilemez; tüm raporlar `python src/plots.py --all` ile yeniden üretilebilir.

## E08 sonuçları — DNN (21 Kasım 2026, RTX 3050, 15 eğitim)
**Bütünlük:** 15/15; aynı train.py (sha256 6b3916e3…) ve models.py (6f02263d…); türler ve damıtma ayarları doğru; yinelenen kayıt yok; 15 raporun hepsinde yeni çalışma noktası bölümü var; ezber testi 15/15. Eğitim başına 3,5–12 dk, 17–48 epoch.

| (doğrulama, 5 seed ort.) | CNN ls01 | **DNN tek** | DNN tek damıtmalı | **DNN 16 çerçeve** | TCN16 (E07a) | Ağaç | Öğretmen W128 |
|---|---|---|---|---|---|---|---|
| Parametre | 73k | 51k | 51k | 193k | 79k | — | 552k |
| Seçim F1 (argmax) | 0,9527 | 0,9702 ± 0,0009 | 0,9730 ± 0,0012 | 0,9889 ± 0,0003 | 0,9917 | 0,9797 | 0,9978 |
| Seçim F1 (ayarlı eşik) | 0,9704 | 0,9753 | 0,9772 | 0,9899 | 0,9929 | 0,9869 | 0,9982 |
| ROC-AUC / AP (saldırı) | 0,99945 / 0,9950 | 0,99970 / 0,9969 | 0,99890 / 0,9950 | 0,99982 / 0,9980 | 0,99990 / 0,9981 | 0,99980 / 0,9988 | 0,99990 / 0,9996 |
| Tespit (saldırı altı YA %1'de) | 0,9672 | 0,9838 | 0,9873 | 0,9999 | 0,9999 | 0,9912 | 1,0000 |
| F1 Flooding / Impersonation | 0,877 / 0,940 | 0,917 / 0,967 | 0,923 / 0,972 | 0,976 / 0,980 | 0,982 / 0,986 | 0,943 / 0,978 | 0,994 / 0,997 |
| Saldırı altında YA | %2,25 | %1,48 | %1,25 | %0,16 | %0,15 | %1,19 | %0,13 |
| Normal deauth → saldırı | 1.250 | 879 | 771 | 75 | 84 | 687 | 75 |
| Kaçırılan (seçim) | 384 | 224 | 258 | 19 | 17 | 202 | 5 |
| Probe Response → Normal | 1 | 1.555 | 1.556 | 388 | 198 | 0 | 1.195 |
| İkili tespit (tümü) | 0,986 | 0,936 | 0,935 | 0,986 | 0,992 | 0,993 | 0,957 |

1. **Tek çerçeve DNN, CNN'den iyi:** argmax +0,0175, eşik ayarlı +0,0049, ROC-AUC/AP de iyi (hepsi p < 0,01). Ama Probe Response taşkınını CNN'in aksine neredeyse tamamen Normal sanıyor (1.555/1.558) → tüm doğrulamada ikili tespit 0,936.
2. **Tek çerçeve DNN'de damıtma (ön kayıtlı kural):** argmax +0,0028 (p = 0,004), saldırı altında YA −0,23 puan (p = 0,001), deauth −108; **ama** eşik ayarlı +0,0019 (p = 0,19, anlamlı değil) ve eşikten bağımsız ölçütler **kötüleşiyor**: ROC-AUC −0,0008 (p = 0,007), AP(saldırı) −0,0019 (p = 0,002), AP(Impersonation) −0,015 (p < 0,001). → CNN'deki (E06) ile aynı desen: karar eşiği kayması, ayırt etme gücü artmıyor. **Damıtmanın katkısı kabul edilmez.** Damıtmanın etkisizliği üç mimaride (CNN, DNN, TCN16) tutarlı.
3. **16 çerçeve DNN vs tek çerçeve DNN:** argmax +0,0187, eşik ayarlı +0,0146, AP(saldırı) +0,0011, sabit YA'da tespit +0,016, saldırı altında YA %1,48 → %0,16, deauth 879 → 75 (hepsi p < 0,01). Kısa geçmişin kazancı mimariden bağımsız. İstisna: AP(Impersonation) −0,028 (seçim çerçevelerinde Flooding beacon'larının Impersonation puanı artıyor; yanlış tür 179 → 272).
4. **16 çerçeve DNN vs TCN16:** TCN16 daha iyi (argmax +0,0028, eşik ayarlı +0,0030, AP Flooding +0,014; p < 0,001) ve 2,4 kat daha az parametreli → zamansal evrişim kısa geçmişi daha verimli kullanıyor.
5. **Ezber/kestirme (DNN 16):** doğrulama pencerelerinin %0,0'ı eğitimde var; görülmemiş pencerede recall Normal 0,999 / Flooding 0,964 / Injection 1,000 / Impersonation 0,999. Komşu-etiket testi temiz (≥%90 saldırı komşulu normal çerçevelerde YA %0,99; saldırı başlangıçlarında %99,7 tespit). Eğitim alt örneği 0,9964 vs doğrulama 0,9889 (fark 0,0075 — TCN16'nın 0,0035'inden büyük; 193k parametre). Probe hariç görülmemiş Flooding vektörlerinde recall 0,945 (TCN16 0,963, ağaç 0,989) → genelleme konusunda en zayıf pencere modeli; raporlanacak.
6. Bağlam kullanımı: son çerçeve ablasyonu 0,66.

---

## E09 + E10 ön kaydı — pencere ızgarası ve LSTM (21 Kasım 2026, sonuçlar görülmeden)
**Yeni makale sorusu (danışmana sorulan yönle uyumlu):** "Hafif bir Wi-Fi saldırı tespit modeli için ne kadar çerçeve geçmişi gerekir ve hangi mimari bunu en verimli kullanır?" Damıtma ikincil bulgu (üç mimaride katkı yok).
**Kod:** `src/models.py` md5 a02afb32… (LSTMWindow eklendi: çerçeveleri zaman sırasıyla okuyan LSTM, 128 birim, 86.020 parametre), `src/train.py` md5 81c87703… (yalnızca pencere girdili türlere "lstm_win" eklendi). Birim test: maskeli konumlar çıktıyı etkilemiyor. Tüm ayarlar küçük veriyle CPU'da denendi.
**Adlandırma:** klasör = `{deney}_{mimari ve amaç}/{mimari}_{pencere}_{damıtma}`; ayar dosyası adı varyantla aynı.

| Deney klasörü | Varyantlar (her biri 5 seed) | Parametre |
|---|---|---|
| `E10_LSTM_tekcerceve_ve_pencere16` | `LSTM_tekcerceve_damitmasiz`, `LSTM_tekcerceve_damitmali_E05b_T4_a09`, `LSTM_pencere16_damitmasiz` | 17.412 / 17.412 / 86.020 |
| `E09a_TCN_pencere_izgarasi` | `TCN_pencere04/08/32/64_damitmasiz` | 78.852 (sabit) |
| `E09b_LSTM_pencere_izgarasi` | `LSTM_pencere04/64_damitmasiz` | 86.020 (sabit) |
| `E09c_DNN_pencere_izgarasi` | `DNN_pencere04/08_damitmasiz` | 79.556 / 117.444 |

Toplam 55 eğitim, Colab L4 (`notebooks/colab_egitim_E09_E10.ipynb`, `AWID_guncelleme_E09_E10.zip`). Eğitim ayarları CNN ls01 ile aynı; damıtma yalnızca tek çerçeve LSTM'de (E06'dan sabit T=4, α=0,9).
**Kurallar:**
1. **Hafif model bütçesi:** temel makaledeki CNN'in boyutu, 154.819 parametre. DNN 16 çerçeve (193.220) bütçe dışı olarak işaretlenir.
2. **Pencere seçimi (her mimari için):** 5 seed ortalama seçim F1'i en iyi pencereyle arasındaki fark, ikisinin seed std'lerinin büyüğünden küçük olan **en küçük pencere**.
3. **TCN-128 (koşullu):** TCN-64, TCN-32'den anlamlı biçimde iyiyse (Welch p < 0,05 ve fark > std) 5 seed ile eklenir; değilse eklenmez.
4. **Karşılaştırma:** (a) ortak pencerelerde (1, 4, 16) mimariler arası Welch testleri; (b) başarı–maliyet (parametre ve kontrollü ölçülen çıkarım süresi) grafiği, Pareto sınırı ve bütçe çizgisi; (c) iki soru: "0,99 seçim F1'ini en düşük maliyetle geçen model" ve "bütçe içinde en başarılı model". Başarı ölçütleri: seçim F1 (argmax ve eşik ayarlı), ROC-AUC/AP, saldırı altında yanlış alarm.
5. Damıtma (tek çerçeve LSTM): E06/E08 ile aynı kural (argmax ile birlikte eşik ayarlı ya da eşikten bağımsız ölçütte de anlamlı iyileşme yoksa katkı kabul edilmez).
- **Düzeltme (aynı gün, eğitimden önce):** LSTM'in pencere noktaları bir arada dursun diye 16 çerçevelik LSTM, E10'dan `E09b_LSTM_pencere_izgarasi/LSTM_pencere16_damitmasiz`'e taşındı; E10 klasörü `E10_LSTM_tekcerceve` (yalnızca `LSTM_tekcerceve_damitmasiz`, `LSTM_tekcerceve_damitmali_E05b_T4_a09`). Ayarların içeriği değişmedi; toplam yine 55 eğitim. Defter ve zip güncellendi.

### Karşılaştırma şekilleri betiği (21 Kasım 2026)
- `src/compare_models.py` (md5 a2…, bkz. dosya): KAYIT listesindeki tüm (mimari, pencere, damıtma) eğitimleri için doğrulama ölçütlerini seed bazında yeniden hesaplar (`results/karsilastirma/metrics_val.csv`, `metrics_val_summary.csv`) ve dört makale şekli üretir (PNG + PDF, İngilizce, IEEE boyutu, renk körlüğüne uygun palet doğrulandı): başarı–parametre (bütçe, 0,99 hedefi, Pareto sınırı, ağaç referans çizgisi), pencere eğrisi, saldırı sırasında yanlış alarm, damıtmanın etkisi (argmax / eşik ayarlı / AP, %95 GA). Eksik deneyler atlanır; E09/E10 gelince yeniden çalıştırılır. Hız ekseni kontrollü ölçümden sonra eklenecek. Test seti kullanılmaz.
- Not: Transformer W4/W8/W64 tek seed (E04), W16/W32 3 seed; E04 eski seçim kuralıyla eğitilmişti (ölçütler aynı kayıtlı en iyi epoch tahminlerinden hesaplanıyor).
- **Rapor yenileme kontrolü (21 Kasım):** `plots.py --all` sonrası 123/123 eğitimin raporu güncel; hepsinde çalışma noktası bölümü var, yarım dosya / nan yok. Ağaç raporlarında 8 grafik (epoch tabanlı 4 grafik ağaç için uygulanamaz — beklenen). Rapordaki değerler `compare_models.py`'nin bağımsız hesabıyla 7 örnekte birebir aynı. E02 (karıştırılmış etiket) raporunda ROC-AUC 0,511, seçim F1 0,237 → beklendiği gibi şans düzeyi.

## E09 + E10 sonuçları — pencere ızgarası ve tek çerçeve LSTM (22 Kasım 2026)
**Bütünlük:** 55/55 eğitim (DNN W8 seed 3 klasörü sonradan Drive'dan indirildi; Colab'de eğitilmişti, en iyi epoch 12/20). Hepsi aynı kod (train.py sha256 6359d9d2…, models.py 317b864a…), A100 40/80 GB, 5 seed, yinelenen kayıt yok, her eğitimde rapor ve memorization.json var. `deneyler.csv` 178 satır (E09a 20, E09b 15, E09c 10, E10 10); Colab'den gelen `deneyler_colab.csv`'nin 77 satırının hepsi `deneyler.csv`'de bulunduğu doğrulandıktan sonra dosya silindi. `summarize.py` ve `compare_models.py` yeniden çalıştırıldı.
**Kod:** `src/compare_models.py` (md5 30719b73…): (1) seed başına ölçüt önbelleği `results/karsilastirma/cache/` (tahmin dosyasının boyutu + zamanı anahtar; değişirse yeniden hesaplanır) — bilgisayardaki 3 dakikalık komut sınırı yüzünden; sonuçları değiştirmez. (2) Daha canlı palet (renk körlüğü ve kontrast kontrolü geçti): TCN #1a5fd8, LSTM #f0601a, DNN #0a9c6a. (3) `selected_windows()`: kural 2 kodda; başarı–parametre şeklinde W1 ve seçilen pencere dolu, diğer pencereler içi boş; pencere eğrisinde seçilen pencere halkalı, Transformer W4–W64 (1–3 seed) içi boş; yanlış alarm şekli tek çerçeve + seçilen pencereler + W128.

**Doğrulama, seçim çerçeveleri, 5 seed ortalama ± std (argmax / eşik ayarlı / AP saldırı / saldırı altında YA):**
| Model | Param. | Seçim F1 | Ayarlı | AP | YA (saldırı altında) |
|---|---|---|---|---|---|
| CNN W1 | 73.156 | 0,9527 ± 0,0025 | 0,9704 | 0,9950 | %2,25 |
| LSTM W1 | 17.412 | 0,9657 ± 0,0053 | 0,9765 | 0,9963 | %1,82 |
| DNN W1 | 50.884 | 0,9702 ± 0,0009 | 0,9753 | 0,9969 | %1,48 |
| Ağaç W1 | — | 0,9797 ± 0,0006 | 0,9869 | 0,9988 | %1,19 |
| TCN W4 / W8 / W16 / W32 / W64 | 78.852 | 0,9890 / 0,9911 / 0,9917 / 0,9909 / 0,9908 | 0,9917–0,9929 | 0,9981–0,9986 | %0,14–0,24 |
| LSTM W4 / W16 / W64 | 86.020 | 0,9872 / 0,9889 / 0,9896 | 0,9922–0,9924 | 0,9987–0,9994 | %0,22–0,32 |
| DNN W4 / W8 / W16 | 79.556 / 117.444 / 193.220 | 0,9893 / 0,9891 / 0,9889 | 0,9899–0,9914 | 0,9980–0,9984 | %0,16–0,21 |
| Transformer W128 (E05b) | 551.812 | 0,9978 ± 0,0007 | 0,9982 | 0,9996 | %0,13 |

**Ön kayıtlı kurallar:**
1. **Pencere seçimi (kural 2):** TCN → **W8** (en iyi W16; fark 0,0006 < 0,0007). DNN → **W4** (en iyisi W4). LSTM → **W64** (en iyisi W64; W16 farkı 0,0007 > 0,0005). LSTM'in en iyisi denenen en büyük pencerede; eğri hâlâ hafif yükseliyor (W16→W64 +0,0007, p = 0,04) — sınırlama olarak yazılacak, kuralda LSTM-128 yoktu, eklenmiyor.
2. **TCN-128 (kural 3): eklenmez.** TCN W64 − W32 = −0,0001 (p = 0,69).
3. **Mimari karşılaştırma (kural 4a):** W1: Ağaç > DNN ≈ LSTM > CNN (DNN−LSTM +0,0045, p = 0,13). W4: TCN ≈ DNN (p = 0,14), ikisi de LSTM'den iyi (argmax +0,002, p < 0,001; ayarlı eşikte LSTM biraz daha iyi). W16: TCN > DNN ve LSTM (argmax +0,0028, p < 0,001; ayarlı TCN−DNN +0,0030 p < 0,001, TCN−LSTM +0,0005 p = 0,09). Bütçe içinde en başarılı: **TCN W16** (0,9917); 0,99'u en düşük maliyetle geçen: **TCN W8** (78.852 parametre; TCN W8 ve W16 aynı boyutta, kurala göre W8). DNN W16 bütçe dışı ve DNN W4'ten iyi değil.
4. **Damıtma, tek çerçeve LSTM (kural 5):** argmax +0,0130 (p = 0,004), eşik ayarlı +0,0037 (**p = 0,045**), saldırı altında YA %1,82 → %0,85; **ama** ROC-AUC −0,0017 (p < 0,001) ve AP −0,0029 (p < 0,001) kötüleşiyor. Kural lafzen sağlanıyor (eşik ayarlı ölçütte p < 0,05) — **kurala göre LSTM'de katkı kabul edilir**, ancak (a) p sınırda ve dört mimarilik karşılaştırmada çoklu test düzeltmesiyle anlamlı değil (Bonferroni eşiği 0,0125), (b) sıralama ölçütleri CNN/DNN'deki gibi kötüleşiyor, (c) kazancın bir kısmı damıtmasız LSTM'in kararsızlığından (seed std 0,0053; seed 4 0,957) geliyor, damıtma seed'leri dengeliyor (std 0,0014). Makalede: "damıtma yalnızca en küçük modelde (17k) sınırda, eşik ayarlı bir kazanç sağladı; ayırt etme gücünü (AP/AUC) hiçbir tek çerçeve mimaride artırmadı" diye raporlanacak. Kural sonradan değiştirilmiyor.

**Kuşkucu kontroller (yeni pencereler, `~/analiz/e09_suphe.py`):**
- Doğrulama pencerelerinin eğitimde birebir görülme oranı: W4 %0,01, W8–W64 %0,00 → pencere ezberi mümkün değil; tüm tespit görülmemiş pencerelerde.
- Komşu etiket kestirmesi yok: geçmişinde hiç saldırı olmayan saldırı çerçevelerinin %99,4–100'ü yakalanıyor; geçmişi %90+ saldırı olan normal çerçevelerde yanlış alarm %0,2–1,7 (tüm normal: ~%0,1). Geçmişi %50–90 saldırı olan normal çerçevelerde YA %0,7–1,8 (n ≈ 2.000–6.000) — saldırı sınırındaki geçişler, beklenen.
- Eğitim alt kümesi − doğrulama seçim F1 farkı: pencereli modellerde +0,004 … +0,008 (DNN W16 en yüksek), tek çerçevede negatif. Aşırı uyum belirtisi yok.
- "Yalnızca son çerçeve" ablasyonu: pencereli modellerde makro F1 0,95–0,96 → 0,66–0,87 düşüyor (geçmiş gerçekten kullanılıyor). LSTM'de düşüş daha az (0,86–0,87), son çerçeveye daha çok yaslanıyor.
- memorization.json bayrakları: her eğitimde tek bayrak, Flooding'in görülmemiş vektörleri (bilinen Probe Response dilimi). Seçim çerçevelerinde görülmüş/görülmemiş pencere ayrımında Flooding geri çağırma 0,964–0,976 (hepsi görülmemiş).

**Sınıf bazında nerede kaybediliyor:** kısa pencereli bütün modeller Injection ≈ 1,000 ve Normal ≈ 0,999'da; fark Flooding (F1 0,972–0,982, geri çağırma ~0,97) ve Impersonation'da (F1 0,978–0,986, kesinlik ~0,96–0,97). W128 Transformer Flooding geri çağırmada 0,9994, Impersonation kesinlikte 0,995.
**Açık soru (karıştırıcı):** W128'in 0,998'i pencere boyundan mı, model büyüklüğünden mi? Transformer W4–W64 (E04) eski seçim kuralı ve 1–3 seed ile ~0,992–0,993; W128 (E05/E05b) yeni kuralla eğitildi. Kısa pencereli modellerde W16 → W64 artışı yok (TCN), W128 Transformer'ın farkı ayrıştırılamıyor. Karar kullanıcıyla.

## E11 — Transformer pencere kontrolü: ÖN KAYIT (22 Kasım 2026, sonuçlardan önce yazıldı)
**Soru:** W128 Transformer'ın (E05b, 0,9978) kısa pencereli modellere (~0,991) üstünlüğü uzun geçmişten mi, model büyüklüğünden mi? E04'teki Transformer W4–W64 eski seçim kuralı, ls 0,1 ve 1–3 seed ile eğitildiği için W128 ile adil karşılaştırılamıyor.
**Tasarım:** `configs/E11_Transformer_pencere16_ls0.yaml` (md5 e940ea3a…) ve `configs/E11_Transformer_pencere64_ls0.yaml` (md5 e63b37bc…). E05b ile birebir aynı (çözümlenmiş ayar karşılaştırıldı: yalnızca pencere ve adlar farklı). 2 × 5 seed = **10 eğitim**, Colab. Kod değişmedi (train.py md5 81c87703…, models.py a02afb32…). Klasör: `results/runs/E11_Transformer_pencere_kontrolu/Transformer_pencere{16,64}_ls0`.
**Ön kayıtlı karar kuralları (seçim çerçevelerinde, argmax seçim F1, 5 seed):**
1. **Birincil — Transformer W16 vs W128 (E05b):** fark < ikisinin std'lerinin büyüğü → "geçmiş 16 çerçevede doyuyor; W128'in kısa pencereli hafif modellere üstünlüğü model kapasitesinden". W128 anlamlı biçimde iyiyse (Welch p < 0,05 ve fark > std) → "uzun geçmiş büyük modelde ek bilgi sağlıyor; hafif bütçede 4–8 çerçeve yeterli ifadesi bu kayıtla yazılır". Arada kalırsa (p < 0,05 ama fark ≤ std ya da tersi) belirsiz olarak raporlanır.
2. **Kapasite etkisi (aynı pencere):** Transformer W16 vs TCN W16 (Welch); fark "aynı geçmişte model büyüklüğünün katkısı" olarak raporlanır.
3. **İkincil:** W64 aynı karşılaştırmalara girer; Transformer ailesine kural 2 (en küçük eşdeğer pencere) {16, 64, 128} üzerinde uygulanır.
4. Eşlik eden ölçütler: eşik ayarlı F1, AP/ROC-AUC, saldırı altında yanlış alarm, sınıf bazında Flooding geri çağırma (farkın büyük kısmı Flooding'de).
5. **Şekiller:** ana pencere eğrisinde ve başarı–parametre şeklinde Transformer noktaları E11 (W16, W64) + E05b (W128) olur; E04 noktaları ana şekillerden çıkar, yalnızca ek/keşif olarak tabloda kalır.
6. Kuşkucu kontroller E09 ile aynı (pencere görülmüş/görülmemiş, komşu kestirmesi, eğitim–doğrulama farkı, son çerçeve ablasyonu). Test seti kullanılmaz.

## E11 sonuçları — Transformer pencere kontrolü (22 Kasım 2026)
**Bütünlük:** 10/10 eğitim, A100 40 GB, aynı kod (train.py sha256 6359d9d2…, models.py 317b864a…), W16 537.476 / W64 543.620 parametre, ls 0, her eğitimde rapor ve memorization.json var. `deneyler.csv` 178 → 188 (yalnızca E11 satırları eklendi; Colab dosyasındaki diğer 77 satırın hepsi zaten vardı), `deneyler_colab_11.csv` silindi. Seed başı 6–20 dk.
**compare_models.py (md5 59c6af18…):** Transformer ailesi = E11 W16, W64 + E05b W128 (hepsi 5 seed, aynı ayar). E04 satırları "Transformer-E04" adıyla yalnızca tabloda (ön kayıt maddesi 5); Pareto sınırı ve şekiller E04'ü içermez.

| Model | Seçim F1 | Ayarlı | AP | YA (saldırı alt.) | Flooding geri çağırma |
|---|---|---|---|---|---|
| TCN W16 (79k) | 0,9917 ± 0,0007 | 0,9929 | 0,9981 | %0,15 | 0,976 |
| Transformer W16 | 0,9958 ± 0,0010 | 0,9965 | 0,9995 | %0,13 | 0,991 |
| Transformer W64 | 0,9971 ± 0,0014 | 0,9978 | 0,9994 | %0,16 | 0,997 |
| Transformer W128 | 0,9978 ± 0,0007 | 0,9982 | 0,9996 | %0,13 | 0,999 |

**Ön kayıtlı kurallar:**
1. **W128 − W16 = +0,0020** (tol 0,0010, p = 0,007); eşik ayarlı +0,0017 (p = 0,018). → **Uzun geçmiş büyük modelde ek bilgi sağlıyor.** AP, ROC-AUC ve saldırı altında YA'da fark yok (p > 0,4); kazanç Flooding geri çağırmada (0,991 → 0,999).
2. **Aynı pencerede kapasite (Transformer W16 − TCN W16) = +0,0041** (p < 0,001), ayarlı +0,0036, AP +0,0014 (p = 0,004). → TCN W16 ile W128 Transformer arasındaki 0,0061'lik farkın ~2/3'ü model kapasitesi, ~1/3'ü 16 → 128 çerçeve geçmiş.
3. **Transformer ailesinde kural 2:** en iyi W128; W64 farkı 0,0008 < 0,0014 → **seçilen pencere W64**; W16 eşdeğer değil. W64 − W16 = +0,0013 (p = 0,15) tek başına anlamlı değil.
**Makale ifadesi:** "Hafif bütçede (≤155k) geçmişin faydası 4–8 çerçevede doyuyor (TCN, DNN); daha uzun pencereyi kullanabilmek için daha büyük bir model gerekiyor. 540k'lık Transformer'da geçmiş 64 çerçeveye kadar kazanç sağlıyor, kalan farkın çoğu model kapasitesi."
**Kuşkucu kontroller:** doğrulama pencerelerinin eğitimde birebir görülme oranı %0; geçmişinde saldırı olmayan saldırıların %99,3–99,6'sı yakalanıyor; geçmişi %90+ saldırı olan normal çerçevelerde YA %0,8 (W16) / %2,4 (W64, n = 174, küçük örnek). Eğitim alt kümesi − doğrulama seçim F1 ≈ 0. Son çerçeve ablasyonu: W16 0,957 → 0,838, W64 0,966 → 0,771 (geçmiş kullanılıyor). Seed 0 ve 3 (W16) ile seed 4 (W64) erken epoch'ta (2–3) seçildi; W64 seed 4 en zayıf (0,9946) — std'ye yansıdı, raporlanacak.

## Test hazırlığı: hız ölçümü, eşik kalibrasyonu, test betiği, ön kayıt (23 Kasım 2026)
- `src/benchmark_speed.py` (sha256 7f333efc…): 17 damıtmasız model (seed 0), aynı bilgisayarda float32; CPU tek çekirdek ve ekran kartında akış gecikmesi (batch 1, medyan ve p95) ve toplu hız (batch 1024). 3 tur, karışık sıra. Doğrulama verisinden gerçek pencereler; test kullanılmaz. Sahte veriyle denendi (parametre sayıları gerçek modellerle aynı). Ağaç kaydedilmediği için yok (kendi CPU ölçümü raporlanır). Kullanıcı bilgisayarında çalıştıracak.
- `src/calibrate_thresholds.py` (sha256 91c9c770…) → `results/karsilastirma/threshold_calibration.json` (sha256 9fa6774b…): her model/seed için doğrulamada tek P(Normal) çarpanı (compare_models ile aynı ızgara; eşitlikte |k| en küçük). Değerler compare_models'teki eşik ayarlı ortalamalarla aynı. Bazı k'ler ızgara sınırında (+5,0: CNN+KD, TCN16+KD, Transformer W64 bazı seed'ler) — olduğu gibi donduruldu.
- `src/evaluate_test.py` (sha256 de11a495…): `--rehearsal` (doğrulamada aynı yol; kayıtlı val_best ile argmax uyumu ≥ 0,9995 ve seçim F1 farkı ≤ 0,0005), `--test` (prova geçmeden, kod/ön kayıt/eşik dosyası git'te commit edilmeden çalışmaz; TEST_LOCK.json; tamamlandıktan sonra yeniden çalışmaz; yarıda kalırsa aynı kodla sürer), `--summarize`. Ağaç aynı ayar/seed'le yeniden eğitilir, doğrulama tahminleri kayıtlıyla tutmalı. Ön kayıtlı ikincil analiz: sinyal gücü sütunu eğitim ortalamasına sabitlenerek yeniden puanlama (kestirme riski). Sahte veriyle uçtan uca denendi (prova, kilit, tekrar reddi, özet). Kilit compare_models.py dosyasını değil yalnızca model listesinin özetini izler.
- `docs/test_preregistration.md` (İngilizce): testin önceki teması (14 Kasım ön işleme, dağılım incelemesi, tek ağaç kontrolü) açıkça yazıldı; 22 model × 5 seed; birincil ölçüt seçim çerçevelerinde makro F1, eşlik eden tüm çerçevelerde makro F1; H1a–c, H2a–c, H3a–b, H4a; damıtma, hafif model sıralaması, doğrulama→test düşüşü (> 0,02 bayrak), sinyal gücü analizi ikincil; temel makaleyle yalnızca betimsel karşılaştırma.
- `.gitignore`: yalnızca test tahmin klasörleri dışarıda; kilit, prova raporu ve tablolar izlenir.
- Açık not: kurtarma planındaki E12 (sinyal gücü olmadan eğitim) ve E13 (görülmemiş epizot) yapılmadı; E12'nin yerine yeniden eğitimsiz sinyal gücü analizi ön kayda alındı, E13 sınırlama olarak yazılacak.

### Hız ölçümü ve prova sonuçları (23 Kasım 2026, RTX 3050 Laptop, Intel 11. nesil, Windows 11, torch 2.11)
**Prova: GEÇTİ.** 110/110 değerlendirmede argmax uyumu 1,000000, seçim F1 farkı 0 (ağaç dahil: yeniden eğitim birebir aynı tahminleri verdi); en büyük olasılık farkı 0,0005 (float16 yuvarlaması). Kod özetleri ön kayıttakiyle aynı (evaluate_test.py de11a495…). Toplam ~9 dk (ağaç 4,4 dk).
**Hız (CPU tek çekirdek, float32, seed 0; turlar arası fark ≤ %11):**
| Model | Param. | Gecikme medyan (µs) | Toplu hız (çerçeve/s) |
|---|---|---|---|
| DNN W1 / W4 / W8 / W16 | 51k / 80k / 117k / 193k | 74 / 100 / 104 / 115 | 932k / 610k / 402k / 240k |
| CNN W1 | 73k | 149 | 107k |
| LSTM W1 / W4 / W16 / W64 | 17k / 86k | 197 / 212 / 258 / 422 | 54k / 127k / 33k / 8,3k |
| TCN W4 / W8 / W16 / W64 | 79k | 737 / 746 / 754 / 903 | 64k / 43k / 30k / 7,4k |
| Transformer W16 / W64 / W128 | 537k–552k | 1.048 / 2.464 / 5.927 | 3.394 / 561 / 182 |
- AWID'de ortalama 499 çerçeve/s → çerçeve başına bütçe ~2 ms. Bütün hafif modeller tek çekirdekte bunun çok altında; **Transformer W128 tek çekirdekte gerçek zamanı yakalayamıyor** (5,9 ms/çerçeve, 182 çerçeve/s < 499). Makalede maliyet ekseni olarak kullanılacak.
- DNN W4, TCN W8 ile benzer başarıda (seçim F1 0,9893 vs 0,9911) CPU'da ~7 kat daha düşük gecikmeli.
- Ekran kartında batch 1 gecikmesi gürültülü (turlar arası fark %4–126, dizüstü GPU'da çekirdek başlatma yükü) → raporda yalnızca ekran kartı toplu hızı kullanılacak; gecikme için CPU ölçümü esas.

### Test öncesi son eksik kontrolü (23 Kasım 2026)
Kullanıcı isteği: test öncesi hiçbir eksik kalmasın. Eklenenler (evaluate_test.py sha256 b22e98da…; ön kayıt güncellendi):
1. **Test verisi bütünlüğü:** işlenmiş test dosyalarının (X, y, segment, episode, time) SHA-256'sı kodda sabit; biri farklıysa test başlamaz; kilide yazılır.
2. **Seçim dışı kalan pay güvencesi:** bir sınıfın test çerçevelerinin > %10'u (sınıf, tür) kuralıyla dışarıda kalırsa birincil ölçütteki hipotez ancak tüm çerçevelerde de aynı yöndeyse desteklenmiş sayılır (`supported_final`). Test öncesi hangi çiftlerin dışarıda kalacağı bilinmiyor; kural sonuçtan önce konuldu.
3. **Holm düzeltmesi** (9 hipotez) ve **10 sn'lik blok bootstrap %95 aralığı** (2000 örnekleme, seed 0): test örnekleminin belirsizliği (seed'ler yalnızca eğitim değişkenliğini ölçer; testte yalnızca 6 Flooding, 1 Injection, 2 Impersonation epizodu var). Karar kuralını değiştirmez, yanında raporlanır. Bootstrap'ın nokta değeri doğrudan hesaplanan ölçütle birebir aynı (sahte veriyle doğrulandı).
4. **Karışıklık matrisi şekli** (`src/plot_confusion.py`, sha256 dccff0ab…): satır yüzdesi, 5 seed birleşik, köşegen mavi / hata turuncu (kök ölçekli renk). Doğrulama önizlemesi `results/karsilastirma/figures/fig_confusion_val_all.png`. Test şekli yalnızca test tamamlandıktan sonra çizilebilir. Ön kayda betimsel analiz olarak yazıldı; ayrıca çerçeve türü ve parçalanma bayrağına göre sınıf geri çağırma kırılımı.
5. Bilinen sınırlamalar önceden yazıldı (E12/E13 yapılmadı; az epizot).
Kod değiştiği için prova yeniden çalıştırılacak (önceki prova 110/110 uyum 1,000000 ile geçmişti).
**İkinci prova (23 Kasım 17:01, son test kodu b22e98da…): GEÇTİ.** 110/110, argmax uyumu en düşük 1,000000, seçim F1 farkı 0; kod, eşik dosyası ve model listesi özetleri güncel dosyalarla ve ilk provayla aynı. Ön kayıt sha256 210efb57…. Sıradaki: kullanıcı ön kaydı okur → commit + push → `--test`.

## Danışman cevabı ve ek çalışmalar (24 Kasım 2026)
**Danışman (özet):** Hafif zamansal CNN etrafında yeniden konumlandırmaya ve damıtmanın deneysel kanıtlı olumsuz bulgu olarak raporlanmasına onay. IEEE yayını için öncelikler: (1) görülmemiş saldırı epizotlarına genelleme, (2) hesaplama karmaşıklığı, (3) çıkarım gecikmesi, (4) pencere boyu ablasyonu; ayrıca "zamansal bağlamı eklemenin ötesinde" yenilik gösterilmeli.
**Durum:** (3) yapıldı (23 Kasım hız ölçümü). (4) yapıldı (E09 + E11). (2) bugün: `src/complexity.py` → `results/karsilastirma/complexity.csv` (karar başına FLOP: DNN W4 0,16 M, TCN W8 1,08 M, LSTM W64 10,8 M, Transformer W128 169 M; Transformer sayımı analitik formülle birebir; LSTM analitik). (1) için E13 tasarlandı ve ön kayda eklendi (test öncesi, eğitimden önce).
**E13 tasarımı:** `src/make_episode_folds.py` → çakışan/≤5 sn yakın epizotlar grup; iki sabit katlama (A: Flood 0,1,5,7 + Inj 0 + Imp 1,2; B: Flood 2,3,4,6 + Inj 1 + Imp 0); grupların ±5 sn aralığındaki tüm çerçeveler (normal dahil) eğitim ve doğrulamadan çıkarılıp kod 3. Bölme dosyaları sha256 A 3d5494a5…, B dd3e9b12…; tüm kontroller (dışarıda tutulan epizodun hiçbir saldırı çerçevesi eğitimde/doğrulamada yok) geçti. Katlama B sert: eğitimde Impersonation 2.576, Flooding 9.573, doğrulamada Impersonation 57 çerçeve (model seçimi bu sınıfta gürültülü olabilir — sınırlama).
- `src/train.py` (md5 fe9014de…): yalnızca isteğe bağlı `data.split_override` (+ SHA-256 kontrolü) eklendi; git diff 15 satır. Test kilidindeki dosyalar değişmedi (evaluate_test.py b22e98da…, data.py, models.py aynı) → prova geçerli.
- 12 ayar (`configs/E13_{CNN_tekcerceve,TCN_pencere08,DNN_tekcerceve,DNN_pencere04,LSTM_tekcerceve,LSTM_pencere64}_katlama{A,B}.yaml`): çözümlenmiş ayar özgün modelle birebir aynı, yalnızca bölme dosyası farklı (kodla doğrulandı).
- `src/evaluate_heldout_episodes.py` (md5 9eb495ff…): dışarıda tutulan çerçevelerde aynı ölçütler (evaluate_test.metrics), ağaç katlama başına run_tree kuralıyla; seed başına iki katlama ortalaması; H5a–d, H6a–c (Welch, Holm, >%10 dışlama güvencesi); aynı epizot doğrulaması → görülmemiş epizot düşüşü. Sahte veriyle uçtan uca denendi (eğitim → değerlendirme).
- Colab: `notebooks/colab_egitim_E13_gorulmemis_epizot.ipynb`, `AWID_guncelleme_E13_gorulmemis_epizot.zip` (19 dosya). 60 eğitim.
- Ön kayıt bölüm 8 eklendi (sha256 f73ee186…). Test henüz çalıştırılmadı; ön kayıt yeniden commit edildikten sonra çalıştırılabilir (E13'ten bağımsız).

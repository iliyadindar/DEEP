# İtiraz (2. tur) — Görev 1: Quantizasyon ve Histogram (Hafta 2)

**Öğrenci:** Iliya Dindar (20242013101) — GitHub: iliyadindar

Bu dosya, Revizyon 1 değerlendirme raporuna (Aralık 2026) ikinci itirazımı ve kanıtlarını içerir. İtiraz yalnızca `main` dalındaki **ilk teslimin** kodu hakkındadır; aşağıdaki commit ve tarihler o geçmişe aittir ve `git log` / `git show <commit>:<dosya>` ile doğrulanabilir. Bu daldaki (PR #11) yeniden yazılmış kod puanlama için değil, yalnızca bilgi içindir.

## Revizyon 1 puanı
Ham 56 → gecikme sonrası 55,42 → grup kesintisi sonrası **47,11**.

## Madde bazında talebim
| Madde | Puan | Talebim | Gerekçe |
|---|---|---|---|
| 1 — 6 bit quantizasyon | 9/15 | **15/15** | `week2/02_intensity_quantization.ipynb` (`18bc772`, 28.09.2026): `quantize(image, levels)` genel bir fonksiyon; 256'nın her böleni için `bin_width = 256 // levels` ile çalışıyor. 64 seviye (6 bit) bu fonksiyonda yalnız `levels=64` parametresi, yani `floor(x/4)*4`. Raporda formülün doğru olduğu da yazıyor. |
| 2 — 4 çeyrek, ayrı thread | 3/20 | Katılıyorum | İlk teslimde çeyrekler sıralı işlendi. |
| 3 — 1/4 thread süre | 6/15 | **15/15** | `week3/4_thread/README.md` (`a94cd9d`, 05.10.2026) aynı doğrusal yoğunluk dönüşümü ailesinden bir işlem (doğrusal ölçekleme) için 1 ve 4 thread sürelerini, hızlanma oranını ve yorumunu veriyor; ölçüm yöntemi (ısınma, parti medyanı) raporda da doğru kabul edildi. |
| 4 — Paralel histogram | 17/20 | **20/20** | `week3/4_thread/cpu_parallel.py`: histogram 4 parçada yerel histogramlarla paralel sayılıp birleştiriliyor (rapor da doğruluyor). Sonucun `cv2` çıktısıyla piksel piksel aynı olduğu `test_cpu.py` ile gösterildi (en büyük fark 0); bu, doğruluğun geçerli bir testi. |
| 5 — Histogram süre | 12/15 | **15/15** | README tablosu: 1 thread 0,357 ms, 4 thread 0,144 ms, hızlanma 2,48×. Eşitlemede paralel olan adım histogram sayımı; LUT/CDF kısmı README'de belirtildiği gibi küçük ve sıralı. Ölçüm paralel histogramın etkisini gösteriyor. |
| 6 — 0.75·p ve 0.75·p+20 | 9/15 | **15/15** | `week2/06_brightness_contrast.ipynb`: dönüşüm `ALPHA`/`BETA` parametreli (`rint(x·ALPHA+BETA)` + `clip`, ayrıca `cv2.convertScaleAbs` ile kıyas). 0.75·p, aynı fonksiyonun `BETA=0` hali. |

Madde 4–5'teki 2 günlük gecikmeye (×0,98) katılıyorum.

## %15 grup kesintisi
Bu görevde de grup kesintisi uygulandı. Grup çalışmamız baştan beri açıkça yazılıydı ve hocamız bunu biliyordu. Ayrıntılar ve kanıtlar: [`GRUP_CALISMASI.md`](../GRUP_CALISMASI.md). **Kesintinin kaldırılmasını rica ederim** (talepler kabul edilirse net 82,3 olur).

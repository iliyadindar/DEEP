# 7×7 LoG, OpenCV Canny ve Sıfırdan Canny — Ölçüm Özeti

**Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
Tüm sayılar `05_log_canny.ipynb` çıktısıdır (`results/05_log_canny_olcumler.json`). Süreler 4 çekirdekli bir sanal makinede medyan olarak ölçüldü; bu makinede süreler çalıştırmadan çalıştırmaya %30–100 oynayabilir, büyüklük mertebeleri değişmez.

## 7×7 LoG (Madde 5)

Çekirdek formülden üretildi: $\mathrm{LoG}(x,y) = -\frac{1}{\pi\sigma^4}\left(1-\frac{x^2+y^2}{2\sigma^2}\right)e^{-(x^2+y^2)/2\sigma^2}$, σ = 1 (7×7 pencere = ±3σ). Kesilme yüzünden toplam −0.00817 çıktı; ortalama çıkarılarak 0'a çekildi.

| Doğrulama | Sonuç |
| --- | --- |
| Elle NumPy korelasyonu ↔ `cv2.filter2D` | max fark 3.6·10⁻⁵ |
| LoG ↔ `Laplacian(GaussianBlur 7×7, σ=1)` | Pearson ρ = 0.9947 |
| Ayrılabilir yazılış $G''(x)G(y)+G(x)G''(y)$ ↔ formül | max fark 6.9·10⁻¹⁸ |
| 10→50 basamak | +7.98, +7.99 \| −7.99, −7.98: sıfır geçişi tam kenarda |

| Fotoğraf (640×427) | 7×7 LoG | Gauss 5×5 + Laplacian 3×3 |
| --- | --- | --- |
| Eşik T (\|yanıt\|'ın 95. yüzdeliği) | 12.70 | 11.24 |
| Kenar pikseli oranı | %6.93 | %6.42 |
| LoG kenarlarının ±1 px içinde diğer yöntemle örtüşmesi | %97.5 | — |
| σ_n = 15 gürültüde gökyüzünde sahte kenar | %25.9 | %19.5 |
| σ_n = 15 gürültüde E/N | 4.56 | 4.74 |
| Süre | 0.731 ms (49 katsayı) | **0.376 ms** (ayrılabilir Gauss + 5 katsayı) |

LoG ile "Gauss + Laplacian" aynı işlemin iki yazılışıdır ve kenarları neredeyse aynı yerde bulur. Tek 7×7 çekirdek, ayrılabilir 5×5 Gauss + 3×3 Laplacian'dan **yavaştır** (ayrılabilir LoG yazılışı da toplam-0 düzeltmesiyle 1.786 ms). Eşiksiz LoG sıfır geçişi piksellerin %57.0'ını kenar sayar; eşik şarttır.

## Sıfırdan Canny (Madde 7) ↔ `cv2.Canny` (Madde 6): aynılık

Sıfırdan sürüm: elle Gauss (ayrılabilir) → elle tam sayı Sobel → kare büyüklük (L2) veya |Gx|+|Gy| (L1) → tam sayı tan 22.5° testiyle 4 yön sınıfı ve non-maximum suppression → çift eşik → yığın tabanlı 8-komşu histerezis. Hiçbir adımda `cv2.Canny` kullanılmaz.

| Adım testi | Sonuç |
| --- | --- |
| Elle Sobel ↔ `cv2.Sobel(CV_16S)` | fark 0 |
| Tam sayı yön sınıfı ↔ atan2 açısından yuvarlama | 54 628 / 54 628 piksel aynı |
| NMS, yumuşak kenarlı disk | kenar bandı 4.08 px → 1.18 px |
| Histerezis, oyuncak örnek | güçlüye bağlı zayıf zincir kaldı, bağlantısız zayıf parça silindi |
| Numba ile derlenmiş aynı algoritma ↔ saf sürüm | fark 0 |

| Karşılaştırma (aynı 8 bit yumuşatılmış girdi) | Durum sayısı | OpenCV kenar pikseli | Farklı piksel |
| --- | --- | --- | --- |
| 3 görüntü × 5 eşik çifti (eşit ve ters sıralı dahil) × L1/L2 | 30 | 560 971 | **0** |
| Tam işlem hattı (her biri kendi Gauss'uyla), fotoğraf 50/120 L2 | 1 | 8 545 | 341 (%3.99) |

Tam işlem hattındaki farkın tek nedeni, `cv2.GaussianBlur`'un 8 bit girdide sabit noktalı aritmetikle 3 504 pikselde 1 gri düzey farklı yuvarlamasıdır.

## Süre (640×427, medyan)

| İşlem | Süre | `cv2.Canny`'ye oran |
| --- | --- | --- |
| `cv2.Canny` (Gauss hariç) / Gauss dahil | 0.68 / 0.80 ms | 1× |
| Sıfırdan Canny — NumPy + saf Python histerezis | 55.5 ms | ≈80× |
| Sıfırdan Canny — Numba NMS + histerezis | 8.7 ms | ≈13× |
| Adımlar: elle Sobel / NMS (NumPy) / histerezis (saf Python) | 6.2 / 8.4 / 35.9 ms* | |

\*Adımlar ayrı çağrılarda ölçüldü. Bu sanal makinedeki oynama büyüktür: aynı kodla önceki çalıştırmalarda tam sıfırdan sürüm 50–80 ms (`cv2.Canny`'nin ≈110–130 katı), histerezis adımı tek başına 35–66 ms ölçüldü. Her durumda en pahalı adım piksel piksel Python döngüsüyle yapılan histerezistir.

## Doğruluk: kenarları bilinen sentetik görüntü (F1, 1 piksel tolerans)

Gauss 5×5 σ=1 sonrası (LoG hariç). "En iyi eşik": o gürültü düzeyinde F1'i en yüksek yapan eşik (bu yöntemlere avantaj tanır).

| Yöntem | σ_n = 5 | σ_n = 15 | σ_n = 25 | σ_n = 35 |
| --- | --- | --- | --- | --- |
| Sıfırdan Canny, sabit 50/120 (= `cv2.Canny`, fark 0) | **0.999** | **0.993** | 0.803 | 0.145 |
| `cv2.Canny`, en iyi eşik | **0.999** | **0.995** (56/140) | **0.917** (56/140) | **0.823** (68/170) |
| Sobel büyüklüğü, en iyi eşik | 0.903 | 0.898 | 0.846 | 0.782 |
| Prewitt büyüklüğü, en iyi eşik | 0.901 | 0.895 | 0.845 | 0.785 |
| 7×7 LoG sıfır geçişi, en iyi eşik | 0.917 | 0.695 | 0.521 | 0.307 |

**Yorum.** Canny, NMS sayesinde 1 piksel ince kenar (σ_n ≤ 15'te precision 0.99–1.00; Sobel/Prewitt'te ≈0.82) ve histerezis sayesinde kesintisiz kenar (σ_n ≤ 25'te recall 0.97–1.00) verdiği için dört gürültü düzeyinin hepsinde en yüksek F1'e ulaşır — **eşikleri gürültüye uygun seçildiği sürece**. Sabit 50/120 eşikleri σ_n = 35'te çöker (precision 0.078: gürültü gradyanları güçlü kenar sayılır). LoG sıfır geçişi gürültü arttıkça en hızlı bozulan yöntemdir: ikinci türev gürültüyü en çok büyütür ve her gürültü tepeciği kapalı bir sahte kontur üretir.

# Sobel ve Prewitt Operatörlerinin Karşılaştırması

**Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
Tüm sayılar `03_sobel.ipynb` §6'nın çıktısıdır (`results/03_sobel_vs_prewitt.json`). Görüntü: Falcon 9 fotoğrafı (640×427), ön işlem Gauss 5×5, σ = 1, hesaplar `float32`.

**Ortak yapı.** İki operatör de iki 1B çekirdeğin çarpımıdır: türev yönünde aynı merkezi fark `[-1 0 1]`, kenar boyunca ise bir ortalama. Prewitt eşit ağırlıklı `[1 1 1]`, Sobel merkez satıra iki kat ağırlık veren `[1 2 1]` (binom ≈ küçük Gauss) kullanır. Tek fark bu ağırlıklandırmadır. Kazançları farklı olduğu için (10→50 basamakta Prewitt **120**, Sobel **160** = 3×40 ve 4×40) kıyaslarda yanıtlar Prewitt/3 ve Sobel/4 olarak normalize edildi.

**1. Ağırlıklandırma: kenar boyunca yumuşatmanın frekans yanıtı** ($H_P=\frac{1+2\cos\omega}{3}$, $H_S=\cos^2\frac{\omega}{2}$; DFT ile de doğrulandı)

| Periyot (piksel) | ∞ | 8 | 4 | 3 | 2.67 | 2 (Nyquist) |
| --- | --- | --- | --- | --- | --- | --- |
| Prewitt `[1 1 1]/3` | 1.000 | 0.805 | 0.333 | 0.000 | −0.138 | **−0.333** |
| Sobel `[1 2 1]/4` | 1.000 | 0.854 | 0.500 | 0.250 | 0.146 | **0.000** |

Sobel yüksek frekansı tekdüze bastırır ve Nyquist'te sıfırdır; Prewitt'in kutu ortalaması 3 piksel periyotta sıfırdan geçip daha ince desenleri **ters işaretle** geçirir.

**2. Yön doğruluğu** (sinüs ızgarası φ = 0…90°, 1° adım; kenarı yumuşatılmış disk, R = 60 px)

| Test | Prewitt | Sobel |
| --- | --- | --- |
| Izgara λ = 4 px: max / ort. yön hatası | 7.64° / 4.81° | **3.24° / 2.04°** |
| Izgara λ = 6 px | 2.91° / 1.83° | **1.36° / 0.86°** |
| Izgara λ = 10 px | 0.98° / 0.62° | **0.48° / 0.30°** |
| Disk: ort. / max yön hatası | 0.98° / 1.94° | **0.51° / 1.13°** |
| Disk: büyüklüğün yöne göre değişimi | %3.82 | **%2.10** |

Hata 0°, 45° ve 90°'de sıfır, ≈22° ve ≈67°'de en büyüktür. Sobel her dalga boyunda yönü ≈2–2.4 kat daha doğru ölçer ve daha izotroptur.

**3. Gürültü** (normalize yanıt; düz görüntü σ_n = 10; fotoğraf σ_n = 15)

| Ölçüt | Prewitt | Sobel |
| --- | --- | --- |
| Beyaz gürültü, Gauss yok: std / σ_n (teori √6/3 = 0.816, √12/4 = 0.866) | **0.815** | 0.864 |
| Beyaz gürültü, Gauss 5×5 σ=1 sonrası: std / σ_n | **0.282** | 0.292 |
| Fotoğraf, büyüklük E/N, Gauss yok → var | **4.28 → 7.61** | 4.09 → 7.45 |

İdeal basamakta Prewitt bağımsız gürültüyü **≈%6 daha az** büyütür: altı katsayısı eşit olduğu için ortalaması daha etkilidir. "Sobel gürültüye daha dayanıklıdır" yaygın ifadesi bu ölçümle desteklenmedi; Sobel'in üstünlüğü yön doğruluğundadır. Her iki operatörde Gauss ön yumuşatma E/N'yi ≈1.8 kat artırır; operatör seçiminden çok daha etkilidir.

**4. Hız** (Gx + Gy + büyüklük, Gauss hariç, medyan; 4 çekirdekli sanal makine)

| Uygulama | 640×427 | 3840×2160 |
| --- | --- | --- |
| Prewitt — `cv2.filter2D` / `cv2.sepFilter2D` | 0.479 / 0.442 ms | 64.6 / 77.6 ms |
| Sobel — `cv2.Sobel` / `cv2.filter2D` | 0.344 / 0.453 ms | 42.1 / 64.3 ms |
| Elle NumPy (Prewitt / Sobel) | 11.6 / 10.2 ms | 595 / 625 ms |

İkisi de piksel başına 6 çarpma-toplama yapar. Bu sanal makinede süreler çalıştırmadan çalıştırmaya çok oynar ve sıralama her seferinde değişti: önceki bir çalıştırmada aynı dört satır 4K'da 30.1 / 37.1 / 45.4 / 33.7 ms ölçülmüştü (bu kez Sobel öndeydi, o zaman Prewitt). Sistematik bir hız farkı yoktur; Hız seçim ölçütü değildir.

**5. Sonuçların benzerliği** (normalize büyüklükler): Gauss'lu görüntüde Pearson ρ = **0.9997**, ortalama mutlak fark 0.080 gri düzey (ortalama büyüklük 4.00), en güçlü %10 piksellerde IoU **0.977**; Gauss'suz görüntüde ρ = 0.9945, IoU 0.907. Farklar ince kafes çubukları gibi yüksek frekanslı ayrıntılarda toplanır.

**Sonuç.** Gauss ön yumuşatmasından sonra Sobel ve Prewitt neredeyse aynı kenar haritasını verir (ρ ≈ 0.9997) ve aynı hızda çalışır. Prewitt, ideal kenarda beyaz gürültüyü biraz daha az büyütür; Sobel ise kenar **yönünü** belirgin biçimde daha doğru ölçer ve yönden daha bağımsızdır. Yönün kullanıldığı işlemlerde (Canny'nin non-maximum suppression adımı, HOG gibi öznitelikler) Sobel tercih edilmelidir; yalnızca kenar varlığı aranıyorsa ikisi pratikte eşdeğerdir.

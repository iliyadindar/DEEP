# Laplacian, Sobel ve Prewitt ile Kenar Tespiti: Karşılaştırma

**Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
Tüm sayılar `04_laplacian.ipynb` §5'in çıktısıdır (`results/04_laplacian_olcumler.json`). Görüntü: Falcon 9 fotoğrafı (640×427); ön işlem Gauss 5×5, σ = 1; hesaplar `float32` (işaretli sonuç).

## Operatörler

| | Prewitt / Sobel | Laplacian |
| --- | --- | --- |
| Türev | 1. türev (gradyan) | 2. türev, $\nabla^2 I = I_{xx} + I_{yy}$ |
| Çekirdek | yön başına bir 3×3 çekirdek; tüm yönler için Gx, Gy ve $\sqrt{G_x^2+G_y^2}$ | tek 3×3 çekirdek: 4-komşu `[[0,1,0],[1,−4,1],[0,1,0]]` veya 8-komşu `[[1,1,1],[1,−8,1],[1,1,1]]` |
| Kenarda yanıt | büyüklükte tek tepe (10→50 basamak: 120 / 160) | koyu tarafta +, açık tarafta − (L4: +40/−40, L8: +120/−120); kenar = **sıfır geçişi** |
| Doğrusal rampada | rampa boyunca sabit (Sobel 40) | yalnızca rampanın iki ucunda (±5), ortada 0 |
| Yön bilgisi | var: θ = atan2(Gy, Gx) | yok |

Not: `cv2.Laplacian(ksize=1)` 4-komşu çekirdeği uygular (`filter2D` ile fark 0). `ksize=3` ise 8-komşu değil, `[[2,0,2],[0,−8,0],[2,0,2]]` çekirdeğidir.

## 1. Yön bağımsızlığı

Kenarı yumuşatılmış disk (R = 60 px) çevresinde, 5°'lik dilimlerde en büyük yanıtın değişimi (0 = tamamen yönden bağımsız):

| Operatör | Çekirdek sayısı | Yöne göre değişim |
| --- | --- | --- |
| Prewitt-x / Sobel-x (tek yön) | 1 | %144.2 / %140.3 (kendi yönüne paralel kenarı görmez) |
| Prewitt / Sobel büyüklüğü | 2 + büyüklük | %3.82 / **%2.10** |
| Laplacian 4-komşu | 1 | %14.03 |
| Laplacian 8-komşu | 1 | **%4.65** |

Laplacian tek çekirdekle her yöndeki kenarı yakalar; 8-komşu sürümü neredeyse Prewitt büyüklüğü kadar izotroptur. 4-komşu sürüm çapraz kenarlara karşı belirgin biçimde zayıftır. Bedeli: Laplacian kenarın **yönünü** vermez (Canny gibi yön kullanan yöntemlerde kullanılamaz).

## 2. Gürültü duyarlılığı

Basamak kazancına göre normalize yanıtın standart sapması / σ_n (düz görüntü, beyaz gürültü σ_n = 10) ve fotoğrafta σ_n = 15 gürültüyle E/N (kenar gücü / gökyüzü gürültüsü) ile gökyüzünde sahte kenar oranı:

| Operatör | std/σ_n Gauss yok (teori) | std/σ_n Gauss var | E/N Gauss yok → var | Gökyüzünde sahte kenar, Gauss yok → var |
| --- | --- | --- | --- | --- |
| Prewitt | 0.815 (0.816) | 0.282 | 4.26 → **7.62** | %25.3 → **%0.0** |
| Sobel | 0.864 (0.866) | 0.291 | 4.09 → 7.45 | %28.9 → **%0.0** |
| Laplacian 4-komşu | **4.471** (4.472) | 0.340 | **1.52** → 4.74 | **%87.3** → %19.5 |
| Laplacian 8-komşu | 2.827 (2.828) | 0.305 | 1.93 → 5.03 | %86.4 → %14.5 |

İkinci türev yüksek frekansı birinci türevden çok daha fazla kuvvetlendirir: aynı basamak yüksekliği için 4-komşu Laplacian gürültüyü Prewitt'in ≈5.5 katı büyütür. Gauss ön yumuşatma her operatörü iyileştirir ama Laplacian için **zorunludur**: Gauss'suz Laplacian'ın sıfır geçişleri gökyüzünün %87'sini kenar sayar. Gauss'tan sonra bile Laplacian'ın E/N değeri Sobel/Prewitt'inkinin ≈%62–68'idir.

## 3. Çift kenar

| Operatör | Yumuşak yapay basamakta \|yanıt\| tepe sayısı | Roket gövdesini kesen satırda (y = 250) tepe sayısı |
| --- | --- | --- |
| Prewitt-x / Sobel-x | 1 / 1 | 3 / 3 |
| Laplacian L4 / L8 | **2 / 2** | **7 / 7** |

Laplacian her kenarın iki yanında zıt işaretli iki tepe üretir. |L| eşiklenirse her kenar **iki paralel çizgi** olur (`results/04_cift_kenar.png`). Bu yüzden Laplacian'da kenar |L| ile değil, + ile − arasındaki sıfır geçişiyle bulunur.

## 4. Kenar kalınlığı ve doğruluk

Kenarları bilinen sentetik görüntü (dikdörtgen, daire, üçgen; σ_n = 8). Her yöntem için F1'i en yüksek yapan eşik seçildi; kalınlık = tespit edilen piksel / gerçek kenar pikseli; doğruluk 1 piksel toleransla:

| Yöntem | Kalınlık (piksel) | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Prewitt büyüklüğü > T | 3.17 | 0.820 | 1.000 | 0.901 |
| Sobel büyüklüğü > T | 3.14 | 0.822 | 1.000 | **0.903** |
| \|L4\| > T | 2.54 (çift çizgi) | 0.700 | 0.872 | 0.776 |
| \|L8\| > T | 2.91 (çift çizgi) | 0.668 | 0.913 | 0.771 |
| L4 sıfır geçişi | 1.15 | 0.823 | 0.919 | 0.868 |
| L8 sıfır geçişi | **1.09** | **0.851** | 0.919 | 0.884 |

Sıfır geçişi en **ince** (≈1 piksel) ve en yüksek precision'lı kenarı verir; Sobel/Prewitt eşiklenmiş büyüklüğü 3 piksel kalınlığındadır ama hiçbir kenarı kaçırmaz (recall 1.00) ve gürültüye daha dayanıklı olduğu için F1'de biraz öndedir. Fotoğrafta eşikli sıfır geçişleri (T = |L|'nin 95. yüzdeliği) piksellerin %6.4'ünü işaretler ve gökyüzünde hiç sahte kenar bırakmaz; eşiksiz sıfır geçişi ise piksellerin %54.6'sını kenar sayar.

## 5. Hız (640×427, Gauss hariç, medyan)

| İşlem | Süre |
| --- | --- |
| Laplacian 4-komşu (`cv2.Laplacian`) / 8-komşu (`filter2D`) | 0.097 / 0.133 ms |
| Sobel / Prewitt Gx + Gy + büyüklük | 0.268 / 0.309 ms |
| Sıfır geçişi araması (NumPy, 4 yön) | 3.32 ms |

Laplacian tek çekirdek olduğu için filtre olarak 2–3 kat hızlıdır, ama kenar haritası için gereken sıfır geçişi araması bu kazancı aşar.

## Sonuç

| Ölçüt | Daha iyi olan |
| --- | --- |
| Tek çekirdekle yönden bağımsızlık | Laplacian (özellikle 8-komşu) |
| Kenar yönü bilgisi | Sobel / Prewitt |
| Gürültüye dayanıklılık | Sobel / Prewitt (Laplacian ≈3.5–5.5 kat daha duyarlı) |
| Kenar inceliği / konum hassasiyeti | Laplacian sıfır geçişi (≈1 px) |
| Çift kenar sorunu | Sobel / Prewitt'te yok; Laplacian'da |L| eşiklenirse var |
| Toplam doğruluk (F1, sentetik) | Sobel ≈ Prewitt (0.90) > L8 sıfır geçişi (0.88) > L4 (0.87) |

Laplacian, kenarın tam yerini ince çizgiyle verdiği için gürültüsüz ve keskin görüntülerde değerlidir, ama gürültüye en duyarlı operatördür ve mutlaka Gauss ile birlikte (yani LoG olarak, bkz. `05_log_canny`) kullanılmalıdır. Genel amaçlı kenar tespitinde Sobel/Prewitt daha sağlamdır; ikisinin üstünlüklerini (gradyan + 1 piksellik inceltme) birleştiren yöntem Canny'dir.

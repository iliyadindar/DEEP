# Hafta 4 — Görev 3: Kenar Tespit Filtreleri

**Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.

3×3 Prewitt, Sobel ve Laplacian çekirdekleri, hafif Gauss yumuşatmasından (5×5, σ = 1) sonra gri tonlamalı bir görüntüde test edilir ve ölçümlerle karşılaştırılır; ayrıca 7×7 LoG, OpenCV Canny ve sıfırdan yazılmış bir Canny eklenmiştir. Tüm filtre hesapları `float32` (`CV_32F`) ile yapılır, işaretli sonuçlar mutlak değer + ölçekleme ile gösterilir; her filtre elle NumPy uygulamasıyla `cv2.filter2D` / `cv2.Sobel` / `cv2.Laplacian` / `cv2.Canny` karşısında sayısal olarak doğrulanır.

Test görüntüsü: fırlatma rampasındaki Falcon 9 (640×427, SpaceX, kamu malı; kaynak kaydı `assets/sources.json`). Doğruluk ölçümleri için ayrıca kenarları kesin bilinen sentetik görüntüler kod içinde üretilir.

## Dosyalar

| Notebook | Düz Python (aynı kod) | İçerik | Sonuç dosyaları (`results/`) |
| --- | --- | --- | --- |
| [01_prewitt_x.ipynb](01_prewitt_x.ipynb) | [01_prewitt_x.py](01_prewitt_x.py) | Gauss + Prewitt-x | `01_*.png`, `01_olcumler.json` |
| [02_prewitt_y.ipynb](02_prewitt_y.ipynb) | [02_prewitt_y.py](02_prewitt_y.py) | Gauss + Prewitt-y, x+y büyüklük ve yön | `02_*.png`, `02_olcumler.json` |
| [03_sobel.ipynb](03_sobel.ipynb) | [03_sobel.py](03_sobel.py) | Gauss + yatay/dikey Sobel, büyüklük; Sobel–Prewitt ölçümleri | `03_*.png`, `03_sobel_vs_prewitt.json` |
| [04_laplacian.ipynb](04_laplacian.ipynb) | [04_laplacian.py](04_laplacian.py) | Gauss + Laplacian 4/8-komşu, sıfır geçişleri; Laplacian–Sobel–Prewitt ölçümleri | `04_*.png`, `04_laplacian_olcumler.json` |
| [05_log_canny.ipynb](05_log_canny.ipynb) | [05_log_canny.py](05_log_canny.py) | 7×7 LoG, sıfırdan Canny, `cv2.Canny` ile süre/doğruluk kıyası | `05_*.png`, `05_log_canny_olcumler.json` |

Belgeler: **[SOBEL_VS_PREWITT.md](SOBEL_VS_PREWITT.md)** (tek sayfalık karşılaştırma), **[LAPLACIAN_VS_SOBEL_PREWITT.md](LAPLACIAN_VS_SOBEL_PREWITT.md)** (Laplacian karşılaştırma dokümanı), **[CANNY_LOG.md](CANNY_LOG.md)** (LoG ve Canny ölçüm özeti). Belgelerdeki her sayı ilgili notebook'un çıktısından alınmıştır.

## Değerlendirme maddeleri

| Madde | Puan | Nerede | Ne yapıldı |
| --- | --- | --- | --- |
| 1 — Prewitt-x | 10 | `01_prewitt_x` §2–§7 | Gauss çekirdeği formülden + `cv2.GaussianBlur` doğrulaması; `[[-1 0 1]]×3` `CV_32F` ile; elle NumPy, ayrılabilir, `sepFilter2D` ve çift döngü ↔ `cv2.filter2D` (max fark ≤ 3.4·10⁻⁵); basamak testi (120 / 0 / 80); işaretli ve \|R\| ölçekli gösterim, `uint8` çıkışın negatif kenarları sildiğinin gösterimi; Gauss'lu/Gauss'suz gürültü kıyası (E/N 5.06 → 9.39); σ taraması; süre |
| 2 — Prewitt-y | 10 | `02_prewitt_y` §2–§7 | `[[-1 -1 -1],[0 0 0],[1 1 1]]`; elle NumPy / ayrılabilir / transpoz ilişkisi / çift döngü ↔ `cv2.filter2D` (≤ 1.2·10⁻⁴); basamak testi (±120 / 0); dikey profil; 3 gürültü düzeyinde Gauss'lu/Gauss'suz E/N (σ_n = 15: 3.93 → 7.23, ölçülen gürültü √6·σ_n teorisiyle aynı); Prewitt-x ile büyüklük ve yön haritası; süre |
| 3 — Sobel Gx/Gy/büyüklük + `SOBEL_VS_PREWITT.md` | 10 | `03_sobel` §2–§5 (Sobel), §6 (ölçümler); [SOBEL_VS_PREWITT.md](SOBEL_VS_PREWITT.md) | Gx, Gy, \|G\|, θ; `cv2.Sobel` ↔ `filter2D` ↔ elle NumPy ↔ ayrılabilir (≤ 1.4·10⁻⁴), `cv2.magnitude`/`cv2.phase` kontrolü; basamak 160; Gauss etkisi (E/N 4.09 → 7.45). Tek sayfalık belgede ölçülmüş tablolar: ağırlıklandırma (frekans yanıtı), yön doğruluğu (ızgara + disk), gürültü, hız (640×427 ve 4K), benzerlik |
| 4 — Laplacian 4/8-komşu + karşılaştırma belgesi | 10 | `04_laplacian` §2–§5; [LAPLACIAN_VS_SOBEL_PREWITT.md](LAPLACIAN_VS_SOBEL_PREWITT.md) | iki çekirdek, `cv2.Laplacian(ksize=1)` ile fark 0; işaretli sonuç (`CV_32F`, mavi–kırmızı); eşiksiz (%54.6 kenar) ve eşikli sıfır geçişleri; ölçümlü kıyas: yön bağımsızlığı, gürültü duyarlılığı, çift kenar, kenar kalınlığı, F1, süre |
| 5 — 7×7 LoG | 10 | `05_log_canny` §2; [CANNY_LOG.md](CANNY_LOG.md) | çekirdek formülden, toplam 0'a çekilmiş; `filter2D` ↔ elle (3.6·10⁻⁵), LoG ↔ Laplacian(Gauss) (ρ = 0.9947), ayrılabilir yazılış; sıfır geçişi kenar haritası; Gauss + 3×3 Laplacian ile örtüşme (%97.5), gürültü ve süre kıyası |
| 6 — OpenCV Canny, süre/doğruluk kıyası | 10 | `05_log_canny` §4–§5; [CANNY_LOG.md](CANNY_LOG.md) | `cv2.Canny` ile 30 durumda piksel piksel kıyas (fark 0); süre tablosu; 4 gürültü düzeyinde sentetik görüntüde precision/recall/F1 (Canny, Sobel, Prewitt, LoG) |
| 7 — Canny sıfırdan | 40 | `05_log_canny` §3 (+ §4.1) | Gauss, Sobel, büyüklük/yön, NMS (tam sayı tan 22.5° testi), çift eşik, yığın tabanlı histerezis — `cv2.Canny` kullanılmadan; her adım için birim testi ve ara görüntüler; L1/L2 desteği; `cv2.Canny` ile 560 971 kenar pikselinde 0 fark; Numba ile hızlandırılmış eş sürüm |

## Çalıştırma

```
pip install -r requirements.txt
python 01_prewitt_x.py        # veya 02_…, 03_…, 04_…, 05_…  (şekiller results/ altına yazılır)
```

ya da notebook'u Jupyter'de açıp **Run All** (çıktılarıyla kaydetmek için: `python -m nbconvert --to notebook --execute --inplace 05_log_canny.ipynb`). Görüntü `assets/` altında yoksa kaynak adresinden indirilir. GPU gerekmez; her notebook 4 çekirdekli CPU'da 10–30 s sürer. Numba yüklü değilse yalnızca `05_log_canny` §3.3 (hızlandırılmış Canny) atlanır.

Kaydedilen çıktılar: Python 3.13, NumPy 2.5.3, OpenCV 5.1.0 (headless), Matplotlib 3.11.2, Numba 0.68.1, 4 çekirdekli Linux sanal makinesi. Bu makinede süre ölçümleri çalıştırmadan çalıştırmaya %30–100 oynar; tablolardaki süreler o çalıştırmanın medyanlarıdır, sıralama ve büyüklük mertebeleri yorumlarda buna göre değerlendirilmiştir. Süre dışındaki tüm sayılar (sabit rastgele tohumlarla) her çalıştırmada aynıdır.

## Öne çıkan sonuçlar

- **Gauss ön yumuşatma** (σ_n = 15 gürültü): kenar/gürültü oranı Prewitt-x 5.06 → 9.39, Prewitt-y 3.93 → 7.23, Sobel büyüklüğü 4.09 → 7.45. Kenar gücü ≈%60–63'üne düşer ama gürültü ≈3 kat azalır. σ taramasında σ = 1, ince kule kafesinin yanıtının %53.5'ini korurken σ = 2 yalnızca %31.2'sini korur.
- **Sobel ↔ Prewitt:** Gauss'tan sonra normalize büyüklükler neredeyse aynı (ρ = 0.9997). Sobel yönü ≈2.2–2.4 kat daha doğru ölçer (λ = 4 px ızgarada max hata 3.24° / 7.64°), Prewitt beyaz gürültüyü ≈%6 daha az büyütür (0.815 / 0.864 · σ_n). Hızları aynıdır.
- **Laplacian:** tek çekirdekle yönden bağımsız (8-komşu: %4.65 değişim), 1 piksellik sıfır geçişi kenarları (kalınlık 1.09 px; Sobel eşiklemede 3.14 px), ama gürültüyü Prewitt'in ≈5.5 katı büyütür ve |L| eşiklenirse çift kenar verir; Gauss'suz sıfır geçişleri gökyüzünün %87'sini kenar sayar.
- **Canny:** sıfırdan yazılan sürüm `cv2.Canny` ile 30 durumda (5 eşik çifti, L1/L2, 3 görüntü) **piksel piksel aynı** (560 971 kenar pikselinde 0 fark). Sentetik görüntüde F1: σ_n = 15'te Canny 0.993, Sobel 0.898, Prewitt 0.895, LoG 0.695. Sabit 50/120 eşikleri σ_n = 35'te çöker (F1 0.145), eşik gürültüye göre seçilince Canny yine en iyisidir (0.823). Saf Python sürümü `cv2.Canny`'den ≈80–130 kat, Numba sürümü ≈13–21 kat yavaştır (süreler bu sanal makinede çalıştırmalar arasında oynadı).

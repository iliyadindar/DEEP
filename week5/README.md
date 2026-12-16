# Hafta 5 — Görev 4: Renk Uzayları (renk histogramları, gri dönüşüm, renk uzayları, X-ray renklendirme, CUDA)

**Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.

Ders: EBLG351 Görüntü İşleme (Nişantaşı Üniversitesi). Görev 1–4'ün girdisi Hafta 4 klasöründeki renkli [`rocket.jpg`](../week4/assets/rocket.jpg) fotoğrafıdır (640×427, kamu malı; kaynak kaydı [`sources.json`](../week4/assets/sources.json)). Notebook'lar dosyayı hem repo kökünden hem `week5/` içinden bulur; repo dışında (ör. Colab) açılırsa aynı kamu malı dosyayı indirir.

## Dosyalar

Her notebook'un kodu, notebook okunamazsa diye, aynı adlı `.py` dosyasında birebir bulunur (`# %%` hücre biçimi, `python NN_ad.py` ile baştan sona çalışır).

| Dosya | İçerik | Kaydedilen sonuçlar (`results/`) |
| --- | --- | --- |
| [01_histogram_opencv.ipynb](01_histogram_opencv.ipynb) · [.py](01_histogram_opencv.py) | Madde 1: okuma (BGR), doğru gösterim (RGB), `cv2.calcHist` ile B/G/R histogramları, ayrı + üst üste çizim, sayısal yorum | `m1_girdi_bgr_rgb.png`, `m1_histogram_ayri.png`, `m1_histogram_ust_uste.png`, `m1_baskin_kanal.png`, `m1_satir_ortalamalari.png`, `m1_histogramlar_opencv.npy` |
| [02_histogram_manual.ipynb](02_histogram_manual.ipynb) · [.py](02_histogram_manual.py) | Madde 2: döngü + sayaçlarla genel `calc_hist(img, channel, bins, value_range, mask)`, OpenCV ile eşitlik kanıtı | `m2_kendi_histogram_ayri.png`, `m2_kendi_histogram_ust_uste.png`, `m2_kutu_maske_karsilastirma.png` |
| [03_grayscale.ipynb](03_grayscale.ipynb) · [.py](03_grayscale.py) | Madde 3: `cv2.cvtColor` ve kendi BT.601 sabit noktalı gri dönüşüm, SAD hata, kayan nokta farkının açıklaması | `m3_gri_karsilastirma.png`, `m3_gri_histogram.png`, `m3_gri_kendi.png` |
| [04_color_spaces.ipynb](04_color_spaces.ipynb) · [.py](04_color_spaces.py) | Madde 4: kendi BGR→GRAY/YCrCb/YUV/XYZ/HSV ve YCrCb→BGR, fonksiyon referansı tablosu ile seçim, OpenCV ile hata | `m4_renk_uzaylari.png`, `m4_hata_tablosu.png` |
| [05_xray_pseudocolor.ipynb](05_xray_pseudocolor.ipynb) · [.py](05_xray_pseudocolor.py) | Madde 5: HUMS X-ray (`ThreatsRGB`) → gri → operatör paleti, gerekçe, orijinalle karşılaştırma | `m5_palet.png`, `m5_xray_karsilastirma.png`, `m5_yakin_plan.png`, `m5_sinif_uyumu.png`, `m5_<görüntü>_palet.png`, `m5_<görüntü>_gri.png`, `m5_palet_lut_bgr.npy` |
| [06_cuda.ipynb](06_cuda.ipynb) · [.py](06_cuda.py) | Madde 6: beş görevin CUDA C++ kernel'ları (CuPy `RawModule`), NVRTC derleme, CPU'da doğrulama, GPU doğruluk ve süre | `m6_kernels.cu` (kernel kaynağı); GPU'da çalışınca `m6_sureler.png`, `m6_gpu_foto_palet.png` |
| [requirements.txt](requirements.txt) | Gerekli paketler | |

## Değerlendirme maddeleri

| Madde | Puan | Nerede (dosya + bölüm) | Ne yapıldı |
| --- | --- | --- | --- |
| 1 | 15 | `01_histogram_opencv` §1–§5 | Görüntü `cv2.imread` ile BGR okunur, `COLOR_BGR2RGB` ile doğru renklerde gösterilir (yanlış gösterimle yan yana). `cv2.calcHist([img],[i],None,[256],[0,256])` ile üç kanal; her kanal kendi renginde, eksen etiketli, ayrı ayrı ve üst üste (doğrusal + log) çizilir. Kanal başına ortalama/medyan/std/tepe/karanlık–parlak oranları, baskın kanal haritası ve satır ortalamalarıyla **sayısal yorum** (§5). |
| 2 | 15 | `02_histogram_manual` §1–§5 | `calc_hist(img, channel, bins=256, value_range=(0,256), mask=None)`: 256 elemanlı kutu tablosu (OpenCV formülü) + iki iç içe `for` döngüsü ve sayaçlar. Her kanal ayrı çalıştırılıp çizilir. `cv2.calcHist` ile 14 senaryo × 3 kanal (farklı kutu sayıları, aralıklar, kesirli aralık, dairesel/rastgele maske), uç durumlar ve 1.800 (kutu, aralık) çiftinde **en büyük fark 0**. Tam sayı kutu formülünün OpenCV'den neden farklı olabileceği gösterilir (§4). |
| 3 | 15 | `03_grayscale` §1–§6 | `cv2.cvtColor(BGR2GRAY)` ve kendi `bgr_to_gray` (BGR sırası, BT.601, OpenCV'nin 15 bit katsayıları 3735/19235/9798, `+2¹⁴ >> 15` yuvarlama). Hata = SAD: **fotoğrafta 0, 16.777.216 rengin tamamında 0**. Kayan nokta sürümünün farkı (fotoğrafta 1, tüm renklerde 22.313, hepsi 1 seviye) katsayı yaklaşıklığı ve x,5 yuvarlamasıyla açıklanır. |
| 4 | 15 | `04_color_spaces` §1–§7 | Altı dönüşüm OpenCV'nin 8 bit sabit noktalı aritmetiğiyle yazıldı; `DONUSUM_TABLOSU` (fonksiyon referansı tutan sözlük) ve `TABLO_DIZI[i]` ile seçilir, `donustur(img, fonksiyon)` çağırır. Her biri `cv2.cvtColor` ile karşılaştırıldı: **SAD = 0, en büyük hata = 0** (fotoğraf + tüm renkler). Kayan nokta sürümlerinin neden 1 seviye fark verdiği ölçülüp açıklanır; gidiş-dönüş kaybı analiz edilir. |
| 5 | 15 | `05_xray_pseudocolor` §1–§7 | `kagglehub` ile `orvile/hums-x-ray-dataset` → `ThreatsRGB`, eşit aralıklı 5 görüntü (try/except). Ağ yoksa **açıkça etiketli sentetik yedek**. Gri (kendi fonksiyon, SAD 0) → çift enerji tarzı operatör paleti (opak/metal/karışık/organik/boş), L* griyle doğrusal, bant sınırları ayrı kalibrasyon görüntülerinden sınıf dengeli doğrulukla seçilir. Orijinal / gri / palet / JET karşılaştırması, karışıklık matrisi, ΔE, otomatik sayısal yorum. |
| 6 | 25 | `06_cuda` §1–§8 | CUDA C++: `hist_kernel` (shared memory + `atomicAdd`, kutu/aralık/maske), `gray_kernel` + `sad_kernel` (blok içi ağaç indirgeme, 64 bit `atomicAdd` + `atomicMax`), `convert_kernel` (`__device__` fonksiyonlar, **`__device__ PixelFn d_table[6]`** fonksiyon pointer tablosu), `lut_kernel` (palet paylaşımlı bellekte). NVRTC (`compute_75`) ile hatasız derleme; aynı C++ piksel kodu CPU'da derlenip tüm renklerde OpenCV ile SAD 0; histogram/SAD/LUT kernel algoritmaları Numba ile öykünülüp fark 0. GPU doğruluk (§6) ve 4096×4096 CPU–GPU süreleri (kernel / kopyalı, §7) için kod hazır. |

## Çalıştırma

```bash
pip install -r requirements.txt
cd week5            # veya repo kökünden: python week5/01_histogram_opencv.py
python 01_histogram_opencv.py
python 02_histogram_manual.py
python 03_grayscale.py
python 04_color_spaces.py
python 05_xray_pseudocolor.py     # 06'dan önce çalıştırın (06, palet LUT'unu ve X-ray gri görüntülerini kullanır)
python 06_cuda.py
```

veya notebook'ları Jupyter/VS Code/Colab'da baştan sona çalıştırın.

- **Madde 5 — gerçek veri:** Kaydedilmiş çıktılar kaggle.com'a erişilemeyen bir ortamda üretildiği için **sentetik yedek** görüntülerdendir (şekil başlıklarında `[SENTETİK YEDEK]` yazar). Gerçek HUMS sonuçları için `05_xray_pseudocolor.ipynb` Colab'da çalıştırılmalıdır (`!pip install -q kagglehub` gerekirse); kod değişmeden `ThreatsRGB` klasörünü bulur ve "OTOMATİK YORUM" satırları gerçek verinin sayılarını yazar.
- **Madde 6 — GPU:** GPU hücreleri yalnızca CuPy + NVIDIA GPU varsa çalışır; yoksa `GPU bulunamadı — bu bölüm Colab T4 üzerinde çalıştırılmalı` yazar ve atlar. GPU çıktıları için Colab'da *Runtime → Change runtime type → T4 GPU* seçilip `06_cuda.ipynb` çalıştırılmalıdır (CuPy Colab'da kuruludur).

## Önemli sonuçlar (kayıtlı çalıştırmadan)

- **Madde 1:** 640×427 = 273.280 piksel. Ortalamalar B 82,27 > G 61,29 > R 52,27; medyanlar 80 / 55 / 43; std 30,07 / 30,31 / 36,44; en sık değerler 77 / 52 / 31. Piksellerin %85,82'sinde B en büyük kanal (alacakaranlık gökyüzü); R'nin %75,71'i 64'ün altında. R > B olan piksellerin %67,9'u alt şeritte (projektörler, kuleler); ≥192 değerler R'de %1,81, B'de %0,24.
- **Madde 2:** Kendi `calc_hist` ile `cv2.calcHist` arasında bütün senaryolarda en büyük kutu farkı **0** (14 senaryo × 3 kanal, 4 uç durum, 1.800 (kutu, aralık) çifti). Tam sayı kutu formülü 1.500 çiftin 141'inde OpenCV'den farklı kutu verir (ör. `bins=147, [0,255)`, `v=85`: double ara değer 48,99999999999999).
- **Madde 3:** Kendi gri dönüşüm SAD = **0** (fotoğraf) ve **0** (16.777.216 renk). Kayan nokta: 1 / 22.313 (en büyük fark 1); 14 bit katsayılar: 2 / 43.864; basit ortalama: 1.485.367; BGR'yi RGB sanmak: 2.060.365.
- **Madde 4:** Altı dönüşümün hepsinde fotoğrafta ve bütün renklerde SAD = **0**, en büyük hata = **0**. Kayan noktalı sürümler (tüm renkler): YCrCb 5.385.885, XYZ 527.549, HSV 577.887 (hepsi en fazla 1 seviye; HSV'deki 179, ton çemberinin 0↔179 sarmasıdır). BGR→YCrCb→BGR gidiş-dönüşte en büyük fark 1.
- **Madde 5 (sentetik yedek):** Kalibre edilen bant sınırları 39 / 105 / 129 / 233; palet L* 10,2 → 97,8 (monoton), JET'te 78 azalan adım. Ortalama sınıf uyumu %92,3; ortalama ΔE kendi palet 22,3, JET 81,6. Geri çağırma: opak %99,9, metal %93,7, karışık %47,8, organik %92,6, boş %100. Karışık sınıfın zayıflığı, gri görüntünün malzeme (iki enerji oranı) bilgisini taşımamasından gelir.
- **Madde 6 (GPU'suz kanıt):** NVRTC 12.9 `compute_75` derlemesi başarılı ve uyarısız, beş `.entry` ve `d_table` PTX'te. Aynı C++ piksel kodu (g++, `d_table[which]` üzerinden) altı dönüşümde fotoğraf + tüm renklerde toplam SAD **0**. Histogram kernel öykünmesi `cv2.calcHist` ile fark 0; gri + SAD kernel öykünmesi SAD 0 (sıfırdan farklı testte 22.313 ve 1.431.633.920, NumPy ile aynı); LUT kernel öykünmesi `cv2.LUT` ile SAD 0. CPU (OpenCV 5.1, 4 çekirdek) 4096×4096 süreleri: histogram (3 kanal) 43,91 ms, gri 2,40 ms, YCrCb 9,23 ms, YUV 9,07 ms, XYZ 19,34 ms, HSV 12,05 ms, YCrCb→BGR 9,40 ms, LUT 28,85 ms. **GPU süreleri ve GPU hata satırları Colab T4'te çalıştırılınca oluşur.**

# Hafta 3 — Görev 2: Uzamsal Filtreler

**Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.

EBLG351 Görüntü İşleme · teslim tarihi 12.10.2026. Beş görev (doğrusal kontrast germe, histogram eşitleme, CLAHE, 3×3 ortalama konvolüsyon, 5×5 medyan) ve ek ödev (4 thread ve CUDA sürümleri). Bütün temel algoritmalar döngülerle elle yazıldı (hız için Numba `@njit`); OpenCV yalnızca karşılaştırma için kullanıldı.

## Dosyalar

| Notebook | Aynı kod (.py) | İçerik | Sonuç dosyaları (`results/`) |
| --- | --- | --- | --- |
| [01_dogrusal_olcekleme.ipynb](01_dogrusal_olcekleme.ipynb) | [01_dogrusal_olcekleme.py](01_dogrusal_olcekleme.py) | Görev 1: döngüyle min/max, doğrusal germe | `01_girdi_*`, `01_cikti_*`, `01_karsilastirma_goruntu_histogram.png` |
| [02_histogram_esitleme.ipynb](02_histogram_esitleme.ipynb) | [02_histogram_esitleme.py](02_histogram_esitleme.py) | Görev 2: histogram, CDF, `cdf_min` LUT | `02_girdi_*`, `02_cikti_*_esitlenmis.png`, `02_grafik_*.png` |
| [03_clahe.ipynb](03_clahe.ipynb) | [03_clahe.py](03_clahe.py) | Görev 3: OpenCV CLAHE ve elle CLAHE | `03_cikti_opencv_clahe.png`, `03_cikti_elle_clahe.png`, `03_karsilastirma.png`, `03_karo_kirpma.png`, `03_cliplimit_etkisi.png`, `03_izgara_etkisi.png` |
| [04_ortalama_filtre.ipynb](04_ortalama_filtre.ipynb) | [04_ortalama_filtre.py](04_ortalama_filtre.py) | Görev 4: 3×3 ortalama, gerçek konvolüsyon, MSE/PSNR | `04_girdi_*`, `04_cikti_ortalama_3x3.png`, `04_karsilastirma.png` |
| [05_medyan_filtre.ipynb](05_medyan_filtre.ipynb) | [05_medyan_filtre.py](05_medyan_filtre.py) | Görev 5: 5×5 medyan, eklemeli sıralama, PSNR | `05_girdi_*`, `05_cikti_*`, `05_karsilastirma.png` |
| [06_dort_thread.ipynb](06_dort_thread.ipynb) | [06_dort_thread.py](06_dort_thread.py) | Ek (a): beş görevin 4 thread'li sürümleri | `06_hizlanma.png` |
| [07_cuda.ipynb](07_cuda.ipynb) | [07_cuda.py](07_cuda.py) | Ek (b): beş görevin CUDA C++ çekirdekleri (CuPy `RawModule`) | `07_emulasyon_ciktilari.png` (GPU'da ayrıca `07_gpu_cikti_gorev*.png`) |

[ortak.py](ortak.py) yalnızca yardımcıları içerir (dosya yolları, test görüntüsü üretimi, gürültü ekleme, grafik kaydetme, fark/MSE/PSNR, süre ölçümü); ödevin istediği algoritmaların hepsi notebook'ların içindedir. Fotoğrafın kaynağı ve lisansı: [assets/README.md](assets/README.md) (NASA, kamu malı).

## Değerlendirme maddeleri

| Madde | Puan | Nerede | Ne yapıldı |
| --- | ---: | --- | --- |
| 1 | 15 | `01_dogrusal_olcekleme` §1–§8 | Sentetik sahne ve gerçek fotoğraf düşük kontrastlı yapıldı, `cv2.imread` ile tek kanallı açıldı (§1). Min/max iki iç içe döngüyle bulunup yazdırıldı (§2). `float` hesapla [0, 255]'e doğrusal ölçekleme, `max == min` koruması (§3). `cv2.normalize` ile maks/ort. fark 0 (§4). Önce/sonra görüntü **ve** histogramlar tek şekilde (§5). Sabit görüntü ve diğer kenar durumları (§6), süre (§7), yorum (§8). |
| 2 | 15 | `02_histogram_esitleme` §2–§9 | Histogram ve CDF döngüyle (§2). LUT = `round((cdf − cdf_min)/(N − cdf_min)·255)`, sabit görüntü koruması (§3). LUT döngüyle uygulanıp çıktı kaydedildi (§4). `cv2.equalizeHist` ile maks/ort. fark 0 (§5). Görüntü, histogram, CDF ve LUT grafikleri (§6). Sabit görüntü + 2000 rastgele görüntü testi, `float64`/`float32` yuvarlama farkının açıklaması (§7). |
| 3 | 15 | `03_clahe` §2–§8 | `cv2.createCLAHE`, `clipLimit` ve `tileGridSize` açıklaması (§2). Elle CLAHE: `REFLECT_101` genişletme (§3.1), karo histogramı (§3.2), kırpma + yeniden dağıtma (§3.3), karo LUT'ları (§3.4), karo merkezleri arasında çift doğrusal ara değerleme (§3.5). OpenCV ile fark 0 (§4). 14 parametre/boyut testi (ızgaraya bölünmeyen 500×377, 333×250, tek yönde bölünmeyen boyutlar dahil) ve 300 rastgele test, hepsinde fark 0 (§5). |
| 4 | 15 | `04_ortalama_filtre` §1–§8 | Gauss gürültülü görüntü, σ = 20 (§1). `reflect101` doldurma, boyut korunuyor (§2). İç içe döngülerle gerçek konvolüsyon, çekirdeğin 180° çevrilmesi açıklandı (§3). `cv2.blur`, `cv2.filter2D`, `cv2.boxFilter` ile fark 0; simetrik olmayan çekirdekle çevirme testi (§4). MSE/PSNR tabloları (§5). |
| 5 | 15 | `05_medyan_filtre` §1–§8 | %10 tuz-biber gürültüsü (§1). `cv2.medianBlur(img, 5)` (§2). `replicate` doldurma (§3.1), kendi eklemeli sıralamamız (§3.2), 25 komşu + 13. eleman (§3.3). OpenCV ile fark 0, kenar şeridi ve özel boyutlarda da 0 (§4). PSNR tablosu (§5). |
| 6a | ek (25 içinde) | `06_dort_thread` §1–§9 | Numba `prange` ile 4 satır bandı, 4 thread (§1). Beş görevin hepsinin paralel sürümü; min/max ve histogramda **thread başına yerel sonuç + birleştirme**, CLAHE'de karolar paralel (§2–§6). 1 thread ↔ 4 thread ↔ OpenCV eşitlik tabloları, hepsi 0 (§7). Paylaşılan histogramla yarış durumu gösterimi (§7). 512×512 ve 2048×2048 için 1/4 thread süre ve hızlanma tabloları + şekil + yorum (§8, §9). |
| 6b | ek (25 içinde) | `07_cuda` §1–§8 | 10 CUDA C++ çekirdeği, CuPy `RawModule` ile yükleniyor (§1, §4): min/max indirgeme (paylaşımlı bellek + `atomicMin/Max`) + ölçekleme; paylaşımlı bellekte `atomicAdd` histogram, tarama ile CDF/LUT, LUT uygulama; CLAHE karo histogramı, kırpma/dağıtma + LUT, ara değerleme; paylaşımlı bellek karolu 3×3 konvolüsyon; thread başına sıralamalı 5×5 medyan. NVRTC derleme denetimi: 10/10 çekirdek uyarısız (§2). Çekirdek mantığının birebir CPU emülasyonu, OpenCV'ye fark 0 (§3–§5). GPU'da doğrulama ve CPU ↔ GPU süreleri (kopyalı/kopyasız) kodu (§6, §7) — **GPU gerektirir, Colab T4'te çalıştırılmalı.** |

## Çalıştırma

```bash
pip install -r requirements.txt
cd week3
python 01_dogrusal_olcekleme.py      # her .py baştan sona çalışır, çıktıları results/ altına yazar
# ya da notebook'u açıp "Run All"
```

Notebook'lar hem `week3/` klasöründen hem de repo kökünden açıldığında `ortak.py`'yi bulur (Colab'da repo otomatik indirilir). Bu klasördeki notebook'lar kayıtlı çıktılarıyla birlikte gelir (4 çekirdekli CPU, GPU yok). **`07_cuda.ipynb`'nin §6–§7 GPU bölümleri** bu makinede atlanmıştır ("GPU bulunamadı — bu bölüm Colab T4 üzerinde çalıştırılmalı"); GPU çıktıları için notebook Colab'da *Runtime → Change runtime type → T4 GPU* seçilerek çalıştırılmalıdır (CuPy Colab'da hazır gelir).

## Temel sonuçlar (kayıtlı çalıştırmadan)

Ortam: Python 3.13.18, NumPy 2.5.3, OpenCV 5.1.0, Numba 0.68.1; 4 çekirdekli Linux sanal makinesi. Süreler ortanca değerlerdir ve paylaşımlı makinede çalıştırmadan çalıştırmaya değişebilir.

| Görev | OpenCV'ye maks / ort. fark | Diğer sonuç |
| --- | --- | --- |
| 1 · Doğrusal germe | 0 / 0 (`cv2.normalize`) | Aralık 95–172 (astronot) ve 81–144 (sentetik) → 0–255 |
| 2 · Histogram eşitleme | 0 / 0 (`cv2.equalizeHist`) | 2000 rastgele görüntüde `float64` formülü 5 görüntüde ±1 (OpenCV `float32` hesaplıyor), `float32` sürümü 0 |
| 3 · CLAHE (2.0, 8×8) | 0 / 0 (`cv2.createCLAHE`) | 14 ek test + 300 rastgele test: hepsi 0 (500×377 dahil) |
| 4 · 3×3 ortalama | 0 / 0 (`cv2.blur`, `cv2.filter2D`) | PSNR 22.59 → 27.53 dB (σ = 20) |
| 5 · 5×5 medyan | 0 / 0 (`cv2.medianBlur`) | PSNR 14.74 → 27.78 dB (%10 tuz-biber) |

**4 thread (06):** bütün görevlerde 1 thread ↔ 4 thread ↔ OpenCV farkı 0.

| Görev | 1 thread (ms) 2048×2048 | 4 thread (ms) 2048×2048 | Hızlanma | 512×512 hızlanma |
| --- | ---: | ---: | ---: | ---: |
| 1 · Doğrusal germe | 2.825 | 0.744 | 3.80× | 2.06× |
| 2 · Histogram eşitleme | 7.581 | 2.077 | 3.65× | 1.89× |
| 3 · CLAHE | 21.888 | 6.244 | 3.51× | 2.75× |
| 4 · 3×3 ortalama | 72.178 | 17.698 | 4.08× | 2.23× |
| 5 · 5×5 medyan | 357.804 | 125.215 | 2.86× | 3.66× |

**CUDA (07):** 10 çekirdeğin hepsi NVRTC 12.9 ile `compute_75` için uyarısız derlendi; çekirdeklerin CPU emülasyonu beş görevde OpenCV ile birebir aynı sonucu verdi (37×45 rastgele görüntüdeki tek 1'lik fark Görev 2'deki `float32`/`float64` farkıdır; çekirdek `float64` formülüyle birebir aynı). GPU süreleri bu makinede ölçülemedi.

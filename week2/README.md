# EBLG351 Görüntü İşleme — Görev 1: Quantizasyon ve Histogram (Hafta 2)

**Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.

Kullanılan görüntüler: `assets/astronaut.png` (512×512) ve `assets/coffee.png` (400×600), her ikisi de gri seviye olarak
okunur. Süre ölçümlerinde ayrıca astronaut'un 4096×4096'ya büyütülmüş hâli kullanılır. Kaynak ve lisanslar:
[assets/README.md](assets/README.md).

## Dosyalar

| Not defteri (çıktılarıyla) | Aynı kod, düz Python | İçerik | Üretilen sonuçlar (`results/`) |
|---|---|---|---|
| [01_quantization_6bit.ipynb](01_quantization_6bit.ipynb) | [01_quantization_6bit.py](01_quantization_6bit.py) | Madde 1: 6 bit (64 seviye) kuantizasyon | `m1_yan_yana_orijinal_6bit.png`, `m1_transfer_ve_histogram.png`, `m1_*_gri_8bit.png`, `m1_*_kuantize_6bit.png` |
| [02_quadrant_threads.ipynb](02_quadrant_threads.ipynb) | [02_quadrant_threads.py](02_quadrant_threads.py) | Madde 2–3: çeyrek başına thread ve farklı parlaklık; 1 thread ↔ 4 thread süreleri | `m2_ceyrek_parlaklik_4thread.png`, `m2_*_4thread_sonuc.png`, `m3_sure_karsilastirma.png`, `m3_sure_olcumleri.json` |
| [03_parallel_histogram.ipynb](03_parallel_histogram.ipynb) | [03_parallel_histogram.py](03_parallel_histogram.py) | Madde 4–5: thread'lerle paralel histogram; 1 thread ↔ 4 thread süreleri | `m4_paralel_histogram.png`, `m4_seritler.png`, `m5_histogram_sure.png`, `m5_histogram_sureleri.json` |
| [04_linear_transforms.ipynb](04_linear_transforms.ipynb) | [04_linear_transforms.py](04_linear_transforms.py) | Madde 6: `s = 0,75·p` ve `s = 0,75·p + 20` | `m6_goruntuler.png`, `m6_fark_goruntuleri.png`, `m6_transfer_ve_histogram.png`, `m6_istatistikler.json`, `m6_*_T1.png`, `m6_*_T2.png` |

`.py` dosyaları "percent" biçimindedir (`# %%` hücre ayırıcıları); `.ipynb` dosyaları bunlardan üretilmiş ve
çalıştırılarak çıktıları kaydedilmiştir. Kod hücreleri iki biçimde birebir aynıdır.

## Değerlendirme maddeleri

| Madde | Puan | Nerede (dosya + bölüm) | Ne yapıldı |
|---|---|---|---|
| 1 | 15 | `01_quantization_6bit` — Bölüm 2–6 | Görüntüler `cv2.IMREAD_GRAYSCALE` ile okundu; `q = floor(x / w)·w`, `w = 256/64 = 4` ile 6 bit (64 seviye) kuantizasyon; önce/sonra farklı değer sayısı yazdırıldı (256 → 64, ≤ 64 kontrolü); formül, float `floor` ve OpenCV `bitwise_and` sonuçları birebir aynı (maks. fark 0); orijinal ve kuantize yan yana, fark görüntüsü, yakın plan, transfer eğrisi, histogramlar ve yorum. |
| 2 | 20 | `02_quadrant_threads` — Bölüm 3–6 | 4 çeyrek, **her biri kendi `threading.Thread`'inde** (4 farklı `native_id` yazdırılıyor), çeyreklere **+60 / −40 / +30 / −70** parlaklık, 0–255 kırpma, ana thread'de birleştirme; tek sayılı boyutlar (511×509, 1×1, 1×7, 3×5 …) ve kaplama kontrolü; her çeyrek tek thread'li NumPy referansı ve OpenCV `cv2.add/cv2.subtract` ile karşılaştırıldı (maks./ort. fark 0); sonuç ve fark görüntüleri. |
| 3 | 15 | `02_quadrant_threads` — Bölüm 7–11 | `perf_counter_ns`, 5 ısınma, 300 (küçük) / 30 (büyük) tekrar, medyan + çeyrekler arası aralık; **1 thread tüm görüntü ↔ 4 thread çeyrekler** (+ sıralı çeyrek referansı, hazır thread havuzu); Numba `@njit(nogil=True)` ve NumPy çekirdekleri; orijinaller + 4096×4096; thread maliyeti, etkin bant genişliği, salt kopya hızı, hesap-yoğun kontrol deneyi ve GIL deneyi (`nogil=False`, saf Python) ile yorum. |
| 4 | 20 | `03_parallel_histogram` — Bölüm 3–5 | 4 parça (şerit; çeyrek bölmesi de test edildi), her thread **açık sayma döngüsüyle** (`@njit(nogil=True)`) kendi 256 kutulu yerel histogramını sayar, ana thread kutu kutu toplar; `np.bincount` ve `cv2.calcHist` ile fark 0, toplam = piksel sayısı; ortak diziye kilitsiz yazmanın sayım kaybettirdiği gösterildi; yığılmış (thread başına renkli) histogram grafikleri. |
| 5 | 15 | `03_parallel_histogram` — Bölüm 6–9 | 1 thread ↔ 4 thread (yeni Thread / hazır havuz) + sıralı şerit referansı, `np.bincount` ve `cv2.calcHist` karşılaştırması; medyan, hızlanma tablosu, ns/piksel; orijinaller + 4096×4096 büyütülmüş + 4096×4096 gürültü; GIL deneyi ve yorum. |
| 6 | 15 | `04_linear_transforms` — Bölüm 2–8 | `s = 0,75·p` ve `s = 0,75·p + 20` (`float32`, `rint`, 0–255 kırpma); OpenCV `convertScaleAbs` ile fark 0; ortalama/min/maks/std (ölçülen + formülle beklenen); görüntüler, histogramlar, transfer eğrileri; `T2 − T1` fark görüntüsü (her yerde 20, kırpılan 0 ve nedeni), her iki çıktının orijinalle farkı; yorum. |

## Nasıl çalıştırılır

```bash
pip install -r requirements.txt
python 01_quantization_6bit.py        # veya 02_..., 03_..., 04_...
```

Ya da not defterini Jupyter'de açıp **Restart Kernel and Run All** ile çalıştırın. Komut satırından çıktılarıyla birlikte
yeniden üretmek için:

```bash
python -m nbconvert --to notebook --execute --inplace 02_quadrant_threads.ipynb --ExecutePreprocessor.timeout=1800
```

Her not defteri bu klasörün içinden (veya bir üst klasörden) çalıştırıldığında `assets/` klasörünü kendisi bulur ve
şekilleri `results/` klasörüne yazar. Kaydedilen çalıştırmada her not defteri 30 saniyeden kısa sürdü.

## Önemli sonuçlar (kaydedilen çalıştırmadan)

Ölçüm ortamı: Python 3.13, NumPy 2.5, OpenCV 5.1, Numba 0.68; Intel Xeon @ 2,10 GHz, **4 mantıksal çekirdek**
(`os.cpu_count() = 4`, sürecin kullanabildiği 4). Makine paylaşımlı bir sanal makinedir; ölçüm sırasında başka süreçler de
çalıştığı için (yük ortalaması ≈ 1,7–2,2) 4 thread'in pratik paralel tavanı hesap-yoğun kontrol deneyinde yalnızca
1,24–1,68× çıktı. Süreler başka bir bilgisayarda farklı olacaktır.

* **Madde 1:** astronaut ve coffee: 256 → **64** farklı gri değer; maks. hata 3, ort. hata 1,329 / 1,481; PSNR 43,25 / 42,74 dB.
* **Madde 2:** her üç örnekte (512×512, 400×600, 511×509) 4 thread'li sonuç, referanslarla **maks. fark 0**; astronaut'ta
  sağ alt çeyrekte (−70) 42 397 piksel 0'a kırpıldı.
* **Madde 3 (Numba, medyan):**

  | Görüntü | 1 thread tüm | 1 thread sıralı çeyrek | 4 thread (yeni Thread) | 4 thread (havuz) | Oran 1T / 4T |
  |---|---|---|---|---|---|
  | astronaut 512×512 | 0,049 ms | 0,054 ms | 0,643 ms | 0,373 ms | 0,08× |
  | coffee 400×600 | 0,044 ms | 0,047 ms | 0,521 ms | 0,308 ms | 0,08× |
  | 4096×4096 | 3,488 ms | 3,535 ms | 2,478 ms | 2,150 ms | 1,41× (havuz 1,62×) |

  NumPy ile 4096×4096: 11,678 → 4,947 ms (2,36×). 4 boş thread'in maliyeti ≈ 371 µs. GIL'i tutan aynı çekirdek
  (`nogil=False`) 4 thread'de yavaşladı (0,77×).
* **Madde 4:** paralel histogram `np.bincount` ve `cv2.calcHist` ile tüm görüntülerde birebir aynı (maks. fark 0); kilitsiz
  ortak dizi denemesinde 4096×4096'da her denemede 0,6–1,5 milyon sayım kayboldu.
* **Madde 5 (medyan):** astronaut 0,161 ms (1T) → 0,535 ms (4T, 0,30×); 4096×4096 14,070 ms → 9,642 ms (1,46×), havuzla
  8,212 ms (1,71×); `nogil=False` ile yalnızca 1,08×. `np.bincount` 90,6 ms, `cv2.calcHist` 8,590 ms.
* **Madde 6:** astronaut ortalama 114,97 → 86,23 (T1) → 106,23 (T2), std 75,04 → 56,27 → 56,27, aralık [0,255] → [0,191] →
  [20,211]; coffee 103,13 → 77,35 → 97,35. `T2 − T1` her pikselde tam 20 (kırpılan piksel 0); OpenCV ile fark 0.

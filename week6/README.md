# Hafta 6 — Görev 5: Hough Dönüşümü (doğru, çember, eş merkezli çember, CUDA)

**Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.

Doğrular ve çemberler önce OpenCV fonksiyonlarıyla, sonra tamamen kendi yazdığım Hough dedektörleriyle bulunur; eş merkezli çemberler oylamanın içinde yakalanır; son olarak doğru oylaması CUDA C++ çekirdeğine taşınır. Ana test görüntüsü, doğruları ve çemberleri kesin bilinen 512×512 sentetik bir görüntüdür (9 doğru: üçgen, −14° döndürülmüş dikdörtgen, eğik şerit; 9 çember: 4 ve 3 halkalı iki "hedef tahtası" + 2 tek disk; σ = 12 gürültü). Böylece her yöntem gerçek değerlerle sayısal olarak karşılaştırılır. Sonda gerçek bir fotoğrafta (Falcon 9, `assets/rocket.jpg`, kamu malı, kaynak `assets/sources.json`) deneme yapılır.

![Eş merkezli kümeler](results/05_es_merkezli.png)

## Dosyalar

| Dosya | İçerik |
| --- | --- |
| [hough_odev.ipynb](hough_odev.ipynb) | Bütün maddeler; açıklamalar ve kod yorumları Türkçe, çıktılarıyla kaydedildi |
| [hough_odev.py](hough_odev.py) | Notebook'un birebir aynı kodu, düz Python (percent formatı, `python hough_odev.py` ile baştan sona çalışır) |
| [cuda/hough_dogru_oyla.cu](cuda/) | Madde 6'nın CUDA C++ çekirdeği (notebook tarafından yazılır) ve NVRTC'nin ürettiği PTX (`hough_dogru_oyla.ptx`) |
| [results/](results/) | Bütün şekiller ve tablolar: `00_*` kenar çıkarma, `01_*` OpenCV doğruları, `02_*` kendi doğru dedektörü (**`02_akumulator_log.png`**: log ölçekli oylama matrisi), `03_*` HoughCircles, `04_*` kendi 3B çember dedektörü, `05_*` eş merkezli kümeler, `06_sureler.png`, `07_*` gerçek fotoğraf, `08_ozet_tablo.md`, `sureler.json` |
| [requirements.txt](requirements.txt) | Kullanılan sürümler |

## Değerlendirme maddeleri

| Madde | Puan | Nerede | Ne yapıldı |
| --- | --- | --- | --- |
| 1 | 15 | `hough_odev` §0.2, §1 | Gauss 5×5 → **Canny 50/150** → kenar görüntüsüne **median** (3×3 kalınlaştır → 5×5 median → ince Canny için maske; doğrudan 3×3 median kenarların %72,4'ünü siliyor, bu yöntem %0; yapay tuz deneyinde sahte piksellerin %95'i silinip gerçek kenarların %100'ü korunuyor). `cv2.HoughLines` (ρ=1, θ=1°, eşik 60; sonsuz doğrular **kırmızı**) ve `cv2.HoughLinesP` (eşik 40, minLineLength 30, maxLineGap 5; parçalar **yeşil**); her parametre açıklandı, eşik taraması (40–120), gerçek değerle eşleştirme |
| 2 | 15 | `hough_odev` §2 | cos/sin tabloları **bir kez**; kenar pikselleri × θ üzerinde **açık saf Python oylama döngüsü** (1451 × 180 (ρ, θ) matrisi); NumPy sürümüyle 0 fark, OpenCV `HoughLinesWithAccumulator` ile 266 hücrede en çok ±1; matris **log ölçekli resim** olarak kaydedildi (`02_akumulator_log.png`, yorumlu hâli `02_akumulator_yorumlu.png`) ve yorumlandı; eşik 60 + 3×3 yerel maksimum + görüntü uzayında "aynı kenar" bastırması; çizim; gerçek değerle karşılaştırma: 9/9, 0 tekrar, 0 yanlış |
| 3 | 15 | `hough_odev` §3 | Canny + median kenar haritası; `cv2.HoughCircles` girdisi 5×5 median gri (neden ikili kenar haritası olmadığı açıklandı ve ölçüldü); `dp`, `minDist`, `param1`, `param2`, `minRadius`, `maxRadius` tek tek açıklandı, minDist × param2 taraması; çemberler **yeşil**, merkezler **kırmızı** |
| 4 | 15 | `hough_odev` §4 | 720'lik açı tablosu bir kez; yarıçap başına tekrarsız oy şablonu; 3B matris **`A[r, b, a]`** (81 × 512 × 512); piksel × yarıçap × açı **açık döngüsü** (Numba); aynı fonksiyonun saf Python hâli (`py_func`) ve `np.bincount` vektörize sürümüyle **0 farklı hücre**; oy oranı A/T(r) ≥ 0,5 + 3B yerel maksimum; çizim (sarı çember, mor merkez); 9/9, 0 yanlış, merkez ve yarıçap hatası 0 px |
| 5 | 15 | `hough_odev` §5 | Gradyan yönlü oylama; **aynı döngüde** her oy hem `A[r,b,a]`'ya hem ortak merkez haritasına `C[b,a] += 1/(2πr)` eklenir (C = Σ_r A[r]/(2πr) farkı 1,3·10⁻¹⁴); C tek-halka kalibrasyonuyla "halka eşdeğeri"ne çevrilir; ≥ 1,7 → eş merkezli küme; yarıçaplar A'nın profilinden. Sonuç: 2/2 küme (3,89 ve 3,06 halka eşdeğeri), 7/7 halka, tek diskler (1,34 ve 1,23) doğru biçimde elendi; gruplar ayrı renklerle çizildi |
| 6 | 25 | `hough_odev` §6.0–§6.4 | CUDA C++ çekirdeği (CuPy `RawModule`): **kenar pikseli başına bir thread**, **`atomicAdd`**, cos/sin **`__constant__`** bellekte, FMA'sız `double` (`__dmul_rn`/`__dadd_rn`) ile CPU'yla birebir yuvarlama. NVRTC (`compute_75`) derlemesi başarılı; PTX'te `atom.global.add.u32`, `ld.const.f64`, FMA yok. Thread algoritmasının Numba emülasyonu, iki farklı blok sırasıyla CPU döngüsüne göre **0 farklı hücre**. Süre tablosu: CPU döngü / NumPy / Numba / GPU kopyalı / GPU yalnız çekirdek (**GPU satırları Colab T4'te çalıştırılınca dolar**) |
| ek | — | §7, §8 | Gerçek fotoğrafta doğrular (OpenCV ve kendi dedektörüm); OpenCV ve kendi uygulamalarım için gerçek değerlere göre özet tablo |

## Çalıştırma

```
pip install -r requirements.txt
python hough_odev.py          # şekiller results/ altına, CUDA kaynağı cuda/ altına yazılır
```

ya da notebook'u Jupyter'de açıp **Run All** (çıktılarıyla kaydetmek için `python -m nbconvert --to notebook --execute --inplace hough_odev.ipynb`). Notebook `week6` klasöründen çalıştırılır; `assets/rocket.jpg` yoksa kaynak adresinden indirilir. 4 çekirdekli CPU'da toplam ≈ 40 s sürer.

**GPU (Madde 6):** §6.3 yalnızca `cupy` kurulu ve NVIDIA GPU varsa çalışır, yoksa `GPU bulunamadı — bu bölüm Colab T4 üzerinde çalıştırılmalı` yazıp atlar. Kayıtlı çıktılar GPU'suz bir makinede üretildi; GPU ölçümleri için notebook'u Colab'da açın, *Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU* seçip *Tümünü çalıştır* (CuPy ve Numba Colab'da hazırdır; `assets/` klasörünün notebook'un yanında olması ya da internet erişimi gerekir).

## Temel sonuçlar

Sentetik görüntüde (9 doğru, 9 çember), kayıtlı çalıştırmadan (`results/08_ozet_tablo.md`; süreler bu makinenin CPU'sunda, ısınmadan sonra medyan, çalıştırmadan çalıştırmaya biraz oynar):

| Tür | Yöntem | Bulunan / gerçek | Tekrar | Yanlış | Hata | Süre (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| Doğru | `cv2.HoughLines` (eşik 60) | 9/9 | 8 | 2 | 0,24° / 0,37 px | 2,2 |
| Doğru | `cv2.HoughLinesP` | 9/9 | 14 parça | 0 | kenarların %96'sı kapsandı | 4,0 |
| Doğru | Kendi (Python döngüsü + tepe bastırma) | 9/9 | 0 | 0 | 0,24° / 0,37 px | 133 |
| Doğru | Kendi, CUDA çekirdeği | emülasyonda matris CPU ile aynı (0 fark) | | | | GPU'da ölçülecek |
| Çember | `cv2.HoughCircles` (minDist 50, param2 20) | 4/9 | — | 0 | merkez 0,71 px / r 0,27 px | 3,5 |
| Çember | Kendi 3B `[r, b, a]` (Numba döngüsü) | 9/9 | — | 0 | 0 px / 0 px | 760 |
| Eş merkezli | Kendi (oylama içinde C haritası) | 7/7 halka, 2/2 küme | — | 0 | 0 px / 0 px | 167 |

* **Doğrular:** oylama matrisim OpenCV'ninkiyle (yalnızca 3 hücrede ±1, float/double tablo farkı) aynı; fark tepe seçiminde. OpenCV'nin 4-komşuluk kuralı aynı kenar için tekrarlar veriyor; eşik taraması tek bir eşikle hem tam hem tekrarsız sonuç alınamadığını gösteriyor (eşik 80'de 7/9 ve hâlâ 3 tekrar). Görüntü uzayında tanımlanan "aynı kenar" bastırması 9 doğruyu tekrarsız buluyor.
* **Çemberler:** `HoughCircles` her merkez için tek yarıçap seçtiğinden eş merkezli kümelerden yalnızca birer halka döndürüyor (4/9). 3B oylama 9/9; bedeli 81 MB matris ve ≈ 0,7–0,9 s.
* **Eş merkezli:** C haritası halka sayısını doğrudan veriyor (A kümesi 3,89 ≈ 4, B kümesi 3,06 ≈ 3); tek diskler 1,7 eşiğinin altında.
* **CUDA:** CPU tarafında saf Python döngüsü ≈ 130–165 ms, NumPy ≈ 8–13 ms, Numba (tek çekirdek) ≈ 2,5–3 ms (`results/sureler.json`). GPU satırları (kopyalı ve yalnız çekirdek) Colab T4'te çalıştırıldığında `06_sureler.png` ve tabloya eklenir.
* **Gerçek fotoğraf:** kendi dedektörüm 13 doğru (7 dikeye yakın: roket gövdesi ve kule bacakları; 6 yataya yakın: ufuk/rampa), `cv2.HoughLines` aynı eşikte 76 (çoğu tekrar), `HoughLinesP` 11 parça.

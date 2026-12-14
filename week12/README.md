# Digital Image Processing — Week 12: Template Matching (Şablon Eşleştirme)

**Group members: Nmertgules and Iliya**

OpenCV `matchTemplate` ile fikstürde parça arama ve doluluk kontrolü, `my_ssd` / `my_ncc` fonksiyonlarının NumPy ile yazılması, konveyör videosunda parça sayma ve eşik/şablon analizi. Veri sentetik olarak üretilmiştir (`template_matching_veri_seti.zip`).

## Dosyalar

| Dosya | İçerik |
| --- | --- |
| [week12.ipynb](week12.ipynb) · [Colab](https://colab.research.google.com/github/iliyadindar/DEEP/blob/main/week12/week12.ipynb) | Bütün görevler; açıklamalar Türkçe, çıktılarıyla kaydedildi |
| [requirements.txt](requirements.txt) | Gerekli Python paketleri |

Veri seti: `fikstur_A.png`, `fikstur_B.png` (750 × 530, 4 × 6 = 24 cep), `sablon_parca.png` (68 × 68), `sablon_konveyor.png` (66 × 66), `konveyor_kolay.mp4`, `konveyor_zor.mp4` (960 × 540, 30 fps, 600 kare) ve `*_dogru_cevap.json` dosyaları.

## Görevler

| Görev | Yapılan işlem |
| --- | --- |
| 1 | `sablon_parca.png` şablonu `fikstur_A.png` içinde altı `matchTemplate` yöntemiyle aranır; en iyi konum `minMaxLoc` ile bulunur, altı skor haritası yan yana gösterilir ve yöntemler yorumlanır |
| 2 | `TM_CCOEFF_NORMED` + eşik + `cv2.dnn.NMSBoxes` ile iki fikstürdeki parçalar bulunur, her cep "doğru / boş / ters-eğik / kusurlu" olarak sınıflanır ve cevap dosyasıyla karşılaştırılır; `fikstur_B` için 0,6 ve 0,8 eşikleri ve şablon döndürme ile açı doğrulaması karşılaştırılır |
| 3 | `my_ssd` ve `my_ncc` NumPy ile yazılır (kaydırmalı döngü ve FFT sürümleri); OpenCV ile piksel farkı ve süre karşılaştırılır; `fikstur_B` ve eğimli ışık altında dayanıklılık sınanır |
| 4 | Her karede şablon eşleştirme + NMS, en yakın komşu takibi, x = 480 çizgisini geçen her parçanın bir kez sayılması; sayaçlı çıktı videosu ve cevap dosyasıyla karşılaştırma |
| 5 | `konveyor_zor` için 0,5 – 0,9 eşik taraması, hatalı sayımın başladığı eşikler, nesne türüne göre skor dağılımı ve fikstür şablonunun videoda denenmesi |

## Sonuçlar

**Görev 2 — doluluk (cevap dosyasıyla uyuşan cep sayısı, 24 cep):**

| Deneme | Doğru sınıflanan cep |
| --- | --- |
| `fikstur_A`, eşik 0,8 | 24 / 24 |
| `fikstur_B`, eşik 0,6 | 22 / 24 (6° eğik ve kusurlu parça "doğru" sanılır) |
| `fikstur_B`, eşik 0,8 | 23 / 24 (6° eğik parça "doğru" sanılır) |
| `fikstur_B`, eşik 0,8 + açı doğrulaması | 24 / 24 |

**Görev 3 — dayanıklılık (en güçlü K tepeden kaçı gerçek parça):**

| Senaryo | `my_ssd` | `my_ncc` |
| --- | --- | --- |
| `fikstur_A` (temiz) | 20 / 20 | 20 / 20 |
| `fikstur_A` + eğimli ışık | 16 / 20 | 20 / 20 |
| `fikstur_B` | 12 / 17 | 17 / 17 |

**Görev 4 — sayım (eşik 0,8):**

| Video | Sayılan | Cevap | Kaçan | Yanlış |
| --- | --- | --- | --- | --- |
| `konveyor_kolay` | 19 | 19 | 0 | 0 |
| `konveyor_zor` | 14 | 14 | 0 | 0 |

**Görev 5 — `konveyor_zor` eşik taraması:**

| Eşik | Sayılan | Kaçan | Yanlış sayılan |
| --- | --- | --- | --- |
| 0,50 – 0,55 | 21 | 0 | 7 (4 kare pul + 3 altıgen somun) |
| 0,60 – 0,70 | 18 | 0 | 4 (kare pul) |
| 0,75 – 0,85 | 14 | 0 | 0 |
| 0,90 | 10 | 4 | 0 |

Hatasız eşik aralığı 0,71 – 0,88. Fikstür şablonu videoda 0,75 – 0,85 eşiklerinde hiç parça bulamaz; şablon, aramanın yapılacağı sahneden kırpılmalıdır.

## Çalıştırma

**Colab:** `week12.ipynb` dosyasını açın, `template_matching_veri_seti.zip` dosyasını çalışma alanına yükleyin (ilk hücre bulamazsa yükleme penceresi açar) ve *Çalışma zamanı → Tümünü çalıştır* deyin (GPU gerekmez). Çıktı videoları ve şekiller `results/` klasörüne yazılır.

**Kendi bilgisayarınızda:** `pip install -r week12/requirements.txt`, zip dosyasını notebook'un yanına koyun ve notebook'u çalıştırın.

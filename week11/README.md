# Hafta 11 — Görüntü Öznitelikleri, Doku ve Yerel Tanımlayıcılar

**Group members: Nmertgules and Iliya**

Yerel parlaklık histogramı (8 seleli, en yoğun sele modu), LBP, HOG, SIFT ve ORB öznitelikleri; yedi yöntemin ölçümlerle karşılaştırılması. Ana test görüntüsü skimage'in `camera()` görüntüsü; bölge tanımlayıcılarının testinde `astronaut()`, `coffee()` ve `chelsea()` da kullanılır.

![Dayanıklılık ölçümleri](results/task6_dayaniklilik.png)

## Dosyalar

| Dosya | İçerik |
| --- | --- |
| [week11.ipynb](week11.ipynb) · [Colab](https://colab.research.google.com/github/iliyadindar/DEEP/blob/main/week11/week11.ipynb) | Bütün görevler; açıklamalar Türkçe, çıktılarıyla kaydedildi |
| [results/](results/) | Şekiller ve görev çıktıları |
| [requirements.txt](requirements.txt) | Gerekli Python paketleri |

## Görevler

| Görev | Yapılan işlem |
| --- | --- |
| 1 | Her piksel için n × n komşuluktaki (n = 3, 5, 9, 15) parlaklıkları 8 sele (her biri 32 genişliğinde) ayırır, en yoğun seleyi (mod) seçer ve çıktıyı 32 ile çarpıp kaydeder |
| 2 | `skimage.feature.local_binary_pattern`: klasik (yarıçap 1, 8 komşu) ve `uniform` (yarıçap 2, 16 komşu); parlaklık değişiminde kodların aynı kaldığının kontrolü |
| 3 | `skimage.feature.hog`, 9 yönelim, 2 × 2 blok (L2-Hys), 8 × 8 ve 16 × 16 piksel hücre; HOG görselleştirmesi |
| 4 | OpenCV `SIFT_create()` ile anahtar noktalar ve tanımlayıcılar; anahtar noktalar ölçek ve yönleriyle, bir noktanın 128 sayılık tanımlayıcısı 4 × 4 histogram olarak çizilir |
| 5 | OpenCV `ORB_create(nfeatures=500)` ile anahtar noktalar ve 256 bitlik ikili tanımlayıcılar |
| 6 | FAST, BRIEF, ORB, HOG, SIFT, LBP ve renk histogramı için yedi bozma altında dayanıklılık (dönme, ölçek, karartma, gürültü, bulanıklık) ve süre ölçümü; bunlara dayanan avantaj, dezavantaj ve kullanım alanı tablosu |

## Çalıştırma

**Colab:** yukarıdaki Colab bağlantısını açıp *Çalışma zamanı → Tümünü çalıştır* (GPU gerekmez). Test görüntüsü skimage ile geldiği için ayrıca indirme gerekmez.

**Kendi bilgisayarınızda:** `pip install -r week11/requirements.txt`, sonra notebook'u repo kökünden ya da `week11/` içinden çalıştırın (~30 saniye). Şekiller `week11/results/` klasörüne yazılır.

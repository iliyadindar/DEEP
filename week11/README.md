# Digital Image Processing — Week 11: Image Features, Textures, and Local Descriptors

**Group members: Nmertgules and Iliya**

Yerel parlaklık histogramı (8 seleli, en yoğun sele modu), LBP, HOG, SIFT ve ORB öznitelikleri; yöntemlerin avantaj ve dezavantajlarının karşılaştırması. Test görüntüsü olarak skimage'in `camera()` (cameraman) görüntüsü kullanılır.

## Dosyalar

| Dosya | İçerik |
| --- | --- |
| [week11.ipynb](week11.ipynb) · [Colab](https://colab.research.google.com/github/iliyadindar/DEEP/blob/main/week11/week11.ipynb) | Bütün görevler; açıklamalar Türkçe, çıktılarıyla kaydedildi |
| [requirements.txt](requirements.txt) | Gerekli Python paketleri |

## Görevler

| Görev | Yapılan işlem |
| --- | --- |
| 1 | Her piksel için 5 × 5 komşuluktaki parlaklıkları 8 sele (her biri 32 genişliğinde) ayırır, en yoğun seleyi (mod) seçer ve çıktıyı 32 ile çarpıp kaydeder |
| 2 | `skimage.feature.local_binary_pattern`, yarıçap 2, 16 komşu, `uniform` yöntem |
| 3 | `skimage.feature.hog`, 8 yönelim, 16 × 16 piksel hücre, 1 × 1 blok; HOG görselleştirmesi |
| 4 | OpenCV `SIFT_create()` ile anahtar noktalar ve tanımlayıcılar; anahtar noktalar ölçek ve yönleriyle çizilir |
| 5 | OpenCV `ORB_create(nfeatures=500)` ile anahtar noktalar ve tanımlayıcılar |
| 6 | FAST, BRIEF, ORB, HOG, SIFT, LBP ve renk histogramı için avantaj, dezavantaj ve kullanım alanı tablosu (Markdown) |

## Çalıştırma

**Colab:** yukarıdaki Colab bağlantısını açıp *Çalışma zamanı → Tümünü çalıştır* (GPU gerekmez). Test görüntüsü skimage ile geldiği için ayrıca indirme gerekmez.

**Kendi bilgisayarınızda:** `pip install -r week11/requirements.txt`, sonra notebook'u **repo kökünden** çalıştırın. Notebook şekilleri `week11/results/` yoluna yazar (klasör ilk hücrede oluşturulur). Notebook `week11/` klasörünün içinden çalıştırılırsa çıktılar `week11/week11/results/` altına düşer.

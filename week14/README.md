# Hafta 14 — Nesne Sınıflandırma (Caltech-101)

Caltech-101'den 5 sınıf (**airplanes, Motorbikes, watch, bonsai, butterfly**): renk histogramı, LBP ve HoG öznitelikleri; kendi k-NN sınıflandırıcısı ile `cv::ml::KNearest`, `cv::ml::SVM` (doğrusal ve RBF, `trainAuto`) ve `cv::ml::RTrees` karşılaştırması.

## Dosyalar

| Dosya | İçerik |
| --- | --- |
| [week14.ipynb](week14.ipynb) · [Colab](https://colab.research.google.com/github/iliyadindar/DEEP/blob/main/week14/week14.ipynb) | Bütün görevler; Colab'da çalıştırıldı, çıktılarıyla kaydedildi |

## Görevler

| Görev | Notebook bölümü | Yapılan işlem |
| --- | --- | --- |
| 1 | §1 | Sınıf başına en fazla 100 resim, sınıf oranları korunarak %70 eğitim / %30 test (344 / 147), `SEED = 42`; eğitim ve test kümelerinin kesişmediği `assert` ile kontrol edilir |
| 2 | §2 | Her resim 128×128; HSV renk histogramı (512), 4×4 hücreli uniform LBP (160), HoG (8100); her biri L2 normalize edilip uç uca eklenir (8772). `float32` (CV_32F) öznitelik matrisi ve `int32` (CV_32S) etiket vektörü |
| 3 | §3 | Kendi k-NN'i (Öklid uzaklığı, çoğunluk oyu, eşitlikte en yakın komşu) ve `cv2.ml.KNearest`, k = 1, 3, 5 |
| 4 | §4 | `SVM` doğrusal ve RBF (`trainAuto`, 5 katlı çapraz doğrulama), `RTrees` (200 ağaç); modeller `models/` altına kaydedilip testte dosyadan yüklenir |
| 5 | §5–6 | Doğruluk ve karışıklık matrisleri, en iyi modelle yalnız renk / yalnız LBP / yalnız HoG / hepsi tablosu, yanlış sınıflandırılan 11 resim ve olası nedenleri |

## Sonuçlar (test kümesi, 147 resim)

| Model | Doğruluk |
| --- | --- |
| RTrees (200 ağaç) | 0,925 |
| SVM – RBF | 0,912 |
| SVM – doğrusal | 0,912 |
| Kendi k-NN, k = 1 / 3 / 5 | 0,660 / 0,687 / 0,673 |
| `cv::ml::KNearest`, k = 1 / 3 / 5 | 0,660 / 0,633 / 0,646 |

En iyi model (RTrees) ile öznitelik karşılaştırması: yalnız renk 0,694, yalnız LBP 0,741, yalnız HoG 0,932, hepsi 0,925.

## Çalıştırma

Notebook Colab için yazıldı. İlk hücre `cv2.HOGDescriptor` ve `cv2.ml`'in bulunduğu OpenCV 4.x'i kontrol eder, yoksa `opencv-contrib-python` 4.x kurup oturumu yeniden başlatır (sonra *Tümünü çalıştır* bir kez daha). Veri kümesi, aynı resimleri içeren Hugging Face kopyasından (`flwrlabs/caltech101`) `datasets` paketiyle indirilir; yalnızca bu 5 sınıf `101_ObjectCategories/` altına yazılır. Ayrıca `scikit-image` ve `pandas` gerekir.

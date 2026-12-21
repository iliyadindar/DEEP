# Hafta 14 — Nesne Sınıflandırma (Caltech-101)

Caltech-101'den 5 sınıf (**airplanes, Motorbikes, watch, bonsai, butterfly**): renk histogramı, LBP ve HoG öznitelikleri; kendi k-NN sınıflandırıcısı ile `cv::ml::KNearest`, `cv::ml::SVM` (doğrusal ve RBF, `trainAuto`) ve `cv::ml::RTrees` karşılaştırması.

## Dosyalar

| Dosya | İçerik |
| --- | --- |
| [week14.ipynb](week14.ipynb) · [Colab](https://colab.research.google.com/github/iliyadindar/DEEP/blob/main/week14/week14.ipynb) | Bütün görevler; baştan sona çalıştırılıp çıktılarıyla kaydedildi |

## Görevler

| Görev | Notebook bölümü | Yapılan işlem |
| --- | --- | --- |
| 1 | §1 | Sınıf başına en fazla 100 resim, sınıf oranları korunarak %70 eğitim / %30 test (344 / 147), `SEED = 42`; eğitim ve test kümelerinin kesişmediği `assert` ile kontrol edilir |
| 2 | §2 | Her resim 128×128; HSV renk histogramı (512), 4×4 hücreli uniform LBP (160), HoG (8100); her biri L2 normalize edilip uç uca eklenir (8772). `float32` (CV_32F) öznitelik matrisi ve `int32` (CV_32S) etiket vektörü |
| 3 | §3 | Kendi k-NN'i (çoğunluk oyu, eşitlikte en yakın komşu), uzaklık olarak Hafta 13'teki yakınlık ölçütü: renk ve LBP için 1 − Bhattacharyya, HoG için kosinüs, ortalama S, D = 1 − S. `cv2.ml.KNearest` ile k = 1, 3, 5 karşılaştırması; aynı ölçüyle kıyas için kendi k-NN'i Öklid ile de çalıştırılır |
| 4 | §4 | `SVM` doğrusal ve RBF (`trainAuto`, 5 katlı çapraz doğrulama), `RTrees` (200 ağaç); modeller `models/` altına kaydedilip testte dosyadan yüklenir |
| 5 | §5–6 | Doğruluk ve karışıklık matrisleri, en iyi modelle yalnız renk / yalnız LBP / yalnız HoG / hepsi tablosu, sınıf bazında TP/FP/TN/FN, kesinlik, duyarlılık, F1; yanlış sınıflandırılan 10 resim ve olası nedenleri |

## Sonuçlar (test kümesi, 147 resim)

| Model | Doğruluk |
| --- | --- |
| SVM – doğrusal (C = 2,5) | 0,952 |
| SVM – RBF (C = 12,5, γ = 0,03375) | 0,952 |
| RTrees (200 ağaç) | 0,905 |
| Kendi k-NN, Hafta 13 ölçütü, k = 1 / 3 / 5 | 0,782 / 0,803 / 0,782 |
| Kendi k-NN, Öklid, k = 1 / 3 / 5 | 0,694 / 0,694 / 0,714 |
| `cv::ml::KNearest` (Öklid), k = 1 / 3 / 5 | 0,694 / 0,680 / 0,728 |

Öklid ile çalışan kendi k-NN'i, k = 1'de `KNearest` ile birebir aynı tahminleri verir. Hafta 13 ölçütü k-NN doğruluğunu yaklaşık 7–11 puan artırır.

En iyi model (doğrusal SVM) ile öznitelik karşılaştırması: yalnız renk 0,517, yalnız LBP 0,844, yalnız HoG 0,932, hepsi 0,952.

## Çalıştırma

Notebook Colab için yazıldı. İlk hücre `cv2.HOGDescriptor` ve `cv2.ml`'in bulunduğu OpenCV 4.x'i kontrol eder, yoksa `opencv-contrib-python` 4.x kurup oturumu yeniden başlatır (sonra *Tümünü çalıştır* bir kez daha). `101_ObjectCategories/` klasörü varsa veri indirilmez. Yoksa aynı resimleri içeren Hugging Face kopyası (`flwrlabs/caltech101`) `datasets` paketiyle indirilir ve yalnızca bu 5 sınıf `101_ObjectCategories/` altına yazılır. Kayıtlı çıktılar resmi `caltech-101.zip` arşivinden çıkarılan resimlerle alındı; Hugging Face kopyasında dosya sırası farklı olabildiği için Colab'da sayılar biraz değişebilir. Ayrıca `scikit-image` ve `pandas` gerekir.

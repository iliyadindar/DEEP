# Digital Image Processing — Week 13: Feature Vectors (Öznitelik Vektörü Oluşturma)

**Group members: Nmertgules and Iliya**

ROI'lerden renk histogramı, LBP histogramı, HoG ve diğer özniteliklerle (renk momentleri, GLCM doku ölçüleri, kenar ölçüleri) öznitelik vektörleri oluşturma; iki öznitelik vektörü arasındaki yakınlık ölçülerinin yazılması ve gerçeklenmesi. Bütün öznitelikler ve ölçüler NumPy ile kendimiz yazıldı; notebook yalnızca NumPy ve Pillow ile çalışır (OpenCV veya scikit-image gerekmez).

![ROI'ler ve 1. görüntüdeki gerçek karşılıkları](results/roiler.png)

## Dosyalar

| Dosya | İçerik |
| --- | --- |
| [week13.ipynb](week13.ipynb) · [Colab](https://colab.research.google.com/github/iliyadindar/DEEP/blob/main/week13/week13.ipynb) | Bütün görevler; açıklamalar Türkçe, çıktılarıyla kaydedildi |
| [week13.py](week13.py) | Notebook'un birebir aynısı (`# %%` hücre biçimi), `python week13.py` ile baştan sona çalışır |
| [assets/](assets/) | Hafta 10'daki Middlebury Tsukuba çiftinin 1. ve 3. görüntüsü ve 3. görüntünün gerçek fark haritası |
| [results/](results/) | Kaydedilen şekiller, ROI öznitelik vektörleri (`.npz`) ve eşleşme sonuçları (`.json`) |
| [requirements.txt](requirements.txt) | Gerekli Python paketleri |

**Neden stereo çifti?** Aynı sahne iki kameradan çekildiği için, 3. görüntüden alınan bir ROI'nin 1. görüntüdeki gerçek karşılığı fark haritasından bilinir. Böylece yakınlık ölçüleri "doğru eşi en yakın buluyor mu?" sorusuyla sayısal olarak sınanabilir.

## Görevler

| Görev | Yapılan işlem |
| --- | --- |
| 1 | ROI'nin ortak (3B) renk histogramı, L1 normalize öznitelik vektörü: RGB 4 × 4 × 4 = 64 boyut ve HSV 8 × 3 × 3 = 72 boyut (kendi RGB→HSV dönüşümümüzle); her kutu kendi rengiyle çizildi |
| 2 | Uniform LBP (8 komşu, 58 uniform kod + 1 ortak kutu = 59 boyut); HoG (64 × 64, 8 × 8 hücre, 9 yön, oy paylaştırma, 2 × 2 blok L2-Hys = 1764 boyut); diğer öznitelikler (RGB renk momentleri 9, GLCM kontrast/homojenlik/enerji/korelasyon/entropi 5, kenar ölçüleri 2 = 16 boyut); hepsinin birleşik vektörü (1911 boyut) |
| 3 | Öklid, kosinüs, histogram kesişimi, ki-kare ve Bhattacharyya ölçülerinin gerçeklenmesi; bizim ölçümüz $S$: her grup kendi uygun ölçüsüyle [0, 1] benzerliğe çevrilip ağırlıklı ortalaması alınır (renk ve LBP için 1 − Bhattacharyya, HoG için kosinüs, diğer öznitelikler için z-ölçekli Öklid'in üsteli). Ölçüler 7 adlandırılmış ve 40 ızgara ROI'sinde doğru eşi bulma oranıyla, parlaklık, gürültü ve döndürme altında sınandı |

## Sonuçlar

**Doğru eşleşme oranı, 40 ROI (her biri 40 aday arasından), bozulma yok:**

| Vektör | Öklid | Kosinüs | Kesişim | Ki-kare | Bhattacharyya |
| --- | --- | --- | --- | --- | --- |
| Renk RGB | 87,5 % | 90,0 % | 92,5 % | 95,0 % | 92,5 % |
| Renk HSV | 100 % | 97,5 % | 100 % | 95,0 % | 95,0 % |
| LBP | 97,5 % | 97,5 % | 97,5 % | 97,5 % | 97,5 % |
| HoG | 100 % | 100 % | – | – | – |
| Diğer (16) | 75,0 % | 80,0 % | – | – | – |
| Birleşik (1911) | 100 % | 100 % | – | – | – |
| **Bizim ölçüm $S$** | **100 %** | | | | |

**Dayanıklılık (1. görüntü bozulduğunda doğru eşleşme oranı):**

| Bozulma | Renk | LBP | HoG | Diğer | $S$ eşit ağırlık | $S$, HoG × 3 |
| --- | --- | --- | --- | --- | --- | --- |
| Yok | 95,0 % | 97,5 % | 100 % | 82,5 % | 100 % | 100 % |
| Parlaklık × 1,3 | 80,0 % | 85,0 % | 100 % | 35,0 % | 95,0 % | 100 % |
| Parlaklık × 0,7 | 70,0 % | 97,5 % | 100 % | 27,5 % | 95,0 % | 100 % |
| Gürültü σ = 15 | 42,5 % | 25,0 % | 95,0 % | 22,5 % | 92,5 % | 100 % |
| × 0,7 + gürültü | 10,0 % | 12,5 % | 90,0 % | 27,5 % | 72,5 % | 95,0 % |
| ROI 90° döndürülmüş | 95,0 % | 0 % | 2,5 % | 82,5 % | 85,0 % | 75,0 % |

Hiçbir öznitelik her koşulda en iyi değil: HoG parlaklık ve gürültüye en dayanıklı, ama döndürmede çöküyor; renk histogramı ve "diğer" vektör döndürmeden etkilenmiyor ama parlaklığa duyarlı. Grupları kendi ölçüleriyle karşılaştırıp ağırlıklandıran $S$, ağırlıklar uygulamaya göre seçilerek tek gruptan daha iyi sonuç verebiliyor.

## Çalıştırma

```bash
pip install -r requirements.txt
cd week13
python week13.py        # veya week13.ipynb'yi Jupyter/VS Code/Colab'da baştan sona çalıştırın
```

Colab'da açılırsa notebook gerekli üç görüntüyü GitHub'dan kendisi indirir. Çalışma süresi birkaç saniyedir.

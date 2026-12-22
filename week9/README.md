# Hafta 9 — Renkli Görüntüler ve Renk Uzayları

**Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu hafta Aralık 2026'da, Dr. Ulaş Vural'ın isteği üzerine yapay zekâ (Claude) desteğiyle baştan yeniden yazılmıştır. Önceki grup sürümü (Nmertgules ve Iliya) git geçmişinde duruyor: `git show 8c34cdb:week9/renk_uzaylari_odev.ipynb`.

Renk uzaylarının karşılaştırması; BMP boyutları; 8K görüntüde piksel işlemi ve süre ölçümü; HSV, HSI (kendi formülüm), YUV (kendi BT.601 matrisim) ve Lab dönüşümleri; RGB, YCbCr ve HSV ile ten tespiti; web kamerasında hareket tabanlı ROI içinde ten tespiti; renk uzayları + Hough ile kırmızı çemberli trafik işareti tespiti.

![Ten tespiti](results/5_ten_tespiti.png)

## Dosyalar

| Dosya | İçerik |
| --- | --- |
| [renk_uzaylari.ipynb](renk_uzaylari.ipynb) | Bütün maddeler; açıklamalar Türkçe, çıktılarıyla kaydedildi |
| [renk_uzaylari.py](renk_uzaylari.py) | Notebook'un birebir aynı kodu, düz Python (percent formatı) |
| [renk_uzaylari.html](renk_uzaylari.html) | Notebook'un HTML çıktısı |
| [webcam_hareket_ten.py](webcam_hareket_ten.py) | Haftalık görev 1'in gerçek zamanlı programı (notebook tarafından yazılır ve içe aktarılır) |
| [assets/](assets/) | `astronaut.png`, `coffee.png` (week2'deki kamu malı / CC0 görsellerin kopyası; [assets/README.md](assets/README.md)) |
| [results/](results/) | Şekiller, sanal kamera çıktısı (`h1_sanal_kamera.gif`) ve bütün ölçümler (`olcumler.json`) |

BMP çıktıları (renkli/gri 1000 × 1000, iki adet 8K, dört renk uzayı, ten maskeleri; toplam ~210 MB) notebook çalışınca `calisma/` klasörüne yazılır ve boyutları yüzünden git'e eklenmez.

## Ödev maddeleri

| Madde | Ne yapıldı |
| --- | --- |
| 1 | RGB, gri, HSV/HSL, HSI, YUV/YCbCr, CIE Lab: kanallar, avantaj, dezavantaj ve tercih edildiği problemler (tablo) ve kısa seçim rehberi |
| 2 | 1000 × 1000 renkli BMP oluşturulup OpenCV ile açıldı ve gösterildi; gri seviyeye çevrilip BMP kaydedildi; BMP başlığı okunarak disk boyutu çözünürlük ve kanal sayısıyla açıklandı (3 000 054 / 1 001 078 bayt, oran 2,997; gri BMP'deki 1024 baytlık palet) |
| 3 | 8K (7680 × 4320) 3 kanallı BMP oluşturuldu, OpenCV ile açıldı, her piksel 2'ye bölündü, kaydedildi. Yalnızca düzenleme süresi `perf_counter_ns` ile 20 tekrar: NumPy `// 2` ~18 ms, `>> 1` ~42 ms, `cv2.divide` ~110 ms (yuvarlar; süresi OpenCV sürümüne ve makineye çok bağlı); saf Python döngüsü ~10 s (1/40'ında ölçülüp ölçeklendi) |
| 4 | Renkli BMP'den HSV (OpenCV), HSI (kendi formülüm), YUV (kendi BT.601 matrisim, OpenCV ile en fazla 1 seviye fark) ve Lab (OpenCV); dördü de BMP olarak kaydedildi, kanallar ayrı ayrı gösterildi |
| 5 | RGB (normalize kromatiklik kuralı), YCbCr ve HSV ile ten tespiti; ten dışı tam kırmızı. Astronot yüzünün bulunan oranı ve tensiz kahve fotoğrafındaki yanlış pozitif oranıyla karşılaştırma |
| Haftalık 1 | Çift fark (iki ardışık farkın kesişimi) ile hareket, "yeterince hareket" eşiği, bağlantılı bileşenlerden ROI, yalnızca ROI içinde YCbCr ten tespiti. Kamera yerine sanal kamera kaydı (hareketsiz kahve sahnesi önünde hareket eden yüz) |
| Haftalık 2 | Kırmızı maske (RGB, HSV, Lab, YCrCb) + `HoughCircles` + çevre desteği ve yuvarlaklık doğrulaması (STOP sekizgeni ve üçgenler elenir); renksiz Hough ile karşılaştırma; ışık koşullarına göre duyarlılık. Kaggle'ın gerçek fotoğrafları için eğik işaretleri daireye çeviren elips normalleştirmesi |

## Sonuçlar

**Ten tespiti** (yüz elipsinin bulunan oranı / tensiz kahve fotoğrafında ten sayılan oran): RGB %94,9 / %36,9, YCbCr %98,5 / %59,7, HSV %87,8 / %26,8. YCbCr en az kaçırıyor, HSV en az yanlış alarm veriyor.

**Hareket tabanlı ROI:** 60 karelik kayıtta yüz 44 karede görünüyor; ROI beklenen 42 karenin hepsinde bulundu, kimse yokken hiç ROI oluşmadı. Hareketsiz kahve sahnesinin %58'i ten kuralına uyuyor ama ROI dışında kaldığı için hiçbiri boyanmıyor. ROI ortalama karenin %6,5'i; ten maskesi ROI'de bütün kareye göre ~8 kat hızlı.

**Kırmızı çemberli işaretler, sentetik set** (kendi ürettiğim 24 pozitif / 24 negatif test görüntüsü):

| Uzay | Doğruluk | Kesinlik | Duyarlılık | F1 |
| --- | --- | --- | --- | --- |
| Gri (renksiz Hough) | 0,562 | 0,541 | 0,833 | 0,656 |
| RGB | 0,896 | 1,000 | 0,792 | 0,884 |
| HSV | 1,000 | 1,000 | 1,000 | 1,000 |
| Lab | 1,000 | 1,000 | 1,000 | 1,000 |
| YCrCb | 1,000 | 1,000 | 1,000 | 1,000 |

RGB'nin kaçırdıkları karanlık görüntülerdeki işaretler (`R > 100` eşiği). Test seti sentetik ve temiz olduğu için bu skorlar iyimser.

**Kırmızı çemberli işaretler, gerçek fotoğraflar** (Kaggle, `tabishalam0/traffic-signs-dataset-germany-uk-usa`; 47 pozitif / 88 negatif test fotoğrafı):

| Dedektör | Bulunan | Yanlış alarm | Kesinlik | Duyarlılık | F1 |
| --- | --- | --- | --- | --- | --- |
| Daire arayan (sentetik setteki), HSV | 12 / 47 | 0 / 88 | 1,000 | 0,255 | 0,407 |
| Elips normalleştirmeli, HSV | 38 / 47 | 1 / 88 | 0,974 | 0,809 | 0,884 |
| Elips normalleştirmeli, RGB | 38 / 47 | 1 / 88 | 0,974 | 0,809 | 0,884 |
| Elips normalleştirmeli, Lab | 37 / 47 | 1 / 88 | 0,974 | 0,787 | 0,871 |
| Elips normalleştirmeli, YCrCb | 36 / 47 | 1 / 88 | 0,973 | 0,766 | 0,857 |

Fotoğraflarda işaretler eğik ya da ezik, yani elips; daire arayan dedektör bu yüzden çoğunu kaçırıyor. Klasör adları güvenilir etiket olmadığı için (etiketlenen 228 görüntünün 25'inde yanlış) 240 görüntü tek tek bakılarak, Claude yardımıyla etiketlendi: [assets/kaggle_etiketler.csv](assets/kaggle_etiketler.csv). Eşikler ayrı 93 "ayar" fotoğrafında seçildi, tablo hiç ayar yapılmayan test fotoğraflarından. Tek yanlış alarm bir trafik ışığının kırmızı lambası.

![Haftalık görev 2, gerçek fotoğraflar](results/h2_kaggle_elips.png)

![Haftalık görev 2, HSV](results/h2_kendi_set_hsv.png)

## Çalıştırma

```
pip install -r requirements.txt
python renk_uzaylari.py
```

ya da notebook'u Jupyter'de ya da Colab'da (repo klonlanmış olarak) açıp *Tümünü çalıştır*. Notebook `week9` klasöründen ya da repo kökünden çalışır; ~1 dakika sürer, ~210 MB BMP yazar ve Kaggle veri kümesini (~25 MB) indirir. Gerçek kamerayla: `python webcam_hareket_ten.py` (çıkış `q`), video dosyasıyla: `python webcam_hareket_ten.py video.mp4`. Kaydedilen çıktılar Windows üzerinde Python 3.14, NumPy 2.3, OpenCV 4.13 ile üretildi; süreler makineye göre değişir.

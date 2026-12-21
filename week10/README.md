# Hafta 10 — Stereo Eşleştirme

**Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu hafta Aralık 2026'da, Dr. Ulaş Vural'ın isteği üzerine yapay zekâ (Claude) desteğiyle baştan yeniden yazılmıştır. Önceki grup sürümü (Nmertgules ve Iliya) git geçmişinde duruyor: `git show a611e04:week10/stereo_odev.ipynb`.

Middlebury 2001 **Tsukuba** sahnesinin 1. ve 3. görüntüsü (`scene1.row3.col1`, `scene1.row3.col3`) ile fark haritası: OpenCV StereoBM/StereoSGBM, NumPy ile yazdığım blok eşleştirici, aynı imzalı SAD/SSD/ZNCC fonksiyonları, 8 yollu Semi-Global Matching ve kenar tabanlı seyrek stereo.

![Kendi SGM'im: P1 × P2 taraması](results/04_sgm_yumusaklik.png)

## Dosyalar

| Dosya | İçerik |
| --- | --- |
| [stereo_eslestirme.ipynb](stereo_eslestirme.ipynb) | Bütün maddeler; açıklamalar Türkçe, çıktılarıyla kaydedildi |
| [stereo_eslestirme.py](stereo_eslestirme.py) | Notebook'un birebir aynı kodu, düz Python (percent formatı, `python stereo_eslestirme.py` ile baştan sona çalışır) |
| [stereo_eslestirme.html](stereo_eslestirme.html) | Notebook'un HTML çıktısı |
| [assets/](assets/) | `tsukuba.zip` içinden col1, col3 ve col3 için gerçek fark haritası (PNG) |
| [results/](results/) | Şekiller (`00`–`05`) ve bütün ölçümler (`olcumler.json`) |

## Ödev maddeleri

| Madde | Bölüm | Ne yapıldı |
| --- | --- | --- |
| 1 | §1 | `StereoBM` (blok 15) ve `StereoSGBM` (blok 5, 3-way) ile col3 referanslı harita (görüntüler aynalanarak verilir). Renklerin anlamı; haritanın neden tek başına metrik derinlik vermediği (`Z = f·B/d`, kalibrasyon gerekir, uzak nesnelerde hata büyür) |
| 2 | §2 | StereoBM'siz blok eşleştirici: `sliding_window_view` ile bütün pencereler, her `d` için maliyet hacmi, `argmin` + parabolle alt-piksel, isteğe bağlı teklik testi. Pencere 5 / 9 / 15. Küçük bir bölgede iç içe döngülü sürümle karşılaştırma: 0 farklı piksel |
| 3 | §3 | `sad(a, b)`, `ssd(a, b)`, `zncc(a, b)`: aynı imzalı fonksiyonlar `blok_eslestir(..., benzerlik=...)`'ye parametre olarak verilir (C++'taki fonksiyon işaretçisinin karşılığı). Normal çiftte ve col1 pozlaması değiştirilmiş (`0,6·I + 50`) çiftte test; avantaj/dezavantaj tablosu |
| 4 | §4 | SGM'i (ödevde "SGBC") kendim yazdım: 5×5 census + Hamming veri maliyeti, 8 doğrultuda dinamik programlama, P1/P2 cezaları, alt-piksel ve sol–sağ tutarlılık. Yumuşaklık parametresinin görevi, 7 × 8'lik P1 × P2 taraması ve dört uç ayarın görüntüsüyle açıklandı |
| Ev ödevi | §5 | Canny kenarlarında (ve ayrıca dikeye yakın kenarlarda) seyrek eşleştirme, aynı `sad` fonksiyonuyla; yoğun BM ve SGM ile hız ve aynı piksellerde doğruluk karşılaştırması |

**Referans görüntü:** gerçek fark haritası col3 için verildiğinden bütün haritalar col3 koordinatlarında. col1–col3 arasında iki kamera adımı olduğu için gerçek fark `truedisp / 16 × 2` = 10–28 px.

**Ölçüt:** kötü % = gerçek farkı bilinen piksellerden hatası 2 px'den büyük olanların **veya değer verilmeyenlerin** oranı; RMSE yalnızca değer verilen piksellerde.

## Sonuçlar

| Yöntem | Kötü % | RMSE (px) | Kapsama % | Süre |
| --- | --- | --- | --- | --- |
| OpenCV StereoBM (blok 15) | 23,5 | 2,35 | 81,8 | ~5 ms |
| OpenCV StereoSGBM (blok 5) | 11,8 | 2,45 | 92,6 | ~4 ms |
| Kendi BM, SAD 5×5 / 9×9 / 15×15 | 22,9 / 17,2 / 15,0 | 4,36 / 3,90 / 3,67 | 100 | ~0,6 / 1,7 / 3,9 s |
| Kendi BM, SSD 9×9 | 18,9 | 4,08 | 100 | ~1,7 s |
| Kendi BM, ZNCC 9×9 | 18,6 | 4,35 | 100 | ~5,1 s |
| **Kendi SGM, census, 8 yol, P1 = 16, P2 = 64** | **7,7** | 3,02 | 100 | ~0,7 s |
| Kendi SGM + sol–sağ tutarlılık | 10,9 | 2,31 | 93,4 | ~1,5 s |

Süreler 4 çekirdekli bir Linux bulut makinesinde, Python 3.13, NumPy 2.5, OpenCV 5.1 ile ölçüldü; makineye göre değişir. Doğruluk sayıları rastgelelik içermez, her çalıştırmada aynıdır.

**SAD / SSD / ZNCC:** aynı pozlamada üçü yakın (%17,2 / %18,9 / %18,6). col1'in pozlaması `0,6·I + 50` yapılınca SAD %68,1'e, SSD %62,2'ye çıkıyor; ZNCC %18,6'da kalıyor, çünkü doğrusal parlaklık/kontrast değişimine karşı değişmez. Bedeli yaklaşık 3 kat süre.

**Yumuşaklık:** ceza yokken SGM %50,8 hata verir (tek piksellik census). En iyi bölge P1 ≈ 8–32, P2 ≈ 32–96 (~%7,4–8). P2 = 640'ta ince yapılar kaybolur, hata %17–19'a çıkar.

**Seyrek stereo:** Canny pikselleri görüntünün %10,1'i, dikeye yakın olanlar %5,1'i. Kenar bulma dahil ~80 ms / ~40 ms; aynı 9×9 SAD ile bütün görüntü ~1,7 s. Aynı piksellerde kötü %: seyrek 23,3 (teklik testiyle %12'si boş, RMSE 3,09), yoğun BM 18,3 (RMSE 3,73), SGM 9,7. Dikeye yakın kenarlarda seyrek 16,0, yoğun BM 12,8, SGM 8,7. Bedel kapsama: seyrek harita piksellerin yalnızca ~%9'unda değer veriyor.

![Seyrek stereo](results/05_seyrek_stereo.png)

## Çalıştırma

```
pip install -r requirements.txt
python stereo_eslestirme.py         # şekiller ve olcumler.json results/ altına yazılır
```

ya da notebook'u Jupyter'de ya da Colab'da açıp *Tümünü çalıştır*. Notebook `week10` klasöründen ya da repo kökünden çalışır; `assets/` içinde görüntüler yoksa `tsukuba.zip`'i Middlebury'den indirir. Tamamı ~1,5 dakika sürer (çoğu ZNCC ve P1 × P2 taraması).

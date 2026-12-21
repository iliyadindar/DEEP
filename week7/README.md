# Hafta 7 — Fourier Dönüşümü (DFT / FFT)

**Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu hafta Aralık 2026'da, Dr. Ulaş Vural'ın isteği üzerine yapay zekâ (Claude) desteğiyle baştan yeniden yazılmıştır. Önceki grup sürümü (Nmertgules ve Iliya) git geçmişinde duruyor: `git show 61fcd22:week7/fft_odev.ipynb`. [OBJECTION.md](OBJECTION.md) o ilk teslim hakkındaki itirazdır ve değiştirilmedi.

Sinüs üretme, gürültü ekleme ve temizleme; kendi yazdığım DFT ve radix-2 FFT ile 1B ve 2B frekans analizi; eşik tabanlı frekans filtresi; resimde gürültü, ters dönüşüm ve yakınlık ölçütleri; zone plate üzerinde Butterworth LPF / HPF / BPF / BRF.

![Madde 10 — zone plate üzerinde dört filtre](results/m10_filtreler.png)

## Dosyalar

| Dosya | İçerik |
| --- | --- |
| [fourier_donusumu.ipynb](fourier_donusumu.ipynb) | Bütün maddeler; açıklamalar Türkçe, çıktılarıyla kaydedildi |
| [fourier_donusumu.py](fourier_donusumu.py) | Notebook'un birebir aynı kodu, düz Python (percent formatı, `python fourier_donusumu.py` ile baştan sona çalışır) |
| [fourier_donusumu.html](fourier_donusumu.html) | Notebook'un HTML çıktısı |
| [assets/](assets/) | `zone_plate.png` (Madde 10) ve `astronaut_gri_256.png` (Madde 7–9); kaynaklar [assets/README.md](assets/README.md) |
| [results/](results/) | Her maddenin şekli (`m1_` … `m10_`) ve bütün sayılar (`olcumler.json`) |

## Ödev maddeleri

| Madde | Ne yapıldı |
| --- | --- |
| 1 | `sinus_doldur(vektor, genlik, faz, frekans=None, periyot=None, fs)`: dışarıdan verilen vektörü yerinde doldurur, uzunluk 2'nin kuvveti değilse hata verir; frekans ya da periyotla çalışır. Vektör (stem) ve sinüs dalgası çizildi |
| 2 | `gurultu_ekle(vektor, oran)`: vektörün genliğini (`max\|x\|`) ölçer, `σ = oran · genlik` Gauss gürültüsü ekler; oran ∈ [0, 1] denetlenir; 0 / 0,1 / 0,5 / 1 karşılaştırması |
| 3 | Gauss ve medyan filtreleri kendi yazdığım fonksiyonlarla (SciPy ile 0 fark); σ ve pencere taraması, RMSE ile yorum |
| 4 | `dft` (tanımdan, O(N²)) ve `fft` (iteratif radix-2 Cooley–Tukey); `np.fft` ile 1e-11 fark; harmonik vektörü genlik ölçeğinde; gürültüsüz / gürültülü yorum; hız karşılaştırması |
| 5 | 50 Hz / A = 12 ve 30 Hz / A = 5, ikisine de 0,2 oranında gürültü; ayrı ayrı ve toplamın DFT analizi |
| 6 | Eşik altındaki harmonikleri silip ters FFT ile yeniden üretim (otomatik eşik = gürültü tabanının 4 katı); üç sinyalde RMSE, eşik taraması |
| 7 | `dft2`: satır ve sütunlara kendi FFT'im; `harmonik_matris(resim)` kaydırılmış genliği döndürür; `np.fft.fft2` ile 2e-12 fark |
| 8 | `gauss_gurultusu(resim, sigma)` ve `tuz_biber(resim, oran, tuz_payi)`; harmonik matrisler, log oran haritası ve radyal ortalama genlik ile orijinalle karşılaştırma |
| 9 | Ters 2B DFT (doğrudan ve alçak geçiren maskeyle); ZMNCC; MSE, PSNR, MAE, SSIM; yakınlık ölçütlerinin avantaj / dezavantaj raporu ve parlaklık değişimi deneyi |
| 10 | Butterworth (n = 2) LPF, HPF, BPF, BRF; temiz, Gauss ve tuz-biber girdiler; gürültü RMS, kenar oranı, ortalama parlaklık; ideal maskenin çınlamasıyla karşılaştırma; yorum |

## Bazı sonuçlar

Rastgelelik tek bir sabit tohumlu üreteçten (`np.random.default_rng(2026)`) geldiği için sayılar her çalıştırmada aynıdır.

* **Madde 3:** gürültülü sinyal RMSE 1,27 → Gauss σ = 4 ile 0,38, medyan w = 15 ile 0,49.
* **Madde 4:** temiz sinyalde 6 Hz'de genlik 4,000, gürültülüde 3,995 ve ~0,09'luk düz gürültü tabanı. Kendi FFT'im N = 2048'de kendi DFT'imden ~250 kat hızlı.
* **Madde 6:** toplam sinyalde yalnızca 30 ve 50 Hz bileşenleri kalıyor; RMSE 2,74 → 0,40.
* **Madde 9:** Gauss gürültüsünde doğrudan ters DFT ZMNCC 0,967, alçak geçiren maskeyle 0,983; tuz-biberde 0,924 → 0,979, medyan 3×3 ile 0,993. `0,7·I + 0,25` yapılan resimde ZMNCC 1,000 kalırken PSNR 16,8 dB'e düşüyor.
* **Madde 10:** LPF gürültü RMS'yi 0,130'dan 0,033'e indiriyor ama kenar oranını 0,36'ya düşürüyor; HPF ve BRF gürültüyü neredeyse olduğu gibi geçiriyor; HPF ve BPF'de ortalama parlaklık 0. İdeal LPF'in çıktısı 1,26'ya taşarken (çınlama) Butterworth 1,003'te kalıyor.

## Çalıştırma

```
pip install -r requirements.txt
python fourier_donusumu.py          # şekiller ve olcumler.json results/ altına yazılır
```

ya da notebook'u Jupyter'de ya da Colab'da (repo klonlanmış olarak) açıp *Tümünü çalıştır*. Notebook `week7` klasöründen ya da repo kökünden çalışır. Tamamı ~30 saniye sürer. Kaydedilen çıktılar Linux üzerinde Python 3.13, NumPy 2.5, SciPy 1.18, OpenCV 5.1 ve Matplotlib 3.11 ile üretildi.

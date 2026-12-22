# %% [markdown]
# # Hafta 9 — Renkli Görüntüler ve Renk Uzayları
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu hafta Aralık 2026'da, Dr. Ulaş Vural'ın
# isteği üzerine yapay zekâ (Claude) desteğiyle baştan yeniden yazılmıştır. Önceki grup sürümü git geçmişinde duruyor.
#
# | Bölüm | Ödev maddesi |
# | --- | --- |
# | 1 | Yaygın renk uzayları: avantaj, dezavantaj, hangi problemde hangisi |
# | 2 | 1000 × 1000 renkli BMP: aç, göster, griye çevir, BMP kaydet; disk boyutunu çözünürlük ve kanal sayısıyla kıyasla |
# | 3 | 8K 3 kanallı BMP oluştur, OpenCV ile aç, her pikseli 2'ye böl, kaydet; yalnızca düzenleme süresini hassas ölç |
# | 4 | RGB BMP'yi HSV, HSI, YUV ve CIE Lab'a çevirip BMP olarak kaydet |
# | 5 | RGB'de ten tespiti (ten dışı tam kırmızı); daha uygun uzaylarda (YCbCr ve HSV) aynısı |
# | H1 | Haftalık görev 1: web kamerası, ardışık çerçevelerde hareketli bölge, yalnızca ROI içinde ten tespiti |
# | H2 | Haftalık görev 2: kırmızı çemberli trafik işaretlerini renk uzayları + Hough ile tespit eden sistem |
#
# Büyük BMP dosyaları `calisma/` klasörüne yazılır (git'e eklenmez); şekiller ve ölçümler `results/` altındadır.

# %%
from pathlib import Path
import json
import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np

KLASOR = Path('.') if Path.cwd().name == 'week9' else Path('week9')
if not KLASOR.is_dir():
    KLASOR = Path('.')
VARLIK = KLASOR / 'assets'
CIKTI = KLASOR / 'results'
CALISMA = KLASOR / 'calisma'
CIKTI.mkdir(exist_ok=True)
CALISMA.mkdir(exist_ok=True)
plt.rcParams.update({'figure.dpi': 80, 'axes.titlesize': 10})
olcumler = {}


def rgb_goster(eksen, bgr, baslik):
    eksen.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    eksen.set_title(baslik)
    eksen.axis('off')


def kaydet(ad):
    plt.savefig(CIKTI / ad, dpi=80, bbox_inches='tight')

# %% [markdown]
# ## 1. Renk uzayları
#
# Bir renk uzayı, bir pikselin rengini hangi eksenlerle ve hangi sayılarla anlattığımızdır. Seçim, problemin hangi
# bilgiye ihtiyaç duyduğuna göre yapılır: parlaklık mı, renk tonu mu, algısal renk farkı mı, yoksa sadece hız mı?
#
# | Uzay | Kanallar | Avantajları | Dezavantajları | Tercih edildiği problemler |
# | --- | --- | --- | --- | --- |
# | **RGB** (OpenCV'de BGR) | Kırmızı, yeşil, mavi; toplamsal karışım | Kamera sensörü ve ekran doğrudan bu uzayda çalışır, dönüşüm maliyeti yok; anlaması kolay | Parlaklık ve renk üç kanala dağılmış: gölge veya ışık değişince üç değer birlikte değişir; kanallar birbiriyle güçlü korelasyonlu; Öklid uzaklığı algısal farkla uyuşmaz | Görüntüyü okuma, saklama, gösterme; derin ağların girdisi; sabit ışıkta basit renk eşikleme |
# | **Gri seviye** | Tek kanal: parlaklık (ör. `0,299R + 0,587G + 0,114B`) | Veri 3'te 1'e iner, işlemler hızlanır; şekil ve doku bilgisi korunur | Renk bilgisi tamamen kaybolur: aynı parlaklıktaki kırmızı ve yeşil ayırt edilemez | Kenar ve köşe bulma, şablon eşleştirme, Hough, OCR, stereo, çoğu öznitelik çıkarımı (LBP, HOG, SIFT) |
# | **HSV / HSL** | Ton (H, açı), doygunluk (S), değer / açıklık (V/L) | Renk tonu tek kanalda; ışık değişimi büyük ölçüde V'ye gider; "kırmızı nesne" gibi kurallar H aralığıyla kolay yazılır; insan sezgisine yakın | H açısaldır: kırmızı 0° ve 360°'de iki parça halinde; S ve V düşükken H gürültülü ve anlamsızdır; algısal olarak düzgün değil | Renge göre nesne takibi ve segmentasyon, renk seçici araçlar, trafik işareti / top / meyve tespiti |
# | **HSI** | Ton, doygunluk, yoğunluk `I = (R+G+B)/3` | HSV gibi tonu ayırır; I aritmetik ortalama olduğundan analitik olarak sade, ders kitaplarında standart | OpenCV'de hazır fonksiyonu yok; düşük doygunlukta H yine kararsız; dönüşümü arccos içerir | Renk segmentasyonu, tıbbi ve uzaktan algılama görüntülerinde renk analizi |
# | **YUV / YCbCr** | Parlaklık (Y) ve iki renk farkı (U/Cb: mavi−Y, V/Cr: kırmızı−Y) | Parlaklık ayrıdır; göz renk ayrıntısına daha az duyarlı olduğu için Cb/Cr seyreltilebilir (4:2:0); doğrusal ve ucuz dönüşüm; ten rengi Cb–Cr düzleminde dar bir bölgede toplanır | Algısal olarak düzgün değil; uç değerlerde kırpma; YUV, YCbCr, YIQ gibi birbirine yakın birçok tanım var | JPEG/MPEG/H.264 sıkıştırma, TV yayını, ten tespiti, parlaklık işlemleri (yalnız Y üzerinde histogram eşitleme) |
# | **CIE L\*a\*b\*** | Açıklık (L\*), yeşil↔kırmızı (a\*), mavi↔sarı (b\*) | Cihazdan bağımsız; yaklaşık algısal olarak düzgün: iki renk arasındaki Öklid uzaklığı (ΔE) insanın algıladığı farka yakın | Dönüşüm doğrusal değil, beyaz noktası ve RGB profili gerektirir; daha pahalı; 8 bit gösterimde ölçeklenmiş değerler | Renk ölçümü ve kalite kontrol, renk düzeltme, renk farkına dayalı kümeleme / segmentasyon, baskı |
#
# **Kısa seçim rehberi:** Işık değişse de rengin tonuyla karar verilecekse HSV/HSI; ten tespiti ve sıkıştırma gibi
# parlaklık–renk ayrımı yeterli olan doğrusal işler için YCbCr; renk farkının "insan gözüne göre" ölçülmesi
# gerekiyorsa Lab; renk gerekmeyen ve hız önemliyse gri seviye; okuma, saklama ve gösterme için RGB.

# %% [markdown]
# ## 2. 1000 × 1000 renkli BMP, gri seviyeye dönüşüm ve disk boyutu
#
# Kahve fotoğrafını (600 × 400) 1000 × 1000'e getirip (önce kısa kenarı 1000 olacak şekilde büyütüp ortadan kırpıyorum)
# 24 bitlik renkli BMP olarak kaydediyorum. Sonra OpenCV ile **açıp** gösteriyorum, gri seviyeye çevirip yine BMP
# olarak kaydediyorum.

# %%
kaynak = cv2.imread(str(VARLIK / 'coffee.png'))
olcek = 1000 / min(kaynak.shape[:2])
buyuk = cv2.resize(kaynak, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_CUBIC)
y0, x0 = (buyuk.shape[0] - 1000) // 2, (buyuk.shape[1] - 1000) // 2
cv2.imwrite(str(CALISMA / 'renkli_1000.bmp'), buyuk[y0:y0 + 1000, x0:x0 + 1000])

renkli = cv2.imread(str(CALISMA / 'renkli_1000.bmp'), cv2.IMREAD_COLOR)    # OpenCV ile açma
gri = cv2.cvtColor(renkli, cv2.COLOR_BGR2GRAY)
cv2.imwrite(str(CALISMA / 'gri_1000.bmp'), gri)

fig, eksen = plt.subplots(1, 2, figsize=(11, 5.5))
rgb_goster(eksen[0], renkli, f'renkli_1000.bmp  {renkli.shape[1]}×{renkli.shape[0]}×{renkli.shape[2]}')
eksen[1].imshow(gri, cmap='gray', vmin=0, vmax=255)
eksen[1].set_title(f'gri_1000.bmp  {gri.shape[1]}×{gri.shape[0]}×1')
eksen[1].axis('off')
plt.tight_layout()
kaydet('2_renkli_gri_bmp.png')
plt.show()


def bmp_basligi(yol):
    """BMP dosya ve bilgi başlığından birkaç alanı okur."""
    veri = Path(yol).read_bytes()[:54]
    return {'dosya_boyutu': int.from_bytes(veri[2:6], 'little'),
            'piksel_verisi_baslangici': int.from_bytes(veri[10:14], 'little'),
            'bit_derinligi': int.from_bytes(veri[28:30], 'little')}


satirlar = []
for ad, kanal in [('renkli_1000.bmp', 3), ('gri_1000.bmp', 1)]:
    yol = CALISMA / ad
    baslik = bmp_basligi(yol)
    satir_bayt = ((1000 * kanal + 3) // 4) * 4                      # her satır 4 bayta hizalanır
    piksel = satir_bayt * 1000
    satirlar.append({'dosya': ad, 'kanal': kanal, 'disk': os.path.getsize(yol), **baslik, 'piksel_verisi': piksel,
                     'ek_bilgi': baslik['piksel_verisi_baslangici']})
    print(f'{ad:16s} kanal {kanal}, {baslik["bit_derinligi"]:2d} bit/piksel, disk {os.path.getsize(yol):>9,} bayt = '
          f'{baslik["piksel_verisi_baslangici"]} bayt başlık/palet + {piksel:,} bayt piksel '
          f'(1000 × 1000 × {kanal})')
oran = satirlar[0]['disk'] / satirlar[1]['disk']
print(f'Renkli / gri disk oranı: {oran:.4f}')
olcumler['bolum2'] = satirlar

# %% [markdown]
# **Kıyas.** BMP sıkıştırmasızdır; dosya boyutu = başlık (+ palet) + genişlik × yükseklik × kanal sayısı bayttır
# (satırlar 4 baytın katına tamamlanır; 1000 zaten 4'ün katı). Renkli dosya `54 + 3 000 000` bayt, gri dosya ise
# `54 + 1024 + 1 000 000` bayttır: 8 bitlik gri BMP, 256 girişlik bir renk paleti (256 × 4 bayt) taşır. Piksel verisi
# tam 3 kat, dosyalar ise paletten dolayı 3'ten biraz küçük oranla (≈ 2,997) farklıdır. Çözünürlük iki katına çıksa
# (2000 × 2000) piksel verisi 4 katına çıkar: boyut piksel sayısıyla ve kanal sayısıyla doğru orantılıdır, içerikten
# bağımsızdır (PNG/JPEG gibi sıkıştırılmış biçimlerde ise içerik belirleyicidir).

# %% [markdown]
# ## 3. 8K (7680 × 4320) üç kanallı BMP: piksel değerlerini 2'ye bölme ve süre ölçümü
#
# 8K görüntüyü kendim oluşturuyorum: astronot fotoğrafı 8K'ya büyütülüp üzerine renkli gradyanlar ve şekiller ekleniyor;
# böylece bütün renk ve parlaklık aralığı kullanılıyor. Dosya OpenCV ile **diskten açılıyor**; süre yalnızca
# **düzenleme** adımı için ölçülüyor (açma ve kaydetme hariç). Ölçüm `time.perf_counter_ns()` ile, 20 tekrarın
# en küçüğü ve medyanı olarak veriliyor (ilk çalıştırmadaki bellek ayırma etkisi ısınmayla dışarıda bırakılıyor).
#
# Dört yolu karşılaştırıyorum: NumPy tamsayı bölme (`// 2`), bit kaydırma (`>> 1`, aynı sonuç), OpenCV `cv2.divide`
# (yuvarlayarak böler) ve saf Python döngüsü. Saf Python döngüsü 100 milyon eleman için dakikalar süreceği için
# görüntünün 1/40'ı (108 satır) üzerinde ölçülüp bütün görüntüye ölçekleniyor.

# %%
G8, Y8 = 7680, 4320
astro = cv2.imread(str(VARLIK / 'astronaut.png'))
taban = cv2.resize(astro[:, :, :], (G8, Y8), interpolation=cv2.INTER_LINEAR)
yy, xx = np.mgrid[0:Y8, 0:G8].astype(np.float32)
gradyan = np.dstack([xx / G8 * 255, yy / Y8 * 255, (1 - xx / G8) * 255]).astype(np.uint8)
sekiz_k = cv2.addWeighted(taban, 0.7, gradyan, 0.3, 0)
for i, renk in enumerate([(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 255, 255)]):
    cv2.circle(sekiz_k, (900 + i * 1450, 3700), 420, renk, -1)
del yy, xx, gradyan, taban
cv2.imwrite(str(CALISMA / '8k_orijinal.bmp'), sekiz_k)
del sekiz_k

goruntu8k = cv2.imread(str(CALISMA / '8k_orijinal.bmp'), cv2.IMREAD_COLOR)       # açma: ölçüme dahil değil
print(f'Açılan görüntü: {goruntu8k.shape[1]}×{goruntu8k.shape[0]}×{goruntu8k.shape[2]}, {goruntu8k.dtype}, '
      f'{goruntu8k.size:,} değer; dosya {os.path.getsize(CALISMA / "8k_orijinal.bmp"):,} bayt')


def sure_olc(islem, tekrar=20):
    islem()                                                   # ısınma
    sureler = []
    for _ in range(tekrar):
        bas = time.perf_counter_ns()
        sonuc = islem()
        sureler.append(time.perf_counter_ns() - bas)
    return sonuc, np.array(sureler) / 1e6


yari_np, t_np = sure_olc(lambda: goruntu8k // 2)
yari_kaydir, t_kaydir = sure_olc(lambda: goruntu8k >> 1)
yari_cv, t_cv = sure_olc(lambda: cv2.divide(goruntu8k, 2))
print('// 2 ile >> 1 aynı mı:', np.array_equal(yari_np, yari_kaydir))
print('cv2.divide ile // 2 arasındaki en büyük fark:', int(np.abs(yari_cv.astype(int) - yari_np).max()),
      '(cv2.divide yuvarlar: 255/2 → 128, // 2 → 127)')


def python_dongusu(goruntu, satir_sayisi):
    cikti = np.empty((satir_sayisi,) + goruntu.shape[1:], np.uint8)
    kaynak_liste = goruntu[:satir_sayisi].tolist()          # NumPy indeksleme yükünü değil döngüyü ölçmek için
    for y in range(satir_sayisi):
        satir_k = kaynak_liste[y]
        satir_c = cikti[y]
        for x in range(len(satir_k)):
            b, g, r = satir_k[x]
            satir_c[x] = (b // 2, g // 2, r // 2)
    return cikti


PARCA = Y8 // 40
bas = time.perf_counter_ns()
parca = python_dongusu(goruntu8k, PARCA)
t_python = (time.perf_counter_ns() - bas) / 1e6 * (Y8 / PARCA)
print('Python döngüsü sonucu NumPy ile aynı mı (ölçülen parça):', np.array_equal(parca, yari_np[:PARCA]))

cv2.imwrite(str(CALISMA / '8k_yari_parlaklik.bmp'), yari_np)                    # kaydetme: ölçüme dahil değil

print(f'\n{"yöntem":32s} {"en küçük":>10s} {"medyan":>10s}')
for ad, t in [('NumPy  // 2', t_np), ('NumPy  >> 1', t_kaydir), ('OpenCV cv2.divide', t_cv)]:
    print(f'{ad:32s} {t.min():8.1f} ms {np.median(t):8.1f} ms')
print(f'{"saf Python döngüsü (ölçekli)":32s} {t_python / 1000:8.1f} s')
olcumler['bolum3'] = {'numpy_bolme_ms': [float(t_np.min()), float(np.median(t_np))],
                      'numpy_kaydirma_ms': [float(t_kaydir.min()), float(np.median(t_kaydir))],
                      'cv2_divide_ms': [float(t_cv.min()), float(np.median(t_cv))],
                      'python_dongusu_s_olcekli': t_python / 1000}

fig, eksen = plt.subplots(1, 2, figsize=(15, 4.6))
rgb_goster(eksen[0], cv2.resize(goruntu8k, (960, 540), interpolation=cv2.INTER_AREA), '8K orijinal (küçültülmüş önizleme)')
rgb_goster(eksen[1], cv2.resize(yari_np, (960, 540), interpolation=cv2.INTER_AREA), 'Her piksel // 2 (önizleme)')
plt.tight_layout()
kaydet('3_8k_yari_parlaklik.png')
plt.show()

# %% [markdown]
# **Yorum.** 8K × 3 kanal ≈ 99,5 milyon değer. Vektörel işlemler (NumPy, OpenCV) bu değerleri derlenmiş C döngülerinde ve
# SIMD komutlarıyla işler; süre neredeyse yalnızca belleği okuma/yazma hızıyla sınırlıdır (~100 MB okunur, ~100 MB
# yazılır). Saf Python döngüsünde her eleman bir Python nesnesidir; her adımda tür denetimi, nesne oluşturma ve
# yorumlayıcı yükü vardır, bu yüzden aynı iş yüzlerce kat (bu ölçümde ~500 kat) yavaştır. Video gibi gerçek zamanlı işlerde piksel başına
# Python döngüsü kullanılmamalıdır. `// 2` ile `>> 1` aynı sonucu verir; `cv2.divide` ise yuvarlama yaptığı için tek
# değerlerde 1 fazla verir — "2'ye bölme" tanımına göre seçim yapılmalıdır.

# %% [markdown]
# ## 4. RGB'den HSV, HSI, YUV ve CIE Lab'a dönüşüm ve BMP kaydı
#
# Girdi, Bölüm 2'deki renkli BMP (OpenCV ile açılıyor). HSV ve Lab için OpenCV, **HSI** için kendi formülüm, **YUV**
# için kendi BT.601 matrisim (OpenCV ile karşılaştırarak doğruluyorum) kullanılıyor.
#
# HSI formülleri (R, G, B ∈ [0, 1]):
# * `I = (R + G + B) / 3`
# * `S = 1 − min(R, G, B) / I` (I = 0 ise S = 0)
# * `θ = arccos( ½[(R−G) + (R−B)] / √[(R−G)² + (R−B)(G−B)] )`; `H = θ` (B ≤ G) ya da `360° − θ` (B > G)
#
# 8 bitlik BMP'ye yazmak için her kanal [0, 255]'e ölçekleniyor (H: 0–360° → 0–255). Not: BMP bu dosyaları "BGR" diye
# saklar; bir görüntüleyici ile açılınca kanallar renk olarak yorumlanır, bu yüzden "sahte renkli" görünürler.

# %%
def bgr_to_hsi(bgr):
    b, g, r = [k.astype(np.float64) / 255.0 for k in cv2.split(bgr)]
    yogunluk = (r + g + b) / 3.0
    en_kucuk = np.minimum(np.minimum(r, g), b)
    doygunluk = np.where(yogunluk > 0, 1.0 - en_kucuk / np.maximum(yogunluk, 1e-12), 0.0)
    pay = 0.5 * ((r - g) + (r - b))
    payda = np.sqrt((r - g) ** 2 + (r - b) * (g - b))
    teta = np.degrees(np.arccos(np.clip(pay / np.maximum(payda, 1e-12), -1.0, 1.0)))
    ton = np.where(b > g, 360.0 - teta, teta)
    ton[payda < 1e-12] = 0.0                       # gri pikselde ton tanımsız: 0 kabul
    return ton, doygunluk, yogunluk


def bgr_to_yuv(bgr):
    """BT.601: Y = 0,299R + 0,587G + 0,114B; U = 0,492(B − Y) + 128; V = 0,877(R − Y) + 128."""
    b, g, r = [k.astype(np.float64) for k in cv2.split(bgr)]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = 0.492 * (b - y) + 128
    v = 0.877 * (r - y) + 128
    return np.clip(np.rint(np.dstack([y, u, v])), 0, 255).astype(np.uint8)


renkli = cv2.imread(str(CALISMA / 'renkli_1000.bmp'))
ton, doy, yog = bgr_to_hsi(renkli)
hsi8 = np.dstack([ton / 360 * 255, doy * 255, yog * 255]).round().astype(np.uint8)
hsv8 = cv2.cvtColor(renkli, cv2.COLOR_BGR2HSV)                     # OpenCV: H 0–179, S ve V 0–255
yuv_kendi = bgr_to_yuv(renkli)
yuv_cv = cv2.cvtColor(renkli, cv2.COLOR_BGR2YUV)
lab8 = cv2.cvtColor(renkli, cv2.COLOR_BGR2Lab)
print('Kendi YUV ile cv2 BGR2YUV arasında en büyük fark:', int(np.abs(yuv_kendi.astype(int) - yuv_cv).max()), 'seviye')
yogunluk_kontrol = np.abs(yog * 255 - renkli.astype(float).mean(axis=2)).max()
print(f'HSI I kanalı = kanal ortalaması kontrolü: en büyük fark {yogunluk_kontrol:.1e}')

donusumler = {'hsv': hsv8, 'hsi': hsi8, 'yuv': yuv_kendi, 'lab': lab8}
for ad, veri in donusumler.items():
    yol = CALISMA / f'renkli_1000_{ad}.bmp'
    cv2.imwrite(str(yol), veri)
    print(f'{yol.name:24s} kaydedildi ({os.path.getsize(yol):,} bayt)')

kanal_adlari = {'hsv': ('H (0–179)', 'S', 'V'), 'hsi': ('H (0–360° → 0–255)', 'S', 'I'),
                'yuv': ('Y', 'U', 'V'), 'lab': ('L*', 'a*', 'b*')}
fig, eksen = plt.subplots(4, 4, figsize=(16, 16))
for i, (ad, veri) in enumerate(donusumler.items()):
    eksen[i, 0].imshow(veri[:, :, ::-1])
    eksen[i, 0].set_title(f'{ad.upper()} BMP, görüntüleyicide göründüğü gibi')
    for j in range(3):
        eksen[i, j + 1].imshow(veri[:, :, j], cmap='gray', vmin=0, vmax=255)
        eksen[i, j + 1].set_title(f'{ad.upper()} — {kanal_adlari[ad][j]}')
for e in eksen.flat:
    e.axis('off')
plt.tight_layout()
kaydet('4_renk_uzaylari.png')
plt.show()

# %% [markdown]
# Kanallar ayrı ayrı bakınca uzayların ne ayırdığı görülüyor: HSV/HSI'da fincanın ve ahşabın tonu (H) parlaklıktan
# bağımsız düz bölgeler halinde; YUV ve Lab'da ilk kanal (Y, L\*) gri seviye resmin kendisi, renk kanalları (U/V, a\*/b\*)
# ise neredeyse sabit gri üzerinde yalnızca renkli bölgelerde sapıyor. Kendi YUV dönüşümüm OpenCV ile en fazla birkaç
# seviye farklı (OpenCV aynı katsayıların yuvarlanmış tamsayı sürümünü kullanıyor).

# %% [markdown]
# ## 5. İnsan teni tespiti: RGB, YCbCr ve HSV
#
# Test görüntüleri: astronot portresi (yüz ve eller) ve kahve fotoğrafı (**hiç ten yok**, ama ahşap ve kahve tonları tene
# benziyor). Kahve fotoğrafında ten olarak işaretlenen her piksel bir **yanlış pozitif**tir; bu bana bir sayısal ölçüt
# veriyor. Astronot için yüz bölgesini elle çizilmiş bir elipsle işaretleyip "yüzün yüzde kaçı bulundu" ölçüyorum
# (kaba bir referans; eller ve boyun elips dışında kalıyor).
#
# Kurallar:
# * **RGB (normalize kromatiklik):** `r = R/(R+G+B)`, `g = G/(R+G+B)` düzleminde ten bir bölgede toplanır; parlaklık
#   etkisini azaltmak için RGB'nin kendisi yerine bu oranları kullanıyorum: `0,36 < r < 0,55`, `0,28 < g < 0,36`,
#   `r > g`, ayrıca çok karanlık pikselleri (`R+G+B < 90`) atıyorum.
# * **YCbCr:** Y kullanılmıyor; `77 ≤ Cb ≤ 127` ve `133 ≤ Cr ≤ 173` (Chai ve Ngan, 1999).
# * **HSV:** OpenCV ölçeğinde `H ≤ 17` ya da `H ≥ 170` (kırmızı–turuncu tonları), `0,15 ≤ S ≤ 0,68`, `V ≥ 0,35`.
#
# Ten olmayan bütün pikseller **tam kırmızı** (BGR = 0, 0, 255) yapılıyor.

# %%
def ten_rgb(bgr):
    b, g, r = [k.astype(np.float32) for k in cv2.split(bgr)]
    toplam = r + g + b + 1e-6
    rn, gn = r / toplam, g / toplam
    return (rn > 0.36) & (rn < 0.55) & (gn > 0.28) & (gn < 0.36) & (rn > gn) & (toplam > 90)


def ten_ycbcr(bgr):
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    return (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173)


def ten_hsv(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1].astype(np.float32) / 255
    v = hsv[:, :, 2].astype(np.float32) / 255
    return ((h <= 17) | (h >= 170)) & (s >= 0.15) & (s <= 0.68) & (v >= 0.35)


def ten_disi_kirmizi(bgr, maske):
    cikti = bgr.copy()
    cikti[~maske] = (0, 0, 255)
    return cikti


astronot = cv2.imread(str(VARLIK / 'astronaut.png'))
kahve = cv2.imread(str(VARLIK / 'coffee.png'))
yuz = np.zeros(astronot.shape[:2], bool)
cv2.ellipse(yuz.view(np.uint8), (228, 133), (42, 54), 0, 0, 360, 1, -1)      # yüz: elle yerleştirilmiş elips

yontemler = {'RGB (normalize)': ten_rgb, 'YCbCr': ten_ycbcr, 'HSV': ten_hsv}
print(f'{"yöntem":18s} {"yüzün bulunan %":>16s} {"kahvede yanlış pozitif %":>25s}')
tablo5 = {}
for ad, fonk in yontemler.items():
    bulunan = 100 * fonk(astronot)[yuz].mean()
    yanlis = 100 * fonk(kahve).mean()
    tablo5[ad] = {'yuz_bulunan': float(bulunan), 'kahve_yanlis_pozitif': float(yanlis)}
    print(f'{ad:18s} {bulunan:16.1f} {yanlis:25.1f}')
olcumler['bolum5'] = tablo5

fig, eksen = plt.subplots(2, 4, figsize=(18, 8.5))
for i, resim in enumerate((astronot, kahve)):
    rgb_goster(eksen[i, 0], resim, 'orijinal' + (' (yüz elipsi: sarı)' if i == 0 else ' (ten yok)'))
    if i == 0:
        kontur, _ = cv2.findContours(yuz.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        eksen[0, 0].plot(kontur[0][:, 0, 0], kontur[0][:, 0, 1], 'y-', lw=1.5)
    for j, (ad, fonk) in enumerate(yontemler.items(), start=1):
        maske = fonk(resim)
        cv2.imwrite(str(CALISMA / f'ten_{["astronot", "kahve"][i]}_{ad.split()[0].lower()}.bmp'),
                    ten_disi_kirmizi(resim, maske))
        rgb_goster(eksen[i, j], ten_disi_kirmizi(resim, maske), f'{ad}: ten %{100 * maske.mean():.1f}')
plt.tight_layout()
kaydet('5_ten_tespiti.png')
plt.show()

# %% [markdown]
# **Yorum.**
# * RGB uzayında ten kuralı yazmak zordur: parlaklık üç kanala dağıldığı için ışık azalınca ya da artınca bütün
#   eşikler kayar. Normalize kromatiklik (`r, g`) bunun bir kısmını giderse de karanlık ve doymuş bölgelerde kararsızdır;
#   yüzün ~%95'ini bulurken kahve fotoğrafının ~%37'sini de ten sayıyor.
# * **YCbCr**'de parlaklık (Y) kurala hiç girmez; ten Cb–Cr düzleminde bir dikdörtgene düşer. Gölgeli yüz bölgelerini de
#   yakaladığı için yüzün en büyük kısmını (~%98) bulur ve dönüşümü doğrusal olduğu için ucuzdur. Bedeli, aralığın geniş
#   olması: kahve fotoğrafındaki ahşap ve kahve tonlarının ~%60'ı da aynı dikdörtgene düşüyor.
# * **HSV**'de ton kırmızı–turuncu aralığına ve doygunluk bir banda sınırlandığı için yanlış pozitif en azdır (~%27),
#   ama gölgeli ve soluk ten piksellerini kaçırır (yüzün ~%88'i bulunuyor).
# * Yani "daha uygun uzay" iki şekilde kazanç sağlıyor: YCbCr kaçırmayı, HSV yanlış alarmı azaltıyor (RGB ikisinin arasında kalıyor ama eşikleri ışığa en duyarlı olan o). Hiçbir sabit renk
#   eşiği tek başına yeterli değil; renk kuralı genellikle bir ön filtredir ve arkasından şekil (yüz dedektörü), hareket
#   ya da öğrenilmiş bir model gelir. Haftalık görev 1'de YCbCr'yi seçtim, çünkü orada yanlış pozitifleri hareket tabanlı
#   ROI zaten eliyor ve kaçırmanın az olması daha önemli. İki test görüntüsü farklı ten renklerini kapsamadığı için bu
#   sayılar yalnızca bu resimler için geçerlidir.

# %% [markdown]
# ## Haftalık görev 1 — Web kamerası: hareketli bölge (ROI) ve yalnızca ROI içinde ten tespiti
#
# Gerçek zamanlı program `webcam_hareket_ten.py` dosyasındadır (`python webcam_hareket_ten.py` web kamerasını açar,
# `python webcam_hareket_ten.py video.mp4` bir videoyu oynatır, `q` ile çıkılır). Notebook aynı modülü içe aktarıp
# fonksiyonlarını kullanır.
#
# Yöntem:
# 1. Her kare gri seviyeye çevrilip 5×5 Gauss ile yumuşatılır.
# 2. **Çift fark (double difference):** `|I_t − I_{t−1}| > T` **ve** `|I_{t−1} − I_{t−2}| > T` olan pikseller hareketli
#    kabul edilir. Tek farkta hareket eden nesnenin hem eski hem yeni konumu işaretlenir ("hayalet"); iki farkın
#    kesişimi nesnenin `t−1` anındaki konumunu verir. Ardından açma–kapama ile gürültü temizlenir, kalan bölgeler büyütülür.
# 3. **"Yeterince piksel hareket etti mi":** hareketli piksel sayısı kare alanının %0,5'inden azsa kare tamamen
#    **arka plan** sayılır, ROI yoktur.
# 4. **ROI:** bağlantılı bileşenlerin alanı eşiği geçenlerin sınırlayıcı kutuları (biraz genişletilmiş). ROI dışı
#    karartılarak gösterilir.
# 5. **Yalnızca ROI içinde** YCbCr ten maskesi hesaplanır ve ten pikselleri **yeşil** ile renklendirilir.
#
# Bu çalışmanın yapıldığı bulut bilgisayarında kamera olmadığı için kamerayı bir **sanal kamera kaydıyla** taklit
# ediyorum: arka plan kahve fotoğrafı (ten rengine benzeyen ahşap ve kahve tonları içeriyor, ama hareketsiz), önünde
# astronotun yüzü bir yol boyunca hareket ediyor; her kareye sensör gürültüsü ekleniyor ve ilk ve son karelerde kimse
# hareket etmiyor. Kayıt `cv2.VideoCapture` ile kare kare okunup gerçek kamera akışıyla aynı fonksiyonlardan geçiriliyor.

# %%
KAMERA_KODU = r'''"""Haftalık görev 1: web kamerasında hareketli bölge (ROI) ve yalnızca ROI içinde ten tespiti.

Kullanım:  python webcam_hareket_ten.py            -> web kamerası (çıkış: q)
           python webcam_hareket_ten.py video.mp4  -> video dosyası
"""
import sys
import time

import cv2
import numpy as np

FARK_ESIGI = 18             # gri seviye farkı bu değeri aşarsa piksel değişmiş sayılır
EN_AZ_HAREKET = 0.005       # hareketli piksel oranı bunun altındaysa kare tamamen arka plan
EN_AZ_ALAN = 400            # bundan küçük hareket bileşenleri gürültü sayılır
PAY = 12                    # ROI kutusuna her yönden eklenen pay (piksel)
CB_ARALIK, CR_ARALIK = (77, 127), (133, 173)


def on_isle(kare):
    return cv2.GaussianBlur(cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY), (5, 5), 0)


def hareket_maskesi(g2, g1, g0):
    """Çift fark: iki ardışık farkın kesişimi; g0 en yeni kare."""
    d1 = cv2.absdiff(g0, g1) > FARK_ESIGI
    d2 = cv2.absdiff(g1, g2) > FARK_ESIGI
    maske = (d1 & d2).astype(np.uint8) * 255
    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, cekirdek)
    return cv2.dilate(cv2.morphologyEx(maske, cv2.MORPH_CLOSE, cekirdek, iterations=2), cekirdek, iterations=3)


def roi_listesi(maske):
    yuk, gen = maske.shape
    if cv2.countNonZero(maske) < EN_AZ_HAREKET * yuk * gen:
        return []                                       # yeterince hareket yok: hepsi arka plan
    sayi, _, istatistik, _ = cv2.connectedComponentsWithStats(maske)
    kutular = []
    for i in range(1, sayi):
        x, y, w, h, alan = istatistik[i]
        if alan >= EN_AZ_ALAN:
            kutular.append((max(0, x - PAY), max(0, y - PAY), min(gen, x + w + PAY), min(yuk, y + h + PAY)))
    return kutular


def ten_maskesi(parca):
    ycrcb = cv2.cvtColor(parca, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    maske = ((cb >= CB_ARALIK[0]) & (cb <= CB_ARALIK[1]) & (cr >= CR_ARALIK[0]) & (cr <= CR_ARALIK[1]))
    maske = maske.astype(np.uint8) * 255
    return cv2.morphologyEx(maske, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0


def kare_isle(kare, gri_gecmis):
    """gri_gecmis: son iki karenin gri hâli (liste). Çıktı karesi, ROI kutuları ve bilgi döndürür."""
    g0 = on_isle(kare)
    kutular = []
    maske = np.zeros(g0.shape, np.uint8)
    if len(gri_gecmis) == 2:
        maske = hareket_maskesi(gri_gecmis[0], gri_gecmis[1], g0)
        kutular = roi_listesi(maske)
    gri_gecmis[:] = (gri_gecmis + [g0])[-2:]
    cikti = (cv2.cvtColor(cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) * 0.4).astype(np.uint8)
    ten_sayisi = 0
    for x0, y0, x1, y1 in kutular:
        parca = kare[y0:y1, x0:x1]
        ten = ten_maskesi(parca)                       # ten tespiti YALNIZCA ROI içinde
        boyali = parca.copy()
        boyali[ten] = (0.35 * parca[ten] + 0.65 * np.array([0, 255, 0])).astype(np.uint8)
        cikti[y0:y1, x0:x1] = boyali
        cv2.rectangle(cikti, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 255), 2)
        ten_sayisi += int(ten.sum())
    yazi = f'ROI: {len(kutular)}  ten pikseli: {ten_sayisi}' if kutular else 'hareket yok: tumu arka plan'
    cv2.putText(cikti, yazi, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return cikti, kutular, maske, ten_sayisi


def main(kaynak=0):
    kamera = cv2.VideoCapture(kaynak)
    if not kamera.isOpened():
        print('Kamera / video açılamadı')
        return
    gecmis, onceki = [], time.perf_counter()
    while True:
        tamam, kare = kamera.read()
        if not tamam:
            break
        cikti, _, maske, _ = kare_isle(kare, gecmis)
        simdi = time.perf_counter()
        cv2.putText(cikti, f'{1 / max(simdi - onceki, 1e-6):.0f} FPS', (10, cikti.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        onceki = simdi
        cv2.imshow('kamera', kare)
        cv2.imshow('hareket maskesi', maske)
        cv2.imshow('ROI ve ten', cikti)
        if cv2.waitKey(1 if kaynak == 0 else 60) & 0xFF == ord('q'):
            break
    kamera.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 0)
'''
(KLASOR / 'webcam_hareket_ten.py').write_text(KAMERA_KODU, encoding='utf-8')

import importlib
import sys
sys.path.insert(0, str(KLASOR.resolve()))
import webcam_hareket_ten as kamera_modulu
importlib.reload(kamera_modulu)

# --- Sanal kamera kaydı ---
GEN, YUK, KARE = 640, 480, 60
uretec = np.random.default_rng(9)
sahne = cv2.resize(kahve, (GEN, YUK), interpolation=cv2.INTER_AREA)
yuz_parca = astronot[48:208, 172:288].copy()                                # astronotun yüzü
yuz_parca = cv2.resize(yuz_parca, (96, 132), interpolation=cv2.INTER_AREA)
alfa = np.zeros(yuz_parca.shape[:2], np.float32)
cv2.ellipse(alfa, (48, 66), (44, 62), 0, 0, 360, 1.0, -1)
alfa = cv2.GaussianBlur(alfa, (9, 9), 0)[..., None]
gercek_konum = []
yazici = cv2.VideoWriter(str(CALISMA / 'sanal_kamera.avi'), cv2.VideoWriter_fourcc(*'MJPG'), 10, (GEN, YUK))
for t in range(KARE):
    kare = sahne.astype(np.float32).copy()
    if 8 <= t < KARE - 8:                                                   # baştaki ve sondaki 8 karede kimse yok
        s = (t - 8) / (KARE - 17)
        x = int(40 + s * (GEN - 180))
        y = int(170 + 90 * np.sin(2 * np.pi * s))
        h, w = yuz_parca.shape[:2]
        kare[y:y + h, x:x + w] = alfa * yuz_parca + (1 - alfa) * kare[y:y + h, x:x + w]
        gercek_konum.append((t, x, y, x + w, y + h))
    kare += uretec.normal(0, 3.0, kare.shape)                               # sensör gürültüsü
    yazici.write(np.clip(kare, 0, 255).astype(np.uint8))
yazici.release()

# --- Kaydı kamera gibi kare kare oku ve işle ---
kamera = cv2.VideoCapture(str(CALISMA / 'sanal_kamera.avi'))
gecmis, kareler, ozet = [], [], []
while True:
    tamam, kare = kamera.read()
    if not tamam:
        break
    bas = time.perf_counter()
    cikti, kutular, maske, ten_sayisi = kamera_modulu.kare_isle(kare, gecmis)
    sure_kare = (time.perf_counter() - bas) * 1000
    bas = time.perf_counter()
    for x0, y0, x1, y1 in kutular:                                          # yalnız ROI'de ten maskesi
        kamera_modulu.ten_maskesi(kare[y0:y1, x0:x1])
    sure_roi = (time.perf_counter() - bas) * 1000
    bas = time.perf_counter()
    kamera_modulu.ten_maskesi(kare)                                         # karşılaştırma: bütün karede ten
    sure_tum = (time.perf_counter() - bas) * 1000
    roi_alani = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in kutular)
    ozet.append({'kare': len(ozet), 'roi': len(kutular), 'roi_orani': roi_alani / (GEN * YUK),
                 'ten': ten_sayisi, 'kare_ms': sure_kare, 'roi_ten_ms': sure_roi, 'tum_kare_ten_ms': sure_tum,
                 'kutular': kutular})
    kareler.append(cikti)
kamera.release()

hareketli_kareler = {k[0] for k in gercek_konum}
# Çift fark t−1 anındaki konumu verdiği için ilk iki hareketli karede ROI beklenmez
beklenen = {t for t in hareketli_kareler if t - 2 in hareketli_kareler}
bulunan = {o['kare'] for o in ozet if o['roi'] > 0}
print(f'Kare sayısı {len(ozet)}; nesne görünen kare {len(hareketli_kareler)}, ROI beklenen {len(beklenen)}, '
      f'ROI bulunan {len(bulunan)}')
print(f'Beklenen karelerde ROI bulunma oranı: %{100 * len(beklenen & bulunan) / len(beklenen):.1f}; '
      f'nesne yokken ROI oluşan kare: {len(bulunan - hareketli_kareler - {t + 1 for t in hareketli_kareler})}')
roi_kareleri = [o for o in ozet if o['roi'] > 0]
print(f'ROI ortalama kare alanının %{100 * np.mean([o["roi_orani"] for o in roi_kareleri]):.1f}\'i; '
      f'ten maskesi yalnız ROI\'de {np.mean([o["roi_ten_ms"] for o in roi_kareleri]):.3f} ms, '
      f'bütün karede {np.mean([o["tum_kare_ten_ms"] for o in roi_kareleri]):.3f} ms; '
      f'bütün işlem (hareket + ROI + ten + çizim) kare başına {np.mean([o["kare_ms"] for o in ozet]):.2f} ms')
# Hareketsiz arka planda (kahve sahnesi) bütün karede ten maskesi kaç piksel bulur? ROI sayesinde bunlar işlenmez.
print(f'Hareketsiz sahnede ten kuralına uyan piksel oranı: %{100 * kamera_modulu.ten_maskesi(sahne).mean():.1f} '
      f'(ROI dışında kaldıkları için hiçbiri boyanmadı)')
olcumler['haftalik1'] = {'kare': len(ozet), 'nesne_gorunen': len(hareketli_kareler), 'roi_beklenen': len(beklenen),
                         'roi_bulunan': len(bulunan),
                         'roi_orani_ort': float(np.mean([o['roi_orani'] for o in roi_kareleri])),
                         'sahne_ten_orani': float(kamera_modulu.ten_maskesi(sahne).mean())}

secilen = [4, 12, 22, 34, 46, 56]
fig, eksen = plt.subplots(2, 3, figsize=(18, 9.5))
for e, t in zip(eksen.flat, secilen):
    rgb_goster(e, kareler[t], f'kare {t}: ' + (f'{ozet[t]["roi"]} ROI' if ozet[t]['roi'] else 'hareket yok'))
plt.tight_layout()
kaydet('h1_hareket_roi_ten.png')
plt.show()

from PIL import Image
gif_kareleri = [Image.fromarray(cv2.cvtColor(cv2.resize(k, (320, 240)), cv2.COLOR_BGR2RGB)) for k in kareler]
gif_kareleri[0].save(CIKTI / 'h1_sanal_kamera.gif', save_all=True, append_images=gif_kareleri[1:], duration=100, loop=0)

# %% [markdown]
# **Gözlem.** Kahve sahnesinin önemli bir kısmı ten kuralına uyuyor (ahşap, kahve, fincan gölgeleri). Bütün karede ten
# arasaydık bu bölgelerin hepsi "ten" olarak boyanacaktı. Hareket tabanlı ROI sayesinde yalnızca hareket eden yüzün
# çevresi işleniyor; sahne hareketsiz olduğu sürece hiçbir piksel boyanmıyor ve kimse yokken (ilk ve son kareler) ROI
# oluşmuyor. ROI karenin ortalama ~%6'sı olduğu için ten maskesi de bütün kareye göre birkaç kat ucuzluyor. Çift fark yöntemi nesnenin bir önceki
# karedeki konumunu verdiği için ROI hareketin bir kare gerisinde kalır; bunu kutuya eklenen pay telafi eder. Hareket
# eden ama ten olmayan nesneler ROI oluşturur, ama içlerinde ten pikseli bulunmaz.

# %% [markdown]
# ## Haftalık görev 2 — Kırmızı çemberli trafik işaretlerinin tespiti (renk uzayları + Hough)
#
# Ödevin istediği veri kümesi Kaggle'daki `tabishalam0/traffic-signs-dataset-germany-uk-usa`. Aşağıdaki hücre onu
# `kagglehub` ile indirir (API anahtarı gerekmez, ~25 MB). Dedektör iki yerde ölçülüyor: kendi ürettiğim, doğru cevabı
# bilinen sentetik test setinde ve veri kümesinin **gerçek fotoğraflarında**. İndirme başarısız olursa yalnızca
# sentetik bölüm çalışır.
#
# **Dedektör (her renk uzayı için aynı iskelet):**
# 1. Görüntü, uzun kenarı 480 px olacak şekilde ölçeklenir.
# 2. Seçilen uzayda **kırmızı maskesi**: RGB'de oran kuralı, HSV'de iki parçalı ton aralığı (kırmızı 0° ve 180°
#    civarında), Lab'da `a* > 150`, YCrCb'de `Cr > 158`. Karşılaştırma için renksiz bir taban çizgisi: gri görüntüde
#    doğrudan Hough.
# 3. Maske kapama ile birleştirilir, 7×7 Gauss ile yumuşatılıp `cv2.HoughCircles` (HOUGH_GRADIENT) uygulanır.
# 4. **Doğrulama:** (a) aday çemberin çevresinde 90 noktanın en az %70'i kırmızı maskede olmalı (ince halka da
#    yakalansın diye `0,8r–1,15r` bandında örnekleniyor); (b) adaya karşılık gelen kırmızı bileşenin dış konturu
#    yuvarlak olmalı: kontur noktalarının merkeze uzaklıklarının 5.–95. yüzdelik aralığı medyanın %5,5'inden küçük
#    olmalı. Daire için bu oran ~0,01–0,03, düzgün sekizgen için ~0,07 (köşe `r`, kenar ortası `0,924r`), üçgen için
#    0,5'in üstündedir; **STOP sekizgeni ve üçgen uyarı işaretleri** burada elenir.

# %%
def kirmizi_maske(bgr, uzay):
    if uzay == 'RGB':
        b, g, r = [k.astype(np.int16) for k in cv2.split(bgr)]
        maske = (r > 100) & (r > 1.6 * g) & (r > 1.6 * b)
    elif uzay == 'HSV':
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        maske = ((h <= 9) | (h >= 165)) & (s >= 90) & (v >= 50)
    elif uzay == 'Lab':
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
        maske = (lab[:, :, 1] > 150) & (lab[:, :, 0] > 30)
    elif uzay == 'YCrCb':
        ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        maske = (ycc[:, :, 1] > 158) & (ycc[:, :, 2] < 130)
    else:
        raise ValueError(uzay)
    maske = maske.astype(np.uint8) * 255
    return cv2.morphologyEx(maske, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))


ACILAR = np.linspace(0, 2 * np.pi, 90, endpoint=False)
COS, SIN = np.cos(ACILAR), np.sin(ACILAR)


def cevre_destegi(maske, x, y, r):
    yuk, gen = maske.shape
    isabet = np.zeros(len(ACILAR), bool)
    for oran in (0.8, 0.9, 1.0, 1.08, 1.15):
        xs = np.clip(np.rint(x + oran * r * COS).astype(int), 0, gen - 1)
        ys = np.clip(np.rint(y + oran * r * SIN).astype(int), 0, yuk - 1)
        isabet |= maske[ys, xs] > 0
    return isabet.mean()


def daireden_sapma(maske, x, y, r):
    """Adaya karşılık gelen kırmızı bileşenin dış konturu ne kadar daire? Kontur noktalarının kendi ağırlık
    merkezine uzaklıklarının yayılımı (5.–95. yüzdelik aralığı / medyan). Daire ≈ 0,02–0,04; düzgün sekizgen
    (köşe r, kenar ortası 0,924 r) ≈ 0,07; üçgen > 0,5. Uygun bileşen yoksa sonsuz döner."""
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    en_iyi = np.inf
    for k in konturlar:
        (cx, cy), rk = cv2.minEnclosingCircle(k)
        if np.hypot(cx - x, cy - y) < 0.35 * r and 0.75 * r < rk < 1.45 * r and len(k) >= 20:
            noktalar = k[:, 0, :].astype(np.float64)
            momentler = cv2.moments(k)
            if momentler['m00'] <= 0:
                continue
            merkez = np.array([momentler['m10'], momentler['m01']]) / momentler['m00']
            uzaklik = np.hypot(*(noktalar - merkez).T)
            p5, p50, p95 = np.percentile(uzaklik, [5, 50, 95])
            en_iyi = min(en_iyi, (p95 - p5) / p50)
    return en_iyi


DAIRE_ESIGI = 0.055


def kirmizi_cember_bul(bgr, uzay='HSV', hedef=480):
    olcek = hedef / max(bgr.shape[:2])
    kucuk = cv2.resize(bgr, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
    yuk, gen = kucuk.shape[:2]
    if uzay == 'Gri':
        kaynak = cv2.GaussianBlur(cv2.cvtColor(kucuk, cv2.COLOR_BGR2GRAY), (5, 5), 1.5)
        maske = None
    else:
        maske = kirmizi_maske(kucuk, uzay)
        kaynak = cv2.GaussianBlur(maske, (7, 7), 2)
    adaylar = cv2.HoughCircles(kaynak, cv2.HOUGH_GRADIENT, dp=1.2, minDist=min(yuk, gen) / 5, param1=120,
                               param2=22, minRadius=int(0.05 * min(yuk, gen)), maxRadius=int(0.5 * max(yuk, gen)))
    bulunan = []
    if adaylar is not None:
        for x, y, r in adaylar[0]:
            if maske is not None:
                if cevre_destegi(maske, x, y, r) < 0.70 or daireden_sapma(maske, x, y, r) > DAIRE_ESIGI:
                    continue
            bulunan.append((x / olcek, y / olcek, r / olcek))
    return bulunan, maske

# %% [markdown]
# ### Kaggle veri kümesini indirme

# %%
veri_kumesi = None
try:
    import kagglehub
    kok = Path(kagglehub.dataset_download('tabishalam0/traffic-signs-dataset-germany-uk-usa'))
    adaylar_kok = [p for p in kok.rglob('*') if p.is_dir() and p.name.lower() == 'dataset']
    veri_kumesi = adaylar_kok[0] if adaylar_kok else kok
    print('Veri kümesi indirildi:', sum(1 for _ in veri_kumesi.glob('*/*/*.jp*g')), 'fotoğraf')
except Exception as hata:                                    # ağ yok, kagglehub kurulu değil vb.
    print(f'Kaggle veri kümesi indirilemedi ({type(hata).__name__}); kendi test setim kullanılacak.')

# %% [markdown]
# ### Kendi test setim (doğru cevabı bilinen)
#
# 48 görüntü (640 × 480): 24 **pozitif** (kırmızı halkalı hız sınırı ve "girilmez" işaretleri, kırmızı halkalı
# "geçme yasağı" tipi işaretler) ve 24 **negatif** (kırmızı **STOP sekizgeni**, kırmızı kenarlı **üçgen** uyarı
# işaretleri, **mavi** daire zorunlu yön işaretleri, **sarı** eşkenar dörtgen). Her görüntüde arka plan (gökyüzü
# gradyanı, yeşil bitki dokusu ya da gri beton dokusu), işaretin boyutu, konumu, rengi ve ışığı rastgele
# değişiyor; bir kısmı karanlık (×0,45) ya da çok aydınlık (+60), bulanık ya da gürültülü. Bu, ışık değişiminin renk
# uzaylarını nasıl etkilediğini görmeyi sağlıyor.

# %%
def arka_plan(uretec, gen=640, yuk=480):
    tur = uretec.integers(3)
    if tur == 0:                                              # gökyüzü
        y = np.linspace(0, 1, yuk)[:, None, None]
        ust, alt = np.array([235, 200, 150]), np.array([250, 235, 215])
        return np.broadcast_to(ust * (1 - y) + alt * y, (yuk, gen, 3)).astype(np.float32).copy()
    if tur == 1:                                              # yeşil doku
        gurultu = cv2.GaussianBlur(uretec.normal(0, 1, (yuk, gen)).astype(np.float32), (0, 0), 6)
        gurultu = (gurultu - gurultu.min()) / (np.ptp(gurultu) + 1e-6)
        return np.dstack([40 + 40 * gurultu, 90 + 90 * gurultu, 50 + 40 * gurultu]).astype(np.float32)
    doku = cv2.GaussianBlur(uretec.normal(0, 1, (yuk, gen)).astype(np.float32), (0, 0), 1.5)   # gri beton / asfalt
    doku = 120 + 25 * doku / (doku.std() + 1e-6)
    return np.dstack([doku, doku + 3, doku + 6]).astype(np.float32)


KIRMIZI, BEYAZ, SIYAH, MAVI, SARI = (30, 30, 205), (245, 245, 245), (25, 25, 25), (170, 80, 20), (30, 200, 240)


def isaret_ciz(kare, tur, cx, cy, r, uretec):
    if tur == 'hiz':
        cv2.circle(kare, (cx, cy), r, KIRMIZI, -1, cv2.LINE_AA)
        cv2.circle(kare, (cx, cy), int(r * 0.78), BEYAZ, -1, cv2.LINE_AA)
        yazi = str(uretec.choice([30, 50, 70, 80]))
        olcek = r / 38
        (w, h), _ = cv2.getTextSize(yazi, cv2.FONT_HERSHEY_DUPLEX, olcek, max(1, int(olcek * 2)))
        cv2.putText(kare, yazi, (cx - w // 2, cy + h // 2), cv2.FONT_HERSHEY_DUPLEX, olcek, SIYAH,
                    max(1, int(olcek * 2)), cv2.LINE_AA)
    elif tur == 'girilmez':
        cv2.circle(kare, (cx, cy), r, KIRMIZI, -1, cv2.LINE_AA)
        cv2.rectangle(kare, (cx - int(0.7 * r), cy - int(0.15 * r)), (cx + int(0.7 * r), cy + int(0.15 * r)), BEYAZ, -1)
    elif tur == 'yasak':
        cv2.circle(kare, (cx, cy), r, KIRMIZI, -1, cv2.LINE_AA)
        cv2.circle(kare, (cx, cy), int(r * 0.8), BEYAZ, -1, cv2.LINE_AA)
        cv2.rectangle(kare, (cx - int(0.45 * r), cy - int(0.2 * r)), (cx - int(0.1 * r), cy + int(0.3 * r)), SIYAH, -1)
        cv2.rectangle(kare, (cx + int(0.1 * r), cy - int(0.2 * r)), (cx + int(0.45 * r), cy + int(0.3 * r)), KIRMIZI, -1)
    elif tur == 'stop':
        aci = np.pi / 8 + np.arange(8) * np.pi / 4
        nokta = np.stack([cx + r * np.cos(aci), cy + r * np.sin(aci)], 1).astype(np.int32)
        cv2.fillPoly(kare, [nokta], KIRMIZI, cv2.LINE_AA)
        cv2.putText(kare, 'STOP', (cx - int(0.75 * r), cy + int(0.2 * r)), cv2.FONT_HERSHEY_DUPLEX, r / 48, BEYAZ,
                    max(1, r // 25), cv2.LINE_AA)
    elif tur == 'ucgen':
        nokta = np.array([[cx, cy - r], [cx - int(0.87 * r), cy + r // 2], [cx + int(0.87 * r), cy + r // 2]], np.int32)
        cv2.fillPoly(kare, [nokta], KIRMIZI, cv2.LINE_AA)
        ic = ((nokta - [cx, cy]) * 0.62 + [cx, cy + int(0.08 * r)]).astype(np.int32)
        cv2.fillPoly(kare, [ic], BEYAZ, cv2.LINE_AA)
    elif tur == 'mavi':
        cv2.circle(kare, (cx, cy), r, MAVI, -1, cv2.LINE_AA)
        cv2.arrowedLine(kare, (cx - int(0.5 * r), cy), (cx + int(0.55 * r), cy), BEYAZ, max(2, r // 8), tipLength=0.4)
    elif tur == 'sari':
        nokta = np.array([[cx, cy - r], [cx + r, cy], [cx, cy + r], [cx - r, cy]], np.int32)
        cv2.fillPoly(kare, [nokta], SIYAH, cv2.LINE_AA)
        cv2.fillPoly(kare, [((nokta - [cx, cy]) * 0.85 + [cx, cy]).astype(np.int32)], SARI, cv2.LINE_AA)


def test_seti(adet=48, tohum=7):
    uretec = np.random.default_rng(tohum)
    pozitif_turler, negatif_turler = ['hiz', 'girilmez', 'yasak'], ['stop', 'ucgen', 'mavi', 'sari']
    set_ = []
    for i in range(adet):
        pozitif = i % 2 == 0
        tur = uretec.choice(pozitif_turler if pozitif else negatif_turler)
        kare = np.ascontiguousarray(arka_plan(uretec))
        r = int(uretec.integers(45, 150))
        cx = int(uretec.integers(r + 10, 640 - r - 10))
        cy = int(uretec.integers(r + 10, 480 - r - 10))
        isaret = np.clip(kare, 0, 255).astype(np.uint8)          # OpenCV çizim fonksiyonları uint8 ister
        isaret_ciz(isaret, tur, cx, cy, r, uretec)
        isaret = isaret.astype(np.float32)
        isik = uretec.choice(['normal', 'karanlik', 'aydinlik'], p=[0.6, 0.2, 0.2])
        if isik == 'karanlik':
            isaret *= 0.45
        elif isik == 'aydinlik':
            isaret += 60
        if uretec.random() < 0.4:
            isaret = cv2.GaussianBlur(isaret, (0, 0), float(uretec.uniform(0.8, 2.0)))
        isaret += uretec.normal(0, float(uretec.uniform(2, 8)), isaret.shape)
        set_.append({'goruntu': np.clip(isaret, 0, 255).astype(np.uint8), 'pozitif': pozitif, 'tur': str(tur),
                     'isik': str(isik), 'cember': (cx, cy, r) if pozitif else None})
    return set_


test = test_seti()
UZAYLAR = ['Gri', 'RGB', 'HSV', 'Lab', 'YCrCb']


def degerlendir(ornekler, dedektor=kirmizi_cember_bul, uzaylar=UZAYLAR):
    sonuc = {}
    for uzay in uzaylar:
        dp = yp = yn = dn = 0
        hatalar = []
        bas = time.perf_counter()
        for o in ornekler:
            bulunan, _ = dedektor(o['goruntu'], uzay)
            var = len(bulunan) > 0
            if o['pozitif'] and var:
                dp += 1
                if o.get('cember'):
                    cx, cy, r = o['cember']
                    en_yakin = min(bulunan, key=lambda c: np.hypot(c[0] - cx, c[1] - cy))
                    hatalar.append(np.hypot(en_yakin[0] - cx, en_yakin[1] - cy) / r)
            elif o['pozitif']:
                yn += 1
            elif var:
                yp += 1
            else:
                dn += 1
        sure = (time.perf_counter() - bas) / len(ornekler) * 1000
        kesinlik = dp / (dp + yp) if dp + yp else 0.0
        duyarlilik = dp / (dp + yn) if dp + yn else 0.0
        f1 = 2 * kesinlik * duyarlilik / (kesinlik + duyarlilik) if kesinlik + duyarlilik else 0.0
        sonuc[uzay] = {'DP': dp, 'YP': yp, 'YN': yn, 'DN': dn, 'dogruluk': (dp + dn) / len(ornekler),
                       'kesinlik': kesinlik, 'duyarlilik': duyarlilik, 'F1': f1,
                       'merkez_hatasi_r': float(np.mean(hatalar)) if hatalar else float('nan'), 'ms': sure}
    return sonuc


def tablo_yaz(sonuc):
    print(f'{"uzay":6s} {"DP":>3s} {"YP":>3s} {"YN":>3s} {"DN":>3s} {"doğruluk":>9s} {"kesinlik":>9s} '
          f'{"duyarlılık":>11s} {"F1":>6s} {"merkez hatası/r":>16s} {"ms/görüntü":>11s}')
    for uzay, s in sonuc.items():
        print(f'{uzay:6s} {s["DP"]:3d} {s["YP"]:3d} {s["YN"]:3d} {s["DN"]:3d} {s["dogruluk"]:9.3f} '
              f'{s["kesinlik"]:9.3f} {s["duyarlilik"]:11.3f} {s["F1"]:6.3f} {s["merkez_hatasi_r"]:16.3f} '
              f'{s["ms"]:11.1f}')


print('Kendi test setim (24 pozitif, 24 negatif):')
sonuc_test = degerlendir(test)
tablo_yaz(sonuc_test)
olcumler['haftalik2_kendi_set'] = sonuc_test

isik_sonuc = {}
for isik in ('normal', 'karanlik', 'aydinlik'):
    altkume = [o for o in test if o['isik'] == isik and o['pozitif']]
    isik_sonuc[isik] = {u: sum(len(kirmizi_cember_bul(o['goruntu'], u)[0]) > 0 for o in altkume) / max(1, len(altkume))
                        for u in UZAYLAR[1:]}
    print(f'Işık = {isik:9s} ({len(altkume)} pozitif): duyarlılık ' +
          ', '.join(f'{u} {v:.2f}' for u, v in isik_sonuc[isik].items()))
olcumler['haftalik2_isik'] = isik_sonuc

fig, eksen = plt.subplots(4, 6, figsize=(21, 12.5))
for e, o in zip(eksen.flat, test[:24]):
    goster = o['goruntu'].copy()
    bulunan, _ = kirmizi_cember_bul(o['goruntu'], 'HSV')
    for x, y, r in bulunan:
        cv2.circle(goster, (int(x), int(y)), int(r), (0, 255, 0), 4)
        cv2.circle(goster, (int(x), int(y)), 4, (0, 255, 0), -1)
    dogru = (len(bulunan) > 0) == o['pozitif']
    rgb_goster(e, goster, f'{o["tur"]}, {o["isik"]} → {"bulundu" if bulunan else "yok"} '
                          f'{"✓" if dogru else "✗"}')
plt.suptitle('HSV dedektörü, test setinin ilk 24 görüntüsü (yeşil = bulunan kırmızı çember)')
plt.tight_layout()
kaydet('h2_kendi_set_hsv.png')
plt.show()

ornek = next(o for o in test if o['tur'] == 'hiz' and o['isik'] == 'karanlik')
fig, eksen = plt.subplots(1, 5, figsize=(21, 3.6))
rgb_goster(eksen[0], ornek['goruntu'], 'karanlık bir hız sınırı işareti')
for e, uzay in zip(eksen[1:], UZAYLAR[1:]):
    _, m = kirmizi_cember_bul(ornek['goruntu'], uzay)
    e.imshow(m, cmap='gray')
    e.set_title(f'{uzay} kırmızı maskesi')
    e.axis('off')
plt.tight_layout()
kaydet('h2_maskeler_karanlik.png')
plt.show()

# %% [markdown]
# ### Gerçek fotoğraflar: Kaggle veri kümesi
#
# **Klasör adı etiket olarak kullanılamıyor.** Fotoğraflar arama sonuçlarından toplanmış: `speed_limit_30` içinde mavi
# levhalar ve ABD'nin dikdörtgen hız levhaları, `stop/Germany` içinde park yasağı işareti, birçok klasörde onlarca
# işaretlik posterler var. 2614 dosyanın yalnızca 2019'u farklı içerikte. Bu yüzden:
#
# 1. Yakın kopyalar algısal özetle (dHash, 256 bitte en çok 20 fark) elendi; 1893 farklı görüntü kaldı.
# 2. 16 sınıf × 3 ülke = 48 klasörün her birinden sabit tohumla 5 görüntü seçildi: **2'si ayar, 3'ü test**.
# 3. 240 görüntünün her biri tek tek bakılarak etiketlendi: `var` (kırmızı halkalı ya da kırmızı dolu yuvarlak işaret,
#    eğik/ezik olsa da), `yok`, `haric` (çok işaretli poster ya da şüpheli). Etiketleme Claude ile yapıldı; liste
#    `assets/kaggle_etiketler.csv` dosyasında, denetlenebilir.
#
# Eşikler yalnızca **ayar** görüntülerine bakılarak seçildi; aşağıdaki sonuç tabloları **test** görüntülerindendir.

# %%
POZITIF_ANAHTAR = ('speed_limit', 'no_entry', 'no_u_turn', 'no_parking')
kaggle = {'ayar': [], 'test': []}
if veri_kumesi is not None:
    satirlar = (KLASOR / 'assets' / 'kaggle_etiketler.csv').read_text(encoding='utf-8').split()[1:]
    uyumsuz = 0
    for satir in satirlar:
        yol, kume, etiket = satir.split(',')
        if etiket == 'haric':
            continue
        klasor_pozitif = yol.startswith(POZITIF_ANAHTAR)
        uyumsuz += klasor_pozitif != (etiket == 'var')
        kaggle[kume].append({'goruntu': cv2.imread(str(veri_kumesi / yol)), 'pozitif': etiket == 'var',
                             'tur': yol.split('/')[0]})
    for kume, liste in kaggle.items():
        print(f'{kume}: {sum(o["pozitif"] for o in liste)} pozitif, {sum(not o["pozitif"] for o in liste)} negatif')
    print(f'Klasör adından tahmin edilen etiket {uyumsuz}/{sum(map(len, kaggle.values()))} görüntüde yanlış')
    print('\nSentetik sette kullanılan dedektör (daire arar), gerçek TEST fotoğraflarında:')
    sonuc_kaggle = degerlendir(kaggle['test'])
    tablo_yaz(sonuc_kaggle)
    olcumler['haftalik2_kaggle_daire'] = sonuc_kaggle
else:
    print('Veri kümesi indirilemedi; bu bölüm atlandı.')

# %% [markdown]
# ### Eğik işaretler için düzeltme: elipsi daireye çevirmek
#
# Renk maskesi bu fotoğraflarda çoğunlukla doğru; sorun geometride. Fotoğraflar 224 × 224'e **en-boy oranı
# bozularak** küçültülmüş ve birçok işarete yandan bakılıyor, yani çember görüntüde **elips**. `HoughCircles` ile
# yuvarlaklık doğrulaması ise yalnızca daire kabul ediyor.
#
# Düzeltme, her kırmızı bölgeyi ayrı ayrı normalleştirmek: dolu bölgenin kovaryansı $\Sigma$ ise
# $A = \frac{R}{2}\,\Sigma^{-1/2}$ dönüşümü her elipsi yarıçapı $R$ olan daireye çevirir (dolu elipste yarı eksen
# $2\sqrt{\lambda}$). Aynı dönüşüm ezilmiş bir sekizgeni düzgün sekizgene, üçgeni eşkenar üçgene çevirir, daireye
# **çeviremez**; bu yüzden aynı Hough + çevre desteği + yuvarlaklık (≤ 0,055) kontrolü STOP ve üçgenleri elemeye devam
# eder. Bulunan daire, özdeğerlerle görüntüye elips olarak geri çizilir.

# %%
NORM_R, NORM_BOY = 80, 220


def bolge_normallestir(bolge):
    """Dolu bölgenin ikinci momentlerinden, onu yarıçapı NORM_R olan daireye benzeten afin dönüşüm ve elips."""
    m = cv2.moments(bolge, binaryImage=True)
    cx, cy = m['m10'] / m['m00'], m['m01'] / m['m00']
    kov = np.array([[m['mu20'], m['mu11']], [m['mu11'], m['mu02']]]) / m['m00']
    oz, yon = np.linalg.eigh(kov)                             # dolu elipste yarı eksen = 2 * sqrt(özdeğer)
    kucuk, buyuk = 2 * np.sqrt(np.maximum(oz, 1e-6))
    A = yon @ np.diag([NORM_R / kucuk, NORM_R / buyuk]) @ yon.T
    M = np.hstack([A, (np.array([NORM_BOY / 2] * 2) - A @ [cx, cy])[:, None]])
    return M, (cx, cy, buyuk, kucuk, np.degrees(np.arctan2(yon[1, 1], yon[0, 1])))


def kirmizi_elips_bul(bgr, uzay='HSV', hedef=480, daire_esigi=DAIRE_ESIGI):
    olcek = hedef / max(bgr.shape[:2])
    kucuk = cv2.resize(bgr, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA if olcek < 1 else cv2.INTER_CUBIC)
    maske = kirmizi_maske(kucuk, uzay)
    konturlar, hiyerarsi = cv2.findContours(maske, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    bulunan = []
    for kontur, h in zip(konturlar, hiyerarsi[0] if hiyerarsi is not None else []):
        if h[3] >= 0 or min(cv2.boundingRect(kontur)[2:]) < 0.05 * min(maske.shape):   # iç kontur ya da çok küçük
            continue
        dolu = np.zeros_like(maske)
        cv2.drawContours(dolu, [kontur], -1, 255, -1)
        M, (cx, cy, a, b, aci) = bolge_normallestir(dolu)
        if b < 0.35 * a:                                      # çok yassı: çatı kenarı, şerit, yazı
            continue
        norm = cv2.warpAffine(dolu & maske, M, (NORM_BOY, NORM_BOY), flags=cv2.INTER_LINEAR)
        norm = cv2.threshold(norm, 127, 255, cv2.THRESH_BINARY)[1]
        adaylar = cv2.HoughCircles(cv2.GaussianBlur(norm, (7, 7), 2), cv2.HOUGH_GRADIENT, 1.2, NORM_R / 2, param1=120,
                                   param2=18, minRadius=int(0.8 * NORM_R), maxRadius=int(1.2 * NORM_R))
        for x, y, r in (adaylar[0][:3] if adaylar is not None else []):
            if cevre_destegi(norm, x, y, r) >= 0.70 and daireden_sapma(norm, x, y, r) <= daire_esigi:
                bulunan.append((cx / olcek, cy / olcek, a / olcek, b / olcek, aci))
                break
    return bulunan, maske


ELIPS_UZAYLAR = UZAYLAR[1:]                                   # renksiz Hough'un maskesi yok
print('Kendi test setim, elips dedektörü:')
sonuc_elips_sentetik = degerlendir(test, kirmizi_elips_bul, ELIPS_UZAYLAR)
tablo_yaz(sonuc_elips_sentetik)
olcumler['haftalik2_kendi_set_elips'] = sonuc_elips_sentetik

if veri_kumesi is not None:
    print('\nYuvarlaklık eşiği, AYAR fotoğraflarında (doğru bulunan / yanlış alarm):')
    for esik in (0.045, 0.055, 0.065, 0.075, 0.090):
        s = degerlendir(kaggle['ayar'], lambda g, u: kirmizi_elips_bul(g, u, daire_esigi=esik), ELIPS_UZAYLAR)
        print(f'  {esik:.3f}: ' + ', '.join(f'{u} {v["DP"]}/{v["YP"]}' for u, v in s.items()))
    print('\nElips dedektörü, gerçek TEST fotoğraflarında:')
    sonuc_kaggle_elips = degerlendir(kaggle['test'], kirmizi_elips_bul, ELIPS_UZAYLAR)
    tablo_yaz(sonuc_kaggle_elips)
    olcumler['haftalik2_kaggle_elips'] = sonuc_kaggle_elips

    gruplar = {'doğru bulunan': [], 'kaçan': [], 'yanlış alarm': [], 'doğru elenen': []}
    for o in kaggle['test']:
        bulunan, _ = kirmizi_elips_bul(o['goruntu'], 'HSV')
        ad = {(True, True): 'doğru bulunan', (True, False): 'kaçan', (False, True): 'yanlış alarm',
              (False, False): 'doğru elenen'}[o['pozitif'], len(bulunan) > 0]
        gruplar[ad].append((o, bulunan))
    fig, eksen = plt.subplots(3, 8, figsize=(20, 9.2))
    for sira, ad in zip(eksen, ('doğru bulunan', 'kaçan', 'doğru elenen')):
        liste = gruplar[ad]
        if ad == 'doğru elenen':                              # zor negatifler: kırmızı içeren sınıflar
            liste = [x for x in liste if x[0]['tur'] in ('stop', 'slippery_road', 'school_ahead', 'road_work')]
        for e in sira:
            e.axis('off')
        for e, (o, bulunan) in zip(sira, [liste[i] for i in np.unique(np.linspace(0, len(liste) - 1, 8).astype(int))]
                                   if liste else []):
            goster = o['goruntu'].copy()
            for x, y, a, b, aci in bulunan:
                cv2.ellipse(goster, ((x, y), (2 * a, 2 * b), aci), (0, 255, 0), 3)
            rgb_goster(e, goster, f'{ad}: {o["tur"]}')
    print('HSV:', {ad: len(l) for ad, l in gruplar.items()})
    plt.suptitle('Elips dedektörü (HSV), gerçek test fotoğrafları. Veri: Tabish Alam, Kaggle, CC BY 4.0')
    plt.tight_layout()
    kaydet('h2_kaggle_elips.png')
    plt.show()

with open(CIKTI / 'olcumler.json', 'w', encoding='utf-8') as dosya:
    json.dump(olcumler, dosya, ensure_ascii=False, indent=1, default=float)

# %% [markdown]
# ### Haftalık görev 2 — Yorum
#
# * **Renksiz Hough (gri)** her görüntüde bir şeyler bulur: mavi daireler, sarı levhalar ve arka plandaki dokular da
#   daire gibi oy toplar. Renk bilgisi olmadan "kırmızı çember" sorusu cevaplanamaz; kesinliği bu yüzden düşüktür.
# * **Renk maskesi** aramayı yalnızca kırmızı piksellere indirir. Hough, maskenin yumuşatılmış hâlinde çalıştığı için
#   kenarlar temiz ve az sayıda aday çıkar. Mavi ve sarı işaretler maske aşamasında, **STOP sekizgeni ve üçgenler**
#   yuvarlaklık doğrulamasında elenir.
# * **Işık:** Sentetik sette RGB oran kuralı, `R > 100` eşiği yüzünden karanlık görüntülerdeki işaretlerin hiçbirini bulamadı
#   (karanlıkta kırmızı ~92'ye iniyor). HSV'de ton ve doygunluk parlaklık ×0,45 olsa da değişmediği için, Lab ve
#   YCrCb'de ise kırmızılık bir renk-fark kanalında (`a*`, `Cr`) ölçüldüğü için bu üç uzay bütün ışık koşullarında
#   işaretleri buldu. Bu sette kesinlik bütün renk uzaylarında 1: yanlış alarmı renksiz Hough üretiyor.
# * Sentetik sette HSV, Lab ve YCrCb'nin hatasız çıkması **yanıltıcıydı**: orada bütün işaretler kusursuz daire.
#   Aynı dedektör gerçek test fotoğraflarında 47 işaretin yalnızca **12'sini** (%26) buldu. Dört renk uzayında da aynı 12
#   çıkması, sorunun renkte değil geometride olduğunu gösteriyor. Renksiz Hough ise 135 fotoğrafın hepsinde "çember" buldu,
#   yani hiçbir bilgi vermiyor.
# * **Elips normalleştirmesi** HSV'de duyarlılığı %26'dan **%81'e** (38/47) çıkardı; 88 negatifte tek yanlış alarm var:
#   bir trafik ışığının kırmızı lambası. 47 pozitif küçük bir örnek olduğundan %81'in %95 güven aralığı kabaca %67–%90.
#   Renk uzayları arasındaki 1–2 görüntülük farklar bu yüzden anlamlı sayılmaz.
# * **Kaçan 9 işaret:** uzaktaki çok küçük işaretler, kırmızısı solmuş, güneşte parlamış ya da ince kalmış halkalar,
#   kadrajda kesilen işaretler ve kırmızısı başka bir kırmızı bölgeyle birleşenler (üst üste levhalar, tuğla, ahşap).
#   Birleşen bölgeler için kenar tabanlı ek bir ayırma (beyaz iç bölge ile halka arasındaki geçiş) gerekir.
# * **Eşik ödünleşmesi:** yuvarlaklık eşiği 0,075'e çıkarılınca ayar fotoğraflarında birkaç işaret daha bulunuyor ama
#   yanlış alarmlar başlıyor; düzgün sekizgenin sapması ~0,07 olduğu için 0,055'te bıraktım.
# * HSV'yi varsayılan seçtim: kırmızıyı sezgisel tek bir kuralla (ton aralığı + yeterli doygunluk) tanımlıyor ve hem
#   karanlık sentetik görüntülerde hem gerçek fotoğraflarda en iyi sonucu verenler arasında.

# %% [markdown]
# # Hafta 10 — Stereo Eşleştirme (Tsukuba, 1. ve 3. görüntü)
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da, Dr. Ulaş Vural'ın
# isteği üzerine yapay zekâ (Claude) desteğiyle baştan yeniden yazılmıştır. Önceki grup sürümü git geçmişinde duruyor.
#
# | Bölüm | Ödev maddesi |
# | --- | --- |
# | 0 | Veri: `tsukuba.zip` içindeki `scene1.row3.col1` ve `scene1.row3.col3`, gerçek fark haritası, ölçüt |
# | 1 | OpenCV `StereoBM` ve `StereoSGBM`; renklerin anlamı; gerçek derinlik verir mi? |
# | 2 | StereoBM kullanmadan kendi blok eşleştiricim |
# | 3 | SAD, SSD ve ZNCC benzerlik ölçüleri; aynı imzalı fonksiyonların parametre olarak verilmesi; avantaj/dezavantaj tablosu |
# | 4 | Kendi SGM ("SGBC") gerçeklemem; yumuşaklık (smoothness) parametresinin görevi |
# | 5 | Ev ödevi: kenar tabanlı seyrek (sparse) stereo; yoğun yöntemlerle hız ve doğruluk karşılaştırması |
#
# Bütün maliyet hesapları NumPy ile yazıldı; OpenCV yalnızca Bölüm 1'de (StereoBM/SGBM), Canny'de ve görüntü okumada kullanılır.

# %%
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# Notebook week10 klasöründen ya da repo kökünden çalışabilir
KLASOR = Path('.') if Path.cwd().name == 'week10' else Path('week10')
if not KLASOR.is_dir():
    KLASOR = Path('.')
VARLIK = KLASOR / 'assets'
CIKTI = KLASOR / 'results'
VARLIK.mkdir(exist_ok=True)
CIKTI.mkdir(exist_ok=True)

plt.rcParams.update({'figure.dpi': 80, 'axes.titlesize': 10})

# %% [markdown]
# ## 0. Veri ve ölçüt
#
# Ödev, `tsukuba.zip` içindeki 1. ve 3. görüntüyü istiyor: `scene1.row3.col1.ppm` ve `scene1.row3.col3.ppm`.
# İki görüntü aynı satırda (row3), yatayda iki kamera adımı aralıklı çekilmiş ve zaten rektifiye; yani bir noktanın
# iki görüntüdeki karşılığı aynı satırdadır, arama yalnızca yatayda yapılır.
#
# Zip'teki gerçek fark (`truedisp.row3.col3.pgm`) **col3** görüntüsü için ve **komşu** kamera çifti için verilmiş,
# 16 ile ölçeklenmiş olarak saklanıyor. col3'teki bir nokta col1'de daha sağda görünür (`x + d`). col1–col3 arasında
# iki adım olduğu için bizim çiftimizdeki fark `truedisp / 16 × 2`'dir. Bu yüzden bütün haritaları **col3 referanslı**
# hesaplıyorum: col3'teki her piksel için col1'de `x + d` aranır.
#
# Dosyalar `assets/` altında PNG olarak duruyor; yoksa zip Middlebury'den indirilir.

# %%
DOSYA_ADLARI = {
    'scene1.row3.col1.ppm': 'tsukuba_col1.png',
    'scene1.row3.col3.ppm': 'tsukuba_col3.png',
    'truedisp.row3.col3.pgm': 'tsukuba_truedisp_col3.png',
}
if not all((VARLIK / hedef).exists() for hedef in DOSYA_ADLARI.values()):
    adres = 'https://vision.middlebury.edu/stereo/data/scenes2001/data/tsukuba/tsukuba.zip'
    with urllib.request.urlopen(adres) as yanit:
        arsiv = zipfile.ZipFile(io.BytesIO(yanit.read()))
    for kaynak, hedef in DOSYA_ADLARI.items():
        veri = np.frombuffer(arsiv.read(kaynak), np.uint8)
        cv2.imwrite(str(VARLIK / hedef), cv2.imdecode(veri, cv2.IMREAD_UNCHANGED))

renkli_col1 = cv2.imread(str(VARLIK / 'tsukuba_col1.png'))
renkli_col3 = cv2.imread(str(VARLIK / 'tsukuba_col3.png'))
col1 = cv2.cvtColor(renkli_col1, cv2.COLOR_BGR2GRAY).astype(np.float32)
col3 = cv2.cvtColor(renkli_col3, cv2.COLOR_BGR2GRAY).astype(np.float32)
gercek = cv2.imread(str(VARLIK / 'tsukuba_truedisp_col3.png'), cv2.IMREAD_GRAYSCALE).astype(np.float32) * 2 / 16
bilinen = gercek > 0
YUK, GEN = col3.shape
D_MAKS = 32          # gerçek fark en çok 28 px; StereoBM 16'nın katı istediği için 32
print(f'Görüntü {GEN}×{YUK}; gerçek fark {gercek[bilinen].min():.0f}–{gercek.max():.0f} px; '
      f'gerçek farkı bilinen piksel oranı %{100 * bilinen.mean():.1f}')

# %% [markdown]
# **Ölçüt.** Her harita için şu üç sayıyı veriyorum (yalnızca gerçek farkı bilinen piksellerde):
#
# * **Hata > 2 px oranı** (`kötü %`): hatası 2 pikselden büyük olan **veya hiç değer verilmemiş** piksellerin oranı.
#   Bu çiftte 2 px, Middlebury'nin komşu kamera ölçeğindeki 1 px'lik standart eşiğine denk.
# * **RMSE**: değer verilen piksellerde hatanın karekök ortalaması (büyük hataları daha çok cezalandırır).
# * **Kapsama %**: değer verilen piksellerin oranı (OpenCV ve tutarlılık kontrolü emin olmadığı pikselleri boş bırakır).

# %%
def olc(fark, alan=None):
    """Bir fark haritasını gerçek farkla karşılaştırır. NaN = değer yok."""
    gecerli = bilinen if alan is None else (bilinen & alan)
    tahmin, dogru = fark[gecerli], gercek[gecerli]
    var = np.isfinite(tahmin)
    hata = np.abs(tahmin - dogru)
    kotu = (~var) | (hata > 2)
    return {'kotu': 100 * kotu.mean(),
            'rmse': float(np.sqrt(np.mean(hata[var] ** 2))) if var.any() else float('nan'),
            'kapsama': 100 * var.mean()}


def satir(ad, fark, sure_ms=None, alan=None):
    m = olc(fark, alan)
    sure = '' if sure_ms is None else f'{sure_ms:9.1f} ms'
    print(f'{ad:42s} kötü %{m["kotu"]:5.1f}   RMSE {m["rmse"]:5.2f} px   kapsama %{m["kapsama"]:5.1f} {sure}')
    return m


def harita_ciz(eksen, fark, baslik):
    renk = plt.get_cmap('turbo').copy()
    renk.set_bad('#202020')
    goruntu = eksen.imshow(np.ma.masked_invalid(fark), cmap=renk, vmin=0, vmax=D_MAKS)
    eksen.set_title(baslik)
    eksen.axis('off')
    return goruntu


def zamanla(fonksiyon, tekrar=3):
    """Fonksiyonu bir kez ısındırıp `tekrar` kez çalıştırır; sonucu ve ortalama süreyi (ms) döndürür."""
    fonksiyon()
    bas = time.perf_counter()
    for _ in range(tekrar):
        sonuc = fonksiyon()
    return sonuc, (time.perf_counter() - bas) / tekrar * 1000


fig, eksen = plt.subplots(1, 3, figsize=(15, 4.2))
eksen[0].imshow(cv2.cvtColor(renkli_col1, cv2.COLOR_BGR2RGB))
eksen[0].set_title('col1 (1. görüntü)')
eksen[1].imshow(cv2.cvtColor(renkli_col3, cv2.COLOR_BGR2RGB))
eksen[1].set_title('col3 (3. görüntü, referans)')
for e in eksen[:2]:
    e.axis('off')
cb = harita_ciz(eksen[2], np.where(bilinen, gercek, np.nan), 'Gerçek fark (gri = bilinmiyor)')
fig.colorbar(cb, ax=eksen[2], fraction=0.035, label='fark (px)')
plt.tight_layout()
plt.savefig(CIKTI / '00_veri.png', dpi=80)
plt.show()

# %% [markdown]
# ## 1. OpenCV `StereoBM` ve `StereoSGBM`
#
# İki eşleştirici de **sol** görüntüyü referans alır ve karşılığı diğer görüntüde **sola** doğru (`x − d`) arar.
# Bizim referansımız col3 ve karşılık col1'de **sağda** (`x + d`). İki görüntüyü yatay olarak aynalarsam yön tersine
# döner: aynalanmış col3'teki nokta aynalanmış col1'de solda görünür. Bu yüzden OpenCV'ye (aynalı col3, aynalı col1)
# veriyorum ve çıkan haritayı geri aynalıyorum. Çıktı `int16` ve 16 ile çarpılmış; negatif değer "eşleşme yok" demek.

# %%
def opencv_col3_referans(eslestirici):
    sol = np.ascontiguousarray(col3[:, ::-1]).astype(np.uint8)
    sag = np.ascontiguousarray(col1[:, ::-1]).astype(np.uint8)
    ham = eslestirici.compute(sol, sag)[:, ::-1].astype(np.float32) / 16.0
    return np.where(ham >= 0, ham, np.nan)


stereo_bm = cv2.StereoBM_create(numDisparities=D_MAKS, blockSize=15)
SGBM_BLOK = 5
stereo_sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=D_MAKS, blockSize=SGBM_BLOK,
                                    P1=8 * SGBM_BLOK ** 2, P2=32 * SGBM_BLOK ** 2, disp12MaxDiff=1,
                                    uniquenessRatio=10, speckleWindowSize=80, speckleRange=2,
                                    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

tablo = {}   # yöntem adı -> (harita, süre ms); sondaki karşılaştırmada tekrar kullanılır
for ad, es in [('OpenCV StereoBM (blok 15)', stereo_bm), ('OpenCV StereoSGBM (blok 5)', stereo_sgbm)]:
    harita, sure = zamanla(lambda es=es: opencv_col3_referans(es), tekrar=10)
    tablo[ad] = (harita, sure)
    satir(ad, harita, sure)

fig, eksen = plt.subplots(1, 3, figsize=(15, 4.2))
harita_ciz(eksen[0], np.where(bilinen, gercek, np.nan), 'Gerçek fark')
harita_ciz(eksen[1], tablo['OpenCV StereoBM (blok 15)'][0], 'StereoBM, blok 15')
cb = harita_ciz(eksen[2], tablo['OpenCV StereoSGBM (blok 5)'][0], 'StereoSGBM, blok 5')
fig.colorbar(cb, ax=eksen, fraction=0.02, label='fark (px)')
plt.savefig(CIKTI / '01_opencv_bm_sgbm.png', dpi=80, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### Renklerin anlamı ve derinlik
#
# * Renk, pikselin iki görüntü arasında kaç piksel kaydığını (fark, *disparity*) gösterir. `turbo` ölçeğinde kırmızıya
#   yakın renkler **büyük fark = kameraya yakın** (öndeki lamba, heykel başı), maviye yakın renkler **küçük fark = uzak**
#   (arka plandaki raf ve duvar) demektir. Koyu gri, eşleştiricinin değer vermediği piksellerdir: sol kenardaki şerit
#   (col1'de karşılığı görüntü dışında kalır), örtülme (*occlusion*) bölgeleri ve dokusuz yüzeyler.
# * **Gerçek derinlik vermez, yalnızca göreli sıralama verir.** Derinlik `Z = f · B / d` ile bulunur; bunun için odak
#   uzaklığı `f` (piksel cinsinden) ve iki kamera arasındaki uzaklık `B` gerekir, yani kalibrasyon. Tsukuba'da bu değerler
#   verilmediği için harita "hangi nesne daha yakın" sorusunu cevaplar, "kaç metre" sorusunu cevaplamaz. Ayrıca `Z`, `d` ile
#   ters orantılı olduğu için 1 piksellik fark hatası uzak nesnelerde (küçük `d`) çok daha büyük bir derinlik hatasına
#   dönüşür; `d`'yi 0'a yakın olan piksellerde derinlik neredeyse belirsizdir.
# * StereoBM sabit 15×15 pencerede yalnızca en iyi eşleşmeyi seçer; emin olmadığı pikselleri boş bırakır ve nesne
#   kenarlarını pencere boyunca "şişirir". StereoSGBM ise komşu piksellerin farkları arasındaki atlamalara ceza verir
#   (Bölüm 4'te kendim yazıyorum), bu yüzden düz yüzeylerde daha temiz, kenarlarda daha keskindir.

# %% [markdown]
# ## 2. Kendi blok eşleştiricim (StereoBM kullanmadan)
#
# Fikir: col3'teki her `(y, x)` pikseli için çevresindeki `k×k` pencereyi, col1'de aynı satırda `x + d` merkezli
# pencerelerle (`d = 0 … D_MAKS−1`) karşılaştır; maliyeti en küçük `d`'yi seç (*winner takes all*).
#
# Uygulama:
# 1. `sliding_window_view` ile iki görüntünün **bütün** `k×k` pencerelerini kopyasız bir 4B görünüm olarak alıyorum:
#    `P[y, x]` = (y, x) merkezli pencere. Böylece bir benzerlik fonksiyonu tek bir pencere çifti için yazılır ve aynı
#    kod bütün pikseller için bir kerede çalışır.
# 2. Her `d` için col1'in pencere görünümünü `d` sütun kaydırıp maliyet fonksiyonunu çağırıyorum; sonuç
#    `M[d, y, x]` maliyet hacmi.
# 3. `argmin` ile fark; en küçük maliyetin iki komşusuna parabol oturtarak **alt-piksel** düzeltme.
# 4. İsteğe bağlı **teklik (uniqueness) testi**: en iyi maliyet ikinci en iyiden (komşu `d`'ler hariç) yeterince
#    küçük değilse piksel boş bırakılır.
#
# Görüntü dışına taşan pencereler için kenarlar yansıtılarak dolduruldu; col1'de `x + d` görüntü dışındaysa maliyet
# sonsuz kabul edilir.

# %%
def pencereler(goruntu, k):
    """Her pikselin k×k komşuluğunu (y, x, k, k) şeklinde, kopyasız bir görünüm olarak döndürür."""
    yarim = k // 2
    dolu = np.pad(goruntu, yarim, mode='reflect')
    return sliding_window_view(dolu, (k, k))


def sad(a, b):
    """Mutlak farklar toplamı: küçük = benzer."""
    return np.abs(a - b).sum(axis=(-2, -1))


def maliyet_hacmi(benzerlik, k, referans=None, hedef=None, d_maks=D_MAKS):
    """M[d, y, x]: col3'teki (y, x) penceresi ile col1'deki (y, x+d) penceresinin maliyeti."""
    referans = col3 if referans is None else referans
    hedef = col1 if hedef is None else hedef
    p_ref, p_hdf = pencereler(referans, k), pencereler(hedef, k)
    yuk, gen = referans.shape
    hacim = np.full((d_maks, yuk, gen), np.inf, np.float32)
    for d in range(d_maks):
        hacim[d, :, :gen - d] = benzerlik(p_ref[:, :gen - d], p_hdf[:, d:])
    return hacim


def kazanan_fark(hacim, alt_piksel=True, teklik=None):
    """Maliyet hacminden fark haritası: argmin + parabol ile alt-piksel + isteğe bağlı teklik testi."""
    d_sayisi = hacim.shape[0]
    en_iyi = np.argmin(hacim, axis=0)
    fark = en_iyi.astype(np.float32)
    if alt_piksel:
        ic = (en_iyi > 0) & (en_iyi < d_sayisi - 1)
        y, x = np.nonzero(ic)
        d = en_iyi[ic]
        c0, c1, c2 = hacim[d - 1, y, x], hacim[d, y, x], hacim[d + 1, y, x]
        payda = c0 - 2 * c1 + c2
        uygun = np.isfinite(payda) & (payda > 1e-6)
        duzeltme = np.zeros_like(c1)
        duzeltme[uygun] = 0.5 * (c0[uygun] - c2[uygun]) / payda[uygun]
        fark[y, x] += np.clip(duzeltme, -0.5, 0.5)
    if teklik is not None:
        maske_disi = hacim.copy()
        y, x = np.indices(en_iyi.shape)
        for kom in (-1, 0, 1):
            dd = np.clip(en_iyi + kom, 0, d_sayisi - 1)
            maske_disi[dd, y, x] = np.inf
        ikinci = maske_disi.min(axis=0)
        birinci = hacim[en_iyi, y, x]
        fark[birinci * (1 + teklik) > ikinci] = np.nan
    fark[~np.isfinite(hacim.min(axis=0))] = np.nan
    return fark


def blok_eslestir(k=9, benzerlik=sad, teklik=None, **ayar):
    return kazanan_fark(maliyet_hacmi(benzerlik, k, **ayar), teklik=teklik)


bm_sonuclari = {}
for k in (5, 9, 15):
    harita, sure = zamanla(lambda k=k: blok_eslestir(k), tekrar=1)
    bm_sonuclari[k] = harita
    tablo[f'Kendi BM, SAD {k}×{k}'] = (harita, sure)
    satir(f'Kendi BM, SAD {k}×{k}', harita, sure)

harita_teklik = blok_eslestir(9, teklik=0.15)
satir('Kendi BM, SAD 9×9 + teklik testi (%15)', harita_teklik)

# Doğrulama: alt-piksel düzeltmesi kapalıyken 9×9 SAD sonucunu, aynı şeyi iç içe döngüyle yapan yavaş bir
# sürümle küçük bir bölgede karşılaştırıyorum.
def yavas_blok_eslestir(y0, y1, x0, x1, k=9):
    yarim = k // 2
    ref = np.pad(col3, yarim, mode='reflect')
    hdf = np.pad(col1, yarim, mode='reflect')
    sonuc = np.zeros((y1 - y0, x1 - x0), np.int32)
    for y in range(y0, y1):
        for x in range(x0, x1):
            pencere = ref[y:y + k, x:x + k]
            maliyetler = [np.abs(pencere - hdf[y:y + k, x + d:x + d + k]).sum() if x + d < GEN else np.inf
                          for d in range(D_MAKS)]
            sonuc[y - y0, x - x0] = int(np.argmin(maliyetler))
    return sonuc


hizli = np.argmin(maliyet_hacmi(sad, 9), axis=0)[120:150, 100:160]
yavas = yavas_blok_eslestir(120, 150, 100, 160)
print(f'Doğrulama (30×60 bölge): vektörize ve döngülü sürüm {np.sum(hizli != yavas)} pikselde farklı')

fig, eksen = plt.subplots(1, 4, figsize=(19, 4))
for e, k in zip(eksen, (5, 9, 15)):
    m = olc(bm_sonuclari[k])
    harita_ciz(e, bm_sonuclari[k], f'Kendi BM, SAD {k}×{k}  (kötü %{m["kotu"]:.1f})')
m = olc(harita_teklik)
cb = harita_ciz(eksen[3], harita_teklik, f'9×9 + teklik testi  (kapsama %{m["kapsama"]:.0f})')
fig.colorbar(cb, ax=eksen, fraction=0.015, label='fark (px)')
plt.savefig(CIKTI / '02_kendi_blok_eslestirme.png', dpi=80, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### Bölüm 2 — Gözlem
#
# * **Pencere boyutu** bir ödünleşimdir. 5×5 pencere ince yapıları (lamba kolu) korur ama dokusuz bölgelerde gürültülü
#   noktalar üretir; 15×15 pencere düz bölgeleri temizler ama nesne sınırlarını pencere yarısı kadar dışarı taşırır
#   (*foreground fattening*) ve ince yapıları siler. Bu sahnede hata oranı pencere büyüdükçe düşüyor (%23 → %17 → %15),
#   çünkü sahnenin büyük kısmı geniş düz yüzeylerden oluşuyor; buna karşılık 15×15 haritada lamba kolu neredeyse kayboluyor.
#   Bölüm 3 ve 5'te ortadaki 9×9'u kullanıyorum.
# * **Teklik testi** belirsiz eşleşmeleri (tekrarlı doku, dokusuz yüzey, örtülme) boş bırakır: değer verilen piksellerde
#   RMSE 3,9'dan 2,75 px'e iner, karşılığında kapsama %82'ye düşer (boşlar kötü sayıldığı için kötü % yükselir).
#   StereoBM'nin boş pikselleri de aynı türden bir testten gelir.
# * Vektörize sürüm, döngülü sürümle aynı sonucu verir; fark yalnızca hızdadır.

# %% [markdown]
# ## 3. Benzerlik ölçüleri: SAD, SSD, ZNCC
#
# Üç fonksiyonun **imzası aynıdır**: `f(a, b) -> maliyet`; `a` ve `b` pencere yığınlarıdır, son iki eksen pencerenin
# kendisidir. Hepsi "küçük = daha benzer" dönecek şekilde yazıldı (ZNCC bir benzerlik olduğu için `1 − ZNCC`
# döndürülür). Böylece `blok_eslestir(..., benzerlik=zncc)` diyerek fonksiyonu parametre olarak veriyorum. C++'ta aynı şey
# `using Maliyet = float (*)(const cv::Mat&, const cv::Mat&);` tanımı ve `blokEslestir(..., Maliyet f)` imzasıyla bir
# fonksiyon işaretçisi (function pointer) olarak yapılır.
#
# İkinci test: col1'in parlaklığını ve kontrastını değiştiriyorum (`0,6 · I + 50`). Gerçek kameralarda iki görüntünün
# pozlaması hiçbir zaman birebir aynı değildir; bu deney hangi ölçünün buna dayanıklı olduğunu gösterir.

# %%
def ssd(a, b):
    """Kare farklar toplamı: büyük farkları daha çok cezalandırır."""
    fark = a - b
    return (fark * fark).sum(axis=(-2, -1))


def zncc(a, b):
    """1 − sıfır ortalamalı normalize çapraz korelasyon: 0 = aynı desen, 2 = ters desen."""
    a0 = a - a.mean(axis=(-2, -1), keepdims=True)
    b0 = b - b.mean(axis=(-2, -1), keepdims=True)
    pay = (a0 * b0).sum(axis=(-2, -1))
    payda = np.sqrt((a0 * a0).sum(axis=(-2, -1)) * (b0 * b0).sum(axis=(-2, -1))) + 1e-6
    return 1.0 - pay / payda


col1_pozlama = np.clip(0.6 * col1 + 50, 0, 255).astype(np.float32)
olcum3 = {}
haritalar3 = {}
for ad, fonk in [('SAD', sad), ('SSD', ssd), ('ZNCC', zncc)]:
    for kosul, hedef in [('aynı pozlama', col1), ('col1 = 0,6·I + 50', col1_pozlama)]:
        harita, sure = zamanla(lambda f=fonk, h=hedef: blok_eslestir(9, f, hedef=h), tekrar=1)
        haritalar3[(ad, kosul)] = harita
        olcum3[(ad, kosul)] = (olc(harita), sure)
        satir(f'{ad} 9×9, {kosul}', harita, sure)
    tablo[f'Kendi BM, {ad} 9×9'] = (haritalar3[(ad, 'aynı pozlama')], olcum3[(ad, 'aynı pozlama')][1])

fig, eksen = plt.subplots(2, 3, figsize=(15, 8.2))
for j, ad in enumerate(('SAD', 'SSD', 'ZNCC')):
    for i, kosul in enumerate(('aynı pozlama', 'col1 = 0,6·I + 50')):
        m = olcum3[(ad, kosul)][0]
        cb = harita_ciz(eksen[i, j], haritalar3[(ad, kosul)], f'{ad}, {kosul}: kötü %{m["kotu"]:.1f}')
fig.colorbar(cb, ax=eksen, fraction=0.015, label='fark (px)')
plt.savefig(CIKTI / '03_sad_ssd_zncc.png', dpi=80, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### Bölüm 3 — Avantaj / dezavantaj tablosu
#
# | Ölçü | Tanım (pencere `a`, `b`) | Avantaj | Dezavantaj |
# | --- | --- | --- | --- |
# | **SAD** | `Σ \|a − b\|` | En ucuz işlem (çıkarma + mutlak değer); aykırı piksellere SSD'den daha az duyarlı; donanımda (SIMD, FPGA) kolay | Parlaklık/kontrast farkına dayanıksız: kamera pozlaması değişince maliyetler kayar ve yanlış eşleşme artar |
# | **SSD** | `Σ (a − b)²` | Türevlenebilir, istatistiksel yorumu var (Gauss gürültüsü altında en olası eşleşme); büyük farkları güçlü cezalandırır | Aykırı değerlere ve örtülmeye SAD'den daha duyarlı; parlaklık farkına yine dayanıksız; kare alma biraz daha pahalı |
# | **ZNCC** | `1 − Σ a₀b₀ / √(Σ a₀² Σ b₀²)`, `a₀ = a − ā` | Doğrusal parlaklık ve kontrast değişimine (`b = α·a + β`) karşı tamamen değişmez; sonuç [0, 2] aralığında, eşiklemesi kolay | En pahalısı (ortalama, varyans, bölme); dokusuz pencerede payda ≈ 0, sonuç kararsız; doğrusal olmayan ışık değişimlerinde yine bozulur |
#
# Ölçümler (yukarıdaki çıktı) tabloyu doğruluyor: aynı pozlamada üç ölçü birbirine yakın; col1'in pozlaması
# değişince SAD ve SSD'nin hata oranı büyük ölçüde artarken ZNCC neredeyse aynı kalıyor. ZNCC'nin bedeli hesap süresidir.

# %% [markdown]
# ## 4. Kendi Semi-Global Matching (SGM / ödevdeki adıyla "SGBC") gerçeklemem
#
# Blok eşleştirmede her piksel komşularından habersiz karar verir. SGM bunun yerine şu enerjiyi küçültmeye çalışır:
#
# $$E(D) = \sum_p C(p, D_p) + \sum_{q \in N(p)} P_1 \,[|D_p - D_q| = 1] + \sum_{q \in N(p)} P_2 \,[|D_p - D_q| > 1]$$
#
# Tüm görüntüde bunu tam çözmek zordur; SGM enerjiyi birkaç doğrultudaki 1B yollar boyunca dinamik programlama ile
# yaklaşık çözer. Her doğrultu `r` için:
#
# $$L_r(p, d) = C(p, d) + \min\big(L_r(p-r, d),\; L_r(p-r, d\pm1) + P_1,\; \min_k L_r(p-r, k) + P_2\big) - \min_k L_r(p-r, k)$$
#
# Bütün yolların toplamı `S(p, d) = Σ_r L_r(p, d)` alınır ve fark `argmin_d S` olur.
#
# Benim gerçeklemem:
# * **Veri maliyeti:** 5×5 **Census** dönüşümü + Hamming uzaklığı. Census her pikselin komşularını merkezden büyük/küçük
#   diye bitlere çevirir; parlaklığın sıralaması korunduğu sürece maliyet değişmez. (İstenirse SAD hacmi de verilebilir;
#   ikisini de deniyorum.)
# * **8 doğrultu:** yatay, dikey ve iki çapraz eksenin iki yönü. Her doğrultuda görüntü satır satır (ya da sütun sütun)
#   ilerlenir, bir önceki satırın sonucu doğrultuya göre bir piksel kaydırılarak kullanılır; yani bir adımda bütün bir
#   satır vektörel olarak güncellenir.
# * **Son işlem:** alt-piksel parabolü ve sol–sağ tutarlılık kontrolü (col1 referanslı harita da hesaplanır; iki harita
#   1 pikselden fazla uyuşmuyorsa piksel örtülme kabul edilip boş bırakılır).

# %%
def census(goruntu, k=5):
    """k×k census: komşu < merkez ise 1. Sonuç her piksel için (k*k-1) bitlik bir bool vektör."""
    p = pencereler(goruntu, k).reshape(*goruntu.shape, k * k)
    merkez = p[..., k * k // 2:k * k // 2 + 1]
    bitler = p < merkez
    return np.delete(bitler, k * k // 2, axis=-1)


def census_hacmi(referans, hedef, d_maks=D_MAKS, yon=+1, k=5):
    """M[d, y, x] = Hamming(census_ref(y, x), census_hedef(y, x + yon*d))."""
    c_ref, c_hdf = census(referans, k), census(hedef, k)
    yuk, gen = referans.shape
    hacim = np.full((d_maks, yuk, gen), np.nan, np.float32)
    for d in range(d_maks):
        if yon > 0:
            hacim[d, :, :gen - d] = (c_ref[:, :gen - d] != c_hdf[:, d:]).sum(axis=-1)
        else:
            hacim[d, :, d:] = (c_ref[:, d:] != c_hdf[:, :gen - d]).sum(axis=-1)
    # Görüntü dışına düşen d'ler: o pikselin geçerli en büyük maliyeti (yolları bozmamak için sonsuz kullanmıyorum)
    en_buyuk = np.nanmax(hacim, axis=0, keepdims=True)
    return np.where(np.isnan(hacim), en_buyuk, hacim)


def yol_topla(hacim, dy, dx, P1, P2):
    """(dy, dx) doğrultusundaki yol maliyeti L_r(p, d); sonuç (y, x, d) düzeninde.

    Görüntü, yolun ilerlediği eksen boyunca adım adım taranır ve her adımda bütün bir satır (ya da sütun) birlikte
    güncellenir. Çapraz yollarda bir önceki satır, x yönünde bir piksel kaydırılarak kullanılır.
    """
    C = np.moveaxis(hacim, 0, -1)                     # (y, x, d)
    yatay = dy == 0
    if yatay:                                          # yatay yol: sütunlar boyunca ilerlenir
        C = C.transpose(1, 0, 2)
        adim, kayma = dx, 0
    else:
        adim, kayma = dy, dx
    if adim < 0:                                       # geriye giden yol: ekseni ters çevirip ileri tara
        C = C[::-1]
    L = np.empty_like(C)
    L[0] = C[0]
    for i in range(1, C.shape[0]):
        onceki = L[i - 1]
        if kayma > 0:                                  # (y-1, x-1) -> (y, x)
            onceki = np.concatenate([C[i, :1], onceki[:-1]])
        elif kayma < 0:                                # (y-1, x+1) -> (y, x)
            onceki = np.concatenate([onceki[1:], C[i, -1:]])
        en_kucuk = onceki.min(axis=1, keepdims=True)
        bir_asagi = np.pad(onceki[:, :-1], ((0, 0), (1, 0)), constant_values=np.inf)    # L(p-r, d-1)
        bir_yukari = np.pad(onceki[:, 1:], ((0, 0), (0, 1)), constant_values=np.inf)    # L(p-r, d+1)
        L[i] = C[i] + np.minimum(np.minimum(onceki, np.minimum(bir_asagi, bir_yukari) + P1),
                                 en_kucuk + P2) - en_kucuk
    if adim < 0:
        L = L[::-1]
    if yatay:
        L = L.transpose(1, 0, 2)
    return L


DOGRULTULAR_8 = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def sgm_toplam(hacim, P1, P2, dogrultular=DOGRULTULAR_8):
    """S(p, d) = Σ_r L_r(p, d); (d, y, x) düzeninde döndürür."""
    toplam = np.zeros(hacim.shape[1:] + hacim.shape[:1], np.float32)
    for dy, dx in dogrultular:
        toplam += yol_topla(hacim, dy, dx, P1, P2)
    return np.moveaxis(toplam, -1, 0)


def sol_sag_tutarlilik(fark_col3, fark_col1, esik=1.0):
    """col3'teki (y, x) için bulunan d, col1'deki (y, x+d) pikselinin bulduğu fark ile uyuşmalı."""
    yuk, gen = fark_col3.shape
    y, x = np.indices(fark_col3.shape)
    sonuc = fark_col3.copy()
    gecerli = np.isfinite(fark_col3)
    hedef_x = np.clip(np.round(x + np.nan_to_num(fark_col3)).astype(int), 0, gen - 1)
    karsi = fark_col1[y, hedef_x]
    tutarsiz = gecerli & (~np.isfinite(karsi) | (np.abs(fark_col3 - karsi) > esik))
    sonuc[tutarsiz] = np.nan
    return sonuc


def sgm(P1=8.0, P2=96.0, maliyet='census', dogrultular=DOGRULTULAR_8, tutarlilik=True):
    """Kendi SGM'im. maliyet: 'census' (5×5 census + Hamming) ya da 'sad' (5×5 SAD)."""
    if maliyet == 'census':
        hacim3 = census_hacmi(col3, col1, yon=+1)
        hacim1 = census_hacmi(col1, col3, yon=-1) if tutarlilik else None
    else:
        hacim3 = maliyet_hacmi(sad, 5) / 25.0
        hacim3[~np.isfinite(hacim3)] = np.nanmax(hacim3[np.isfinite(hacim3)])
        hacim1 = None
        if tutarlilik:
            p1, p3 = pencereler(col1, 5), pencereler(col3, 5)
            hacim1 = np.full_like(hacim3, hacim3.max())
            for d in range(D_MAKS):
                hacim1[d, :, d:] = sad(p1[:, d:], p3[:, :GEN - d]) / 25.0
    fark = kazanan_fark(sgm_toplam(hacim3, P1, P2, dogrultular))
    if tutarlilik:
        fark1 = np.argmin(sgm_toplam(hacim1, P1, P2, dogrultular), axis=0).astype(np.float32)
        fark = sol_sag_tutarlilik(fark, fark1)
    return fark


SGM_P1, SGM_P2 = 16, 64      # census maliyeti 0–24 aralığında; cezalar bu ölçeğe göre seçildi (aşağıdaki tarama)
sgm_haritasi, sure = zamanla(lambda: sgm(SGM_P1, SGM_P2, tutarlilik=False), tekrar=1)
tablo[f'Kendi SGM, census, 8 yol, P1={SGM_P1}, P2={SGM_P2}'] = (sgm_haritasi, sure)
satir(f'Kendi SGM, census, 8 yol, P1={SGM_P1}, P2={SGM_P2}', sgm_haritasi, sure)
sgm_tutarli, sure = zamanla(lambda: sgm(SGM_P1, SGM_P2), tekrar=1)
tablo['Kendi SGM + sol–sağ tutarlılık'] = (sgm_tutarli, sure)
satir('  aynısı + sol–sağ tutarlılık kontrolü', sgm_tutarli, sure)
satir('  aynısı, yalnız 4 yol (yatay + dikey)', sgm(SGM_P1, SGM_P2, dogrultular=DOGRULTULAR_8[:4], tutarlilik=False))
satir(f'Kendi SGM, SAD 5×5 maliyeti, P1=8, P2=96', sgm(8, 96, maliyet='sad', tutarlilik=False))

fig, eksen = plt.subplots(1, 3, figsize=(15, 4.2))
harita_ciz(eksen[0], tablo['Kendi BM, SAD 9×9'][0], f'Kendi BM 9×9: kötü %{olc(tablo["Kendi BM, SAD 9×9"][0])["kotu"]:.1f}')
harita_ciz(eksen[1], sgm_haritasi, f'Kendi SGM: kötü %{olc(sgm_haritasi)["kotu"]:.1f}')
cb = harita_ciz(eksen[2], sgm_tutarli, f'SGM + tutarlılık: RMSE {olc(sgm_tutarli)["rmse"]:.2f} px')
fig.colorbar(cb, ax=eksen, fraction=0.02, label='fark (px)')
plt.savefig(CIKTI / '04_kendi_sgm.png', dpi=80, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### Yumuşaklık (smoothness) parametreleri P1 ve P2
#
# `P1` ve `P2` maliyete eklenen **yumuşaklık terimidir**: komşu iki pikselin farkı 1 değişirse `P1`, daha çok
# değişirse `P2` kadar ceza ödenir.
# * `P1` küçük eğimleri (yana yatık yüzeyler, yavaş değişen derinlik) yönetir. Çok küçükse eğimli yüzeyler gürültülü
#   olur; çok büyükse eğimli yüzeyler basamaklara döner.
# * `P2` derinlik **süreksizliklerini** (nesne sınırlarını) yönetir. Büyük `P2` gürültüyü bastırır ve dokusuz bölgeleri
#   komşulardan doldurur, ama gerçek sınırları da silip ince nesneleri (lamba kolu) arka plana katar.
# * `P1 = P2 = 0` ise yumuşaklık yoktur ve SGM, tek pikselli census maliyetiyle yapılan bir blok eşleştirmeye iner.
#
# Aşağıda `P1 × P2` ızgarasında hata oranını ölçüyorum (tutarlılık kontrolü kapalı, bütün pikseller sayılıyor) ve dört
# uç ayarı görüntü olarak karşılaştırıyorum.

# %%
P1_LISTE = [0, 2, 4, 8, 16, 32, 64]
P2_LISTE = [0, 16, 32, 64, 96, 160, 320, 640]
izgara = np.full((len(P1_LISTE), len(P2_LISTE)), np.nan)
hacim_census = census_hacmi(col3, col1, yon=+1)
for i, p1 in enumerate(P1_LISTE):
    for j, p2 in enumerate(P2_LISTE):
        if p2 < p1:          # P2 ≥ P1 olmalı (büyük atlama küçükten daha pahalı)
            continue
        izgara[i, j] = olc(kazanan_fark(sgm_toplam(hacim_census, p1, p2)))['kotu']
en_iyi = np.unravel_index(np.nanargmin(izgara), izgara.shape)
print(f'En iyi: P1={P1_LISTE[en_iyi[0]]}, P2={P2_LISTE[en_iyi[1]]} -> kötü %{izgara[en_iyi]:.1f}')

ayarlar = [(0, 0), (2, 16), (16, 64), (32, 640)]
fig = plt.figure(figsize=(21, 5.6))
duzen = fig.add_gridspec(1, 5, width_ratios=[1.5, 1, 1, 1, 1], wspace=0.08)
izgara_ekseni = fig.add_subplot(duzen[0])
izgara_ekseni.imshow(izgara, cmap='magma_r', aspect='auto')
izgara_ekseni.set_xticks(range(len(P2_LISTE)), P2_LISTE)
izgara_ekseni.set_yticks(range(len(P1_LISTE)), P1_LISTE)
izgara_ekseni.set_xlabel('P2')
izgara_ekseni.set_ylabel('P1')
izgara_ekseni.set_title('Kendi SGM (census, 8 yol): kötü piksel %')
for i in range(len(P1_LISTE)):
    for j in range(len(P2_LISTE)):
        if np.isfinite(izgara[i, j]):
            izgara_ekseni.text(j, i, f'{izgara[i, j]:.1f}', ha='center', va='center', fontsize=8,
                               color='white' if izgara[i, j] > 25 else 'black')
for n, (p1, p2) in enumerate(ayarlar):
    e = fig.add_subplot(duzen[n + 1])
    harita = kazanan_fark(sgm_toplam(hacim_census, p1, p2))
    harita_ciz(e, harita, f'P1={p1}, P2={p2}\nkötü %{olc(harita)["kotu"]:.1f}')
plt.savefig(CIKTI / '04_sgm_yumusaklik.png', dpi=80, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### Bölüm 4 — Gözlem
#
# * Ceza yokken (`P1 = P2 = 0`) harita, tek piksellik census eşleşmesinin gürültüsünü olduğu gibi taşır (hata ~%51).
#   Census maliyeti 0–24 aralığında olduğu için cezalar da bu ölçekte anlamlıdır.
# * Küçük cezalar bile (`P1 = 2, P2 = 16`) yollar boyunca bilgi yaydığı için hatayı ~%11'e indirir. En iyi bölge
#   `P1 ≈ 8–32`, `P2 ≈ 32–96` aralığıdır (~%7,4–8): düz yüzeyler (masa, arka duvar) tek renge oturur ve hata, aynı
#   ölçütle kendi blok eşleştiricimin (%15–23) ve OpenCV StereoSGBM'in yarısına yakındır.
# * `P2` çok büyüdüğünde (sağ sütunlar) harita aşırı düzleşir: lamba kolu ve kamera ayağı gibi ince yapılar arka plana
#   karışır, nesne sınırları yolların doğrultusunda taşar ve hata %17–19'a çıkar. `P1` = 0 iken ise eğimli yüzeyler küçük
#   adımlarla da cezasız değişemediği için `P2` ne olursa olsun hata %14–15'te kalır.
# * Kısacası yumuşaklık parametresi, "komşu pikseller büyük olasılıkla aynı derinlikte" önbilgisinin ne kadar güçlü
#   uygulanacağını belirler: az yumuşaklık gürültü, çok yumuşaklık kaybolan sınırlar demektir.
# * Bu sahnede 8 yol ile 4 yol arasındaki fark küçüktür (%7,7 / %7,8); çapraz yollar asıl olarak 4 yolun bıraktığı yatay
#   ve dikey çizgi artefaktlarını azaltır. Sol–sağ tutarlılık kontrolü, örtülen pikselleri boş bıraktığı için kötü %'yi
#   artırır (boşlar da kötü sayılıyor) ama değer verilen piksellerde RMSE'yi 3,0'dan 2,3 px'e düşürür.

# %% [markdown]
# ## 5. Ev ödevi — Kenar tabanlı seyrek (sparse) stereo
#
# Seyrek stereoda yalnızca **kenar pikselleri** eşleştirilir; çünkü kenarlarda doku vardır ve eşleşme güvenilirdir,
# dokusuz bölgelerde ise blok eşleştirme zaten belirsizdir.
#
# Adımlar:
# 1. col3'ü 5×5 Gauss ile yumuşatıp **Canny** (40 / 120) ile kenarları buluyorum.
# 2. Rektifiye çiftte arama yatay olduğu için **yataya yakın kenarlar** (gradyanı neredeyse dikey olan) eşleştirmede
#    belirsizdir: kenar boyunca kaydırınca pencere neredeyse değişmez. Bu yüzden ikinci bir küme olarak yalnızca
#    `|Gx| > |Gy|` olan (dikeye yakın) kenar piksellerini de ayrıca deniyorum.
# 3. Seçilen her kenar pikseli için Bölüm 2'deki **aynı** `sad` fonksiyonunu yalnızca o pikselin penceresine
#    uyguluyorum (`D_MAKS` aday), alt-piksel parabolü ve %10'luk teklik testi ile değer veriyorum.
#
# Karşılaştırma: aynı pencere (9×9 SAD) ile yoğun blok eşleştirme ve SGM. Hız için toplam süreyi (kenar bulma dahil),
# doğruluk için hem kendi piksellerindeki hatayı hem de yoğun yöntemlerin **aynı piksellerdeki** hatasını veriyorum.

# %%
def kenarlar():
    yumusak = cv2.GaussianBlur(col3.astype(np.uint8), (5, 5), 0)
    kenar = cv2.Canny(yumusak, 40, 120) > 0
    gx = cv2.Sobel(yumusak, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(yumusak, cv2.CV_32F, 0, 1, ksize=3)
    return kenar, kenar & (np.abs(gx) > np.abs(gy))


def seyrek_eslestir(alan, k=9, benzerlik=sad, teklik=0.10):
    """Yalnızca `alan` maskesindeki pikseller için fark; diğerleri NaN."""
    p_ref, p_hdf = pencereler(col3, k), pencereler(col1, k)
    y, x = np.nonzero(alan)
    maliyet = np.full((D_MAKS, len(y)), np.inf, np.float32)
    for d in range(D_MAKS):
        icerde = x + d < GEN
        maliyet[d, icerde] = benzerlik(p_ref[y[icerde], x[icerde]], p_hdf[y[icerde], x[icerde] + d])
    fark = kazanan_fark(maliyet[:, None, :], teklik=teklik)[0]
    harita = np.full(col3.shape, np.nan, np.float32)
    harita[y, x] = fark
    return harita


(kenar_tum, kenar_dikey), sure_kenar = zamanla(kenarlar, tekrar=5)
print(f'Canny kenarları piksellerin %{100 * kenar_tum.mean():.1f}, dikeye yakın olanlar %{100 * kenar_dikey.mean():.1f} '
      f'(kenar bulma {sure_kenar:.1f} ms)')

seyrek_tum, sure_tum = zamanla(lambda: seyrek_eslestir(kenar_tum), tekrar=3)
seyrek_dikey, sure_dikey = zamanla(lambda: seyrek_eslestir(kenar_dikey), tekrar=3)
yogun_bm, sure_bm = tablo['Kendi BM, SAD 9×9']
yogun_sgm, sure_sgm = sgm_haritasi, tablo[f'Kendi SGM, census, 8 yol, P1={SGM_P1}, P2={SGM_P2}'][1]

print('\nHız (ms, kenar bulma dahil):')
print(f'  seyrek, bütün kenarlar        {sure_kenar + sure_tum:8.1f}')
print(f'  seyrek, dikeye yakın kenarlar {sure_kenar + sure_dikey:8.1f}')
print(f'  yoğun BM 9×9 (bütün görüntü)  {sure_bm:8.1f}')
print(f'  yoğun SGM (bütün görüntü)     {sure_sgm:8.1f}')

seyrek_tablo = {}
for alan_adi, alan, seyrek in [('bütün kenarlar', kenar_tum, seyrek_tum), ('dikeye yakın kenarlar', kenar_dikey, seyrek_dikey)]:
    print(f'\nDoğruluk, {alan_adi} üzerinde:')
    seyrek_tablo[alan_adi] = {
        'seyrek 9×9 SAD + teklik': satir('  seyrek 9×9 SAD + teklik', seyrek, alan=alan),
        'yoğun BM 9×9': satir('  yoğun BM 9×9 (aynı pikseller)', yogun_bm, alan=alan),
        'yoğun SGM': satir('  yoğun SGM (aynı pikseller)', yogun_sgm, alan=alan),
    }
print('\nBütün görüntü üzerinde (seyrek yöntemin kapsaması):')
satir('  seyrek, bütün kenarlar', seyrek_tum)

fig, eksen = plt.subplots(1, 4, figsize=(20, 4.3))
eksen[0].imshow(col3, cmap='gray')
eksen[0].imshow(np.ma.masked_where(~kenar_tum, kenar_tum), cmap='autumn', alpha=0.9)
eksen[0].set_title('Canny kenarları (col3)')
eksen[0].axis('off')
genis = lambda h: cv2.dilate(np.nan_to_num(h, nan=-1), np.ones((2, 2))).astype(np.float32)
harita_ciz(eksen[1], np.where(genis(seyrek_tum) >= 0, genis(seyrek_tum), np.nan), 'Seyrek: bütün kenarlar')
harita_ciz(eksen[2], np.where(genis(seyrek_dikey) >= 0, genis(seyrek_dikey), np.nan), 'Seyrek: dikeye yakın kenarlar')
cb = harita_ciz(eksen[3], yogun_sgm, 'Yoğun: kendi SGM')
fig.colorbar(cb, ax=eksen, fraction=0.015, label='fark (px)')
plt.savefig(CIKTI / '05_seyrek_stereo.png', dpi=80, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### Ev ödevi — Değerlendirme
#
# * **Hız:** seyrek yöntem maliyeti yalnızca kenar piksellerinde (görüntünün ~%10'u) hesapladığı için, aynı 9×9 SAD ile
#   bütün görüntüyü işleyen yoğun blok eşleştirmeden yaklaşık 20 kat, yalnız dikeye yakın kenarlarla yaklaşık 40 kat
#   hızlıdır. Kenar bulma 1 ms'nin altında kalır; süre kenar sayısıyla doğrusal artar.
# * **Doğruluk:** seyrek eşleştirme yoğun blok eşleştirmeyle aynı maliyeti kullanır. Teklik testi belirsiz kenarları
#   (~%10) boş bıraktığı için kötü % biraz yükselir (boşlar da kötü sayılıyor), ama değer verilen kenarlarda RMSE yoğun
#   BM'den düşüktür. Dikeye yakın kenarlarda hata belirgin olarak azalır, çünkü yatay aramada en ayırt edici yapılar
#   bunlardır; yataya yakın kenarlarda pencere kenar boyunca kaydırılınca neredeyse değişmez. SGM, aynı piksellerde de en
#   iyisidir, çünkü komşulardan bilgi alır.
# * **Bedel:** kapsama. Seyrek harita piksellerin yalnızca ~%9'unda değer verir; dokusuz yüzeylerde hiç bilgi yoktur.
#   Bu nedenle seyrek stereo görsel odometri, SLAM veya engel algılama gibi az sayıda güvenilir noktanın yettiği gerçek
#   zamanlı uygulamalara uygundur. Yoğun harita gerektiğinde (3B yüzey modeli, nesne ayırma) yoğun yöntemler gerekir.

# %% [markdown]
# ## Özet tablo

# %%
print(f'{"Yöntem":44s} {"kötü %":>7s} {"RMSE":>6s} {"kapsama %":>9s} {"süre ms":>9s}')
ozet = {}
for ad, (harita, sure) in tablo.items():
    m = olc(harita)
    ozet[ad] = {**m, 'sure_ms': sure}
    print(f'{ad:44s} {m["kotu"]:7.1f} {m["rmse"]:6.2f} {m["kapsama"]:9.1f} {sure:9.1f}')
m = olc(seyrek_tum, alan=kenar_tum)
print(f'{"Seyrek (kenarlar), yalnız kenar piksellerinde":44s} {m["kotu"]:7.1f} {m["rmse"]:6.2f} {m["kapsama"]:9.1f} '
      f'{sure_kenar + sure_tum:9.1f}')
ozet['Seyrek, kenar piksellerinde'] = {**m, 'sure_ms': sure_kenar + sure_tum}
with open(CIKTI / 'olcumler.json', 'w', encoding='utf-8') as dosya:
    json.dump({'ozet': ozet, 'seyrek': seyrek_tablo,
               'p1p2_izgarasi': {'P1': P1_LISTE, 'P2': P2_LISTE, 'kotu_yuzde': np.round(izgara, 2).tolist()}},
              dosya, ensure_ascii=False, indent=1, default=float)

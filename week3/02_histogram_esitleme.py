# %% [markdown]
# # Hafta 3 · Görev 2 — Histogram eşitleme (Madde 2)
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# **Ders:** EBLG351 Görüntü İşleme · **Görev 2:** Uzamsal Filtreler (teslim: 12.10.2026)
#
# > *Düşük kontrastlı görüntünün histogramını ve kümülatif dağılım fonksiyonunu (CDF) hazır fonksiyon kullanmadan hesaplayınız; CDF'den bir dönüşüm tablosu (LUT) oluşturup görüntüye uygulayınız ve sonucu kaydediniz. Sonucu `cv2.equalizeHist` ile karşılaştırınız.*
#
# | Değerlendirme maddesi | İstenen | Bu notebook'taki bölüm |
# | --- | --- | --- |
# | Madde 2 (15 p) | Histogram ve CDF'nin **döngüyle** hesaplanması | §2 Histogram ve CDF |
# | Madde 2 | `cdf_min` formülüyle LUT: `round((cdf − cdf_min) / (N − cdf_min) · 255)` | §3 LUT |
# | Madde 2 | LUT'un uygulanması ve çıktının kaydedilmesi | §4 LUT'u uygulama |
# | Madde 2 | `cv2.equalizeHist` ile karşılaştırma (maks / ortalama mutlak fark, hedef 0) | §5 OpenCV ile karşılaştırma |
# | Madde 2 | Önce / sonra görüntü, histogram, CDF ve LUT grafikleri | §6 Grafikler |
# | Madde 2 | Sabit görüntü (`N == cdf_min`) koruması ve rastgele testler | §7 Kenar durumları |
# | — | Süre ölçümü ve yorum | §8, §9 |
#
# Aynı kod `02_histogram_esitleme.py` dosyasında da vardır (`python 02_histogram_esitleme.py` ile baştan sona çalışır). Notebook'taki kod ile .py dosyasındaki kod birebir aynıdır.

# %% [markdown]
# ## 0. Kurulum
#
# `ortak.py` yalnızca yol, görüntü üretimi, grafik ve ölçüt yardımcılarını içerir; ödevin istediği bütün algoritmalar aşağıda bu notebook'ta yazılıdır. Hücre, notebook `week3/` içinden ya da repo kökünden açılsa da `ortak.py`'yi bulur.

# %%
import os
import sys


def _hafta_klasorunu_bul():
    """ortak.py'nin bulunduğu week3 klasörünü bulur (week3/, repo kökü ya da Colab)."""
    adaylar = []
    if "__file__" in globals():
        adaylar.append(os.path.dirname(os.path.abspath(__file__)))
    cwd = os.getcwd()
    adaylar += [cwd, os.path.join(cwd, "week3"), "/content/DEEP/week3"]
    for a in adaylar:
        if os.path.isfile(os.path.join(a, "ortak.py")):
            return a
    if "google.colab" in sys.modules:  # Colab'da repo bir kez indirilir
        os.system("git clone -q https://github.com/iliyadindar/DEEP /content/DEEP")
        return "/content/DEEP/week3"
    raise FileNotFoundError("ortak.py bulunamadı: week3/ klasöründen ya da repo kökünden çalıştırın.")


HAFTA = _hafta_klasorunu_bul()
sys.path.insert(0, HAFTA)

import time
import numpy as np
import cv2
import numba
from numba import njit
import matplotlib.pyplot as plt

import ortak
from ortak import goster, kaydet, fark, sure_olc, tablo_yaz

print("Python", sys.version.split()[0], "| NumPy", np.__version__, "| OpenCV", cv2.__version__,
      "| Numba", numba.__version__)


# %% [markdown]
# ## 1. Girdi görüntüleri
#
# Görev 1'deki iki düşük kontrastlı görüntü yeniden üretilir (aynı fonksiyon, aynı parametreler), diske yazılır ve `cv2.imread(..., cv2.IMREAD_GRAYSCALE)` ile tek kanallı olarak okunur:
#
# * **astronot:** NASA fotoğrafı, gri, `95 + 77·I/255` ile [95, 172] aralığına sıkıştırılmış (512×512),
# * **sentetik:** kodla üretilen sahne, [70, 150] aralığına sıkıştırılmış (384×512).

# %%
kaydet("02_girdi_astronot_dusuk_kontrast.png", ortak.dusuk_kontrast(ortak.astronot_gri(), alt=95, ust=172))
kaydet("02_girdi_sentetik_dusuk_kontrast.png", ortak.dusuk_kontrast(ortak.sentetik_sahne(), alt=70, ust=150))
girdiler = {
    ad: cv2.imread(os.path.join(ortak.SONUC, f"02_girdi_{ad}_dusuk_kontrast.png"), cv2.IMREAD_GRAYSCALE)
    for ad in ("astronot", "sentetik")
}
for ad, im in girdiler.items():
    print(f"{ad:9s}: boyut={im.shape}, dtype={im.dtype}, N={im.size} piksel")

# %% [markdown]
# ## 2. Histogram ve CDF (döngüyle)
#
# * `histogram_dongu`: her pikseli bir kez gezip `h[deger] += 1` yapar. Sonuçta $\sum_k h[k] = N$ olmalıdır.
# * `cdf_dongu`: birikimli toplam, $\mathrm{cdf}[k] = \sum_{j \le k} h[j]$; tek bir `for` döngüsüyle hesaplanır. Son eleman $N$'ye eşit olmalıdır.
#
# `np.bincount`, `np.cumsum` ve `cv2.calcHist` yalnızca **kontrol** için çağrılır.

# %%
@njit(cache=True)
def histogram_dongu(img):
    """256 kutulu histogram (döngüyle)."""
    h = np.zeros(256, np.int64)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            h[img[y, x]] += 1
    return h


@njit(cache=True)
def cdf_dongu(h):
    """Birikimli dağılım: cdf[k] = h[0] + ... + h[k] (döngüyle)."""
    cdf = np.zeros(256, np.int64)
    toplam = 0
    for k in range(256):
        toplam += h[k]
        cdf[k] = toplam
    return cdf


for ad, im in girdiler.items():
    h = histogram_dongu(im)
    cdf = cdf_dongu(h)
    h_cv = cv2.calcHist([im], [0], None, [256], [0, 256]).ravel().astype(np.int64)
    print(f"{ad:9s}: toplam(h)={h.sum()}, cdf[255]={cdf[255]}, N={im.size} | "
          f"np.bincount ile aynı: {np.array_equal(h, np.bincount(im.ravel(), minlength=256))} | "
          f"cv2.calcHist ile aynı: {np.array_equal(h, h_cv)} | np.cumsum ile aynı: {np.array_equal(cdf, np.cumsum(h))}")

# %% [markdown]
# ## 3. LUT (dönüşüm tablosu) — `cdf_min` formülü
#
# $$\mathrm{LUT}[k] = \operatorname{round}\!\left(\frac{\mathrm{cdf}[k]-\mathrm{cdf}_{\min}}{N-\mathrm{cdf}_{\min}}\cdot 255\right)$$
#
# * $\mathrm{cdf}_{\min}$: CDF'nin **sıfır olmayan ilk** değeri, yani görüntüdeki en koyu gri seviyenin piksel sayısı. Bu terim çıkarılınca en koyu seviye tam **0**'a gider; çıkarılmasaydı en koyu seviye $255\cdot h_{\min}/N$ gibi sıfırdan büyük bir değere düşer ve aralığın başı boşa harcanırdı.
# * Görüntüde bulunmayan seviyeler ($k <$ en koyu seviye) için pay negatif olur; bu girişler hiç kullanılmaz, yine de 0'a kırpılır.
# * **Koruma:** $N = \mathrm{cdf}_{\min}$ ise görüntü **sabittir** (tek gri seviye) ve payda sıfırdır. Bu durumda LUT birim dönüşüm yapılır, görüntü değişmez. `cv2.equalizeHist` de sabit görüntüyü olduğu gibi bırakır.
# * **Hassasiyet:** Formül iki şekilde hesaplanır. `float64`: formülün doğrudan karşılığı. `float32`: OpenCV'nin yaptığı gibi önce `olcek = 255 / (N − cdf_min)` tek hassasiyette bulunur, sonra `(cdf − cdf_min) · olcek` hesaplanır. Matematiksel olarak aynı formüldür; yalnızca sonucun tam **x.5** çıktığı nadir durumlarda yuvarlama farkı doğabilir (§7'de sayıldı). Ana sonuç `float64` sürümüdür.

# %%
@njit(cache=True)
def lut_hesapla(cdf, N, tek_hassasiyet=False):
    """cdf_min formülüyle 256 girişli LUT. N == cdf_min (sabit görüntü) ise birim LUT."""
    cdf_min = 0
    for k in range(256):                 # sıfır olmayan ilk CDF değeri
        if cdf[k] > 0:
            cdf_min = cdf[k]
            break
    lut = np.empty(256, np.uint8)
    if N == cdf_min:                     # koruma: sabit görüntü, payda = 0
        for k in range(256):
            lut[k] = k
        return lut
    olcek32 = np.float32(255.0) / np.float32(N - cdf_min)
    for k in range(256):
        if tek_hassasiyet:
            v = np.float32(cdf[k] - cdf_min) * olcek32
        else:
            v = (cdf[k] - cdf_min) / (N - cdf_min) * 255.0
        r = round(v)                     # en yakın tam sayı (eşitlikte çift)
        if r < 0:
            r = 0
        elif r > 255:
            r = 255
        lut[k] = r
    return lut


im = girdiler["astronot"]
h = histogram_dongu(im)
cdf = cdf_dongu(h)
lut = lut_hesapla(cdf, im.size)
ilk = int(np.argmax(h > 0))
son = 255 - int(np.argmax(h[::-1] > 0))
print(f"astronot: en koyu seviye={ilk}, cdf_min={cdf[ilk]}, en parlak seviye={son}")
print("Örnek LUT girişleri (k -> LUT[k]):", {k: int(lut[k]) for k in (ilk, ilk + 10, 120, 140, 160, son)})

# %% [markdown]
# ## 4. LUT'u uygulama ve çıktıyı kaydetme
#
# `lut_uygula` her piksel için `out[y, x] = LUT[img[y, x]]` yapar (döngüyle). `histogram_esitle` Madde 2'nin bütün adımlarını sırayla çağırır; `histogram_esitle_saf_python` aynı adımları derlenmemiş saf Python döngüleriyle (`.py_func`) çalıştırır.

# %%
@njit(cache=True)
def lut_uygula(img, lut):
    out = np.empty_like(img)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            out[y, x] = lut[img[y, x]]
    return out


@njit(cache=True)
def histogram_esitle(img, tek_hassasiyet=False):
    h = histogram_dongu(img)
    cdf = cdf_dongu(h)
    lut = lut_hesapla(cdf, img.shape[0] * img.shape[1], tek_hassasiyet)
    return lut_uygula(img, lut)


def histogram_esitle_saf_python(img, tek_hassasiyet=False):
    """Aynı adımlar, derlenmemiş (saf Python) döngülerle: her fonksiyonun .py_func hâli."""
    h = histogram_dongu.py_func(img)
    cdf = cdf_dongu.py_func(h)
    lut = lut_hesapla.py_func(cdf, img.shape[0] * img.shape[1], tek_hassasiyet)
    return lut_uygula.py_func(img, lut)


esitlenmis = {}
for ad, im in girdiler.items():
    esitlenmis[ad] = histogram_esitle(im)
    kaydet(f"02_cikti_{ad}_esitlenmis.png", esitlenmis[ad])
    # kaydedilen dosya geri okunup aynı mı diye bakılır (PNG kayıpsızdır)
    geri = cv2.imread(os.path.join(ortak.SONUC, f"02_cikti_{ad}_esitlenmis.png"), cv2.IMREAD_GRAYSCALE)
    print(f"   {ad}: çıkış aralığı [{esitlenmis[ad].min()}, {esitlenmis[ad].max()}], diskteki dosya ile aynı: "
          f"{np.array_equal(geri, esitlenmis[ad])}")

# %% [markdown]
# ## 5. `cv2.equalizeHist` ile karşılaştırma
#
# Elle yazılan sürümün (Numba ile derlenmiş ve derlenmemiş saf Python hâli) OpenCV'den maksimum ve ortalama mutlak farkı:

# %%
satirlar = []
for ad, im in girdiler.items():
    ocv = cv2.equalizeHist(im)
    for etiket, sonuc in [("Numba döngüsü, float64", esitlenmis[ad]),
                          ("Numba döngüsü, float32", histogram_esitle(im, True)),
                          ("saf Python döngüsü, float64", histogram_esitle_saf_python(im))]:
        mxd, ortd, n = fark(sonuc, ocv)
        satirlar.append([ad, etiket, mxd, f"{ortd:.6f}", n])
tablo_yaz(["görüntü", "elle yazılan sürüm", "maks fark", "ort. fark", "farklı piksel"], satirlar)

# %% [markdown]
# ## 6. Grafikler: önce / sonra görüntü, histogram, normalize CDF ve LUT
#
# Eşitlemeden sonra CDF'nin neredeyse **doğrusal** (köşegen) olması beklenir: bu, gri seviyelerin [0, 255] boyunca olabildiğince eşit kullanıldığı anlamına gelir.

# %%
for ad, im in girdiler.items():
    out = esitlenmis[ad]
    h0, h1 = histogram_dongu(im), histogram_dongu(out)
    c0, c1 = cdf_dongu(h0) / im.size, cdf_dongu(h1) / im.size
    lut = lut_hesapla(cdf_dongu(h0), im.size)
    fig, eks = plt.subplots(2, 3, figsize=(16, 9))
    eks[0, 0].imshow(im, cmap="gray", vmin=0, vmax=255)
    eks[0, 0].set_title(f"{ad}: önce")
    eks[1, 0].imshow(out, cmap="gray", vmin=0, vmax=255)
    eks[1, 0].set_title(f"{ad}: histogram eşitleme sonrası")
    for e in (eks[0, 0], eks[1, 0]):
        e.axis("off")
    for satir, (hh, cc, ren, bas) in enumerate([(h0, c0, "tab:blue", "önce"), (h1, c1, "tab:orange", "sonra")]):
        eks[satir, 1].bar(np.arange(256), hh, width=1.0, color=ren)
        eks[satir, 1].set_xlim(-2, 257)
        eks[satir, 1].set_title(f"histogram ({bas})")
        eks[satir, 1].set_xlabel("parlaklık değeri")
        eks[satir, 1].set_ylabel("piksel sayısı")
        eks[0, 2].plot(np.arange(256), cc, color=ren, label=f"normalize CDF ({bas})")
    eks[0, 2].plot([0, 255], [0, 1], "k:", lw=1, label="ideal (doğrusal)")
    eks[0, 2].set_title("normalize CDF")
    eks[0, 2].set_xlabel("parlaklık değeri")
    eks[0, 2].set_ylabel("cdf / N")
    eks[0, 2].legend()
    eks[1, 2].step(np.arange(256), lut, where="mid", color="tab:green")
    eks[1, 2].set_title("LUT: giriş seviyesi → çıkış seviyesi")
    eks[1, 2].set_xlabel("giriş değeri k")
    eks[1, 2].set_ylabel("LUT[k]")
    fig.suptitle(f"Madde 2 — Histogram eşitleme ({ad})")
    fig.tight_layout()
    goster(fig, f"02_grafik_{ad}.png")

# %% [markdown]
# ## 7. Kenar durumları ve rastgele testler
#
# * **Sabit görüntü:** `N == cdf_min` koruması bölmeyi engeller, görüntü aynen döner. OpenCV de aynı davranır.
# * **Tek piksel, iki seviyeli, tam aralıklı** görüntüler.
# * **Rastgele testler:** boyutu 1–300 piksel ve gri seviye aralığı rastgele olan 2000 görüntüde, iki hassasiyet seçeneğiyle `cv2.equalizeHist`'ten farklı çıkan görüntü sayısı.

# %%
ozel = {
    "sabit 128": np.full((30, 40), 128, np.uint8),
    "sabit 0": np.zeros((5, 5), np.uint8),
    "tek piksel 77": np.array([[77]], np.uint8),
    "iki seviye {10, 200}": np.array([[10, 200, 200], [10, 10, 200]], np.uint8),
    "tam aralık 0..255": np.tile(np.arange(256, dtype=np.uint8), (3, 1)),
}
satirlar = []
for ad, im in ozel.items():
    out = histogram_esitle(im)
    satirlar.append([ad, f"{out.min()}–{out.max()}", bool(np.array_equal(out, im)), fark(out, cv2.equalizeHist(im))[0]])
tablo_yaz(["test", "çıkış aralığı", "girişle aynı", "cv2.equalizeHist'e maks fark"], satirlar)
assert np.array_equal(histogram_esitle(ozel["sabit 128"]), ozel["sabit 128"])

rng = np.random.default_rng(ortak.TOHUM)
farkli = {False: 0, True: 0}
en_buyuk = {False: 0, True: 0}
for _ in range(2000):
    hh, ww = rng.integers(1, 301, 2)
    a = int(rng.integers(0, 256))
    b = int(rng.integers(a, 256))
    im = rng.integers(a, b + 1, (hh, ww)).astype(np.uint8)
    ocv = cv2.equalizeHist(im)
    for tek in (False, True):
        d = fark(histogram_esitle(im, tek), ocv)[0]
        farkli[tek] += d > 0
        en_buyuk[tek] = max(en_buyuk[tek], d)
print(f"2000 rastgele görüntü: float64 sürümü {farkli[False]} görüntüde farklı (en büyük fark {en_buyuk[False]}), "
      f"float32 sürümü {farkli[True]} görüntüde farklı (en büyük fark {en_buyuk[True]}).")

# %% [markdown]
# ## 8. Süre ölçümü
#
# 2 ısınma + 7 ölçümün ortancası (saf Python için 1 ısınma + 3 ölçüm), astronot görüntüsü (512×512).

# %%
im = girdiler["astronot"]
tablo_yaz(["işlem", "süre (ms, ortanca)"], [
    ["histogram eşitleme — saf Python döngüsü", f"{sure_olc(histogram_esitle_saf_python, im, tekrar=3, isinma=1):.2f}"],
    ["histogram eşitleme — Numba döngüsü", f"{sure_olc(histogram_esitle, im):.3f}"],
    ["cv2.equalizeHist (karşılaştırma)", f"{sure_olc(cv2.equalizeHist, im):.3f}"],
])

# %% [markdown]
# ## 9. Yorum
#
# * **Histogram ve CDF:** Döngüyle sayılan histogramın toplamı ve CDF'nin son elemanı her iki görüntüde de piksel sayısına eşit (astronot 262144, sentetik 196608); sonuçlar `np.bincount`, `cv2.calcHist` ve `np.cumsum` ile birebir aynı (§2).
# * **LUT:** Astronot görüntüsünde en koyu seviye 95 ve `cdf_min = 32873`'tür (piksellerin yaklaşık %12.5'i koyu arka plan). `cdf_min` çıkarıldığı için bu seviye tam 0'a, en parlak seviye 172 ise 255'e gider (§3).
# * **OpenCV ile karşılaştırma:** İki görüntüde de elle yazılan sürüm (`float64`, `float32` ve saf Python) `cv2.equalizeHist` ile **piksel piksel aynı**: maksimum fark 0, ortalama fark 0 (§5).
# * **Hassasiyet:** 2000 rastgele görüntüde `float64` formülü 5 görüntüde en fazla 1 gri seviye farklı çıktı, OpenCV'nin yaptığı gibi `float32` ölçekle hesaplayan sürüm ise hiçbirinde farklı çıkmadı (§7). Fark algoritmadan değil, sonucun x.5 sınırına çok yakın düştüğü durumlarda tek ve çift hassasiyetin farklı yuvarlamasından kaynaklanıyor.
# * **Koruma:** Sabit görüntülerde (`N == cdf_min`) payda sıfır olduğu için birim LUT kullanıldı; görüntü değişmedi ve OpenCV ile aynı kaldı.
# * **Grafikler:** Eşitlemeden sonra normalize CDF neredeyse doğrusal ve köşegene paralel (§6): gri seviyeler [0, 255] boyunca hemen hemen eşit kullanılıyor. Astronot görüntüsünde eğrinin 0'da ≈ 0.125'ten başlaması, 0'a eşlenen 32873 koyu pikselden kaynaklanıyor; tek bir gri seviyedeki pikseller LUT ile bölünemez. Histogram yayılıyor ama "düz" olmuyor: eşitleme bir LUT olduğu için aynı seviyedeki pikseller birlikte taşınır, dolu kutu sayısı artamaz; kalabalık kutular arasında büyük, seyrek kutular arasında küçük boşluklar oluşur. Görev 1'deki doğrusal germeden farkı da budur: germe bütün aralığı aynı oranda büyütürken eşitleme, kalabalık bölgeleri (ör. astronot fotoğrafının koyu tonları) daha fazla açar.
# * **Süre:** Aynı döngüler saf Python'da 127 ms, Numba ile derlenince 0.22 ms sürüyor; bu, `cv2.equalizeHist` (0.22 ms) ile aynı mertebe (§8).

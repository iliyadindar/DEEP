# %% [markdown]
# # Hafta 3 · Görev 3 — CLAHE: kontrast sınırlı uyarlamalı histogram eşitleme (Madde 3)
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# **Ders:** EBLG351 Görüntü İşleme · **Görev 2:** Uzamsal Filtreler (teslim: 12.10.2026)
#
# > *Görüntüye `cv2.createCLAHE` ile CLAHE uygulayınız ve `clipLimit`, `tileGridSize` parametrelerini açıklayınız. Ardından CLAHE'yi elle yazınız (karo histogramları, kırpma ve yeniden dağıtma, karo LUT'ları, karo merkezleri arasında çift doğrusal ara değerleme) ve OpenCV ile karşılaştırınız.*
#
# | Değerlendirme maddesi | İstenen | Bu notebook'taki bölüm |
# | --- | --- | --- |
# | Madde 3 (15 p) | `cv2.createCLAHE`, `clipLimit` ve `tileGridSize`'ın açıklanması | §2 OpenCV CLAHE |
# | Madde 3 | Elle CLAHE: karo histogramı | §3.2 |
# | Madde 3 | Kırpma (clipping) + yeniden dağıtma | §3.3 |
# | Madde 3 | Karo başına LUT | §3.4 |
# | Madde 3 | Karo merkezleri arasında çift doğrusal (bilinear) ara değerleme | §3.5 |
# | Madde 3 | OpenCV ile karşılaştırma (maks / ortalama fark, hedef 0) | §4 |
# | Madde 3 | Ek parametre testleri ve ızgaraya **bölünmeyen** boyut | §5 |
# | — | Grafikler, süre ölçümü, yorum | §6, §7, §8 |
#
# Aynı kod `03_clahe.py` dosyasında da vardır (`python 03_clahe.py` ile baştan sona çalışır). Notebook'taki kod ile .py dosyasındaki kod birebir aynıdır.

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
# ## 1. Girdi görüntüsü
#
# Astronot fotoğrafı gri tonlamaya çevrilir, [80, 150] aralığına sıkıştırılır ve üzerine soldan sağa **±35** gri seviyelik bir aydınlatma eğimi eklenir. Böylece görüntünün solu karanlık, sağı aydınlık olur: tek bir global dönüşüm (histogram eşitleme) her iki bölgeyi birden iyileştiremez; yerel (karo tabanlı) bir yöntem gerekir. Görüntü diske yazılıp `cv2.imread` ile tek kanallı okunur.

# %%
kaydet("03_girdi_astronot_dusuk_kontrast_egimli.png",
       ortak.dusuk_kontrast(ortak.astronot_gri(), alt=80, ust=150, aydinlatma=70))
girdi = cv2.imread(os.path.join(ortak.SONUC, "03_girdi_astronot_dusuk_kontrast_egimli.png"), cv2.IMREAD_GRAYSCALE)
print(f"girdi: boyut={girdi.shape}, aralık=[{girdi.min()}, {girdi.max()}], "
      f"sol çeyrek ortalaması={girdi[:, :128].mean():.1f}, sağ çeyrek ortalaması={girdi[:, -128:].mean():.1f}")

# %% [markdown]
# ## 2. OpenCV ile CLAHE ve parametreler
#
# ```python
# clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
# cikti = clahe.apply(girdi)
# ```
#
# * **`tileGridSize=(gx, gy)`**: görüntü `gx` sütun × `gy` satır karoya (tile) bölünür. Her karo için ayrı bir histogram eşitleme dönüşümü (LUT) hesaplanır. Karolar küçüldükçe (ızgara büyüdükçe) dönüşüm daha **yerel** olur: küçük ayrıntılar belirginleşir ama gürültü de büyür ve karolar arası farklar artar. `(1, 1)` ızgara, kırpmalı global histogram eşitlemeye denktir.
# * **`clipLimit`**: her karo histogramının bir kutusunda izin verilen en fazla piksel sayısını, **ortalama kutu yüksekliğinin katı** olarak verir. OpenCV bunu mutlak sayıya şöyle çevirir: `sinir = max(int(clipLimit · karo_alanı / 256), 1)`. Bu sınırı aşan sayımlar kesilir ve 256 kutuya eşit olarak dağıtılır. Eşitlemede LUT'un eğimi histogram yüksekliğiyle orantılı olduğundan bu kırpma, **kontrast artışını (eğimi) sınırlar**: düz bölgelerdeki gürültünün aşırı büyütülmesi engellenir. `clipLimit` büyüdükçe sonuç sınırsız uyarlamalı eşitlemeye (AHE) yaklaşır; `clipLimit ≤ 0` kırpmayı tamamen kapatır. OpenCV'nin varsayılanı `clipLimit=40`, `tileGridSize=(8, 8)`'dir; burada daha ölçülü bir sonuç için `2.0` kullanıldı.
# * **Bölünmeyen boyut:** Görüntü boyutu ızgaraya tam bölünmüyorsa OpenCV görüntüyü sağdan ve alttan `BORDER_REFLECT_101` ile genişletir; histogramlar genişletilmiş görüntüden, ara değerleme ise özgün görüntü üzerinde yapılır (§3.1).

# %%
CLIP, IZGARA = 2.0, (8, 8)
clahe_cv = cv2.createCLAHE(clipLimit=CLIP, tileGridSize=IZGARA)
cikti_cv = clahe_cv.apply(girdi)
kaydet("03_cikti_opencv_clahe.png", cikti_cv)
print(f"OpenCV CLAHE (clipLimit={CLIP}, tileGridSize={IZGARA}): çıkış aralığı [{cikti_cv.min()}, {cikti_cv.max()}]")

# %% [markdown]
# ## 3. Elle CLAHE
#
# ### 3.1 Karo boyutu ve kenar genişletme (`BORDER_REFLECT_101`)
#
# * Yükseklik `H` ve genişlik `W`, ızgaraya (`gy`, `gx`) tam bölünüyorsa karo boyutu `H/gy × W/gx`'tir.
# * Bölünmüyorsa görüntü alttan `gy − H mod gy`, sağdan `gx − W mod gx` piksel genişletilir (OpenCV ile aynı kural; iki boyuttan **biri** bölünmese bile bu formül her iki yöne uygulanır, bölünen yön için tam bir karo yüksekliği/genişliği eklenir).
# * `yansit101(i, n)`: `REFLECT_101` dizini, kenar pikseli tekrarlanmadan yansıtılır: `… 2 1 | 0 1 2 … n−2 n−1 | n−2 n−3 …`.

# %%
@njit(cache=True)
def yansit101(i, n):
    """BORDER_REFLECT_101 dizin eşlemesi (kenar pikseli tekrarlanmaz)."""
    if n == 1:
        return 0
    while i < 0 or i >= n:
        if i < 0:
            i = -i
        if i >= n:
            i = 2 * (n - 1) - i
    return i


@njit(cache=True)
def karo_geometrisi(H, W, gx, gy):
    """(karo yüksekliği, karo genişliği) — OpenCV'nin genişletme kuralına göre."""
    if H % gy == 0 and W % gx == 0:
        return H // gy, W // gx
    return (H + gy - H % gy) // gy, (W + gx - W % gx) // gx


# %% [markdown]
# ### 3.2 Karo histogramı
#
# Her karo için 256 kutulu histogram döngüyle sayılır. Karo genişletilmiş bölgeye taşıyorsa piksel `yansit101` ile özgün görüntüden okunur (genişletilmiş görüntü bellekte ayrıca oluşturulmaz).

# %%
@njit(cache=True)
def karo_histogrami(img, ty, tx, th, tw):
    H, W = img.shape
    hist = np.zeros(256, np.int64)
    for y in range(ty * th, (ty + 1) * th):
        yy = yansit101(y, H)
        for x in range(tx * tw, (tx + 1) * tw):
            hist[img[yy, yansit101(x, W)]] += 1
    return hist


# %% [markdown]
# ### 3.3 Kırpma ve yeniden dağıtma
#
# 1. `sinir`'i aşan her kutu `sinir`'e indirilir; kesilen sayımlar `kesilen` değişkeninde toplanır.
# 2. `kesilen // 256` kadarı **bütün** kutulara eşit eklenir.
# 3. Kalan `artik = kesilen mod 256` sayım, `adim = max(256 // artik, 1)` aralıklarla 0. kutudan başlayarak birer birer eklenir (OpenCV ile aynı kural). Böylece toplam piksel sayısı korunur: kırpmadan önceki ve sonraki histogram toplamları eşittir.
#
# Yeniden dağıtmadan sonra bazı kutular sınırı biraz aşabilir; OpenCV de tekrar kırpma yapmaz.

# %%
@njit(cache=True)
def kirp_ve_dagit(hist, sinir):
    h = hist.copy()
    if sinir <= 0:                         # clipLimit <= 0: kırpma yok
        return h
    kesilen = 0
    for i in range(256):
        if h[i] > sinir:
            kesilen += h[i] - sinir
            h[i] = sinir
    toplu = kesilen // 256
    artik = kesilen - toplu * 256
    for i in range(256):
        h[i] += toplu
    if artik != 0:
        adim = max(256 // artik, 1)
        i = 0
        while i < 256 and artik > 0:
            h[i] += 1
            i += adim
            artik -= 1
    return h


# %% [markdown]
# ### 3.4 Karo başına LUT
#
# Kırpılmış histogramın birikimli toplamı `255 / karo_alanı` ile ölçeklenir ve yuvarlanır: `LUT[k] = round(cdf[k] · 255 / alan)`. OpenCV bu ölçeği tek hassasiyetli (`float32`) hesaplar; birebir aynı sonuç için burada da `float32` kullanılır. (Görev 2'deki `cdf_min` çıkarma işlemi CLAHE'de yoktur; OpenCV'nin tanımı da böyledir.)

# %%
@njit(cache=True)
def karo_lut(hist_kirpik, alan):
    lut = np.empty(256, np.uint8)
    olcek = np.float32(255.0) / np.float32(alan)
    toplam = 0
    for k in range(256):
        toplam += hist_kirpik[k]
        r = round(np.float32(toplam) * olcek)
        lut[k] = min(max(r, 0), 255)
    return lut


@njit(cache=True)
def butun_karo_lutlari(img, clip_limit, gx, gy):
    H, W = img.shape
    th, tw = karo_geometrisi(H, W, gx, gy)
    alan = th * tw
    sinir = max(int(clip_limit * alan / 256), 1) if clip_limit > 0 else 0
    luts = np.empty((gy, gx, 256), np.uint8)
    for ty in range(gy):
        for tx in range(gx):
            luts[ty, tx] = karo_lut(kirp_ve_dagit(karo_histogrami(img, ty, tx, th, tw), sinir), alan)
    return luts


# %% [markdown]
# ### 3.5 Karo merkezleri arasında çift doğrusal ara değerleme
#
# Her karonun LUT'u o karonun **merkezinde** geçerli kabul edilir. Pikselin karo koordinatı `txf = x / tw − 0.5`, `tyf = y / th − 0.5`'tir; böylece karo merkezleri tam sayı koordinatlara denk gelir. Piksel, çevresindeki dört karo merkezinin LUT değerlerinden ağırlıklı ortalamayla eşlenir:
#
# $$O = \big(L_{11}(v)(1-a) + L_{12}(v)\,a\big)(1-b) + \big(L_{21}(v)(1-a) + L_{22}(v)\,a\big)\,b,\quad a = txf-\lfloor txf\rfloor,\; b = tyf-\lfloor tyf\rfloor$$
#
# Kenarlarda karo dizini `[0, g−1]` aralığına kısılır; bu yüzden görüntünün kenar şeritlerinde tek yönlü (doğrusal), köşelerde ise ara değerlemesiz eşleme olur. Ara değerleme karo sınırlarındaki "blok" görünümünü önler. Hesap OpenCV ile aynı sırada `float32` yapılır.

# %%
@njit(cache=True)
def ara_degerle(img, luts, th, tw):
    H, W = img.shape
    gy, gx = luts.shape[0], luts.shape[1]
    out = np.empty((H, W), np.uint8)
    ters_w = np.float32(1.0) / np.float32(tw)
    ters_h = np.float32(1.0) / np.float32(th)
    for y in range(H):
        tyf = np.float32(y) * ters_h - np.float32(0.5)
        ty1 = int(np.floor(tyf))
        b = tyf - np.float32(ty1)
        b1 = np.float32(1.0) - b
        ty2 = min(ty1 + 1, gy - 1)
        ty1 = max(ty1, 0)
        for x in range(W):
            txf = np.float32(x) * ters_w - np.float32(0.5)
            tx1 = int(np.floor(txf))
            a = txf - np.float32(tx1)
            a1 = np.float32(1.0) - a
            tx2 = min(tx1 + 1, gx - 1)
            tx1 = max(tx1, 0)
            v = img[y, x]
            r = ((np.float32(luts[ty1, tx1, v]) * a1 + np.float32(luts[ty1, tx2, v]) * a) * b1
                 + (np.float32(luts[ty2, tx1, v]) * a1 + np.float32(luts[ty2, tx2, v]) * a) * b)
            out[y, x] = min(max(round(r), 0), 255)
    return out


@njit(cache=True)
def clahe_elle(img, clip_limit, gx, gy):
    """Elle CLAHE: karo histogramları -> kırpma/dağıtma -> LUT'lar -> bilinear ara değerleme."""
    th, tw = karo_geometrisi(img.shape[0], img.shape[1], gx, gy)
    luts = butun_karo_lutlari(img, clip_limit, gx, gy)
    return ara_degerle(img, luts, th, tw)


cikti_elle = clahe_elle(girdi, CLIP, *IZGARA)
kaydet("03_cikti_elle_clahe.png", cikti_elle)

# %% [markdown]
# Bir karonun histogramının kırpmadan önce ve sonra nasıl göründüğü (karo: 4. satır, 2. sütun; sınır kırmızı çizgi):

# %%
th, tw = karo_geometrisi(*girdi.shape, *IZGARA)
alan = th * tw
sinir = max(int(CLIP * alan / 256), 1)
h_ham = karo_histogrami(girdi, 3, 1, th, tw)
h_kirp = kirp_ve_dagit(h_ham, sinir)
print(f"karo boyutu {th}×{tw} = {alan} piksel, mutlak kırpma sınırı = int({CLIP}·{alan}/256) = {sinir}")
print(f"toplam: kırpmadan önce {h_ham.sum()}, sonra {h_kirp.sum()} | kesilen sayım = {int(np.maximum(h_ham - sinir, 0).sum())}")
fig, eks = plt.subplots(1, 3, figsize=(16, 4))
eks[0].bar(np.arange(256), h_ham, width=1.0, color="tab:blue")
eks[0].axhline(sinir, color="red", lw=1)
eks[0].set_title("karo histogramı (kırpmadan önce)")
eks[1].bar(np.arange(256), h_kirp, width=1.0, color="tab:orange")
eks[1].axhline(sinir, color="red", lw=1)
eks[1].set_title("kırpma + yeniden dağıtma sonrası")
for e in eks[:2]:
    e.set_xlabel("parlaklık değeri")
    e.set_ylabel("piksel sayısı")
    e.set_xlim(40, 200)
eks[2].plot(karo_lut(kirp_ve_dagit(h_ham, 0), alan), label="kırpmasız LUT (AHE)")
eks[2].plot(karo_lut(h_kirp, alan), label=f"kırpmalı LUT (clipLimit={CLIP})")
eks[2].set_xlabel("giriş değeri")
eks[2].set_ylabel("çıkış değeri")
eks[2].set_title("karo LUT'u: kırpma eğimi sınırlar")
eks[2].legend()
fig.tight_layout()
goster(fig, "03_karo_kirpma.png")

# %% [markdown]
# ## 4. OpenCV ile karşılaştırma

# %%
mxd, ortd, n = fark(cikti_elle, cikti_cv)
print(f"Elle CLAHE ile cv2.createCLAHE({CLIP}, {IZGARA}) arasında: maks fark = {mxd}, ortalama fark = {ortd:.6f}, "
      f"farklı piksel = {n} / {girdi.size}")

# %% [markdown]
# ## 5. Ek parametre testleri ve ızgaraya bölünmeyen boyutlar
#
# Farklı `clipLimit` / `tileGridSize` çiftleri, ızgaraya bölünmeyen kırpılmış boyutlar (ör. 500×377), yalnızca bir yönde bölünen boyutlar ve kare olmayan ızgara denenir.

# %%
testler = [
    # (görüntü adı, görüntü, clipLimit, (gx, gy))
    ("512×512", girdi, 1.0, (8, 8)),
    ("512×512", girdi, 4.0, (8, 8)),
    ("512×512", girdi, 40.0, (8, 8)),
    ("512×512", girdi, 0.0, (8, 8)),
    ("512×512", girdi, 2.0, (4, 4)),
    ("512×512", girdi, 2.0, (16, 16)),
    ("512×512", girdi, 3.0, (5, 7)),
    ("512×512", girdi, 2.0, (1, 1)),
    ("500×377 (bölünmez)", girdi[:500, :377], 2.0, (8, 8)),
    ("500×377 (bölünmez)", girdi[:500, :377], 8.0, (6, 6)),
    ("333×250 (bölünmez)", girdi[:333, 100:350], 2.0, (8, 8)),
    ("512×377 (yalnız genişlik bölünmez)", girdi[:, :377], 2.0, (8, 8)),
    ("500×512 (yalnız yükseklik bölünmez)", girdi[:500, :], 2.0, (8, 8)),
    ("37×45 (küçük)", girdi[200:237, 200:245], 2.0, (8, 8)),
]
satirlar = []
for ad, im, c, (gx, gy) in testler:
    im = np.ascontiguousarray(im)
    ocv = cv2.createCLAHE(clipLimit=c, tileGridSize=(gx, gy)).apply(im)
    mxd, ortd, n = fark(clahe_elle(im, c, gx, gy), ocv)
    satirlar.append([ad, c, f"({gx}, {gy})", "{}×{}".format(*karo_geometrisi(im.shape[0], im.shape[1], gx, gy)),
                     mxd, f"{ortd:.6f}"])
tablo_yaz(["görüntü", "clipLimit", "tileGridSize", "karo (h×w)", "maks fark", "ort. fark"], satirlar)

rng = np.random.default_rng(ortak.TOHUM)
farkli = 0
for _ in range(300):
    hh, ww = rng.integers(16, 200, 2)
    gx, gy = rng.integers(1, 9, 2)
    c = float(rng.choice([0.0, 0.5, 1.0, 2.0, 4.0, 10.0, 40.0]))
    im = rng.integers(0, 256, (hh, ww)).astype(np.uint8)
    farkli += fark(clahe_elle(im, c, gx, gy), cv2.createCLAHE(c, (int(gx), int(gy))).apply(im))[0] > 0
print(f"300 rastgele (boyut, ızgara, clipLimit) testinde OpenCV'den farklı çıkan: {farkli}")

# %% [markdown]
# ## 6. Görsel karşılaştırma
#
# Girdi, global histogram eşitleme (Görev 2'nin yöntemi; burada kısaca `cv2.equalizeHist` ile), OpenCV CLAHE, elle CLAHE ve farklı `clipLimit` değerleri. Altta her görüntünün histogramı.

# %%
global_he = cv2.equalizeHist(girdi)
panolar = [("girdi (eğimli, düşük kontrast)", girdi), ("global histogram eşitleme", global_he),
           (f"OpenCV CLAHE (clip={CLIP}, 8×8)", cikti_cv), (f"elle CLAHE (clip={CLIP}, 8×8)", cikti_elle)]
fig, eks = plt.subplots(2, 4, figsize=(18, 8.5))
for j, (bas, g) in enumerate(panolar):
    eks[0, j].imshow(g, cmap="gray", vmin=0, vmax=255)
    eks[0, j].set_title(bas)
    eks[0, j].axis("off")
    eks[1, j].hist(g.ravel(), bins=256, range=(0, 256), color="tab:gray")
    eks[1, j].set_xlabel("parlaklık değeri")
    eks[1, j].set_ylabel("piksel sayısı")
fig.suptitle("Madde 3 — CLAHE karşılaştırması")
fig.tight_layout()
goster(fig, "03_karsilastirma.png")

fig, eks = plt.subplots(1, 5, figsize=(20, 4.5))
for j, c in enumerate([1.0, 2.0, 4.0, 8.0, 0.0]):
    eks[j].imshow(clahe_elle(girdi, c, 8, 8), cmap="gray", vmin=0, vmax=255)
    eks[j].set_title(f"elle CLAHE, clipLimit={c}" if c > 0 else "kırpmasız (AHE), clipLimit=0")
    eks[j].axis("off")
fig.suptitle("clipLimit'in etkisi (tileGridSize = 8×8)")
fig.tight_layout()
goster(fig, "03_cliplimit_etkisi.png")

fig, eks = plt.subplots(1, 4, figsize=(18, 4.5))
for j, g in enumerate([2, 4, 8, 16]):
    eks[j].imshow(clahe_elle(girdi, 2.0, g, g), cmap="gray", vmin=0, vmax=255)
    eks[j].set_title(f"tileGridSize = {g}×{g}")
    eks[j].axis("off")
fig.suptitle("tileGridSize'ın etkisi (clipLimit = 2)")
fig.tight_layout()
goster(fig, "03_izgara_etkisi.png")

for ad, g in [("global_he", global_he), ("clahe_elle", cikti_elle)]:
    print(f"{ad:10s}: sol çeyrek ortalaması={g[:, :128].mean():6.1f}, sağ çeyrek ortalaması={g[:, -128:].mean():6.1f}, "
          f"std={g.std():5.1f}")

# %% [markdown]
# ## 7. Süre ölçümü (512×512, clipLimit=2, 8×8)

# %%
tablo_yaz(["işlem", "süre (ms, ortanca)"], [
    ["elle CLAHE — Numba döngüleri", f"{sure_olc(clahe_elle, girdi, CLIP, 8, 8):.3f}"],
    ["  yalnız karo LUT'ları", f"{sure_olc(butun_karo_lutlari, girdi, CLIP, 8, 8):.3f}"],
    ["  yalnız ara değerleme", f"{sure_olc(ara_degerle, girdi, butun_karo_lutlari(girdi, CLIP, 8, 8), 64, 64):.3f}"],
    ["cv2.createCLAHE(...).apply", f"{sure_olc(clahe_cv.apply, girdi):.3f}"],
])

# %% [markdown]
# ## 8. Yorum
#
# * **OpenCV ile birebir aynı sonuç:** clipLimit = 2, 8×8 ızgarada elle CLAHE ile `cv2.createCLAHE` arasında maksimum fark **0**, farklı piksel 0 / 262144 (§4). §5'teki 14 parametre/boyut testinin ve 300 rastgele testin hepsinde de fark 0.
# * **Bölünmeyen boyut:** 500×377 görüntü 8×8 ızgara için alttan 4, sağdan 7 piksel `REFLECT_101` ile genişletilip 504×384'e tamamlanıyor, karo 63×48 oluyor. Yalnız bir yönde bölünmeyen durumlarda (512×377, 500×512) OpenCV'nin kuralı gereği bölünen yöne de tam bir karo eklenir (ör. 512 satır → 520, karo yüksekliği 65); bu ayrıntı da uygulandığı için bu testlerde de fark 0.
# * **Kırpma:** 64×64 = 4096 piksellik karoda mutlak sınır int(2·4096/256) = 32. Örnek karoda 2564 sayım kesilip yeniden dağıtıldı, toplam 4096 olarak korundu (§3.5 altındaki şekil). Kırpılmış LUT'un eğimi kırpılmamış (AHE) LUT'tan belirgin şekilde düşük; kontrast artışı bu yolla sınırlanıyor.
# * **Global eşitleme ile karşılaştırma:** Girdide sol çeyrek ortalaması 86.9, sağ çeyrek 132.5 (fark 45.6). Global histogram eşitleme bu farkı **büyütüyor** (63.4 ↔ 184.9, fark 121.5): aydınlatma eğimi de "kontrast" sayılıp gerilir. CLAHE'de fark 101.5 ↔ 129.4'e (27.9) iniyor, çünkü her karo kendi histogramına göre eşitleniyor; yüz, giysi ve arka plan ayrıntıları iki yarıda da görünür hâle geliyor (§6).
# * **Parametrelerin etkisi:** clipLimit büyüdükçe yerel kontrast ve gürültü artıyor, clipLimit = 0 (AHE) en sert sonucu veriyor. Izgara inceldikçe (16×16) dönüşüm daha yerel oluyor; 2×2 ızgara global eşitlemeye yaklaşıyor.
# * **Süre:** Elle CLAHE (Numba) 2.9 ms, OpenCV 0.45 ms (§7). Sürenin büyük kısmı ara değerlemede (2.8 ms): piksel başına dört LUT okuması ve `float32` işlem yapılıyor; OpenCV aynı hesabı SIMD ve çok çekirdekle yapıyor. Karo LUT'ları (64 karo × 256 kutu) yalnızca 0.5 ms sürüyor.

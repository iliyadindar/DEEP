# %% [markdown]
# # Hafta 3 · Görev 1 — Doğrusal kontrast germe (Madde 1)
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# **Ders:** EBLG351 Görüntü İşleme · **Görev 2:** Uzamsal Filtreler (teslim: 12.10.2026)
#
# > *Düşük kontrastlı ve tek kanallı bir görüntüyü OpenCV kullanarak açınız. Bu görüntüdeki minimum ve maksimum değerleri bulunuz. Bulduğunuz bu değerleri kullanarak resimdeki parlaklık değerlerini [0, 255] aralığına doğrusal olarak ölçekleyiniz. Ölçekleme işlemi için hazır fonksiyon kullanmayınız.*
#
# | Değerlendirme maddesi | İstenen | Bu notebook'taki bölüm |
# | --- | --- | --- |
# | Madde 1 (15 p) | Düşük kontrastlı tek kanallı görüntü üretme / gerçek fotoğrafı düşük kontrastlı yapma | §1 Girdi görüntüleri |
# | Madde 1 | Min / max değerlerini **döngüyle** bulup yazdırma | §2 Döngüyle min / max |
# | Madde 1 | float hesapla [0, 255] doğrusal ölçekleme, `max == min` koruması | §3 Doğrusal ölçekleme |
# | Madde 1 | OpenCV ile sayısal doğrulama (maks / ortalama fark) | §4 Doğrulama |
# | Madde 1 | Önce / sonra görüntüleri **ve** histogramları tek karşılaştırma şeklinde | §5 Karşılaştırma şekli |
# | Madde 1 | Kenar durumları (sabit görüntü), süre ölçümü, yorum | §6, §7, §8 |
#
# Aynı kod `01_dogrusal_olcekleme.py` dosyasında da vardır (`python 01_dogrusal_olcekleme.py` ile baştan sona çalışır). Notebook'taki kod ile .py dosyasındaki kod birebir aynıdır.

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
# ## 1. Girdi görüntüleri (düşük kontrastlı, tek kanallı)
#
# İki girdi kullanılır:
#
# 1. **Sentetik sahne:** `ortak.sentetik_sahne()` ile kod ile üretilir, sonra parlaklıklar dar bir aralığa sıkıştırılır (sonuç aralığı 81–144).
# 2. **Gerçek fotoğraf:** NASA'nın kamu malı astronot fotoğrafı (`assets/astronaut.png`) gri tonlamaya çevrilir ve `95 + 77·I/255` dönüşümüyle kontrastı yapay olarak düşürülür.
#
# Ödev "OpenCV kullanarak açınız" dediği için iki görüntü önce PNG olarak diske yazılır, sonra `cv2.imread(..., cv2.IMREAD_GRAYSCALE)` ile **tek kanallı** olarak okunur.

# %%
sentetik_dk = ortak.dusuk_kontrast(ortak.sentetik_sahne(), alt=70, ust=150)
astronot_dk = ortak.dusuk_kontrast(ortak.astronot_gri(), alt=95, ust=172)
kaydet("01_girdi_sentetik_dusuk_kontrast.png", sentetik_dk)
kaydet("01_girdi_astronot_dusuk_kontrast.png", astronot_dk)

# OpenCV ile tek kanallı açma
girdiler = {
    "sentetik": cv2.imread(os.path.join(ortak.SONUC, "01_girdi_sentetik_dusuk_kontrast.png"), cv2.IMREAD_GRAYSCALE),
    "astronot": cv2.imread(os.path.join(ortak.SONUC, "01_girdi_astronot_dusuk_kontrast.png"), cv2.IMREAD_GRAYSCALE),
}
for ad, im in girdiler.items():
    print(f"{ad:9s}: boyut={im.shape}, kanal sayısı={1 if im.ndim == 2 else im.shape[2]}, dtype={im.dtype}")

# %% [markdown]
# ## 2. Minimum ve maksimumun döngüyle bulunması
#
# `min_max_dongu` her pikseli iki iç içe `for` döngüsüyle bir kez gezer ve o ana kadarki en küçük / en büyük değeri tutar (tek geçiş, `O(H·W)`). `np.min`, `np.max` ya da `cv2.minMaxLoc` **kullanılmaz**; yalnızca sonucu kontrol etmek için en sonda çağrılır.
#
# Aynı fonksiyon Numba `@njit` ile derlenir. Numba, Python döngülerini olduğu gibi makine koduna çevirir (döngüler açıkça yazılıdır, vektörleştirme yoktur); `.py_func` ile derlenmemiş saf Python hâline de erişilir. Böylece hem "saf Python döngüsü" hem de hızlı sürüm aynı koddan çalışır.

# %%
@njit(cache=True)
def min_max_dongu(img):
    """Tek kanallı görüntüde en küçük ve en büyük değeri döngüyle bulur."""
    h, w = img.shape
    mn = img[0, 0]
    mx = img[0, 0]
    for y in range(h):
        for x in range(w):
            v = img[y, x]
            if v < mn:
                mn = v
            if v > mx:
                mx = v
    return int(mn), int(mx)


for ad, im in girdiler.items():
    mn_py, mx_py = min_max_dongu.py_func(im)      # saf Python döngüsü
    mn_nb, mx_nb = min_max_dongu(im)              # aynı döngü, Numba ile derlenmiş
    cv_mn, cv_mx, _, _ = cv2.minMaxLoc(im)        # yalnızca kontrol
    print(f"{ad:9s}: döngü (saf Python) min={mn_py}, max={mx_py} | döngü (Numba) min={mn_nb}, max={mx_nb} "
          f"| cv2.minMaxLoc min={int(cv_mn)}, max={int(cv_mx)} | eşit: {(mn_py, mx_py) == (int(cv_mn), int(cv_mx))}")

# %% [markdown]
# ## 3. Doğrusal ölçekleme (float hesap, `max == min` koruması)
#
# $$O(x,y) = \operatorname{round}\!\left( (I(x,y) - \min)\cdot\frac{255}{\max-\min} \right)$$
#
# * Hesap **float** (`float64`) yapılır; uint8 ile çıkarma/çarpma taşma (overflow) ve tam sayı bölme hatası verir.
# * Yuvarlama `round` ile en yakın tam sayıya yapılır (eşitlikte çifte yuvarlama, OpenCV'nin `cvRound`'u ile aynı davranış), sonuç [0, 255] aralığında kırpılır ve uint8'e çevrilir.
# * **Koruma:** `max == min` ise (sabit görüntü) payda sıfırdır. Görüntüde kontrast bilgisi olmadığı için bölme yapılmaz ve görüntü **değiştirilmeden** döndürülür.
# * Ölçekleme için hazır fonksiyon (`cv2.normalize`, `np.interp` vb.) kullanılmaz; `cv2.normalize` yalnızca §4'te doğrulama için çağrılır.

# %%
@njit(cache=True)
def dogrusal_olcekle(img, mn, mx):
    """[mn, mx] aralığını [0, 255]'e doğrusal olarak gerer (döngüyle, float hesap)."""
    h, w = img.shape
    out = np.empty((h, w), np.uint8)
    if mx == mn:                       # koruma: sabit görüntü -> sıfıra bölme yok
        for y in range(h):
            for x in range(w):
                out[y, x] = img[y, x]
        return out
    olcek = 255.0 / (mx - mn)          # float64
    for y in range(h):
        for x in range(w):
            v = (float(img[y, x]) - mn) * olcek
            r = round(v)               # en yakın tam sayı (eşitlikte çift)
            if r < 0:
                r = 0
            elif r > 255:
                r = 255
            out[y, x] = r
    return out


def kontrast_ger(img):
    """Madde 1'in tamamı: döngüyle min/max + doğrusal ölçekleme."""
    mn, mx = min_max_dongu(img)
    return dogrusal_olcekle(img, mn, mx)


cikislar = {}
for ad, im in girdiler.items():
    mn, mx = min_max_dongu(im)
    cikislar[ad] = dogrusal_olcekle(im, mn, mx)
    mn2, mx2 = min_max_dongu(cikislar[ad])
    print(f"{ad:9s}: giriş aralığı [{mn}, {mx}] ({mx - mn + 1} farklı seviye mümkün) -> çıkış aralığı [{mn2}, {mx2}]")
    kaydet(f"01_cikti_{ad}_gerilmis.png", cikislar[ad])

# %% [markdown]
# ## 4. Doğrulama: saf Python döngüsü, Numba, NumPy formülü ve OpenCV
#
# * `dogrusal_olcekle.py_func`: aynı fonksiyonun derlenmemiş saf Python hâli,
# * NumPy vektörel formül: aynı denklemin dizi hâli (yalnızca kontrol),
# * `cv2.normalize(..., 0, 255, cv2.NORM_MINMAX)`: OpenCV'nin hazır doğrusal ölçeklemesi (yalnızca kontrol).
#
# Tablo, Numba çıktısının her birinden **maksimum** ve **ortalama mutlak farkını** verir.

# %%
satirlar = []
for ad, im in girdiler.items():
    mn, mx = min_max_dongu(im)
    saf = dogrusal_olcekle.py_func(im, mn, mx)
    vekt = np.clip(np.rint((im.astype(np.float64) - mn) * (255.0 / (mx - mn))), 0, 255).astype(np.uint8)
    ocv = cv2.normalize(im, None, 0, 255, cv2.NORM_MINMAX)
    for ref_ad, ref in [("saf Python döngüsü", saf), ("NumPy formülü", vekt), ("cv2.normalize", ocv)]:
        mxd, ortd, n = fark(cikislar[ad], ref)
        satirlar.append([ad, ref_ad, mxd, f"{ortd:.6f}", n])
tablo_yaz(["görüntü", "karşılaştırılan", "maks fark", "ort. fark", "farklı piksel"], satirlar)

# %% [markdown]
# ## 5. Karşılaştırma şekli: önce / sonra görüntüler ve histogramlar
#
# Histogramlar da hazır fonksiyon olmadan, döngüyle sayılır (`histogram_dongu`). Germe, histogramı **biçimini değiştirmeden** [0, 255] boyunca yayar: dolu kutuların sayısı aynı kalır, aralarına boş kutular girer (tarak görünümü).

# %%
@njit(cache=True)
def histogram_dongu(img):
    h = np.zeros(256, np.int64)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            h[img[y, x]] += 1
    return h


fig, eks = plt.subplots(2, 4, figsize=(17, 7.5))
for i, (ad, im) in enumerate(girdiler.items()):
    out = cikislar[ad]
    mn, mx = min_max_dongu(im)
    eks[i, 0].imshow(im, cmap="gray", vmin=0, vmax=255)
    eks[i, 0].set_title(f"{ad}: önce (aralık {mn}–{mx})")
    eks[i, 1].imshow(out, cmap="gray", vmin=0, vmax=255)
    eks[i, 1].set_title(f"{ad}: sonra (aralık 0–255)")
    for j, (g, renk, bas) in enumerate([(im, "tab:blue", "önce"), (out, "tab:orange", "sonra")]):
        hst = histogram_dongu(g)
        eks[i, 2 + j].bar(np.arange(256), hst, width=1.0, color=renk)
        eks[i, 2 + j].set_xlim(-2, 257)
        eks[i, 2 + j].set_title(f"{ad}: histogram ({bas}), dolu kutu = {np.count_nonzero(hst)}")
        eks[i, 2 + j].set_xlabel("parlaklık değeri")
        eks[i, 2 + j].set_ylabel("piksel sayısı")
    for k in range(2):
        eks[i, k].axis("off")
fig.suptitle("Madde 1 — Doğrusal kontrast germe: önce / sonra görüntüler ve histogramlar")
fig.tight_layout()
goster(fig, "01_karsilastirma_goruntu_histogram.png")

# %% [markdown]
# ## 6. Kenar durumları: sabit görüntü (`max == min`) ve tam aralık
#
# * Sabit görüntüde koruma devreye girer, görüntü aynen döner (bölme hatası ya da `nan` oluşmaz). OpenCV'nin `cv2.normalize` fonksiyonu bu durumda ölçeği 0 alıp bütün pikselleri alt sınıra (0) çeker; biz bilgi kaybetmemek için görüntüyü korumayı seçtik. Bu fark bilinçli bir tasarım kararıdır.
# * Zaten 0–255 aralığını kullanan görüntü değişmeden kalmalıdır.
# * İki değerli ve tek satırlık görüntüler de denenir.

# %%
testler = {
    "sabit (128)": np.full((40, 50), 128, np.uint8),
    "sabit (0)": np.zeros((7, 9), np.uint8),
    "tam aralık 0..255": np.tile(np.arange(256, dtype=np.uint8), (4, 1)),
    "iki değer {100, 101}": np.array([[100, 101], [101, 100]], np.uint8),
    "tek satır": np.array([[10, 20, 30, 40]], np.uint8),
}
satirlar = []
for ad, im in testler.items():
    out = kontrast_ger(im)
    mn, mx = min_max_dongu(im)
    ocv = cv2.normalize(im, None, 0, 255, cv2.NORM_MINMAX)
    satirlar.append([ad, f"[{mn}, {mx}]", f"[{out.min()}, {out.max()}]", bool(np.array_equal(out, im)),
                     fark(out, ocv)[0]])
tablo_yaz(["test", "giriş aralığı", "çıkış aralığı", "girişle aynı mı", "cv2.normalize'a maks fark"], satirlar)
assert np.array_equal(kontrast_ger(testler["sabit (128)"]), testler["sabit (128)"])
assert np.array_equal(kontrast_ger(testler["tam aralık 0..255"]), testler["tam aralık 0..255"])
assert np.array_equal(kontrast_ger(testler["iki değer {100, 101}"]), np.array([[0, 255], [255, 0]], np.uint8))
print("Kenar durumu testleri geçti.")

# %% [markdown]
# ## 7. Süre ölçümü
#
# Her süre 2 ısınma çalıştırmasından sonra 7 ölçümün ortancasıdır (`time.perf_counter`). Saf Python döngüsü yavaş olduğu için 3 kez ölçülür.

# %%
im = girdiler["astronot"]
mn, mx = min_max_dongu(im)
satirlar = [
    ["min/max — saf Python döngüsü", f"{sure_olc(min_max_dongu.py_func, im, tekrar=3, isinma=1):.2f}"],
    ["min/max — Numba döngüsü", f"{sure_olc(min_max_dongu, im):.3f}"],
    ["ölçekleme — saf Python döngüsü", f"{sure_olc(dogrusal_olcekle.py_func, im, mn, mx, tekrar=3, isinma=1):.2f}"],
    ["ölçekleme — Numba döngüsü", f"{sure_olc(dogrusal_olcekle, im, mn, mx):.3f}"],
    ["cv2.normalize (karşılaştırma)", f"{sure_olc(cv2.normalize, im, None, 0, 255, cv2.NORM_MINMAX):.3f}"],
]
print(f"Görüntü: astronot, {im.shape[0]}×{im.shape[1]} piksel")
tablo_yaz(["işlem", "süre (ms, ortanca)"], satirlar)

# %% [markdown]
# ## 8. Yorum
#
# * **Min / max:** Döngü, sentetik görüntüde **81 / 144**, astronot fotoğrafında **95 / 172** değerlerini buldu; saf Python döngüsü, Numba döngüsü ve `cv2.minMaxLoc` aynı sonucu verdi. İki girdi 256 seviyelik aralığın yalnızca 64 ve 78 genişliğindeki bir dilimini kullanıyor; bu yüzden görüntüler soluk ve gri görünüyor.
# * **Germe:** Çıkış her iki görüntüde tam **0–255** aralığını kullanıyor. Numba döngüsünün sonucu saf Python döngüsü, NumPy formülü ve `cv2.normalize` ile **piksel piksel aynı** (§4 tablosunda maks fark 0, ortalama fark 0).
# * **Histogram:** Germe histogramın biçimini korur; dolu kutu sayısı aynı kalır (§5 başlıklarında sentetikte 39 → 39, astronotta 78 → 78), kutular arasına boşluk girer. Doğrusal germe yeni gri seviye yaratamaz, yalnızca var olanları yayar; bu yüzden histogramın bir bölgede yığılması (ör. astronot fotoğrafının koyu arka planı) giderilmez. Bunu Görev 2'deki histogram eşitleme yapar.
# * **Koruma:** Sabit görüntüde `max == min` koruması sıfıra bölmeyi engelledi ve görüntü aynen döndü (§6). Bu durumda OpenCV görüntüyü 0'a çekiyor; tablodaki 128'lik fark bu bilinçli tasarım farkından kaynaklanıyor.
# * **Süre:** Aynı döngüler saf Python'da 34 ms (min/max) ve 128 ms (ölçekleme) sürerken Numba ile derlenince 0.007 ms ve 0.097 ms'ye iniyor (§7; `cv2.normalize` 0.058 ms, aynı mertebe). Algoritma değişmedi; fark yalnızca yorumlayıcı maliyetinin kalkmasından geliyor.

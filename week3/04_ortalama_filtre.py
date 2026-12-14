# %% [markdown]
# # Hafta 3 · Görev 4 — 3×3 ortalama filtre ile konvolüsyon (Madde 4)
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# **Ders:** EBLG351 Görüntü İşleme · **Görev 2:** Uzamsal Filtreler (teslim: 12.10.2026)
#
# > *Gauss gürültüsü eklenmiş bir görüntüye 3×3 ortalama (mean) çekirdeğini iç içe döngülerle, gerçek konvolüsyon olarak uygulayınız. Görüntü boyutu korunmalıdır. Sonucu OpenCV ile doğrulayınız ve MSE / PSNR ile değerlendiriniz.*
#
# | Değerlendirme maddesi | İstenen | Bu notebook'taki bölüm |
# | --- | --- | --- |
# | Madde 4 (15 p) | Gauss gürültülü görüntü | §1 Girdi |
# | Madde 4 | `reflect101` kenar doldurma, boyutun korunması | §2 Kenar doldurma |
# | Madde 4 | 3×3 ortalama çekirdeği, iç içe döngülerle **gerçek konvolüsyon** (çekirdeğin 180° çevrilmesi ve açıklaması) | §3 Konvolüsyon |
# | Madde 4 | `cv2.blur` / `cv2.filter2D` ile doğrulama | §4 Doğrulama |
# | Madde 4 | MSE / PSNR tablosu | §5 MSE / PSNR |
# | — | Görsel karşılaştırma, süre ölçümü, yorum | §6, §7, §8 |
#
# Aynı kod `04_ortalama_filtre.py` dosyasında da vardır (`python 04_ortalama_filtre.py` ile baştan sona çalışır). Notebook'taki kod ile .py dosyasındaki kod birebir aynıdır.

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
# ## 1. Girdi: temiz görüntü ve Gauss gürültülü görüntü
#
# Temiz referans, astronot fotoğrafının gri hâlidir (512×512). Üzerine ortalaması 0, standart sapması **σ = 20** olan Gauss gürültüsü eklenir (sabit tohum, sonuç [0, 255]'e kırpılıp yuvarlanır). İki görüntü diske yazılıp `cv2.imread` ile okunur. MSE / PSNR temiz referansa göre hesaplanır.

# %%
SIGMA = 20.0
kaydet("04_girdi_temiz.png", ortak.astronot_gri())
kaydet("04_girdi_gauss_gurultulu.png", ortak.gauss_gurultu(ortak.astronot_gri(), sigma=SIGMA))
temiz = cv2.imread(os.path.join(ortak.SONUC, "04_girdi_temiz.png"), cv2.IMREAD_GRAYSCALE)
gurultulu = cv2.imread(os.path.join(ortak.SONUC, "04_girdi_gauss_gurultulu.png"), cv2.IMREAD_GRAYSCALE)
gercek_sigma = (gurultulu.astype(np.float64) - temiz).std()
print(f"boyut={gurultulu.shape}, eklenen gürültünün ölçülen std'si (kırpmadan sonra) = {gercek_sigma:.2f}")

# %% [markdown]
# ## 2. Kenar doldurma: `BORDER_REFLECT_101`
#
# 3×3 çekirdek her pikselin bir komşuluğuna bakar; kenar piksellerinde görüntü dışına çıkan komşular için görüntü her yönden `r = 1` piksel genişletilir. `reflect101` kenarı **tekrarlamadan** yansıtır (`… c b | a b c … | … x y | x w …`): `dolgu[−1] = img[1]`, `dolgu[H] = img[H−2]`. Bu, `cv2.blur` ve `cv2.filter2D`'nin varsayılan kenar türüdür (`BORDER_DEFAULT = BORDER_REFLECT_101`). Doldurulmuş görüntü `(H+2r)×(W+2r)` olur; konvolüsyon yalnızca özgün `H×W` konumlar için hesaplandığından **çıkış boyutu girişle aynıdır**.

# %%
@njit(cache=True)
def yansit101(i, n):
    """BORDER_REFLECT_101 dizin eşlemesi."""
    if n == 1:
        return 0
    while i < 0 or i >= n:
        if i < 0:
            i = -i
        if i >= n:
            i = 2 * (n - 1) - i
    return i


@njit(cache=True)
def kenar_doldur_reflect101(img, r):
    H, W = img.shape
    out = np.empty((H + 2 * r, W + 2 * r), img.dtype)
    for y in range(H + 2 * r):
        yy = yansit101(y - r, H)
        for x in range(W + 2 * r):
            out[y, x] = img[yy, yansit101(x - r, W)]
    return out


dolgu = kenar_doldur_reflect101(gurultulu, 1)
print(f"doldurulmuş boyut {dolgu.shape} | cv2.copyMakeBorder(BORDER_REFLECT_101) ile aynı: "
      f"{np.array_equal(dolgu, cv2.copyMakeBorder(gurultulu, 1, 1, 1, 1, cv2.BORDER_REFLECT_101))}")
kucuk = np.arange(12, dtype=np.uint8).reshape(3, 4)
print("küçük örnek (3×4):\n", kucuk, "\nreflect101 ile 1 piksel doldurulmuş:\n", kenar_doldur_reflect101(kucuk, 1))

# %% [markdown]
# ## 3. Gerçek konvolüsyon (iç içe döngüler)
#
# Ayrık 2B konvolüsyonun tanımı:
#
# $$g(y,x) = (f * k)(y,x) = \sum_{i=-r}^{r}\sum_{j=-r}^{r} k(i,j)\, f(y-i,\,x-j)$$
#
# Görüntü indisinde **eksi** işareti vardır: çekirdek görüntü üzerinde gezdirilmeden önce iki eksende de çevrilir (**180° döndürülür**). Eksi işareti olmayan toplam, yani $\sum k(i,j)\,f(y+i,x+j)$, **korelasyondur**; `cv2.filter2D` aslında korelasyon hesaplar. Kodda bu çevirme açıkça `k[2r − i, 2r − j]` olarak yazılmıştır.
#
# 3×3 ortalama çekirdeğinin dokuz katsayısı da `1/9`'dur; simetrik olduğundan çevrilmiş hâli kendisine eşittir ve konvolüsyon ile korelasyon aynı sonucu verir. Çevirmenin gerçekten yapıldığını göstermek için §4'te **simetrik olmayan** bir çekirdekle de test yapılır.
#
# Toplam `float64` tutulur; `uint8` çıktı için en yakın tam sayıya yuvarlanır ve [0, 255]'e kırpılır (OpenCV'nin `saturate_cast` davranışı).

# %%
@njit(cache=True)
def konvolusyon(img, k):
    """Tek kanallı görüntü ile (2r+1)×(2r+1) çekirdeğin gerçek konvolüsyonu.
    reflect101 doldurma; çıkış float64 ve girişle aynı boyutta."""
    r = k.shape[0] // 2
    H, W = img.shape
    p = kenar_doldur_reflect101(img, r)
    out = np.empty((H, W), np.float64)
    for y in range(H):
        for x in range(W):
            s = 0.0
            for i in range(2 * r + 1):          # p[y+i, x+j] = f(y + i - r, x + j - r)
                for j in range(2 * r + 1):
                    s += k[2 * r - i, 2 * r - j] * p[y + i, x + j]   # çekirdek 180° çevrilmiş
            out[y, x] = s
    return out


@njit(cache=True)
def uint8_yap(f):
    """float -> uint8: en yakın tam sayıya yuvarlama + [0, 255] kırpma."""
    H, W = f.shape
    out = np.empty((H, W), np.uint8)
    for y in range(H):
        for x in range(W):
            out[y, x] = min(max(round(f[y, x]), 0), 255)
    return out


ORTALAMA_3x3 = np.full((3, 3), 1.0 / 9.0)


def ortalama_filtre_3x3(img):
    return uint8_yap(konvolusyon(img, ORTALAMA_3x3))


filtreli = ortalama_filtre_3x3(gurultulu)
kaydet("04_cikti_ortalama_3x3.png", filtreli)
print(f"giriş boyutu {gurultulu.shape} -> çıkış boyutu {filtreli.shape} (korundu: {filtreli.shape == gurultulu.shape})")

# %% [markdown]
# ## 4. Doğrulama
#
# 1. Elle 3×3 ortalama ↔ `cv2.blur(img, (3, 3))` ve `cv2.filter2D(img, -1, 1/9·ones)`.
# 2. Aynı fonksiyonun derlenmemiş saf Python hâli (`.py_func`) ↔ Numba sürümü.
# 3. **Çevirme testi:** simetrik olmayan `K` çekirdeğiyle `konvolusyon(img, K)` sonucu `cv2.filter2D(img, CV_32F, flip(K))` ile aynı, `cv2.filter2D(img, CV_32F, K)` ile **farklı** olmalıdır. Bu, kodun korelasyon değil gerçek konvolüsyon yaptığını gösterir.

# %%
def saf_python_ortalama(img):
    """Aynı adımlar derlenmemiş saf Python döngüleriyle (.py_func)."""
    return uint8_yap.py_func(konvolusyon.py_func(img, ORTALAMA_3x3))


satirlar = []
for ad, ref in [("cv2.blur (3×3)", cv2.blur(gurultulu, (3, 3))),
                ("cv2.filter2D (1/9 çekirdek)", cv2.filter2D(gurultulu, -1, ORTALAMA_3x3)),
                ("cv2.boxFilter (normalize)", cv2.boxFilter(gurultulu, -1, (3, 3))),
                ("saf Python döngüsü", saf_python_ortalama(gurultulu))]:
    mxd, ortd, n = fark(filtreli, ref)
    satirlar.append([ad, mxd, f"{ortd:.6f}", n])
tablo_yaz(["karşılaştırılan", "maks fark", "ort. fark", "farklı piksel"], satirlar)

K = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, -1.0], [3.0, 0.0, 0.5]])
elle = konvolusyon(gurultulu, K)
cv_cevrik = cv2.filter2D(gurultulu.astype(np.float32), cv2.CV_32F, cv2.flip(K, -1).astype(np.float32))
cv_duz = cv2.filter2D(gurultulu.astype(np.float32), cv2.CV_32F, K.astype(np.float32))
print(f"Çevirme testi (simetrik olmayan K): |konvolüsyon − filter2D(flip(K))| maks = {np.abs(elle - cv_cevrik).max():.4f}, "
      f"|konvolüsyon − filter2D(K)| maks = {np.abs(elle - cv_duz).max():.1f}")

# %% [markdown]
# ## 5. MSE / PSNR tablosu
#
# $$\mathrm{MSE} = \frac{1}{HW}\sum (I_{\text{temiz}} - I)^2, \qquad \mathrm{PSNR} = 10\log_{10}\frac{255^2}{\mathrm{MSE}}\ \text{dB}$$
#
# Tabloda gürültülü görüntü, elle 3×3 ortalama ve karşılaştırma için 5×5 ortalama ile 3×3 Gauss bulanıklaştırma (OpenCV) vardır. Ayrıca üç farklı gürültü düzeyi (σ = 10, 20, 30) için elle 3×3 ortalamanın kazancı verilir.

# %%
adaylar = [
    ("gürültülü (filtresiz)", gurultulu),
    ("elle 3×3 ortalama (bu çalışma)", filtreli),
    ("cv2.blur 3×3", cv2.blur(gurultulu, (3, 3))),
    ("cv2.blur 5×5 (karşılaştırma)", cv2.blur(gurultulu, (5, 5))),
    ("cv2.GaussianBlur 3×3 (karşılaştırma)", cv2.GaussianBlur(gurultulu, (3, 3), 0)),
]
tablo_yaz(["görüntü", "MSE", "PSNR (dB)"],
          [[ad, f"{ortak.mse(temiz, g):.2f}", f"{ortak.psnr(temiz, g):.2f}"] for ad, g in adaylar])

satirlar = []
for s in (10.0, 20.0, 30.0):
    g = ortak.gauss_gurultu(temiz, sigma=s)
    f = ortalama_filtre_3x3(g)
    satirlar.append([s, f"{ortak.psnr(temiz, g):.2f}", f"{ortak.psnr(temiz, f):.2f}",
                     f"{ortak.psnr(temiz, f) - ortak.psnr(temiz, g):+.2f}"])
tablo_yaz(["σ", "PSNR gürültülü (dB)", "PSNR 3×3 ortalama (dB)", "kazanç (dB)"], satirlar)

# %% [markdown]
# ## 6. Görsel karşılaştırma
#
# Üst satır: tam görüntüler. Alt satır: yüz bölgesinden 128×128 yakınlaştırma ve elle sonucun `cv2.blur`'dan farkı (tamamen siyah = fark yok).

# %%
y0, x0 = 40, 170
fig, eks = plt.subplots(2, 4, figsize=(18, 9))
for j, (bas, g) in enumerate([("temiz referans", temiz), (f"Gauss gürültülü (σ={SIGMA:.0f})", gurultulu),
                              ("elle 3×3 ortalama", filtreli), ("cv2.blur 3×3", cv2.blur(gurultulu, (3, 3)))]):
    eks[0, j].imshow(g, cmap="gray", vmin=0, vmax=255)
    eks[0, j].set_title(f"{bas}\nPSNR = {ortak.psnr(temiz, g):.2f} dB" if j else bas)
    eks[0, j].axis("off")
    if j < 3:
        eks[1, j].imshow(g[y0:y0 + 128, x0:x0 + 128], cmap="gray", vmin=0, vmax=255)
        eks[1, j].set_title(f"{bas} (yakın)")
        eks[1, j].axis("off")
fm = eks[1, 3].imshow(np.abs(filtreli.astype(int) - cv2.blur(gurultulu, (3, 3))), cmap="magma", vmin=0, vmax=1)
eks[1, 3].set_title("|elle − cv2.blur|")
eks[1, 3].axis("off")
fig.colorbar(fm, ax=eks[1, 3], fraction=0.046)
fig.suptitle("Madde 4 — 3×3 ortalama filtre (gerçek konvolüsyon, reflect101)")
fig.tight_layout()
goster(fig, "04_karsilastirma.png")

# %% [markdown]
# ## 7. Süre ölçümü (512×512)

# %%
tablo_yaz(["işlem", "süre (ms, ortanca)"], [
    ["3×3 ortalama — saf Python döngüsü", f"{sure_olc(saf_python_ortalama, gurultulu, tekrar=3, isinma=0):.1f}"],
    ["3×3 ortalama — Numba döngüsü", f"{sure_olc(ortalama_filtre_3x3, gurultulu):.3f}"],
    ["cv2.blur 3×3", f"{sure_olc(cv2.blur, gurultulu, (3, 3)):.3f}"],
    ["cv2.filter2D 3×3", f"{sure_olc(cv2.filter2D, gurultulu, -1, ORTALAMA_3x3):.3f}"],
])

# %% [markdown]
# ## 8. Yorum
#
# * **Doğruluk:** Elle yazılan 3×3 ortalama, `cv2.blur`, `cv2.filter2D` ve `cv2.boxFilter` ile **piksel piksel aynı** (maks fark 0, ortalama fark 0); derlenmemiş saf Python sürümü de aynı sonucu veriyor (§4). `reflect101` doldurma `cv2.copyMakeBorder` ile aynı ve çıkış boyutu (512×512) korunuyor.
# * **Gerçek konvolüsyon:** Simetrik olmayan çekirdekle yapılan testte sonuç `filter2D(flip(K))` ile tamamen aynı (fark 0.0000), çevrilmemiş `filter2D(K)` ile ise 1191.5'e varan fark var. Yani kod korelasyon değil, çekirdeği 180° çeviren gerçek konvolüsyon yapıyor; ortalama çekirdeği simetrik olduğu için bu fark sonuçta görünmüyor.
# * **Gürültü giderme:** σ = 20 için PSNR **22.59 dB → 27.53 dB** (+4.93 dB), MSE 357.84 → 114.87 (§5). Kırpma nedeniyle eklenen gürültünün ölçülen std'si 18.88. Bağımsız gürültünün varyansı 9 pikselin ortalamasında kuramsal olarak 9'da birine iner; MSE'nin yalnızca yaklaşık 3 kat düşmesinin nedeni, filtrenin kenar ve dokuları da bulanıklaştırması (sinyal kaybı).
# * **Karşılaştırma:** 5×5 ortalama daha çok bulanıklaştırdığı için daha düşük PSNR veriyor (25.53 dB); merkeze daha fazla ağırlık veren 3×3 Gauss biraz daha iyi (28.10 dB). σ = 10'da kazanç yalnızca +0.77 dB, σ = 30'da +6.43 dB: gürültü azken bulanıklaştırmanın ayrıntı kaybı, gürültü azalmasının getirisine yaklaşıyor.
# * **Süre:** Saf Python döngüsü 1.17 s, Numba 4.9 ms, `cv2.blur` 0.06 ms (§7). OpenCV kutu filtresini ayrılabilir (önce satır, sonra sütun) kayan toplamlarla ve SIMD ile hesapladığı için piksel başına 9 çarpma yapan doğrudan konvolüsyondan çok daha hızlı.

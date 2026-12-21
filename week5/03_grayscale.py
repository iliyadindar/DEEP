# %% [markdown]
# # Hafta 5 · Görev 4 (Renk Uzayları) — Madde 3: Renkli görüntüyü griye çevirme
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# | Değerlendirme maddesi | Bu dosyadaki bölüm |
# | --- | --- |
# | Madde 3 — `cv2.cvtColor(..., COLOR_BGR2GRAY)` ile gri görüntü | §1 |
# | Madde 3 — kendi fonksiyonumuz (BGR sırası, BT.601, OpenCV'nin 8 bit sabit noktalı katsayıları ve yuvarlaması) | §2 |
# | Madde 3 — hata = mutlak farklar toplamı (SAD); fotoğrafta ve 16.777.216 rengin tamamında 0 | §3 |
# | Madde 3 — kayan noktalı sürümün neden farklı çıktığının açıklaması | §4 |
# | Görsel karşılaştırma ve süre | §5 |
# | Yorum | §6 |
#
# Aynı kod **`03_grayscale.py`** dosyasında da birebir bulunur.
#
# **Ne isteniyor?** Renkli görüntü hem OpenCV ile hem kendi yazdığımız fonksiyonla tek kanallı gri görüntüye çevrilecek; iki sonucun karşılık gelen piksellerinin mutlak farklarının toplamı hata değeri olarak raporlanacak.

# %%
import sys
import time
from pathlib import Path

import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["figure.dpi"] = 80          # notebook içi gösterim çözünürlüğü (kaydedilen dosyalar savefig dpi ile)
import numpy as np
import cv2


def goster():
    if "ipykernel" in sys.modules:
        plt.show()
    else:
        plt.close("all")


try:
    HAFTA = Path(__file__).resolve().parent
except NameError:
    HAFTA = Path.cwd()
SONUC = HAFTA / "results"
SONUC.mkdir(exist_ok=True)
YEDEK_URL = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/rocket.jpg"


def goruntu_yolu():
    for p in [HAFTA.parent / "week4" / "assets" / "rocket.jpg",
              Path("../week4/assets/rocket.jpg"), Path("week4/assets/rocket.jpg")]:
        if p.exists():
            return p
    import urllib.request
    hedef = Path("/tmp/rocket.jpg")
    urllib.request.urlretrieve(YEDEK_URL, hedef)
    return hedef


def tum_renkler():
    """16.777.216 rengin her birini tam bir kez içeren 4096x4096 BGR görüntü."""
    v = np.arange(1 << 24, dtype=np.uint32)
    return np.stack([(v >> 16) & 255, (v >> 8) & 255, v & 255], axis=-1).astype(np.uint8).reshape(4096, 4096, 3)


def medyan_sure(f, tekrar=7, isinma=2):
    for _ in range(isinma):
        f()
    s = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        f()
        s.append(time.perf_counter() - t0)
    return float(np.median(s))


img = cv2.imread(str(goruntu_yolu()), cv2.IMREAD_COLOR)   # BGR
H, W, _ = img.shape
print(f"Görüntü: {W}x{H}, BGR | OpenCV {cv2.__version__}")

# %% [markdown]
# ## §1 OpenCV ile gri dönüşüm
#
# `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)` ITU-R BT.601 parlaklık (luma) formülünü uygular:
#
# $$Y = 0.299\,R + 0.587\,G + 0.114\,B$$
#
# Görüntü BGR sırasıyla okunduğu için katsayılar ters sırada eşleşir: kanal 0 (B) × 0,114, kanal 1 (G) × 0,587, kanal 2 (R) × 0,299.

# %%
gri_cv = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print("cv2 gri:", gri_cv.shape, gri_cv.dtype, "| min/ort/maks =", int(gri_cv.min()), f"{gri_cv.mean():.2f}", int(gri_cv.max()))

# %% [markdown]
# ## §2 Kendi gri dönüşüm fonksiyonumuz
#
# OpenCV 8 bitlik görüntülerde kayan nokta çarpması yapmaz; katsayıları **2¹⁵ = 32768** ile ölçeklenmiş tam sayılar olarak tutar ve sonucu yuvarlayarak geri ölçekler:
#
# $$Y = \left(3735\,B + 19235\,G + 9798\,R + 2^{14}\right) \gg 15$$
#
# * `9798 = round(0.299·32768)`, `19235 = round(0.587·32768)`. Mavi için `round(0.114·32768) = 3736` olurdu; OpenCV 3735 kullanır ki üç katsayının toplamı **tam 32768** olsun. Böylece beyaz (255, 255, 255) tam olarak 255'e gider ve sonuç hiçbir zaman 255'i aşmaz.
# * `+ 2¹⁴` (yarım birim) eklenip 15 bit sağa kaydırmak, "en yakına yuvarlama" demektir (OpenCV'deki `CV_DESCALE` makrosu).
#
# Fonksiyon önce tek piksel için (okunaklı skaler sürüm) yazıldı, sonra aynı tam sayı formülü NumPy ile bütün görüntüye uygulandı. Ara hesap 32 bit tam sayıda yapılır: en büyük ara değer `255·32768 + 16384 < 2³¹`.

# %%
GRI_SHIFT = 15
B2Y, G2Y, R2Y = 3735, 19235, 9798          # BT.601 × 2^15, toplam = 32768
assert B2Y + G2Y + R2Y == 1 << GRI_SHIFT
print("Katsayı kontrolü: round(0.299·2^15) =", round(0.299 * 32768), "| round(0.587·2^15) =", round(0.587 * 32768),
      "| round(0.114·2^15) =", round(0.114 * 32768), "→ OpenCV 3735 kullanır (toplam 32768 olsun diye)")


def gri_piksel(b, g, r):
    """Tek bir BGR pikselin gri değeri (skaler, okunaklı sürüm)."""
    return (b * B2Y + g * G2Y + r * R2Y + (1 << (GRI_SHIFT - 1))) >> GRI_SHIFT


def bgr_to_gray(img_bgr):
    """Kendi BGR -> GRAY dönüşümümüz: BT.601, OpenCV ile aynı 15 bit sabit nokta ve yuvarlama."""
    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3 or img_bgr.dtype != np.uint8:
        raise ValueError("HxWx3 uint8 BGR görüntü bekleniyor")
    b = img_bgr[..., 0].astype(np.int32)    # kanal 0 = mavi
    g = img_bgr[..., 1].astype(np.int32)    # kanal 1 = yeşil
    r = img_bgr[..., 2].astype(np.int32)    # kanal 2 = kırmızı
    y = (b * B2Y + g * G2Y + r * R2Y + (1 << (GRI_SHIFT - 1))) >> GRI_SHIFT
    return y.astype(np.uint8)                # y her zaman 0..255 aralığında


gri_kendi = bgr_to_gray(img)

# Skaler sürüm ile vektörel sürüm aynı mı? (rastgele 2000 piksel)
rng = np.random.default_rng(5)
ys, xs = rng.integers(0, H, 2000), rng.integers(0, W, 2000)
uyusmayan = sum(gri_piksel(*map(int, img[y_, x_])) != gri_kendi[y_, x_] for y_, x_ in zip(ys, xs))
print("Skaler gri_piksel ile vektörel bgr_to_gray arasında uyuşmayan örnek piksel:", uyusmayan)

# %% [markdown]
# ## §3 Hata değeri: mutlak farklar toplamı
#
# Hata `SAD = Σ |gri_kendi(x,y) − gri_cv(x,y)|` olarak tanımlanır (taşma olmasın diye `int64` ile). Fotoğrafa ek olarak, sonucun yalnızca bu görüntüye özgü olmadığını göstermek için **bütün 16.777.216 BGR rengini** içeren 4096×4096 test görüntüsünde de hesaplanır.

# %%
def sad(a, b):
    return int(np.abs(a.astype(np.int64) - b.astype(np.int64)).sum())


hata_foto = sad(gri_kendi, gri_cv)
print(f"Fotoğraf: SAD = {hata_foto}, en büyük fark = {int(np.abs(gri_kendi.astype(int) - gri_cv).max())}, "
      f"farklı piksel = {int(np.count_nonzero(gri_kendi != gri_cv))} / {H*W:,}")

tum = tum_renkler()
gri_tum_cv = cv2.cvtColor(tum, cv2.COLOR_BGR2GRAY)
gri_tum_kendi = bgr_to_gray(tum)
hata_tum = sad(gri_tum_kendi, gri_tum_cv)
print(f"Bütün 16.777.216 renk: SAD = {hata_tum}, farklı piksel = {int(np.count_nonzero(gri_tum_kendi != gri_tum_cv))}")
assert hata_foto == 0 and hata_tum == 0

# %% [markdown]
# ## §4 Kayan noktalı sürüm ve diğer yaklaşımlar neden farklı?
#
# Aynı formül `round(0.299·R + 0.587·G + 0.114·B)` şeklinde kayan noktayla hesaplanırsa sonuç bazı piksellerde 1 seviye farklı çıkar. İki neden vardır:
#
# 1. **Katsayılar birebir aynı değil:** `9798/32768 = 0,2990112…`, `19235/32768 = 0,5870056…`, `3735/32768 = 0,1139832…`. Fark çok küçüktür ama değer bir yuvarlama sınırının (x,5) hemen yakınındaysa sonucu bir tarafa iter.
# 2. **Tam ortadaki değerler:** NumPy `rint` x,5'i en yakın **çift** sayıya yuvarlar (banker yuvarlaması), sabit noktalı hesap ise yukarı yuvarlar.
#
# Karşılaştırma için 14 bitlik katsayılar (OpenCV'nin YCrCb dönüşümündeki Y için kullandığı 4899, 9617, 1868), kanalların basit ortalaması ve BGR'yi yanlışlıkla RGB sanmak da ölçülmüştür.

# %%
def gri_float(im, w=(0.114, 0.587, 0.299)):
    f = im[..., 0] * w[0] + im[..., 1] * w[1] + im[..., 2] * w[2]
    return np.clip(np.rint(f), 0, 255).astype(np.uint8)


def gri_14bit(im):
    b, g, r = [im[..., i].astype(np.int32) for i in range(3)]
    return ((b * 1868 + g * 9617 + r * 4899 + (1 << 13)) >> 14).astype(np.uint8)


yontemler = {
    "kendi (15 bit sabit nokta)": bgr_to_gray,
    "kayan nokta round(0.299R+0.587G+0.114B)": gri_float,
    "14 bit katsayılar (1868, 9617, 4899)": gri_14bit,
    "basit ortalama (B+G+R)/3": lambda im: np.rint(im.astype(np.float64).mean(axis=2)).astype(np.uint8),
    "BGR'yi RGB sanmak (kanal sırası hatası)": lambda im: gri_float(im, (0.299, 0.587, 0.114)),
}
print(f"{'yöntem':<44}{'SAD foto':>12}{'farklı px':>11}{'maks':>6}{'SAD tüm renk':>15}{'farklı renk':>13}{'maks':>6}")
tablo = {}
for ad, f in yontemler.items():
    a, b_ = f(img), f(tum)
    s1, s2 = sad(a, gri_cv), sad(b_, gri_tum_cv)
    tablo[ad] = (s1, s2)
    print(f"{ad:<44}{s1:>12,}{int(np.count_nonzero(a != gri_cv)):>11,}{int(np.abs(a.astype(int)-gri_cv).max()):>6}"
          f"{s2:>15,}{int(np.count_nonzero(b_ != gri_tum_cv)):>13,}{int(np.abs(b_.astype(int)-gri_tum_cv).max()):>6}")

# Kayan nokta farklarının nedenini sayısal olarak göster
fl = tum.astype(np.float64)
deger = fl[..., 0] * 0.114 + fl[..., 1] * 0.587 + fl[..., 2] * 0.299
farkli = gri_float(tum) != gri_tum_cv
kesir = deger[farkli] - np.floor(deger[farkli])
print(f"\nKayan noktalı sürümün farklı olduğu {int(farkli.sum()):,} rengin hepsinde ağırlıklı toplamın kesirli kısım "
      f"[{kesir.min():.4f}, {kesir.max():.4f}] aralığında, yani 0,5 yuvarlama sınırına en fazla "
      f"{np.abs(kesir - 0.5).max():.4f} uzaklıkta.")
tam_yarim = int(np.count_nonzero(np.abs(kesir - 0.5) < 1e-9))
print(f"Bunların {tam_yarim:,} tanesi (1e-9 toleransla) tam x,5 (banker yuvarlaması etkisi), geri kalanı katsayı farkından.")

# %% [markdown]
# ## §5 Görsel karşılaştırma ve süre

# %%
fark_cv = np.abs(gri_kendi.astype(int) - gri_cv)
fark_float = np.abs(gri_float(img).astype(int) - gri_cv)
fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
ax[0, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
ax[0, 0].set_title("Orijinal (BGR → RGB ile gösterim)")
ax[0, 1].imshow(gri_cv, cmap="gray", vmin=0, vmax=255)
ax[0, 1].set_title("cv2.cvtColor(BGR2GRAY)")
ax[0, 2].imshow(gri_kendi, cmap="gray", vmin=0, vmax=255)
ax[0, 2].set_title("Kendi bgr_to_gray")
im1 = ax[1, 0].imshow(fark_cv, cmap="magma", vmin=0, vmax=1)
ax[1, 0].set_title(f"|kendi − cv2| (SAD = {hata_foto})")
fig.colorbar(im1, ax=ax[1, 0], fraction=0.035)
im2 = ax[1, 1].imshow(fark_float, cmap="magma", vmin=0, vmax=1)
ax[1, 1].set_title(f"|kayan nokta − cv2| (SAD = {tablo['kayan nokta round(0.299R+0.587G+0.114B)'][0]})")
fig.colorbar(im2, ax=ax[1, 1], fraction=0.035)
SIRA_HATASI = "BGR'yi RGB sanmak (kanal sırası hatası)"
hata_bgr = np.abs(yontemler[SIRA_HATASI](img).astype(int) - gri_cv)
im3 = ax[1, 2].imshow(hata_bgr, cmap="magma")
ax[1, 2].set_title(f"|kanal sırası hatası − cv2| (SAD = {tablo[SIRA_HATASI][0]:,})")
fig.colorbar(im3, ax=ax[1, 2], fraction=0.035, label="gri seviye farkı")
for a in ax.ravel():
    a.set_xlabel("x (sütun)")
    a.set_ylabel("y (satır)")
fig.suptitle("Madde 3 — Gri dönüşüm karşılaştırması")
fig.tight_layout()
fig.savefig(SONUC / "m3_gri_karsilastirma.png", dpi=110)
goster()
cv2.imwrite(str(SONUC / "m3_gri_kendi.png"), gri_kendi)

# Histogram karşılaştırması: iki gri görüntünün histogramı da aynı olmalı
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(cv2.calcHist([gri_cv], [0], None, [256], [0, 256]).ravel(), color="k", lw=2.5, label="cv2 gri")
ax.plot(cv2.calcHist([gri_kendi], [0], None, [256], [0, 256]).ravel(), color="orange", lw=1, ls="--", label="kendi gri")
ax.set_xlabel("Gri seviye (0–255)")
ax.set_ylabel("Piksel sayısı")
ax.set_title("Gri görüntülerin histogramları (üst üste, aynı)")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(SONUC / "m3_gri_histogram.png", dpi=110)
goster()

t_cv = medyan_sure(lambda: cv2.cvtColor(tum, cv2.COLOR_BGR2GRAY))
t_np = medyan_sure(lambda: bgr_to_gray(tum), tekrar=5)
print(f"4096x4096 görüntüde medyan süre: cv2.cvtColor {t_cv*1000:.2f} ms | kendi (NumPy) {t_np*1000:.1f} ms "
      f"| oran {t_np/t_cv:.0f}x")

# %% [markdown]
# ## §6 Yorum
#
# * Kendi `bgr_to_gray` fonksiyonumuz `cv2.cvtColor` ile **birebir aynı** sonucu verdi: fotoğrafta hata (SAD) **0**, olası **16.777.216 rengin tamamında 0**. Bunun nedeni OpenCV'nin kullandığı 15 bitlik tam sayı katsayılarının (3735, 19235, 9798) ve yarım ekleyip kaydırarak yuvarlamanın aynen uygulanmasıdır; kanal sırası BGR olarak ele alınmıştır.
# * Aynı formülün kayan noktalı hali fotoğrafta yalnızca 1 pikselde, bütün renklerde ise 22.313 renkte (≈%0,13) **en fazla 1 seviye** fark verir. Farklı çıkan renklerin hepsinde ağırlıklı toplamın kesirli kısmı 0,5'e çok yakındır; yani fark, tam sayı katsayılarının gerçek katsayılardan ~10⁻⁵ sapmasından ve tam x,5 değerlerinin farklı yuvarlanmasından gelir. Gözle görülmez ama "hata = 0" isteniyorsa sabit noktalı hesap gerekir.
# * OpenCV'nin YCrCb içindeki 14 bitlik katsayılarını kullanmak bile bütün renklerde 43.864 hata verir; bu, "aynı BT.601 formülü" yazmanın yetmediğini, ölçek ve yuvarlamanın da birebir aynı olması gerektiğini gösterir.
# * Basit ortalama fotoğrafta SAD = 1.485.367 (en büyük fark 44 seviye), kanal sırası hatası SAD = 2.060.365 (en büyük fark 47) üretir: özellikle BGR'yi RGB sanmak, bu mavi ağırlıklı gökyüzünü olduğundan çok daha parlak gösterir, çünkü 0,299 ağırlığı yanlışlıkla en güçlü kanal olan maviye uygulanır. Bu, Madde 1'de vurgulanan BGR sırasının pratik sonucudur.
# * Süre (4096×4096): kayıtlı çalıştırmada `cv2.cvtColor` 4,59 ms, NumPy sürümümüz 268,8 ms (≈59 kat yavaş; süreler çalıştırmadan çalıştırmaya biraz değişir); OpenCV SIMD ve çok çekirdek kullanır, NumPy sürümü ise her adımda ara diziler oluşturur; aynı tam sayı formülünün GPU sürümü Madde 6'dadır.

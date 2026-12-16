# %% [markdown]
# # Hafta 5 · Görev 4 (Renk Uzayları) — Madde 4: Renk uzayı dönüşümlerini kendimiz yazmak
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# | Değerlendirme maddesi | Bu dosyadaki bölüm |
# | --- | --- |
# | Madde 4 — kendi BGR→GRAY, BGR→YCrCb, BGR→YUV, BGR→XYZ, BGR→HSV, YCrCb→BGR fonksiyonları | §1, §2 |
# | Madde 4 — dönüşümün **fonksiyon pointer'ı karşılığı** bir tablodan (fonksiyon referansı tutan sözlük) seçilmesi | §3 |
# | Madde 4 — her dönüşümün `cv2.cvtColor` ile karşılaştırılması, SAD ve en büyük hata (fotoğraf + 16.777.216 renk) | §4 |
# | Görsel sonuçlar, gidiş-dönüş (BGR→YCrCb→BGR) analizi ve süre | §5, §6 |
# | Yorum | §7 |
#
# Aynı kod **`04_color_spaces.py`** dosyasında da birebir bulunur.
#
# **Ne isteniyor?** Altı renk dönüşümü hazır fonksiyon kullanılmadan yazılacak; hangi dönüşümün yapılacağı C/C++'taki fonksiyon pointer dizisine karşılık gelen bir yapı ile seçilecek; her sonuç `cv2.cvtColor` ile karşılaştırılıp hata değerleri yazdırılacak.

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
    """16.777.216 üçlünün her birini tam bir kez içeren 4096x4096x3 uint8 görüntü."""
    v = np.arange(1 << 24, dtype=np.uint32)
    return np.stack([(v >> 16) & 255, (v >> 8) & 255, v & 255], axis=-1).astype(np.uint8).reshape(4096, 4096, 3)


def medyan_sure(f, tekrar=5, isinma=1):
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
# ## §1 Formüller (8 bit, OpenCV ile aynı tam sayı aritmetiği)
#
# OpenCV 8 bitlik görüntülerde dönüşümleri kayan noktayla değil, **sabit noktalı tam sayılarla** yapar: gerçek katsayı `c`, `round(c·2ⁿ)` tam sayısı olarak saklanır; çarpımların toplamına yarım birim (`2ⁿ⁻¹`) eklenip `n` bit sağa kaydırılır (`DESCALE`, en yakına yuvarlama). Sonuç 0–255 aralığına kırpılır (`saturate`). Hata değerinin 0 olması için bu ayrıntıların hepsi aynen uygulanmıştır.
#
# | Dönüşüm | Formül (b, g, r: 0–255 tam sayı) |
# | --- | --- |
# | BGR → GRAY | `Y = DESCALE(3735·b + 19235·g + 9798·r, 15)` (BT.601, 2¹⁵ ölçek; Madde 3) |
# | BGR → YCrCb | `Y = DESCALE(1868·b + 9617·g + 4899·r, 14)`; `Cr = DESCALE((r−Y)·11682 + 128·2¹⁴, 14)`; `Cb = DESCALE((b−Y)·9241 + 128·2¹⁴, 14)`. 11682 = round(0,713·2¹⁴), 9241 = round(0,564·2¹⁴). Çıktı sırası **Y, Cr, Cb** |
# | BGR → YUV | Aynı `Y`; `U = DESCALE((b−Y)·8061 + 128·2¹⁴, 14)`; `V = DESCALE((r−Y)·14369 + 128·2¹⁴, 14)`. 8061 = round(0,492·2¹⁴), 14369 = round(0,877·2¹⁴). Çıktı sırası **Y, U, V** |
# | BGR → XYZ | sRGB/D65 matrisi `M`, katsayılar `round(M·2¹²)`: `X = DESCALE(1689r + 1465g + 739b, 12)`, `Y = DESCALE(871r + 2929g + 296b, 12)`, `Z = DESCALE(79r + 488g + 3892b, 12)`, 0–255'e kırpma. (OpenCV 8 bitte gama doğrusallaştırması yapmaz; matris doğrudan uygulanır.) |
# | BGR → HSV | `V = max(b,g,r)`, `Δ = V − min`; `S = (Δ·sdiv[V] + 2¹¹) ≫ 12`, `sdiv[i] = round(255·2¹²/i)`; ton: `V=r → g−b`, `V=g → b−r+2Δ`, aksi → `r−g+4Δ`; `H = (ton·hdiv[Δ] + 2¹¹) ≫ 12`, `hdiv[i] = round(180·2¹²/(6i))`, `H<0 → H+180`. H aralığı **0–179** (8 bitte 360° sığmadığı için yarıya bölünür) |
# | YCrCb → BGR | `b = Y + DESCALE((Cb−128)·29049, 14)`; `g = Y + DESCALE((Cb−128)·(−5636) + (Cr−128)·(−11698), 14)`; `r = Y + DESCALE((Cr−128)·22987, 14)`; kırpma. 22987 = round(1,403·2¹⁴), 11698 = round(0,714·2¹⁴), 5636 = round(0,344·2¹⁴), 29049 = round(1,773·2¹⁴) |
#
# Not: GRAY için 15 bit, YCrCb/YUV içindeki Y için 14 bit katsayı kullanılır. İki Y değeri bazı renklerde 1 seviye farklıdır; bu yüzden iki ayrı formül yazılmıştır.

# %% [markdown]
# ## §2 Dönüşüm fonksiyonları
#
# Her fonksiyon `HxWx3 uint8` görüntü alır ve `uint8` döndürür (GRAY için `HxW`). Ara hesaplar `int32` ile yapılır; en büyük ara değer `255·32768 + 2¹⁴ < 2³¹` olduğundan taşma olmaz. Kanal sırası OpenCV gibi **BGR**'dir: kanal 0 = B, 1 = G, 2 = R.

# %%
def descale(x, n):
    """(x + 2^(n-1)) >> n : en yakına yuvarlayarak n bit geri ölçekleme (negatiflerde aritmetik kaydırma)."""
    return (x + (1 << (n - 1))) >> n


def doyur(x):
    """0..255 aralığına kırpıp uint8'e çevirir (OpenCV saturate_cast<uchar>)."""
    return np.clip(x, 0, 255).astype(np.uint8)


def kanallar(im):
    return [im[..., i].astype(np.int32) for i in range(3)]


# --- BGR -> GRAY (BT.601, 15 bit) ---
def bgr2gray(im):
    b, g, r = kanallar(im)
    return doyur(descale(b * 3735 + g * 19235 + r * 9798, 15))


# --- BGR -> YCrCb / YUV (ortak Y, 14 bit) ---
def _y14(b, g, r):
    return descale(b * 1868 + g * 9617 + r * 4899, 14)


YARIM_14 = 128 << 14   # 128 kaydırması 2^14 ölçeğinde


def bgr2ycrcb(im):
    b, g, r = kanallar(im)
    y = _y14(b, g, r)
    cr = descale((r - y) * 11682 + YARIM_14, 14)
    cb = descale((b - y) * 9241 + YARIM_14, 14)
    return np.stack([doyur(y), doyur(cr), doyur(cb)], axis=-1)


def bgr2yuv(im):
    b, g, r = kanallar(im)
    y = _y14(b, g, r)
    u = descale((b - y) * 8061 + YARIM_14, 14)
    v = descale((r - y) * 14369 + YARIM_14, 14)
    return np.stack([doyur(y), doyur(u), doyur(v)], axis=-1)


# --- BGR -> XYZ (sRGB / D65 matrisi, 12 bit) ---
M_XYZ = np.array([[0.412453, 0.357580, 0.180423],
                  [0.212671, 0.715160, 0.072169],
                  [0.019334, 0.119193, 0.950227]])        # satırlar X, Y, Z; sütunlar R, G, B
C_XYZ = np.rint(M_XYZ * (1 << 12)).astype(np.int32)


def bgr2xyz(im):
    b, g, r = kanallar(im)
    out = [doyur(descale(r * C_XYZ[i, 0] + g * C_XYZ[i, 1] + b * C_XYZ[i, 2], 12)) for i in range(3)]
    return np.stack(out, axis=-1)


# --- BGR -> HSV (8 bit, H 0..179) ---
HSV_SHIFT = 12
SDIV = np.zeros(256, np.int32)
HDIV = np.zeros(256, np.int32)
for i in range(1, 256):
    SDIV[i] = int(np.rint((255 << HSV_SHIFT) / i))          # 255/V'nin 2^12 ölçekli tablosu
    HDIV[i] = int(np.rint((180 << HSV_SHIFT) / (6.0 * i)))  # 180/(6Δ)'nın 2^12 ölçekli tablosu


def bgr2hsv(im):
    b, g, r = kanallar(im)
    v = np.maximum(np.maximum(b, g), r)
    vmin = np.minimum(np.minimum(b, g), r)
    delta = v - vmin
    s = descale(delta * SDIV[v], HSV_SHIFT)
    ton = np.where(v == r, g - b, np.where(v == g, b - r + 2 * delta, r - g + 4 * delta))
    h = descale(ton * HDIV[delta], HSV_SHIFT)
    h = np.where(h < 0, h + 180, h)
    return np.stack([doyur(h), doyur(s), doyur(v)], axis=-1)


# --- YCrCb -> BGR (ters dönüşüm, 14 bit) ---
def ycrcb2bgr(im):
    y, cr, cb = kanallar(im)               # girdi kanal sırası Y, Cr, Cb
    cr -= 128
    cb -= 128
    b = y + descale(cb * 29049, 14)
    g = y + descale(cb * -5636 + cr * -11698, 14)
    r = y + descale(cr * 22987, 14)
    return np.stack([doyur(b), doyur(g), doyur(r)], axis=-1)


print("XYZ tam sayı katsayıları (satır X,Y,Z; sütun R,G,B):\n", C_XYZ)
print("HSV tabloları örnek: SDIV[1..4] =", SDIV[1:5].tolist(), "| HDIV[1..4] =", HDIV[1:5].tolist())

# %% [markdown]
# ## §3 Fonksiyon pointer'ı karşılığı: dönüşüm tablosu
#
# C/C++'ta `typedef void (*Donusum)(const uchar*, uchar*);` ile tanımlanan bir fonksiyon pointer dizisi, hangi fonksiyonun çağrılacağını çalışma anında seçmeyi sağlar. Python'da fonksiyonlar birinci sınıf nesnedir: bir değişkende, listede veya sözlükte **fonksiyonun kendisine bir referans** saklanabilir ve sonra çağrılabilir. Aşağıdaki `DONUSUM_TABLOSU` sözlüğü fonksiyonları **çağırmadan** (parantezsiz) saklar; `donustur` fonksiyonu hangi dönüşümün yapılacağını bilmez, yalnızca tablodan aldığı referansı çağırır. Tamsayı indeksli erişim (`TABLO_DIZI[i]`) C'deki dizi biçiminin birebir karşılığıdır. Madde 6'daki CUDA sürümünde aynı yapı gerçek `__device__` fonksiyon pointer tablosu ile kurulmuştur.

# %%
# ad -> (fonksiyon referansı, karşılaştırma için OpenCV kodu)
DONUSUM_TABLOSU = {
    "BGR2GRAY": (bgr2gray, cv2.COLOR_BGR2GRAY),
    "BGR2YCrCb": (bgr2ycrcb, cv2.COLOR_BGR2YCrCb),
    "BGR2YUV": (bgr2yuv, cv2.COLOR_BGR2YUV),
    "BGR2XYZ": (bgr2xyz, cv2.COLOR_BGR2XYZ),
    "BGR2HSV": (bgr2hsv, cv2.COLOR_BGR2HSV),
    "YCrCb2BGR": (ycrcb2bgr, cv2.COLOR_YCrCb2BGR),
}
# C'deki "Donusum tablo[6]" dizisinin karşılığı: indeksle seçim
TABLO_ADLARI = list(DONUSUM_TABLOSU)
TABLO_DIZI = [DONUSUM_TABLOSU[a][0] for a in TABLO_ADLARI]


def donustur(goruntu, fonksiyon):
    """Hangi dönüşümün yapılacağını bilmeyen genel çağırıcı: parametre olarak gelen fonksiyonu uygular."""
    return fonksiyon(goruntu)


for i, ad in enumerate(TABLO_ADLARI):
    f = TABLO_DIZI[i]
    print(f"TABLO_DIZI[{i}] = {f.__name__:<10} (nesne kimliği 0x{id(f):x}, çağrılabilir: {callable(f)}) -> '{ad}'")

secim = "BGR2HSV"
ornek = donustur(img, DONUSUM_TABLOSU[secim][0])
print(f"\nÖrnek: donustur(img, DONUSUM_TABLOSU['{secim}'][0]) -> şekil {ornek.shape}, tip {ornek.dtype}")

# %% [markdown]
# ## §4 `cv2.cvtColor` ile karşılaştırma
#
# Her dönüşüm tablodan seçilerek iki girdide çalıştırılır:
#
# 1. **Fotoğraf** (`rocket.jpg`, 273.280 piksel). YCrCb→BGR için girdi, fotoğrafın OpenCV ile elde edilmiş YCrCb halidir (gerçekçi kullanım).
# 2. **Bütün 16.777.216 üçlü** (4096×4096 test görüntüsü). YCrCb→BGR için bu, geçerli BGR'ye karşılık gelmeyen (gamut dışı) Y/Cr/Cb üçlülerini de içerir; kırpma (`saturate`) kuralının da aynı olduğunu sınar.
#
# Hata değerleri: SAD (mutlak farklar toplamı), en büyük mutlak fark ve farklı eleman sayısı.

# %%
def hata(a, b):
    d = np.abs(a.astype(np.int64) - b.astype(np.int64))
    return int(d.sum()), int(d.max()), int(np.count_nonzero(d))


tum = tum_renkler()
ycrcb_foto = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
girdiler = {"foto": (img, ycrcb_foto), "tüm renkler": (tum, tum)}

sonuclar = {}
print(f"{'dönüşüm':<11}{'girdi':<13}{'SAD':>8}{'maks':>6}{'farklı':>9}{'eleman':>13}{'kendi ms':>10}{'cv2 ms':>8}")
for i, ad in enumerate(TABLO_ADLARI):
    fonk, kod = DONUSUM_TABLOSU[ad]
    for g_ad, (bgr_girdi, ycc_girdi) in girdiler.items():
        girdi = ycc_girdi if ad == "YCrCb2BGR" else bgr_girdi
        t0 = time.perf_counter()
        benim = donustur(girdi, TABLO_DIZI[i])          # tablo üzerinden çağrı
        t_k = time.perf_counter() - t0
        t0 = time.perf_counter()
        ref = cv2.cvtColor(girdi, kod)
        t_c = time.perf_counter() - t0
        assert benim.shape == ref.shape and benim.dtype == ref.dtype
        s, m, n = hata(benim, ref)
        sonuclar[(ad, g_ad)] = (s, m, n)
        print(f"{ad:<11}{g_ad:<13}{s:>8}{m:>6}{n:>9}{ref.size:>13,}{t_k*1000:>10.1f}{t_c*1000:>8.1f}")
toplam_sad = sum(v[0] for v in sonuclar.values())
print(f"\nAltı dönüşüm × iki girdi, toplam SAD = {toplam_sad}")
assert toplam_sad == 0

# %% [markdown]
# Yuvarlama ayrıntısının önemini göstermek için aynı dönüşümlerin **kayan noktalı** (katsayılar gerçek sayı, sonuç `rint` ile yuvarlanır) sürümleri de bütün renklerde ölçülmüştür. Bunlar ödevin asıl çözümü değildir; "formül doğru ama hata neden 0 değil?" sorusunun cevabını sayısal olarak gösterir.

# %%
def float_ycrcb(im):
    b, g, r = [im[..., i].astype(np.float64) for i in range(3)]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return np.stack([doyur(np.rint(y)), doyur(np.rint((r - y) * 0.713 + 128)), doyur(np.rint((b - y) * 0.564 + 128))], -1)


def float_xyz(im):
    rgb = im[..., ::-1].astype(np.float64)
    return doyur(np.rint(rgb @ M_XYZ.T))


def float_hsv(im):
    f = im.astype(np.float64)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    v = f.max(-1)
    d = v - f.min(-1)
    s = np.where(v > 0, 255 * d / np.maximum(v, 1), 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(v == r, (g - b) / d, np.where(v == g, 2 + (b - r) / d, 4 + (r - g) / d)) * 30
    h = np.where(d == 0, 0, h)
    h = np.where(h < 0, h + 180, h)
    return np.stack([doyur(np.rint(h) % 180), doyur(np.rint(s)), doyur(v)], -1)


for ad, f, kod in [("BGR2YCrCb", float_ycrcb, cv2.COLOR_BGR2YCrCb), ("BGR2XYZ", float_xyz, cv2.COLOR_BGR2XYZ),
                   ("BGR2HSV", float_hsv, cv2.COLOR_BGR2HSV)]:
    s, m, n = hata(f(tum), cv2.cvtColor(tum, kod))
    print(f"Kayan noktalı {ad:<10}: tüm renklerde SAD = {s:,}, en büyük fark = {m}, farklı eleman = {n:,} / {tum.size:,}")

# HSV'deki 179'luk "en büyük fark" ton çemberinin sarmasından gelir: H=0 ile H=179 komşudur.
h_f, h_c = float_hsv(tum)[..., 0].astype(int), cv2.cvtColor(tum, cv2.COLOR_BGR2HSV)[..., 0].astype(int)
dh = np.abs(h_f - h_c)
dh_cember = np.minimum(dh, 180 - dh)
print(f"Kayan noktalı HSV, H kanalı: doğrusal en büyük fark = {dh.max()}, çember üzerindeki en büyük fark = {dh_cember.max()}, "
      f"sarma (0↔179) yaşayan renk = {int(np.count_nonzero(dh > 90)):,}")

# %% [markdown]
# ## §5 Görsel sonuçlar
#
# Her dönüşümün kanalları ayrı ayrı gösterilir. HSV'nin H kanalı dairesel bir büyüklük olduğu için `hsv` renk haritasıyla, diğerleri gri tonlarla çizilmiştir. Son sütun, kendi sonucumuz ile OpenCV arasındaki mutlak farktır (her yerde 0).

# %%
kanal_adlari = {"BGR2GRAY": ["Y (gri)"], "BGR2YCrCb": ["Y", "Cr", "Cb"], "BGR2YUV": ["Y", "U", "V"],
                "BGR2XYZ": ["X", "Y", "Z"], "BGR2HSV": ["H (0–179)", "S", "V"], "YCrCb2BGR": ["B", "G", "R"]}
fig, ax = plt.subplots(6, 5, figsize=(19, 20))
for satir, ad in enumerate(TABLO_ADLARI):
    fonk, kod = DONUSUM_TABLOSU[ad]
    girdi = ycrcb_foto if ad == "YCrCb2BGR" else img
    benim = donustur(girdi, fonk)
    ref = cv2.cvtColor(girdi, kod)
    ax[satir, 0].imshow(cv2.cvtColor(girdi if ad != "YCrCb2BGR" else img, cv2.COLOR_BGR2RGB))
    ax[satir, 0].set_title(f"{ad}: girdi" + (" (YCrCb, burada BGR hali)" if ad == "YCrCb2BGR" else " (BGR)"))
    kn = benim[..., None] if benim.ndim == 2 else benim
    for k in range(3):
        a = ax[satir, 1 + k]
        if k < kn.shape[2]:
            if ad == "YCrCb2BGR" and k == 0:
                a.imshow(cv2.cvtColor(benim, cv2.COLOR_BGR2RGB))
                a.set_title("Kendi çıktı (RGB gösterim)")
                continue
            cmap = "hsv" if (ad == "BGR2HSV" and k == 0) else "gray"
            vmax = 179 if (ad == "BGR2HSV" and k == 0) else 255
            a.imshow(kn[..., k], cmap=cmap, vmin=0, vmax=vmax)
            a.set_title(f"{kanal_adlari[ad][k]} (ort. {kn[..., k].mean():.1f})")
        else:
            a.axis("off")
    d = np.abs(benim.astype(int) - ref).reshape(H, W, -1).max(-1)
    ax[satir, 4].imshow(d, cmap="magma", vmin=0, vmax=1)
    ax[satir, 4].set_title(f"|kendi − cv2| maks = {d.max()}")
for a in ax.ravel():
    a.set_xticks([])
    a.set_yticks([])
fig.suptitle("Madde 4 — Kendi dönüşümlerimizin kanalları ve OpenCV ile fark haritası", y=0.995)
fig.tight_layout()
fig.savefig(SONUC / "m4_renk_uzaylari.png", dpi=80)
goster()

# Hata tablosunu çubuk grafik olarak da kaydet (tamamı 0 olduğu için metin etiketli)
fig, ax = plt.subplots(figsize=(10, 3.4))
etiket = [f"{a}\n{g}" for (a, g) in sonuclar]
ax.bar(range(len(sonuclar)), [v[0] for v in sonuclar.values()], color="tab:green")
for j, v in enumerate(sonuclar.values()):
    ax.text(j, 0.02, f"SAD={v[0]}\nmaks={v[1]}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(range(len(sonuclar)))
ax.set_xticklabels(etiket, fontsize=7)
ax.set_ylim(0, 1)
ax.set_ylabel("SAD (kendi − cv2)")
ax.set_title("Madde 4 — Altı dönüşümün hata değerleri (fotoğraf ve 16.777.216 renk)")
fig.tight_layout()
fig.savefig(SONUC / "m4_hata_tablosu.png", dpi=110)
goster()

# %% [markdown]
# ## §6 Gidiş-dönüş: BGR → YCrCb → BGR
#
# YCrCb→BGR dönüşümü OpenCV ile birebir aynı olsa da, BGR→YCrCb→BGR zinciri orijinal görüntüyü her zaman geri vermez: 8 bitlik YCrCb'de bilgi yuvarlanır, ayrıca bazı YCrCb üçlüleri geçerli BGR'ye karşılık gelmez. Bu kaybın büyüklüğü aşağıda ölçülmüştür (bu bir "hata" değil, 8 bit nicemlemenin doğal sonucudur; OpenCV'nin kendi zinciri de aynı sonucu verir).

# %%
for g_ad, girdi in [("foto", img), ("tüm renkler", tum)]:
    geri = donustur(donustur(girdi, bgr2ycrcb), ycrcb2bgr)
    geri_cv = cv2.cvtColor(cv2.cvtColor(girdi, cv2.COLOR_BGR2YCrCb), cv2.COLOR_YCrCb2BGR)
    s, m, n = hata(geri, girdi)
    print(f"{g_ad:<12}: |geri − orijinal| SAD = {s:,}, maks = {m}, farklı eleman = {n:,} / {girdi.size:,} "
          f"(%{100*n/girdi.size:.1f}); kendi zincir ile OpenCV zinciri arasındaki SAD = {hata(geri, geri_cv)[0]}")

# Kanalların sahnedeki anlamı: gökyüzü bölgesi (üst şerit) ve projektörler (en az bir kanalı >= 250)
gok = img[:140, 100:550]
isik = img.max(axis=2) >= 250
print("\nBölge ortalamaları (kendi fonksiyonlarımızla):")
for ad in ["BGR2YCrCb", "BGR2YUV", "BGR2XYZ", "BGR2HSV"]:
    f = DONUSUM_TABLOSU[ad][0]
    m_gok = donustur(gok, f).reshape(-1, 3).mean(0)
    m_isik = np.median(donustur(img, f)[isik], axis=0)
    print(f"  {ad:<10} kanallar {kanal_adlari[ad]}: gökyüzü ort. = {np.round(m_gok, 1).tolist()}, "
          f"projektör medyanı = {m_isik.tolist()}")

# Süre karşılaştırması (4096x4096, medyan)
print(f"\n{'dönüşüm':<11}{'kendi (NumPy) ms':>18}{'cv2 ms':>10}{'oran':>8}")
for ad in TABLO_ADLARI:
    fonk, kod = DONUSUM_TABLOSU[ad]
    tk = medyan_sure(lambda: donustur(tum, fonk), tekrar=3)
    tc = medyan_sure(lambda: cv2.cvtColor(tum, kod), tekrar=7)
    print(f"{ad:<11}{tk*1000:>18.1f}{tc*1000:>10.2f}{tk/tc:>8.0f}x")

# %% [markdown]
# ## §7 Yorum
#
# * **Altı dönüşümün hepsinde hata 0.** Fotoğrafta ve 16.777.216 üçlünün tamamında SAD = 0, en büyük fark = 0 (toplam SAD = 0). Bu, yalnızca formüllerin değil, OpenCV'nin 8 bit sabit noktalı katsayılarının (2¹⁴, 2¹⁵, 2¹² ölçekleri), `DESCALE` yuvarlamasının, HSV'deki önceden hesaplanmış bölme tablolarının (`sdiv`, `hdiv`) ve 0–255 kırpmasının da aynen uygulandığını gösterir. YCrCb→BGR testinde gamut dışı üçlüler de olduğu için kırpma kuralı da doğrulanmıştır.
# * **Kayan noktalı sürümler neden farklı?** Aynı formüller gerçek sayılarla hesaplanıp yuvarlandığında hata 0 olmaz (yukarıdaki çıktıda YCrCb, XYZ ve HSV için SAD değerleri). Farkların büyük çoğunluğu 1 seviyedir ve sonucu yuvarlama sınırına (x,5) çok yakın düşen renklerde ortaya çıkar; HSV'de ise tablo ile yapılan bölme ve 0–179 tonuna ölçekleme sırası farkı da eklenir; HSV'de görülen 179'luk "en büyük fark" ton çemberinin sarmasıdır (H = 0 ile 179 komşudur), çember üzerinde ölçülen fark 1'dir. Görsel olarak ayırt edilemez, ancak ödevde istenen "OpenCV ile aynı sonuç" için sabit noktalı hesap gerekir.
# * **Fonksiyon pointer'ı yapısı:** `donustur` fonksiyonu hiçbir dönüşüm adını bilmez; tablodaki referansı çağırır. Yeni bir dönüşüm eklemek için yalnızca tabloya bir satır eklemek yeterlidir. Bu, C'deki `Donusum tablo[]` dizisinin Python karşılığıdır; GPU sürümünde aynı fikir `__device__` fonksiyon pointer dizisiyle gerçeklenmiştir (Madde 6).
# * **Kanalların anlamı (görseller ve bölge ortalamaları):** YCrCb ve YUV'de Y kanalı gri görüntüyle hemen hemen aynıdır, renk bilgisi Cr/Cb (U/V) kanallarına ayrılır. Mavi gökyüzünde Cb ≈ 145,5 ve U ≈ 143,4 (128'in üstü, mavi fazlası), Cr ≈ 118,2 ve V ≈ 116,1 (128'in altı); sarı-turuncu projektörlerde ise ters yönde Cr = 134 > 128, Cb = 104 < 128. HSV'de gökyüzü dar bir ton bandında toplanır (ortalama H ≈ 109,9, yani ≈ 220°, mavi), S ≈ 153 orta-yüksek doygunluk; projektörlerde H = 27 (≈ 54°, sarı-turuncu), V = 254. XYZ'de mavi ağırlıklı Z kanalı gökyüzünde 77,7 ile X (42,5) ve Y'den (44,5) belirgin biçimde parlaktır.
# * **Gidiş-dönüş:** BGR→YCrCb→BGR zinciri 8 bit yuvarlama nedeniyle orijinali birebir vermez: fotoğraftaki elemanların %1,7'si, bütün renklerde %37,9'u değişir, ama hiçbiri 1 seviyeden fazla değil; bu kayıp dönüşümün değil nicemlemenin sonucudur ve OpenCV'nin kendi zinciriyle de aynıdır (aradaki SAD 0).
# * **Süre:** 4096×4096 görüntüde NumPy sürümleri kayıtlı çalıştırmada OpenCV'den 22–64 kat yavaştır (süreler çalıştırmadan çalıştırmaya değişir) (tablo yukarıda); amaç algoritmayı açıkça göstermek ve birebir doğrulamaktır.

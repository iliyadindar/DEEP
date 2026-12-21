# %% [markdown]
# # Hafta 4 — 7×7 LoG, OpenCV Canny ve sıfırdan Canny
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# | Değerlendirme maddesi | Bu notebook'ta nerede | Ne gösteriliyor |
# | --- | --- | --- |
# | 5 — 7×7 LoG | §2 | LoG çekirdeği formülden üretilir; elle korelasyon ↔ `cv2.filter2D`, "Gauss + Laplacian" ile denklik, ayrılabilir hızlı uygulama; sıfır geçişi kenar haritası; Gauss + 3×3 Laplacian ile gürültü/süre kıyası |
# | 7 — Canny sıfırdan | §3 | Gauss çekirdeği, Sobel gradyanı, büyüklük/yön, non-maximum suppression, çift eşik, histerezis — her adım ayrı fonksiyon, hiçbir adımda `cv2.Canny` yok; adım adım birim testleri ve ara görüntüler; Numba ile hızlandırılmış aynı algoritma |
# | 6 — OpenCV Canny + süre/doğruluk kıyası | §4–§5 | `cv2.Canny` ile piksel piksel karşılaştırma (fotoğraf, gürültülü fotoğraf, sentetik; 5 eşik çifti; L1 ve L2), süre tablosu; kenarları bilinen sentetik görüntüde 4 gürültü düzeyinde precision/recall/F1 (Canny, Sobel, Prewitt, LoG) |
#
# Aynı kod düz Python olarak **`05_log_canny.py`** dosyasında da vardır (`python 05_log_canny.py`). Ölçümlerin özeti: **`CANNY_LOG.md`**.
#
# Girdi: Görev 1–4 ile aynı roket fotoğrafı (`assets/rocket.jpg`); doğruluk ölçümü için ayrıca kenarları kesin bilinen sentetik görüntü.

# %%
import sys, time, json
from pathlib import Path
import numpy as np
import cv2
import matplotlib
JUPYTER = "ipykernel" in sys.modules
if not JUPYTER:                      # düz Python olarak çalışırken pencere açma, sadece dosyaya kaydet
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import numba
    NUMBA = True
except ImportError:                  # Numba yoksa yalnızca saf Python/NumPy sürümü çalışır
    NUMBA = False

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ASSETS, OUT = HERE / "assets", HERE / "results"
OUT.mkdir(exist_ok=True)
IMG = ASSETS / "rocket.jpg"
if not IMG.exists():                 # Colab gibi ortamlarda görüntü yoksa kaynak adresinden indir
    import urllib.request
    ASSETS.mkdir(exist_ok=True)
    urllib.request.urlretrieve("https://raw.githubusercontent.com/scikit-image/scikit-image/"
                               "v0.25.2/skimage/data/rocket.jpg", IMG)


def goster(fig, dosya):
    """Şekli results/ altına kaydeder; Jupyter'de gösterir, düz Python'da kapatır."""
    fig.tight_layout()
    fig.savefig(OUT / dosya, dpi=110, bbox_inches="tight")
    if JUPYTER:
        fig.set_dpi(64)              # notebook içindeki kopya küçük tutulur (tam çözünürlük results/ altında)
        plt.show()
    plt.close(fig)


def sure_olc(fn, *args, tekrar=15, isinma=2):
    """Isınma turlarından sonra `tekrar` ölçümün medyanı (ms)."""
    for _ in range(isinma):
        fn(*args)
    t = []
    for _ in range(tekrar):
        t0 = time.perf_counter(); fn(*args); t.append(time.perf_counter() - t0)
    return 1000.0 * float(np.median(t))


def korelasyon(img, k, kenar="reflect"):
    """Elle 2B korelasyon (NumPy kaydır-topla).
    kenar='reflect' → OpenCV BORDER_REFLECT_101, kenar='edge' → BORDER_REPLICATE."""
    k = np.asarray(k, np.float64)
    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2
    P = np.pad(img.astype(np.float64), ((ph, ph), (pw, pw)), mode=kenar)
    H, W = img.shape
    out = np.zeros((H, W), np.float64)
    for i in range(kh):
        for j in range(kw):
            if k[i, j] != 0:
                out += k[i, j] * P[i:i + H, j:j + W]
    return out


gray = cv2.cvtColor(cv2.imread(str(IMG)), cv2.COLOR_BGR2GRAY)
gray_f = gray.astype(np.float32)
SKY = (slice(60, 140), slice(350, 430))
print("OpenCV", cv2.__version__, "| NumPy", np.__version__, "| Numba", numba.__version__ if NUMBA else "yok",
      "| görüntü", gray.shape)

# %% [markdown]
# ## 1. Yardımcı: sıfır geçişleri
#
# LoG ve Laplacian ikinci türevdir: kenarda tepe yapmaz, **işaret değiştirir**. Bir piksel sağ, alt veya çapraz komşusuyla işaret değiştiriyorsa ve iki değerin farkı `T` eşiğinden büyükse, sıfıra daha yakın olanı kenar sayılır (1 piksel incelik). `04_laplacian` ile aynı tanım.

# %%
YONLER = [((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
          ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
          ((slice(None, -1), slice(None, -1)), (slice(1, None), slice(1, None))),
          ((slice(None, -1), slice(1, None)), (slice(1, None), slice(None, -1)))]


def sifir_gecisi(L, T):
    e = np.zeros(L.shape, bool)
    for ia, ib in YONLER:
        a, b = L[ia], L[ib]
        c = (a * b < 0) & (np.abs(a - b) > T)
        yakin_a = np.abs(a) <= np.abs(b)
        e[ia] |= c & yakin_a
        e[ib] |= c & ~yakin_a
    return e

# %% [markdown]
# ## 2. Madde 5 — 7×7 LoG (Laplacian of Gaussian)
#
# LoG, Gauss yumuşatması ile Laplacian'ı **tek çekirdekte** birleştirir (Marr–Hildreth). Normalize Gauss $G_\sigma$'nın Laplacian'ı:
#
# $$\mathrm{LoG}(x,y) = \nabla^2 G_\sigma = -\frac{1}{\pi\sigma^4}\left(1-\frac{x^2+y^2}{2\sigma^2}\right)e^{-\frac{x^2+y^2}{2\sigma^2}}$$
#
# Konvolüsyon doğrusal olduğu için $\nabla^2(G_\sigma * I) = (\nabla^2 G_\sigma) * I$: önce Gauss sonra Laplacian uygulamak ile tek LoG çekirdeği uygulamak **aynı işlemdir**. 7×7 pencere merkezden ±3 piksel = ±3σ'ya uzanır, bu yüzden **σ = 1.0** seçildi (daha büyük σ 7×7'ye sığmaz, kesilir). Pencere sonlu olduğu için katsayı toplamı tam 0 çıkmaz; düz bölgede yanıt 0 olsun diye ortalama çıkarılarak toplam 0'a çekilir. Merkez negatiftir (L4 ile aynı işaret kuralı: koyu tarafta +, açık tarafta −).

# %%
def log_cekirdek(boyut=7, sigma=1.0):
    r = boyut // 2
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)
    q = (x ** 2 + y ** 2) / (2 * sigma ** 2)
    k = -1.0 / (np.pi * sigma ** 4) * (1 - q) * np.exp(-q)
    return k, k - k.mean()

LOG7_ham, LOG7 = log_cekirdek(7, 1.0)
np.set_printoptions(precision=4, suppress=True, linewidth=120)
print("7×7 LoG çekirdeği (σ = 1.0, toplamı 0'a çekilmiş):\n", LOG7)
print(f"Kesilmeden önceki katsayı toplamı = {LOG7_ham.sum():.5f} (her katsayıdan {LOG7_ham.mean():.6f} çıkarıldı)"
      f" | sonra toplam = {LOG7.sum():.1e} | merkez = {LOG7[3, 3]:.4f} | simetrik: {bool(np.allclose(LOG7, LOG7.T))}")

LOG7_f = LOG7.astype(np.float32)
log_cv = cv2.filter2D(gray_f, cv2.CV_32F, LOG7_f, borderType=cv2.BORDER_REFLECT_101)
log_elle = korelasyon(gray_f, LOG7)
print(f"Doğrulama 1 — elle NumPy ↔ cv2.filter2D: max |fark| = {np.abs(log_elle - log_cv).max():.2e}")

# Doğrulama 2: LoG ≈ Laplacian(Gauss(I)); ikisi de σ=1 Gauss + ikinci türev
gauss_lap = cv2.Laplacian(cv2.GaussianBlur(gray_f, (7, 7), 1.0), cv2.CV_32F, ksize=1)
rho = float(np.corrcoef(log_cv.ravel(), gauss_lap.ravel())[0, 1])
egim = float((log_cv * gauss_lap).sum() / (gauss_lap ** 2).sum())
print(f"Doğrulama 2 — LoG ↔ Laplacian(GaussianBlur 7×7 σ=1): Pearson ρ = {rho:.4f}, en küçük kareler ölçek = {egim:.3f}")

# Doğrulama 3: ayrılabilir uygulama. ∇²G = G''(x)G(y) + G(x)G''(y) → iki sepFilter2D toplamı
r = np.arange(-3, 4, dtype=np.float64)
g1 = np.exp(-r ** 2 / 2) / np.sqrt(2 * np.pi)                     # σ = 1
g2 = (r ** 2 - 1) * g1                                            # G''(x) = (x² − σ²)/σ⁴ · G(x)
LOG7_ayr = np.outer(g1, g2) + np.outer(g2, g1)
print(f"Doğrulama 3 — G''(x)G(y)+G(x)G''(y) ↔ formül (kesilmemiş): max |fark| = {np.abs(LOG7_ayr - LOG7_ham).max():.2e}")
dc = LOG7_ham.mean()                                              # toplam-0 düzeltmesi (sabit) ayrı eklenir


def log_ayrilabilir(im):
    a = cv2.sepFilter2D(im, cv2.CV_32F, g2.astype(np.float32), g1.astype(np.float32))
    b = cv2.sepFilter2D(im, cv2.CV_32F, g1.astype(np.float32), g2.astype(np.float32))
    return a + b - np.float32(dc) * cv2.boxFilter(im, cv2.CV_32F, (7, 7), normalize=False)

print(f"            ayrılabilir hızlı LoG ↔ cv2.filter2D(LOG7): max |fark| = {np.abs(log_ayrilabilir(gray_f) - log_cv).max():.2e}")

# Doğrulama 4: basamak kenarı
basamak = np.full((9, 14), 10, np.float32); basamak[:, 7:] = 50
print("10→50 basamak, orta satır:", np.round(cv2.filter2D(basamak, cv2.CV_32F, LOG7_f, borderType=cv2.BORDER_REPLICATE)[4], 2))

# %% [markdown]
# Basamak testinde yanıt kenarın koyu tarafında +, açık tarafında −, kenardan uzakta 0: kenar sütun 6 ile 7 arasındaki **sıfır geçişindedir**. 3×3 Laplacian'dan farkı, tepenin 2–3 piksele yayılmasıdır (σ = 1 yumuşatma çekirdeğin içindedir).
#
# ### 2.1 Fotoğrafta 7×7 LoG ve Gauss 5×5 + 3×3 Laplacian kıyası
#
# Eşik $T$, her yanıtın |yanıt| dağılımının 95. yüzdeliği (iki yöntemin kazancı farklı olduğu için sabit bir sayı yerine). Gürültü kıyası için σ_n = 15 eklenmiş görüntüde gökyüzündeki sahte kenar oranı ve E/N (E: temiz yanıtın en güçlü %2 pikselinde ortalama |yanıt|, N: gökyüzünde RMS) ölçülür.

# %%
L4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)


def gauss_lap3(im):
    return cv2.filter2D(cv2.GaussianBlur(im, (5, 5), 1.0), cv2.CV_32F, L4)


def log7(im):
    return cv2.filter2D(im, cv2.CV_32F, LOG7_f)


rng = np.random.default_rng(20242013101 % 2**32)
noisy = gray_f + rng.normal(0, 15, gray_f.shape).astype(np.float32)
log_tablo = {}
for ad, fn in [("7×7 LoG (σ=1)", log7), ("Gauss 5×5 + Laplacian 3×3", gauss_lap3)]:
    R = fn(gray_f)
    T = float(np.percentile(np.abs(R), 95))
    maske = np.abs(R) >= np.percentile(np.abs(R), 98); maske[SKY] = False
    Rn = fn(noisy)
    E = float(np.abs(Rn[maske]).mean()); Nn = float(np.sqrt((Rn[SKY].astype(np.float64) ** 2).mean()))
    log_tablo[ad] = dict(T=T, kenar_yuzde=float(100 * sifir_gecisi(R, T).mean()),
                         sahte_gokyuzu_yuzde=float(100 * sifir_gecisi(Rn, T)[SKY].mean()), E_N_gurultulu=E / Nn,
                         sure_ms=sure_olc(fn, gray_f, tekrar=51, isinma=5))
log_tablo["7×7 LoG — ayrılabilir (2× sepFilter2D + kutu)"] = dict(sure_ms=sure_olc(log_ayrilabilir, gray_f, tekrar=51, isinma=5))
print(f"{'Yöntem':46s} {'T':>6s} {'kenar %':>8s} {'gökyüzü sahte % (σn=15)':>24s} {'E/N (σn=15)':>11s} {'süre ms':>8s}")
for ad, v in log_tablo.items():
    if "T" in v:
        print(f"{ad:46s} {v['T']:6.2f} {v['kenar_yuzde']:8.2f} {v['sahte_gokyuzu_yuzde']:24.2f} {v['E_N_gurultulu']:11.2f} {v['sure_ms']:8.3f}")
    else:
        print(f"{ad:46s} {'':6s} {'':8s} {'':24s} {'':11s} {v['sure_ms']:8.3f}")

edges_log = sifir_gecisi(log_cv, log_tablo["7×7 LoG (σ=1)"]["T"])
edges_l3 = sifir_gecisi(gauss_lap3(gray_f), log_tablo["Gauss 5×5 + Laplacian 3×3"]["T"])
edges_log_esiksiz = sifir_gecisi(log_cv, 0.0)
ortusme = float((edges_log & cv2.dilate(edges_l3.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)).sum() / edges_log.sum())
print(f"\nEşiksiz LoG sıfır geçişi: piksellerin %{100*edges_log_esiksiz.mean():.1f}'i → eşik şart")
print(f"LoG kenarlarının ±1 piksel içinde Gauss+L4 kenarıyla örtüşen oranı: %{100*ortusme:.1f}")
log_tablo["ortusme_yuzde"] = 100 * ortusme
log_tablo["esiksiz_kenar_yuzde"] = float(100 * edges_log_esiksiz.mean())

lim = np.percentile(np.abs(log_cv), 99.5)
fig, ax = plt.subplots(2, 3, figsize=(17, 9))
ax[0, 0].imshow(gray, cmap="gray"); ax[0, 0].set_title("Gri görüntü")
im = ax[0, 1].imshow(log_cv, cmap="seismic", vmin=-lim, vmax=lim); ax[0, 1].set_title("7×7 LoG yanıtı (işaretli)")
fig.colorbar(im, ax=ax[0, 1], fraction=0.035)
ax[0, 2].imshow(LOG7, cmap="seismic", vmin=-np.abs(LOG7).max(), vmax=np.abs(LOG7).max())
for (i, j), v in np.ndenumerate(LOG7):
    ax[0, 2].text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7)
ax[0, 2].set_title("7×7 LoG çekirdeği, σ = 1"); ax[0, 2].set_xlabel("j"); ax[0, 2].set_ylabel("i")
ax[1, 0].imshow(edges_log_esiksiz, cmap="gray"); ax[1, 0].set_title("LoG sıfır geçişleri, eşik yok")
ax[1, 1].imshow(edges_log, cmap="gray"); ax[1, 1].set_title(f"7×7 LoG sıfır geçişleri, T = {log_tablo['7×7 LoG (σ=1)']['T']:.1f}")
ax[1, 2].imshow(edges_l3, cmap="gray"); ax[1, 2].set_title("Gauss 5×5 + Laplacian 3×3 sıfır geçişleri")
for a in [ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1], ax[1, 2]]:
    a.set_xlabel("x (piksel)"); a.set_ylabel("y (piksel)")
goster(fig, "05_log7x7.png")
cv2.imwrite(str(OUT / "05_log7x7_kenar.png"), (edges_log * 255).astype(np.uint8))

# %% [markdown]
# **Ara yorum (Madde 5).** LoG ile "Gauss + Laplacian" aynı matematiksel işlemin iki yazılışıdır (yukarıdaki ρ ≈ 0.99; tam 1 olmamasının nedeni ayrık Laplacian'ın ve 7×7 kesmenin yaklaşık olması) ve kenarları neredeyse aynı yerlerde bulur (örtüşme oranı yukarıda). "Tek çekirdek = daha hızlı" sezgisi ise ölçümle **doğrulanmadı**: 49 katsayılı 7×7 `filter2D`, ayrılabilir 5×5 Gauss + 5 katsayılı Laplacian'dan daha yavaştır; LoG'u iki ayrılabilir filtrenin toplamı olarak yazmak matematiksel olarak doğrudur (fark ≈10⁻⁵) ama toplam-0 düzeltmesi için gereken kutu filtresiyle birlikte bu makinede hız kazandırmadı. Sayılar §6'da toplanmıştır.

# %% [markdown]
# ## 3. Madde 7 — Canny kenar dedektörü sıfırdan
#
# Canny'nin beş adımı, her biri ayrı bir fonksiyon:
#
# 1. **Gauss yumuşatma:** 1B çekirdek formülden üretilir, ayrılabilir (önce satır, sonra sütun) elle korelasyon. Sonuç 8 bite yuvarlanır (Canny'nin girişi 8 bit görüntüdür).
# 2. **Gradyan:** 3×3 Sobel çekirdekleriyle elle korelasyon → tam sayı `Gx`, `Gy` (görüntü kenarında piksel tekrarı).
# 3. **Büyüklük ve yön:** L2: $|G|=\sqrt{G_x^2+G_y^2}$ (karşılaştırmalarda karekök almadan $G_x^2+G_y^2$ ile, eşiklerin karesiyle kıyaslanır), L1: $|G_x|+|G_y|$; yön $\theta=\operatorname{atan2}(G_y,G_x)$ dört sınıfa yuvarlanır.
# 4. **Non-maximum suppression (NMS):** piksel, gradyan yönündeki iki komşusundan büyük değilse silinir → 1 piksel ince kenar. Yön sınıfı açı hesaplamadan, tam sayılarla bulunur: $|G_y| < \tan 22.5°\,|G_x|$ → yatay komşular; $|G_y| > \tan 67.5°\,|G_x|$ → dikey komşular; aksi halde çapraz (Gx ve Gy aynı işaretliyse ↖↘, değilse ↗↙). $\tan 22.5° \cdot 2^{15}$ sabit noktalı sayı olarak tutulur, $\tan 67.5° = \tan 22.5° + 2$ olduğundan ikinci sınır da tam sayıyla yazılır.
# 5. **Çift eşik + histerezis:** `|G| > high` güçlü kenardır; `low < |G| ≤ high` zayıf adaydır ve yalnızca bir güçlü kenara 8-komşulukla (zincir hâlinde) bağlıysa kenar olur. Bağlantı, güçlü piksellerden başlayan yığın (stack) tabanlı taşkın doldurmayla bulunur.
#
# `cv2.Canny` ile **piksel piksel** aynı sonucu verebilmek için iki ayrıntı OpenCV'nin tanımıyla aynı seçildi: eşitlik kuralı (yatay/dikey yönde bir komşuya `>`, diğerine `>=`; böylece eşit iki piksellik platoda tek piksel kalır) ve görüntü dışındaki büyüklüğün 0 sayılması. Algoritma OpenCV kodundan kopyalanmadı; aynı matematiksel tanım NumPy dizi işlemleriyle yazıldı.

# %%
def gauss_1b(boyut, sigma):
    r = boyut // 2
    x = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def gauss_bulaniklastir(img, boyut=5, sigma=1.0):
    """Adım 1: ayrılabilir Gauss — önce yatay, sonra dikey 1B korelasyon (BORDER_REFLECT_101)."""
    g = gauss_1b(boyut, sigma)
    return korelasyon(korelasyon(img, g[None, :]), g[:, None])


SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float64)
SOBEL_Y = SOBEL_X.T.copy()


def sobel_gradyan(img_u8):
    """Adım 2: tam sayı Sobel türevleri (kenarda BORDER_REPLICATE)."""
    gx = korelasyon(img_u8, SOBEL_X, kenar="edge").astype(np.int32)
    gy = korelasyon(img_u8, SOBEL_Y, kenar="edge").astype(np.int32)
    return gx, gy


def buyukluk(gx, gy, l2=True):
    """Adım 3: L2 için karekök alınmamış kare büyüklük, L1 için |gx|+|gy| (tam sayı)."""
    gx, gy = gx.astype(np.int64), gy.astype(np.int64)
    return gx * gx + gy * gy if l2 else np.abs(gx) + np.abs(gy)


TG22 = int(0.4142135623730950488 * (1 << 15) + 0.5)       # tan(22.5°) · 2^15 ≈ 13573


def yon_sinifi(gx, gy):
    """0: yatay komşular (dikey kenar), 1: çapraz ↖↘, 2: dikey komşular (yatay kenar), 3: çapraz ↗↙."""
    ax_ = np.abs(gx).astype(np.int64)
    ay = np.abs(gy).astype(np.int64) << 15
    tg22x = ax_ * TG22
    tg67x = tg22x + (ax_ << 16)                    # tan67.5 = tan22.5 + 2
    sinif = np.where(ay < tg22x, 0, np.where(ay > tg67x, 2, np.where((gx ^ gy) >= 0, 1, 3)))
    return sinif.astype(np.uint8)


def non_maximum_suppression(gx, gy, mag, low):
    """Adım 4: gradyan yönündeki iki komşudan büyük olmayan pikselleri siler; |G| > low olanları aday bırakır."""
    H, W = mag.shape
    m = np.zeros((H + 2, W + 2), mag.dtype)        # görüntü dışını 0 kabul et
    m[1:-1, 1:-1] = mag
    c = m[1:-1, 1:-1]
    sol, sag = m[1:-1, :-2], m[1:-1, 2:]
    ust, alt = m[:-2, 1:-1], m[2:, 1:-1]
    ust_sol, ust_sag, alt_sol, alt_sag = m[:-2, :-2], m[:-2, 2:], m[2:, :-2], m[2:, 2:]
    s = yon_sinifi(gx, gy)
    tut = ((s == 0) & (c > sol) & (c >= sag)) \
        | ((s == 2) & (c > ust) & (c >= alt)) \
        | ((s == 1) & (c > ust_sol) & (c > alt_sag)) \
        | ((s == 3) & (c > ust_sag) & (c > alt_sol))
    return tut & (mag > low)


def histerezis(aday, mag, high):
    """Adım 5: güçlü pikselden (mag > high) başlayıp 8-komşu adaylar üzerinden yayılan yığın tabanlı izleme."""
    H, W = mag.shape
    kenar = np.zeros((H, W), bool)
    yigin = list(zip(*np.nonzero(aday & (mag > high))))
    for y, x in yigin:
        kenar[y, x] = True
    while yigin:
        y, x = yigin.pop()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W and aday[ny, nx] and not kenar[ny, nx]:
                    kenar[ny, nx] = True
                    yigin.append((ny, nx))
    return kenar


def esikler(low, high, l2):
    low, high = min(low, high), max(low, high)     # cv2.Canny gibi: küçük olan low
    return (int(np.floor(low * low)), int(np.floor(high * high))) if l2 else (int(np.floor(low)), int(np.floor(high)))


def benim_canny(img_u8, low, high, l2=True):
    """Sıfırdan Canny (adım 2–5). Girdi yumuşatılmış 8 bit görüntü (cv2.Canny de yumuşatma yapmaz)."""
    gx, gy = sobel_gradyan(img_u8)
    mag = buyukluk(gx, gy, l2)
    lo, hi = esikler(low, high, l2)
    return histerezis(non_maximum_suppression(gx, gy, mag, lo), mag, hi)


def benim_canny_tam(gri_u8, low, high, boyut=5, sigma=1.0, l2=True):
    """Adım 1–5: elle Gauss + 8 bite yuvarlama + benim_canny."""
    b = np.clip(np.rint(gauss_bulaniklastir(gri_u8.astype(np.float32), boyut, sigma)), 0, 255).astype(np.uint8)
    return benim_canny(b, low, high, l2)

# %% [markdown]
# ### 3.1 Adım adım birim testleri
#
# Her adım ayrı sınanır; OpenCV yalnızca **doğrulama** amacıyla kullanılır.

# %%
# Adım 1: Gauss
g5 = gauss_1b(5, 1.0)
print("Adım 1 — 1B Gauss (5, σ=1):", np.round(g5, 5), f"toplam {g5.sum():.6f}",
      f"| max |g − cv2.getGaussianKernel| = {np.abs(g5 - cv2.getGaussianKernel(5, 1.0).ravel()).max():.1e}")
blur_benim = gauss_bulaniklastir(gray_f, 5, 1.0)
print(f"         elle Gauss ↔ cv2.GaussianBlur (float32): max |fark| = {np.abs(blur_benim - cv2.GaussianBlur(gray_f, (5, 5), 1.0)).max():.2e}")
blur_u8 = np.clip(np.rint(blur_benim), 0, 255).astype(np.uint8)
blur_cv_u8 = cv2.GaussianBlur(gray, (5, 5), 1.0)
print(f"         8 bit: benim (float + yuvarlama) ↔ cv2.GaussianBlur(uint8, sabit noktalı): "
      f"{int((blur_u8 != blur_cv_u8).sum())} piksel farklı, max fark {int(np.abs(blur_u8.astype(int) - blur_cv_u8).max())}")

# Adım 2: Sobel
gx, gy = sobel_gradyan(blur_u8)
gx_cv = cv2.Sobel(blur_u8, cv2.CV_16S, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
gy_cv = cv2.Sobel(blur_u8, cv2.CV_16S, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
print(f"Adım 2 — Gx, Gy ↔ cv2.Sobel(CV_16S): max |fark| = {int(np.abs(gx - gx_cv).max())}, {int(np.abs(gy - gy_cv).max())}")

# Adım 3: büyüklük ve yön sınıfı
mag_sq = buyukluk(gx, gy, True)
mag_cv = cv2.magnitude(gx.astype(np.float32), gy.astype(np.float32))
print(f"Adım 3 — √(kare büyüklük) ↔ cv2.magnitude: max |fark| = {np.abs(np.sqrt(mag_sq) - mag_cv).max():.2e}")
aci = np.degrees(np.arctan2(gy, gx)) % 180
beklenen = np.select([(aci < 22.5) | (aci >= 157.5), aci < 67.5, aci < 112.5], [0, 1, 2], 3)
guclu = mag_sq > 400
uyusmaz = int((yon_sinifi(gx, gy)[guclu] != beklenen[guclu]).sum())
print(f"         tam sayı yön sınıfı ↔ açıdan (atan2) yuvarlama: |G|>20 olan {int(guclu.sum())} pikselde uyuşmayan = {uyusmaz}")

# Adım 4: NMS — yumuşak kenarlı diskte kenar 1 piksel inceliğe inmeli
SS, N, R0 = 8, 200, 60.0
yy, xx = (np.mgrid[0:N * SS, 0:N * SS] + 0.5) / SS
disk = cv2.resize((((xx - N / 2) ** 2 + (yy - N / 2) ** 2) <= R0 ** 2).astype(np.float32) * 150 + 50, (N, N),
                  interpolation=cv2.INTER_AREA)
disk_u8 = np.clip(np.rint(gauss_bulaniklastir(disk, 5, 1.0)), 0, 255).astype(np.uint8)
dgx, dgy = sobel_gradyan(disk_u8)
dmag = buyukluk(dgx, dgy)
kalin = dmag > 100 ** 2
ince = non_maximum_suppression(dgx, dgy, dmag, 100 ** 2)
print(f"Adım 4 — disk (çevre 2πR = {2*np.pi*R0:.0f} px): |G|>100 olan {kalin.sum()} piksel (≈{kalin.sum()/(2*np.pi*R0):.2f} px kalın) → "
      f"NMS sonrası {ince.sum()} piksel (≈{ince.sum()/(2*np.pi*R0):.2f} px kalın)")

# Adım 5: histerezis — oyuncak örnek
oy_mag = np.array([[0, 0, 0, 0, 0, 0, 0, 0],
                   [0, 9, 5, 5, 5, 0, 0, 0],
                   [0, 0, 0, 0, 5, 0, 5, 0],
                   [0, 0, 0, 0, 5, 0, 5, 0],
                   [0, 0, 0, 0, 0, 0, 0, 0]])
oy_kenar = histerezis(oy_mag > 3, oy_mag, 8)
print("Adım 5 — oyuncak örnek (güçlü 9, zayıf 5; low=3, high=8):\n", oy_kenar.astype(int),
      "\n         → güçlü 9'a bağlı zayıf zincir korundu, bağlantısız sağdaki zayıf parça silindi")

# %% [markdown]
# ### 3.2 Fotoğrafta sıfırdan Canny: ara aşamalar
#
# Eşikler `low = 50`, `high = 120` (L2). Oran 1:2.4, Canny'nin önerdiği 1:2–1:3 aralığında.

# %%
LOW, HIGH = 50, 120
mag_f = np.sqrt(mag_sq)
theta = np.degrees(np.arctan2(gy, gx))
nms = non_maximum_suppression(gx, gy, mag_sq, LOW * LOW)
yalniz_guclu = nms & (mag_sq > HIGH * HIGH)
edges_benim = benim_canny(blur_u8, LOW, HIGH)
print(f"NMS sonrası aday (|G| > {LOW}): {nms.sum()} | yalnız güçlü (|G| > {HIGH}): {yalniz_guclu.sum()} | "
      f"histerezis sonrası kenar: {edges_benim.sum()}")
print(f"Histerezis, güçlü kenarlara bağlı {edges_benim.sum() - yalniz_guclu.sum()} zayıf pikseli kenara ekledi; "
      f"bağlı olmayan {nms.sum() - edges_benim.sum()} zayıf aday silindi.")

fig, ax = plt.subplots(2, 3, figsize=(17, 9))
ax[0, 0].imshow(blur_u8, cmap="gray"); ax[0, 0].set_title("1) Gauss 5×5, σ = 1 (elle)")
ax[0, 1].imshow(mag_f, cmap="magma", vmax=np.percentile(mag_f, 99.5)); ax[0, 1].set_title("2–3) Gradyan büyüklüğü √(Gx²+Gy²)")
im = ax[0, 2].imshow(np.where(mag_f > LOW, theta, np.nan), cmap="hsv", vmin=-180, vmax=180)
ax[0, 2].set_title("3) Gradyan yönü θ (|G| > low)"); fig.colorbar(im, ax=ax[0, 2], fraction=0.035, label="derece")
ax[1, 0].imshow(nms, cmap="gray"); ax[1, 0].set_title("4) NMS sonrası adaylar (|G| > low)")
ax[1, 1].imshow(yalniz_guclu, cmap="gray"); ax[1, 1].set_title("5a) Yalnız güçlü kenarlar (|G| > high)")
ax[1, 2].imshow(edges_benim, cmap="gray"); ax[1, 2].set_title("5b) Histerezis sonrası: sıfırdan Canny")
for a in ax.ravel():
    a.set_xlabel("x (piksel)"); a.set_ylabel("y (piksel)")
goster(fig, "05_canny_adimlar.png")
cv2.imwrite(str(OUT / "05_benim_canny.png"), (edges_benim * 255).astype(np.uint8))

# yakın plan: NMS öncesi kalın büyüklük ve sonrası ince kenar
k = (slice(170, 260), slice(280, 370))
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
ax[0].imshow(mag_f[k] > LOW, cmap="gray"); ax[0].set_title("|G| > low (NMS öncesi, kalın)")
ax[1].imshow(nms[k], cmap="gray"); ax[1].set_title("NMS sonrası (1 piksel)")
ax[2].imshow(edges_benim[k], cmap="gray"); ax[2].set_title("Histerezis sonrası")
for a in ax:
    a.set_xlabel("x − 280"); a.set_ylabel("y − 170")
goster(fig, "05_canny_yakin_plan.png")

# %% [markdown]
# ### 3.3 Hızlandırılmış sürüm (Numba)
#
# Saf Python histerezisi her pikseli yorumlayıcıda gezdiği için yavaştır. Aynı algoritma (aynı yön sınıfı, aynı eşitlik kuralları, aynı yığın tabanlı izleme) Numba ile makine koduna derlenir. Sonucun saf sürümle **bit bit aynı** olduğu aşağıda kontrol edilir. (Numba yoksa bu bölüm atlanır.)

# %%
if NUMBA:
    @numba.njit(cache=False)
    def _nms_hist_numba(gx, gy, mag, lo, hi):
        H, W = mag.shape
        durum = np.zeros((H, W), np.uint8)              # 0: aday değil, 1: zayıf aday, 2: kenar
        yigin = np.empty((H * W, 2), np.int32)
        n = 0
        for y in range(H):
            for x in range(W):
                m = mag[y, x]
                if m <= lo:
                    continue
                ax_ = abs(gx[y, x]); ay = abs(gy[y, x]) << 15
                tg22x = ax_ * 13573; tg67x = tg22x + (ax_ << 16)
                def M(yy, xx):
                    return mag[yy, xx] if (0 <= yy < H and 0 <= xx < W) else 0
                if ay < tg22x:
                    ok = m > M(y, x - 1) and m >= M(y, x + 1)
                elif ay > tg67x:
                    ok = m > M(y - 1, x) and m >= M(y + 1, x)
                elif (gx[y, x] ^ gy[y, x]) >= 0:
                    ok = m > M(y - 1, x - 1) and m > M(y + 1, x + 1)
                else:
                    ok = m > M(y - 1, x + 1) and m > M(y + 1, x - 1)
                if ok:
                    if m > hi:
                        durum[y, x] = 2; yigin[n, 0] = y; yigin[n, 1] = x; n += 1
                    else:
                        durum[y, x] = 1
        while n > 0:
            n -= 1
            y = yigin[n, 0]; x = yigin[n, 1]
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    ny = y + dy; nx = x + dx
                    if 0 <= ny < H and 0 <= nx < W and durum[ny, nx] == 1:
                        durum[ny, nx] = 2; yigin[n, 0] = ny; yigin[n, 1] = nx; n += 1
        return durum == 2

    def benim_canny_hizli(img_u8, low, high, l2=True):
        gx, gy = sobel_gradyan(img_u8)
        lo, hi = esikler(low, high, l2)
        return _nms_hist_numba(gx.astype(np.int64), gy.astype(np.int64), buyukluk(gx, gy, l2), lo, hi)

    t0 = time.perf_counter(); e_hizli = benim_canny_hizli(blur_u8, LOW, HIGH)
    print(f"Numba derleme + ilk çalıştırma: {1000*(time.perf_counter()-t0):.0f} ms")
    print("Numba sürümü ↔ saf Python/NumPy sürümü: farklı piksel =", int((e_hizli ^ edges_benim).sum()))
    assert TG22 == 13573
else:
    benim_canny_hizli = None
    print("Numba yok — hızlandırılmış sürüm atlandı.")

# %% [markdown]
# ## 4. Madde 6 — `cv2.Canny` ile karşılaştırma: aynı sonuç ve süre
#
# ### 4.1 Piksel piksel karşılaştırma
#
# Her iki dedektöre **aynı** yumuşatılmış 8 bit görüntü ve aynı eşikler verilir; fark yalnızca dedektörün kendisinden gelebilir. Test kümesi: 3 görüntü (fotoğraf, σ_n = 15 gürültülü fotoğraf, sentetik şekiller) × 5 eşik çifti × L1/L2 = 30 durum.

# %%
def sentetik_uret(sigma_n, tohum):
    """Kenarı yumuşatılmış (4× süper örnekleme) sentetik şekiller + gerçek kenar maskesi."""
    H = W = 400; S = 4
    et_b = np.zeros((H * S, W * S), np.uint8)
    cv2.rectangle(et_b, (40 * S, 50 * S), (180 * S, 170 * S), 1, -1)
    cv2.circle(et_b, (290 * S, 120 * S), 70 * S, 2, -1)
    cv2.fillPoly(et_b, [np.array([[80, 360], [200, 220], [330, 350]], np.int32) * S], 3)
    temiz = cv2.resize(np.array([60, 140, 200, 100], np.float32)[et_b], (W, H), interpolation=cv2.INTER_AREA)
    et = et_b[S // 2::S, S // 2::S]
    gt = np.zeros((H, W), bool)
    gt[:, :-1] |= et[:, :-1] != et[:, 1:]
    gt[:-1, :] |= et[:-1, :] != et[1:, :]
    g = np.random.default_rng(tohum)
    gur = np.clip(np.rint(temiz + g.normal(0, sigma_n, temiz.shape)), 0, 255).astype(np.uint8)
    return gur, gt


noisy_u8 = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
sent_u8, _ = sentetik_uret(15, 1)
girdiler = {"fotoğraf": blur_u8,
            "gürültülü fotoğraf (σn=15)": np.clip(np.rint(gauss_bulaniklastir(noisy_u8, 5, 1.0)), 0, 255).astype(np.uint8),
            "sentetik (σn=15)": np.clip(np.rint(gauss_bulaniklastir(sent_u8, 5, 1.0)), 0, 255).astype(np.uint8)}
cift_listesi = [(20, 60), (50, 120), (80, 200), (30, 30), (150, 60)]       # (30,30) eşit, (150,60) ters sıralı
uyum = []
for gad, im in girdiler.items():
    for lo, hi in cift_listesi:
        for l2 in (True, False):
            a = benim_canny(im, lo, hi, l2)
            b = cv2.Canny(im, lo, hi, L2gradient=l2) > 0
            uyum.append(dict(girdi=gad, low=lo, high=hi, L2=l2, benim=int(a.sum()), opencv=int(b.sum()), fark=int((a ^ b).sum())))
print(f"{'Girdi':28s} {'eşikler':>10s} {'norm':>4s} {'benim':>7s} {'OpenCV':>7s} {'farklı':>7s}")
for u in uyum:
    print(f"{u['girdi']:28s} {str((u['low'], u['high'])):>10s} {'L2' if u['L2'] else 'L1':>4s} {u['benim']:7d} {u['opencv']:7d} {u['fark']:7d}")
toplam_fark = sum(u["fark"] for u in uyum); toplam_kenar = sum(u["opencv"] for u in uyum)
print(f"\nToplam: {len(uyum)} durum, {toplam_kenar} OpenCV kenar pikseli, farklı piksel = {toplam_fark}")

edges_cv = cv2.Canny(blur_u8, LOW, HIGH, L2gradient=True) > 0
fark_harita = edges_benim ^ edges_cv
# tam işlem hattı (her biri kendi Gauss'u ile): fark yalnızca 8 bit Gauss yuvarlamasından gelir
tam_benim = benim_canny_tam(gray, LOW, HIGH)
tam_cv = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.0), LOW, HIGH, L2gradient=True) > 0
print(f"Tam işlem hattı (benim Gauss + benim Canny ↔ cv2.GaussianBlur + cv2.Canny): {int((tam_benim ^ tam_cv).sum())} farklı piksel "
      f"/ {int(tam_cv.sum())} kenar (%{100*(tam_benim ^ tam_cv).sum()/tam_cv.sum():.2f}) — nedeni yukarıdaki 8 bit Gauss yuvarlama farkı")

fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
ax[0].imshow(edges_cv, cmap="gray"); ax[0].set_title(f"cv2.Canny ({LOW}, {HIGH}, L2)")
ax[1].imshow(edges_benim, cmap="gray"); ax[1].set_title(f"Sıfırdan Canny ({LOW}, {HIGH}, L2)")
vis = np.zeros(edges_cv.shape + (3,), np.uint8)
vis[edges_cv & edges_benim] = (255, 255, 255); vis[edges_cv & ~edges_benim] = (255, 60, 60); vis[edges_benim & ~edges_cv] = (60, 160, 255)
ax[2].imshow(vis); ax[2].set_title(f"Fark (kırmızı: yalnız OpenCV, mavi: yalnız benim): {int(fark_harita.sum())} piksel")
for a in ax:
    a.set_xlabel("x (piksel)"); a.set_ylabel("y (piksel)")
goster(fig, "05_canny_vs_opencv.png")

# %% [markdown]
# ### 4.2 Çalışma süresi
#
# 640×427 yumuşatılmış girdide (Gauss hariç) ve tam işlem hattında (Gauss dahil); medyan. Sıfırdan sürümün adımları ayrıca ölçülür.

# %%
sure = {}
sure["cv2.Canny (Gauss hariç)"] = sure_olc(cv2.Canny, blur_u8, LOW, HIGH, None, 3, True, tekrar=51, isinma=5)
sure["cv2.GaussianBlur + cv2.Canny"] = sure_olc(lambda g: cv2.Canny(cv2.GaussianBlur(g, (5, 5), 1.0), LOW, HIGH, L2gradient=True), gray, tekrar=51, isinma=5)
sure["sıfırdan Canny — NumPy + saf Python histerezis"] = sure_olc(benim_canny, blur_u8, LOW, HIGH, tekrar=15, isinma=2)
sure["sıfırdan Canny tam (elle Gauss dahil)"] = sure_olc(benim_canny_tam, gray, LOW, HIGH, tekrar=7, isinma=1)
if NUMBA:
    sure["sıfırdan Canny — Numba NMS+histerezis"] = sure_olc(benim_canny_hizli, blur_u8, LOW, HIGH, tekrar=15, isinma=2)
adim = {"  adım 2: Sobel (elle NumPy)": sure_olc(sobel_gradyan, blur_u8, tekrar=7, isinma=1),
        "  adım 3: kare büyüklük": sure_olc(buyukluk, gx, gy, tekrar=7, isinma=1),
        "  adım 4: NMS (vektörel NumPy)": sure_olc(non_maximum_suppression, gx, gy, mag_sq, LOW * LOW, tekrar=7, isinma=1),
        "  adım 5: histerezis (saf Python)": sure_olc(histerezis, nms, mag_sq, HIGH * HIGH, tekrar=15, isinma=2)}
print(f"{'İşlem (640×427)':48s} {'medyan ms':>10s} {'cv2.Canny’ye oran':>18s}")
for k_, v in {**sure, **adim}.items():
    print(f"{k_:48s} {v:10.3f} {v / sure['cv2.Canny (Gauss hariç)']:17.0f}×")

# %% [markdown]
# ## 5. Madde 6 — Doğruluk: kenarları bilinen sentetik görüntü
#
# Doğruluk ölçmek için gerçek kenarların bilinmesi gerekir. 400×400 sentetik görüntü (dikdörtgen, daire, üçgen; gri düzeyler 60/140/200/100, kenarlar 4× süper örneklemeyle yumuşatılmış) dört gürültü düzeyinde (σ_n = 5, 15, 25, 35) üretilir. **Gerçek kenar**: etiketi komşusundan farklı pikseller. Tespit, gerçek kenara en fazla **1 piksel** uzaktaysa doğrudur:
#
# * **Precision** = doğru tespit / tüm tespit (sahte kenar az mı?)
# * **Recall** = yakalanan gerçek kenar / tüm gerçek kenar (kenar kaçırılıyor mu?)
# * **F1** = ikisinin harmonik ortalaması
#
# Yöntemler (hepsi Gauss 5×5 σ=1 sonrası, LoG hariç — LoG yumuşatmayı içerir): sıfırdan Canny (sabit 50/120), `cv2.Canny` (sabit 50/120), `cv2.Canny` en iyi eşik (high taranır, low = 0.4·high), Sobel ve Prewitt büyüklüğü en iyi tek eşik, 7×7 LoG sıfır geçişi en iyi eşik. "En iyi eşik" o gürültü düzeyinde F1'i en yüksek yapan eşiktir — yani bu yöntemlere avantaj tanınır; sabit eşikli Canny bu avantajı almaz.

# %%
k3 = np.ones((3, 3), np.uint8)


def skor(det, gt, gt_tol):
    p = (det & gt_tol).sum() / max(1, det.sum())
    r = (gt & cv2.dilate(det.astype(np.uint8), k3).astype(bool)).sum() / max(1, gt.sum())
    return float(p), float(r), float(2 * p * r / max(1e-9, p + r))


def en_iyi(adaylar, gt, gt_tol):
    best = None
    for etiket_, det in adaylar:
        s = skor(det, gt, gt_tol)
        if best is None or s[2] > best[2]:
            best = (*s, etiket_)
    return best


PXk = np.array([[-1, 0, 1]] * 3, np.float32)
dogruluk = []
ornek_haritalar = {}
for sn in [5, 15, 25, 35]:
    im_u8, gt = sentetik_uret(sn, 100 + sn)
    gt_tol = cv2.dilate(gt.astype(np.uint8), k3).astype(bool)
    s_blur = np.clip(np.rint(gauss_bulaniklastir(im_u8, 5, 1.0)), 0, 255).astype(np.uint8)
    sf = s_blur.astype(np.float32)
    m_sob = cv2.magnitude(cv2.Sobel(sf, cv2.CV_32F, 1, 0), cv2.Sobel(sf, cv2.CV_32F, 0, 1))
    m_pre = cv2.magnitude(cv2.filter2D(sf, cv2.CV_32F, PXk), cv2.filter2D(sf, cv2.CV_32F, PXk.T))
    lg = cv2.filter2D(im_u8.astype(np.float32), cv2.CV_32F, LOG7_f)
    d_benim = benim_canny(s_blur, LOW, HIGH)
    d_cv = cv2.Canny(s_blur, LOW, HIGH, L2gradient=True) > 0
    satir = {"σ_n": sn,
             "Sıfırdan Canny (50/120)": (*skor(d_benim, gt, gt_tol), "50/120"),
             "cv2.Canny (50/120)": (*skor(d_cv, gt, gt_tol), "50/120"),
             "cv2.Canny (en iyi eşik)": en_iyi([(f"{0.4*h:.0f}/{h}", cv2.Canny(s_blur, 0.4 * h, h, L2gradient=True) > 0)
                                                for h in range(40, 401, 10)], gt, gt_tol),
             "Sobel |G| (en iyi eşik)": en_iyi([(f"{t:.0f}", m_sob > t) for t in np.percentile(m_sob, np.arange(70, 99.6, 0.5))], gt, gt_tol),
             "Prewitt |G| (en iyi eşik)": en_iyi([(f"{t:.0f}", m_pre > t) for t in np.percentile(m_pre, np.arange(70, 99.6, 0.5))], gt, gt_tol),
             "7×7 LoG sıfır geçişi (en iyi eşik)": en_iyi([(f"{t:.1f}", sifir_gecisi(lg, t)) for t in np.linspace(2, 160, 80)], gt, gt_tol),
             "fark_benim_cv": int((d_benim ^ d_cv).sum())}
    dogruluk.append(satir)
    if sn == 25:
        ornek_haritalar = {"Gürültülü sentetik (σn=25)": im_u8, "Gerçek kenar": gt, "Sıfırdan Canny 50/120": d_benim,
                           "Sobel |G| en iyi eşik": m_sob > float(satir["Sobel |G| (en iyi eşik)"][3]),
                           "7×7 LoG sıfır geçişi": sifir_gecisi(lg, float(satir["7×7 LoG sıfır geçişi (en iyi eşik)"][3]))}

yontem_adlari = [k_ for k_ in dogruluk[0] if k_ not in ("σ_n", "fark_benim_cv")]
for satir in dogruluk:
    print(f"\nσ_n = {satir['σ_n']}  (sıfırdan Canny ↔ cv2.Canny farklı piksel: {satir['fark_benim_cv']})")
    print(f"  {'Yöntem':36s} {'eşik':>9s} {'Precision':>9s} {'Recall':>7s} {'F1':>6s}")
    for ad in yontem_adlari:
        p, r_, f, e = satir[ad]
        print(f"  {ad:36s} {e:>9s} {p:9.3f} {r_:7.3f} {f:6.3f}")

fig, ax = plt.subplots(1, 5, figsize=(21, 4.6))
for a, (t, im) in zip(ax, ornek_haritalar.items()):
    a.imshow(im, cmap="gray"); a.set_title(t); a.set_xlabel("x"); a.set_ylabel("y")
goster(fig, "05_sentetik_dogruluk.png")

fig, ax = plt.subplots(figsize=(9, 4))
for ad in yontem_adlari:
    ax.plot([s["σ_n"] for s in dogruluk], [s[ad][2] for s in dogruluk], "o-", label=ad)
ax.set_xlabel("gürültü σ_n"); ax.set_ylabel("F1 (1 piksel tolerans)"); ax.set_title("Gürültü arttıkça kenar tespit doğruluğu")
ax.grid(alpha=0.3); ax.legend(fontsize=8)
goster(fig, "05_f1_gurultu.png")

json.dump({"log": log_tablo, "log_dogrulama": dict(pearson_gauss_lap=rho),
           "canny_uyum": uyum, "canny_uyum_toplam_fark": toplam_fark, "sure_ms": {**sure, **adim},
           "dogruluk": [{k_: (v if not isinstance(v, tuple) else dict(precision=v[0], recall=v[1], f1=v[2], esik=v[3]))
                         for k_, v in s.items()} for s in dogruluk]},
          open(OUT / "05_log_canny_olcumler.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nÖlçümler results/05_log_canny_olcumler.json dosyasına yazıldı.")

# %% [markdown]
# ## 6. Sonuç ve yorum
#
# **Madde 5 — 7×7 LoG.** Formülden üretilen çekirdeğin kesilmeden önceki toplamı −0.00817'dir; her katsayıdan −0.000167 çıkarılarak toplam 0'a çekildi (düz bölgede yanıt 0). Elle korelasyon `cv2.filter2D` ile 3.6·10⁻⁵ farkla aynı; LoG yanıtı "GaussianBlur 7×7 σ=1 + Laplacian" ile ρ = 0.9947 korelasyonlu; ayrılabilir yazılış $G''(x)G(y)+G(x)G''(y)$ formülle 10⁻¹⁷ düzeyinde aynı. Fotoğrafta LoG sıfır geçişleri (T = 12.70) Gauss 5×5 + Laplacian 3×3 kenarlarıyla ±1 pikselde **%97.5** örtüşür. Eşiksiz sıfır geçişi piksellerin %57.0'ını kenar sayar; eşik şarttır. Gürültüde (σ_n = 15) LoG'un gökyüzündeki sahte kenar oranı %25.92, E/N 4.56; Gauss+L4'te %19.53 ve 4.74 — 7×7 LoG'daki σ = 1 yumuşatma, 5×5 σ = 1 Gauss + L4 ile aynı düzeydedir, belirgin bir üstünlüğü yoktur. Süre: 49 katsayılı 7×7 `filter2D` 0.731 ms, ayrılabilir Gauss + L4 0.376 ms (≈2 kat hızlı); LoG'un ayrılabilir yazılışı (2× sepFilter2D + kutu filtresi) 1.786 ms ile bu makinede daha da yavaş. Yani LoG'un değeri hızda değil, ölçeğin (σ) tek parametreyle seçilmesinde ve kapalı, 1 piksellik sıfır geçişi konturlarındadır.
#
# **Madde 7 — sıfırdan Canny.** Her adım ayrı doğrulandı: elle Gauss `cv2.GaussianBlur` ile float'ta 3.7·10⁻⁵ farkla aynı; elle tam sayı Sobel `cv2.Sobel(CV_16S)` ile **0** fark; tam sayı yön sınıflandırması atan2'den yuvarlamayla 54 628 güçlü pikselin hepsinde aynı; NMS, yumuşak kenarlı diskte 4.08 piksel kalınlığındaki bandı **1.18 piksele** indirdi; histerezis oyuncak örnekte güçlü piksele bağlı zayıf zinciri korudu, bağlantısız zayıf parçayı sildi. Fotoğrafta (50/120, L2) NMS sonrası 12 362 aday, 4 047 güçlü piksel; histerezis 4 329 bağlı zayıf pikseli ekledi, 3 986 bağlantısız adayı sildi → 8 376 kenar pikseli. Numba ile derlenen aynı algoritma saf sürümle bit bit aynı sonucu verdi.
#
# **Madde 6 — `cv2.Canny` ile kıyas.** *Aynılık:* 3 görüntü × 5 eşik çifti (eşit ve ters sıralı eşikler dahil) × L1/L2 = 30 durumda, toplam 560 971 kenar pikselinde **farklı piksel sayısı 0**. Her yöntem kendi Gauss'unu kullandığında (tam işlem hattı) 341 piksel (%3.99) farklıdır; bunun tek nedeni `cv2.GaussianBlur`'un 8 bit girdide sabit noktalı aritmetikle 3 504 pikselde 1 gri düzey farklı yuvarlamasıdır — aynı 8 bit girdiyle fark 0'dır. *Süre:* `cv2.Canny` 0.68 ms (Gauss dahil 0.80 ms); sıfırdan NumPy + saf Python sürümü 55.5 ms (≈80 kat yavaş; önceki çalıştırmalarda 50–80 ms, ≈110–130 kat). Adımlar ayrı ölçüldüğünde en pahalısı piksel piksel Python döngüsüyle yapılan histerezistir (35.9 ms; bu adım bu sanal makinede çalıştırmadan çalıştırmaya iki kata kadar oynadı), sonra NMS 8.4 ms ve elle Sobel 6.2 ms gelir. Aynı algoritmanın Numba sürümü 8.7 ms'dir (≈13 kat yavaş; kalan sürenin çoğu elle NumPy Sobel'dir). *Doğruluk (sentetik, 1 px tolerans, F1):* σ_n = 5'te Canny **0.999**, Sobel 0.903, Prewitt 0.901, LoG 0.917; σ_n = 15'te Canny **0.993**, Sobel 0.898, Prewitt 0.895, LoG 0.695. Canny'nin üstünlüğü NMS (1 piksel kenar → σ_n ≤ 15'te precision 0.99–1.00, Sobel/Prewitt'te ≈0.82) ve histerezisten (kopuk zayıf parçaları bağlar → yüksek recall) gelir. Ancak **sabit** 50/120 eşikleri güçlü gürültüde çöker: σ_n = 25'te F1 0.803, σ_n = 35'te 0.145 (precision 0.078 — gürültü kenarları güçlü sayılır). Eşik gürültüye göre seçildiğinde Canny yine en iyisidir (σ_n = 25: 0.917, σ_n = 35: 0.823; en iyi eşikli Sobel 0.846 / 0.782). LoG sıfır geçişi gürültüde en hızlı bozulan yöntemdir (σ_n = 35'te 0.307): ikinci türev gürültüyü en çok büyütür ve her gürültü tepeciği kapalı bir sahte kontur üretir.
#
# **Sonuç.** Genel amaçlı kenar tespitinde Canny en doğru yöntemdir; ama eşikleri görüntünün gürültü düzeyine göre ayarlanmalıdır. Sıfırdan yazılan sürüm `cv2.Canny` ile birebir aynı çıktıyı verir; amacı hız değil algoritmanın her adımını açıkça göstermektir (hız için C++/SIMD veya Numba gerekir).

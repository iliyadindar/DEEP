# %% [markdown]
# # Hafta 4 — Görev 3 ve 4: 3×3 yatay/dikey Sobel ve Sobel–Prewitt karşılaştırması
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# **Ödev metninin 3. maddesi:** 3×3 boyutunda yatay ve dikey Sobel filtrelerini benzer şekilde uygulayınız; filtreleri çalıştırmadan önce görüntüyü Gauss filtresi ile hafif yumuşatınız.
# **Ödev metninin 4. maddesi:** Sobel ve Prewitt operatörlerinin sonuçlarını kıyaslayan bir sayfalık karşılaştırma metnini ekleyiniz.
#
# | Değerlendirme maddesi | Bu notebook'ta nerede | Ne gösteriliyor |
# | --- | --- | --- |
# | 3 — Sobel Gx / Gy / büyüklük | §2–§5 | Gauss 5×5 σ=1 → Sobel Gx, Gy (`CV_32F`), büyüklük ve yön; **`cv2.Sobel`** ve elle NumPy ile doğrulama (max/ort. fark), basamak testi, Gauss'lu/Gauss'suz gürültü kıyası |
# | 3 (devam) — Sobel–Prewitt ölçümleri | §6 (6.1 ağırlıklandırma, 6.2 yön doğruluğu, 6.3 gürültü, 6.4 hız, 6.5 sonuç benzerliği) | tek sayfalık **`SOBEL_VS_PREWITT.md`** belgesindeki tüm tablolar bu bölümün çıktılarıdır (`results/03_sobel_vs_prewitt.json`) |
#
# Aynı kod düz Python olarak **`03_sobel.py`** dosyasında da vardır (`python 03_sobel.py`).

# %% [markdown]
# ## 1. Kurulum ve ön işlem
#
# Görev 1–2 ile aynı görüntü ve aynı hafif yumuşatma: gri → Gauss 5×5, σ = 1 → float32.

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


def sure_olc(fn, *args, tekrar=31, isinma=3):
    """Isınma turlarından sonra `tekrar` ölçümün medyanı (ms)."""
    for _ in range(isinma):
        fn(*args)
    t = []
    for _ in range(tekrar):
        t0 = time.perf_counter(); fn(*args); t.append(time.perf_counter() - t0)
    return 1000.0 * float(np.median(t))


def abs_olcekle(R, yuzdelik=99.5):
    """İşaretli yanıt → |R| → 99.5. yüzdeliğe göre 0..255."""
    A = np.abs(R)
    return np.clip(A / np.percentile(A, yuzdelik) * 255.0, 0, 255).astype(np.uint8)


def korelasyon(img, k):
    """Elle 2B korelasyon (NumPy kaydır-topla). Kenar: np 'reflect' = OpenCV BORDER_REFLECT_101 (cv2.Sobel varsayılanı)."""
    k = np.asarray(k, np.float64)
    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2
    P = np.pad(img.astype(np.float64), ((ph, ph), (pw, pw)), mode="reflect")
    H, W = img.shape
    out = np.zeros((H, W), np.float64)
    for i in range(kh):
        for j in range(kw):
            if k[i, j] != 0.0:
                out += k[i, j] * P[i:i + H, j:j + W]
    return out


def fark(a, b):
    d = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))
    return float(d.max()), float(d.mean())


gray = cv2.cvtColor(cv2.imread(str(IMG)), cv2.COLOR_BGR2GRAY)
gray_f = gray.astype(np.float32)
blur = cv2.GaussianBlur(gray_f, (5, 5), 1.0, borderType=cv2.BORDER_REFLECT_101)
SKY = (slice(60, 140), slice(350, 430))
print("OpenCV", cv2.__version__, "| NumPy", np.__version__, "| görüntü", gray.shape, "| OpenCV iş parçacığı:", cv2.getNumThreads())

# %% [markdown]
# ## 2. Sobel çekirdekleri
#
# $$S_x = \begin{bmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{bmatrix} = \begin{bmatrix}1\\2\\1\end{bmatrix}\begin{bmatrix}-1&0&1\end{bmatrix},\qquad S_y = S_x^T = \begin{bmatrix}-1&-2&-1\\0&0&0\\1&2&1\end{bmatrix}$$
#
# * **Yatay Sobel** ($S_x$): x yönünde türev → **dikey kenarlar**. **Dikey Sobel** ($S_y$): y yönünde türev → **yatay kenarlar**.
# * Prewitt'ten tek farkı, türevin dik yönündeki ortalamanın `[1 1 1]` yerine `[1 2 1]` olmasıdır. `[1 2 1]/4` binom (≈ küçük Gauss) çekirdeğidir: merkez satıra iki kat ağırlık verir.
# * `cv2.Sobel(…, dx=1, dy=0, ksize=3)` çekirdeği `cv2.getDerivKernels` ile kurar; aşağıda bu çekirdeklerin yukarıdaki matrislerle aynı olduğu da yazdırılır.

# %%
SX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
SY = SX.T.copy()
PX = np.array([[-1, 0, 1]] * 3, np.float32)
PY = PX.T.copy()
kx, ky = cv2.getDerivKernels(1, 0, 3)
print("cv2.getDerivKernels(1,0,3): türev =", kx.ravel(), " yumuşatma =", ky.ravel())
print("ky · kxᵀ == S_x :", bool(np.array_equal(np.outer(ky, kx).astype(np.float32), SX)))
print("S_x =\n", SX, "\nS_y =\n", SY)

# %% [markdown]
# ## 3. Doğrulama: `cv2.Sobel` ↔ `cv2.filter2D` ↔ elle NumPy
#
# Gx ve Gy dört yoldan hesaplanır ve `cv2.Sobel` (CV_32F) referans alınarak max/ortalama mutlak fark yazdırılır. Büyüklük $|G| = \sqrt{G_x^2+G_y^2}$ hem `np.hypot` hem `cv2.magnitude` ile, yön $\theta=\operatorname{atan2}(G_y,G_x)$ hem NumPy hem `cv2.phase` ile hesaplanır.

# %%
Gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)                 # referans
Gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
kontroller = [
    ("Gx: cv2.filter2D(S_x)", cv2.filter2D(blur, cv2.CV_32F, SX), Gx),
    ("Gx: elle NumPy kaydır-topla", korelasyon(blur, SX), Gx),
    ("Gx: elle ayrılabilir [1 2 1]ᵀ·[-1 0 1]", korelasyon(korelasyon(blur, [[-1, 0, 1]]), [[1], [2], [1]]), Gx),
    ("Gy: cv2.filter2D(S_y)", cv2.filter2D(blur, cv2.CV_32F, SY), Gy),
    ("Gy: elle NumPy kaydır-topla", korelasyon(blur, SY), Gy),
    ("Gy: (S_x * Iᵀ)ᵀ transpoz", cv2.Sobel(np.ascontiguousarray(blur.T), cv2.CV_32F, 1, 0).T, Gy),
]
M = cv2.magnitude(Gx, Gy)
M_np = np.hypot(korelasyon(blur, SX), korelasyon(blur, SY))
kontroller.append(("|G|: elle NumPy hypot ↔ cv2.magnitude", M_np, M))
theta = np.degrees(np.arctan2(Gy, Gx))
faz = cv2.phase(Gx, Gy, angleInDegrees=True)                     # 0..360
guclu = M > 20
d_faz = np.abs(((theta % 360) - faz + 180) % 360 - 180)[guclu]
print(f"{'Kontrol (referans: cv2.Sobel / cv2.magnitude)':46s} {'max |fark|':>11s} {'ort |fark|':>11s}")
for ad, a, b in kontroller:
    mx, mn = fark(a, b)
    print(f"{ad:46s} {mx:11.2e} {mn:11.2e}")
print(f"{'θ: np.arctan2 ↔ cv2.phase (|G|>20, derece)':46s} {d_faz.max():11.2e} {d_faz.mean():11.2e}")

# %% [markdown]
# ### 3.1 Basamak testi
#
# 10 → 50 kenar: dikey kenarda $G_x = (1+2+1)\times40 = 160$ (Prewitt'te 120), yatay kenarda $G_x = 0$; $G_y$ için tersi. 45° kenarda iki bileşen eşit olmalı.

# %%
dikey = np.full((7, 8), 10, np.float32); dikey[:, 4:] = 50
yatay = dikey.T.copy()
yy, xx = np.mgrid[0:8, 0:8]
capraz = np.where(xx - yy > 0, 50, 10).astype(np.float32)
for ad, im in [("dikey kenar", dikey), ("yatay kenar", yatay), ("45° çapraz", capraz)]:
    gx = cv2.Sobel(im, cv2.CV_32F, 1, 0, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(im, cv2.CV_32F, 0, 1, borderType=cv2.BORDER_REPLICATE)
    px = cv2.filter2D(im, cv2.CV_32F, PX, borderType=cv2.BORDER_REPLICATE)
    print(f"{ad:12s} | Sobel max|Gx|={np.abs(gx).max():5.0f} max|Gy|={np.abs(gy).max():5.0f} "
          f"| Prewitt max|Px|={np.abs(px).max():5.0f} | Sobel Gx orta satır: {gx[3].astype(int)}")

# %% [markdown]
# Beklenen değerler birebir çıktı: dikey kenar Sobel'de **160**, Prewitt'te **120** (oran 4/3 = çekirdek ağırlıklarının toplamı oranı); yatay kenarda Gx = **0**; 45° kenarda Gx ve Gy eşit (yön 45°).
#
# ## 4. Fotoğrafta Sobel Gx, Gy, büyüklük ve yön
#
# İşaretli Gx ve Gy mavi–kırmızı haritayla, |Gx|, |Gy| ve büyüklük 99.5. yüzdeliğe göre 0–255 ölçeklenerek, yön ise renk tonu (parlaklık = büyüklük) olarak gösterilir.

# %%
cv2.imwrite(str(OUT / "03_sobel_x_abs.png"), abs_olcekle(Gx))
cv2.imwrite(str(OUT / "03_sobel_y_abs.png"), abs_olcekle(Gy))
cv2.imwrite(str(OUT / "03_sobel_buyukluk.png"), abs_olcekle(M))
hsv = np.zeros(M.shape + (3,), np.uint8)
hsv[..., 0] = (faz / 2).astype(np.uint8) % 180
hsv[..., 1] = 255
hsv[..., 2] = abs_olcekle(M)
yon_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

fig, ax = plt.subplots(2, 3, figsize=(18, 9.4))
for a, R, ad in [(ax[0, 0], Gx, "Gx (yatay Sobel) işaretli"), (ax[0, 1], Gy, "Gy (dikey Sobel) işaretli")]:
    lim = float(np.percentile(np.abs(R), 99.5))
    im = a.imshow(R, cmap="seismic", vmin=-lim, vmax=lim); a.set_title(ad)
    fig.colorbar(im, ax=a, fraction=0.035)
ax[0, 2].imshow(yon_rgb); ax[0, 2].set_title("Yön θ (renk) × büyüklük (parlaklık)")
ax[1, 0].imshow(abs_olcekle(Gx), cmap="gray"); ax[1, 0].set_title("|Gx| — dikey kenarlar")
ax[1, 1].imshow(abs_olcekle(Gy), cmap="gray"); ax[1, 1].set_title("|Gy| — yatay kenarlar")
ax[1, 2].imshow(abs_olcekle(M), cmap="gray"); ax[1, 2].set_title("|G| = √(Gx² + Gy²)")
for a in ax.ravel():
    a.set_xlabel("x (piksel)"); a.set_ylabel("y (piksel)")
fig.suptitle("Görev 3 — Gauss 5×5 σ=1 + 3×3 Sobel")
goster(fig, "03_sobel_islem_hatti.png")
print(f"Gx aralığı {Gx.min():.1f} … {Gx.max():.1f} | Gy aralığı {Gy.min():.1f} … {Gy.max():.1f} | max |G| = {M.max():.1f}")

# %% [markdown]
# ## 5. Gauss ön yumuşatmanın Sobel büyüklüğüne etkisi
#
# σ_n = 15 Gauss gürültüsü eklenmiş görüntüde dört durum. **E**: temiz+Gauss'lu büyüklüğün en yüksek %2 pikselinde ortalama |G|; **N**: gökyüzünde |G|'nin RMS değeri (büyüklük hep pozitif olduğundan std yerine RMS); **E/N** büyük olan daha iyi.

# %%
rng = np.random.default_rng(20242013101 % 2**32)
noisy = gray_f + rng.normal(0, 15, gray_f.shape).astype(np.float32)


def sobel_mag(im, gauss):
    if gauss:
        im = cv2.GaussianBlur(im, (5, 5), 1.0)
    return cv2.magnitude(cv2.Sobel(im, cv2.CV_32F, 1, 0), cv2.Sobel(im, cv2.CV_32F, 0, 1))


def prewitt_mag(im, gauss):
    if gauss:
        im = cv2.GaussianBlur(im, (5, 5), 1.0)
    return cv2.magnitude(cv2.filter2D(im, cv2.CV_32F, PX), cv2.filter2D(im, cv2.CV_32F, PY))


kenar_maske = M >= np.percentile(M, 98)
kenar_maske[SKY] = False


def en_olc(Mx):
    E = float(Mx[kenar_maske].mean()); N = float(np.sqrt((Mx[SKY].astype(np.float64) ** 2).mean()))
    return E, N, E / N

durumlar = {"temiz, Gauss yok": sobel_mag(gray_f, False), "temiz, Gauss var": M,
            "gürültülü, Gauss yok": sobel_mag(noisy, False), "gürültülü, Gauss var": sobel_mag(noisy, True)}
gauss_tablo = {}
print(f"{'Durum (Sobel |G|)':24s} {'E':>8s} {'N':>8s} {'E/N':>7s}")
for ad, Mx in durumlar.items():
    gauss_tablo[ad] = en_olc(Mx)
    print(f"{ad:24s} {gauss_tablo[ad][0]:8.2f} {gauss_tablo[ad][1]:8.2f} {gauss_tablo[ad][2]:7.2f}")

fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
for a, ad in zip(ax, ["gürültülü, Gauss yok", "gürültülü, Gauss var"]):
    a.imshow(abs_olcekle(durumlar[ad]), cmap="gray"); a.set_title(f"Sobel |G| — {ad} (σ_n=15), E/N = {gauss_tablo[ad][2]:.1f}")
    a.set_xlabel("x"); a.set_ylabel("y")
goster(fig, "03_gauss_etkisi_gurultu.png")

# %% [markdown]
# ## 6. Sobel–Prewitt karşılaştırma ölçümleri (ödevin 4. maddesi; değerlendirmede Madde 3'ün parçası)
#
# `SOBEL_VS_PREWITT.md` belgesindeki her sayı bu bölümde üretilir. Kazançları farklı olduğu için (basamakta 160 ve 120) adil kıyas için yanıtlar **basamak kazancına bölünerek** normalize edilir: Sobel/4, Prewitt/3. Böylece her iki operatör 1 gri düzeyi yüksekliğindeki ideal basamağa 2 (merkezi fark) verir.
#
# ### 6.1 Ağırlıklandırma: dik yöndeki yumuşatmanın frekans yanıtı
#
# İki operatörün türev kısmı aynıdır (`[-1 0 1]`); fark, kenar boyunca yapılan ortalamadadır. Normalize yumuşatma çekirdeklerinin frekans yanıtı: Prewitt $H_P(\omega)=\frac{1+2\cos\omega}{3}$, Sobel $H_S(\omega)=\frac{2+2\cos\omega}{4}=\cos^2(\omega/2)$. ω = π (Nyquist, 2 piksel periyot) en ince ayrıntı/gürültüdür.

# %%
w = np.array([0, np.pi / 4, np.pi / 2, 2 * np.pi / 3, 3 * np.pi / 4, np.pi])
HP, HS = (1 + 2 * np.cos(w)) / 3, (2 + 2 * np.cos(w)) / 4
# sayısal kontrol: DFT ile
HP_dft = np.real(np.fft.fft(np.r_[1, 1, 0, 0, 0, 0, 0, 1] / 3))      # 8 noktada ω = 2πk/8
HS_dft = np.real(np.fft.fft(np.r_[2, 1, 0, 0, 0, 0, 0, 1] / 4))
agirlik_tablo = []
print(f"{'ω':>8s} {'periyot':>8s} {'H_Prewitt':>10s} {'H_Sobel':>9s}")
for wi, a, b in zip(w, HP, HS):
    per = "∞" if wi == 0 else f"{2*np.pi/wi:.2f} px"
    agirlik_tablo.append(dict(omega_pi=round(wi / np.pi, 4), H_prewitt=round(float(a), 4), H_sobel=round(float(b), 4)))
    print(f"{wi/np.pi:6.3f}π {per:>8s} {a:10.4f} {b:9.4f}")
print("DFT kontrolü (ω=π/4, π/2, 3π/4, π):", np.round(HP_dft[[1, 2, 3, 4]], 4), np.round(HS_dft[[1, 2, 3, 4]], 4))

fig, ax = plt.subplots(figsize=(7.5, 3.8))
ww = np.linspace(0, np.pi, 200)
ax.plot(ww / np.pi, (1 + 2 * np.cos(ww)) / 3, label="Prewitt [1 1 1]/3")
ax.plot(ww / np.pi, np.cos(ww / 2) ** 2, label="Sobel [1 2 1]/4")
ax.axhline(0, color="k", lw=0.6); ax.set_xlabel("ω / π (1 = Nyquist)"); ax.set_ylabel("H(ω)")
ax.set_title("Kenar boyunca yumuşatmanın frekans yanıtı"); ax.legend(); ax.grid(alpha=0.3)
goster(fig, "03_agirlik_frekans_yaniti.png")

# %% [markdown]
# ### 6.2 Yön doğruluğu
#
# İki test:
#
# 1. **Sinüs ızgarası:** $f = 128 + 100\cos(\omega(x\cos\varphi + y\sin\varphi))$, φ = 0°…90° (1° adım), dalga boyu λ = 4, 6, 10 piksel. Doğru gradyan yönü φ'dir. Tahmin $\hat\varphi = \operatorname{atan2}(G_y, G_x)$ (yanıtı güçlü iç piksellerin medyanı). Hata = $\hat\varphi-\varphi$.
# 2. **Kenarı yumuşatılmış daire:** 8× süper örneklemeyle çizilmiş, yarıçapı 60 px parlak disk + Gauss σ=1. Kenar halkasındaki her pikselde doğru yön yarıçap doğrultusudur. Ayrıca büyüklüğün çevre boyunca değişimi (**izotropi**) ölçülür: ideal operatörde |G| yöne bağlı olmamalıdır.

# %%
def izgara_hatasi(kx, ky, lam):
    om = 2 * np.pi / lam
    yy, xx = np.mgrid[0:96, 0:96].astype(np.float64)
    hatalar = []
    for phi in np.arange(0, 91, 1.0):
        p = np.radians(phi)
        f = (128 + 100 * np.cos(om * (xx * np.cos(p) + yy * np.sin(p)))).astype(np.float32)
        gx = cv2.filter2D(f, cv2.CV_32F, kx)[8:-8, 8:-8]
        gy = cv2.filter2D(f, cv2.CV_32F, ky)[8:-8, 8:-8]
        m = np.hypot(gx, gy); sec = m > 0.5 * m.max()
        a = np.degrees(np.arctan2(gy[sec], gx[sec])) % 180          # ±180 belirsizliğini kaldır
        a = np.where(a > 135, a - 180, a)
        hatalar.append(float(np.median(a)) - phi)
    return np.array(hatalar)


yon_tablo = {}
print(f"{'λ (px)':>6s} | {'Prewitt max|hata|':>17s} {'ort|hata|':>10s} | {'Sobel max|hata|':>15s} {'ort|hata|':>10s}")
izgara_egriler = {}
for lam in [4, 6, 10]:
    hp, hs = izgara_hatasi(PX, PY, lam), izgara_hatasi(SX, SY, lam)
    izgara_egriler[lam] = (hp, hs)
    yon_tablo[f"izgara_lambda{lam}"] = dict(prewitt_max=float(np.abs(hp).max()), prewitt_ort=float(np.abs(hp).mean()),
                                           sobel_max=float(np.abs(hs).max()), sobel_ort=float(np.abs(hs).mean()))
    print(f"{lam:6d} | {np.abs(hp).max():16.2f}° {np.abs(hp).mean():9.2f}° | {np.abs(hs).max():14.2f}° {np.abs(hs).mean():9.2f}°")

# kenarı yumuşatılmış disk
SS, N, R0 = 8, 200, 60.0
yy, xx = (np.mgrid[0:N * SS, 0:N * SS] + 0.5) / SS
buyuk = (((xx - N / 2) ** 2 + (yy - N / 2) ** 2) <= R0 ** 2).astype(np.float32) * 150 + 50
disk = cv2.resize(buyuk, (N, N), interpolation=cv2.INTER_AREA)            # alan ortalaması = kenar yumuşatma
disk = cv2.GaussianBlur(disk, (5, 5), 1.0)
cy, cx = np.mgrid[0:N, 0:N] + 0.5
r = np.hypot(cx - N / 2, cy - N / 2)
halka = np.abs(r - R0) <= 1.0
dogru = np.degrees(np.arctan2(N / 2 - cy, N / 2 - cx))                  # parlak disk: gradyan merkeze doğru
aci = np.degrees(np.arctan2(cy - N / 2, cx - N / 2))[halka]             # çevre üzerindeki konum açısı
disk_sonuc = {}
for ad, (kx_, ky_, kazanc) in {"Prewitt": (PX, PY, 3.0), "Sobel": (SX, SY, 4.0)}.items():
    gx = cv2.filter2D(disk, cv2.CV_32F, kx_); gy = cv2.filter2D(disk, cv2.CV_32F, ky_)
    tah = np.degrees(np.arctan2(gy, gx))
    hata = (tah - dogru + 180) % 360 - 180
    # izotropi: çevre açısını 5°'lik dilimlere ayırıp her dilimde halkadaki en büyük normalize |G|
    m = (np.hypot(gx, gy) / kazanc)[halka]
    dilim = ((aci + 180) // 5).astype(int)
    tepe = np.array([m[dilim == d].max() for d in np.unique(dilim)])
    disk_sonuc[ad] = dict(ort_hata=float(np.abs(hata[halka]).mean()), max_hata=float(np.abs(hata[halka]).max()),
                          tepe_min=float(tepe.min()), tepe_max=float(tepe.max()),
                          tepe_degisim_yuzde=float(100 * (tepe.max() - tepe.min()) / tepe.mean()))
    print(f"Disk — {ad:7s}: yön hatası ort {disk_sonuc[ad]['ort_hata']:.3f}°, max {disk_sonuc[ad]['max_hata']:.3f}° | "
          f"normalize tepe |G| {tepe.min():.2f}…{tepe.max():.2f} (yöne göre değişim %{disk_sonuc[ad]['tepe_degisim_yuzde']:.2f})")
yon_tablo["disk"] = disk_sonuc

fig, ax = plt.subplots(1, 2, figsize=(14, 4))
phis = np.arange(0, 91)
for lam, ls in zip([4, 6, 10], [":", "-", "--"]):
    ax[0].plot(phis, izgara_egriler[lam][0], "tab:blue", ls=ls, label=f"Prewitt λ={lam}")
    ax[0].plot(phis, izgara_egriler[lam][1], "tab:red", ls=ls, label=f"Sobel λ={lam}")
ax[0].axhline(0, color="k", lw=0.6); ax[0].set_xlabel("gerçek yön φ (derece)"); ax[0].set_ylabel("tahmin − gerçek (derece)")
ax[0].set_title("Sinüs ızgarasında yön hatası"); ax[0].legend(ncol=3, fontsize=8); ax[0].grid(alpha=0.3)
ax[1].imshow(disk, cmap="gray"); ax[1].contour(halka, levels=[0.5], colors="yellow", linewidths=0.6)
ax[1].set_title("Yön testi diski (sarı: ölçülen halka)"); ax[1].set_xlabel("x"); ax[1].set_ylabel("y")
goster(fig, "03_yon_dogrulugu.png")

# %% [markdown]
# ### 6.3 Gürültü duyarlılığı
#
# (a) **Düz görüntü + beyaz gürültü** (σ_n = 10, 512×512): normalize yanıtın (Sobel/4, Prewitt/3) standart sapması, yani "1 gri düzeylik basamak başına gürültü". Teori: Prewitt $\sqrt{6}/3\,\sigma_n = 0.816\,\sigma_n$, Sobel $\sqrt{12}/4\,\sigma_n = 0.866\,\sigma_n$ (Sobel'in ağırlıkları eşit olmadığı için beyaz gürültüyü biraz **daha az** ortalar). Gauss'lu durumda gürültü artık bağımsız değildir; ölçüm sayısaldır.
#
# (b) **Fotoğraf + σ_n = 15**: normalize büyüklükte E/N (§5 ile aynı tanım), Gauss'lu ve Gauss'suz.

# %%
rng2 = np.random.default_rng(7)
duz = (128 + rng2.normal(0, 10, (512, 512))).astype(np.float32)
gurultu_tablo = {}
for gauss in [False, True]:
    im = cv2.GaussianBlur(duz, (5, 5), 1.0) if gauss else duz
    sp = float((cv2.filter2D(im, cv2.CV_32F, PX) / 3)[8:-8, 8:-8].std())
    ss = float((cv2.Sobel(im, cv2.CV_32F, 1, 0) / 4)[8:-8, 8:-8].std())
    gurultu_tablo["duz_gauss_var" if gauss else "duz_gauss_yok"] = dict(prewitt=sp / 10, sobel=ss / 10)
    print(f"Düz gürültü, Gauss {'var' if gauss else 'yok'}: normalize std/σ_n → Prewitt {sp/10:.4f}, Sobel {ss/10:.4f}"
          + ("   (teori 0.8165 / 0.8660)" if not gauss else ""))

kenar_maske_n = (M / 4) >= np.percentile(M / 4, 98)
kenar_maske_n[SKY] = False
for ad, fn, kaz in [("Prewitt", prewitt_mag, 3.0), ("Sobel", sobel_mag, 4.0)]:
    for gauss in [False, True]:
        Mx = fn(noisy, gauss) / kaz
        E = float(Mx[kenar_maske_n].mean()); Nn = float(np.sqrt((Mx[SKY].astype(np.float64) ** 2).mean()))
        gurultu_tablo[f"foto_{ad}_{'gauss' if gauss else 'gausssuz'}"] = dict(E=E, N=Nn, E_N=E / Nn)
        print(f"Fotoğraf σ_n=15, {ad:7s}, Gauss {'var' if gauss else 'yok'}: E = {E:6.2f}, N = {Nn:6.2f}, E/N = {E/Nn:5.2f}")

# %% [markdown]
# ### 6.4 Hız
#
# Gx + Gy + büyüklük (Gauss hariç), 640×427 ve 3840×2160 (4K, aynı görüntü büyütülmüş) float32 girdide; 3 ısınma + 21 ölçümün medyanı. OpenCV çok iş parçacıklı çalışır (yukarıda yazdırılan sayı).

# %%
def prewitt_f2d(im):
    return cv2.magnitude(cv2.filter2D(im, cv2.CV_32F, PX), cv2.filter2D(im, cv2.CV_32F, PY))

def prewitt_sep(im):
    o, d = np.ones(3, np.float32), np.array([-1, 0, 1], np.float32)
    return cv2.magnitude(cv2.sepFilter2D(im, cv2.CV_32F, d, o), cv2.sepFilter2D(im, cv2.CV_32F, o, d))

def sobel_cv(im):
    return cv2.magnitude(cv2.Sobel(im, cv2.CV_32F, 1, 0), cv2.Sobel(im, cv2.CV_32F, 0, 1))

def sobel_f2d(im):
    return cv2.magnitude(cv2.filter2D(im, cv2.CV_32F, SX), cv2.filter2D(im, cv2.CV_32F, SY))

def sobel_numpy(im):
    return np.hypot(korelasyon(im, SX), korelasyon(im, SY))

def prewitt_numpy(im):
    return np.hypot(korelasyon(im, PX), korelasyon(im, PY))

blur4k = cv2.resize(blur, (3840, 2160), interpolation=cv2.INTER_LINEAR)
hiz_tablo = {}
print(f"{'Yöntem (Gx+Gy+|G|)':30s} {'640×427 ms':>11s} {'3840×2160 ms':>13s}")
for ad, fn in [("Prewitt — cv2.filter2D", prewitt_f2d), ("Prewitt — cv2.sepFilter2D", prewitt_sep),
               ("Sobel — cv2.Sobel", sobel_cv), ("Sobel — cv2.filter2D", sobel_f2d),
               ("Prewitt — elle NumPy", prewitt_numpy), ("Sobel — elle NumPy", sobel_numpy)]:
    kucuk = sure_olc(fn, blur, tekrar=21)
    buyuk_t = sure_olc(fn, blur4k, tekrar=5 if "NumPy" in ad else 21, isinma=1 if "NumPy" in ad else 3)
    hiz_tablo[ad] = dict(ms_640=kucuk, ms_4k=buyuk_t)
    print(f"{ad:30s} {kucuk:11.3f} {buyuk_t:13.2f}")

# %% [markdown]
# ### 6.5 Sonuçların benzerliği
#
# Aynı Gauss'lu fotoğrafta normalize büyüklükler (Sobel/4, Prewitt/3) karşılaştırılır: Pearson korelasyonu, ortalama mutlak fark, en güçlü %10 kenar piksellerinin örtüşmesi (IoU). Fark haritası farkların nerede toplandığını gösterir.

# %%
Mp = prewitt_mag(gray_f, True) / 3
Ms = M / 4
rho = float(np.corrcoef(Mp.ravel(), Ms.ravel())[0, 1])
mad = float(np.abs(Mp - Ms).mean())
tp, ts = Mp >= np.percentile(Mp, 90), Ms >= np.percentile(Ms, 90)
iou = float((tp & ts).sum() / (tp | ts).sum())
D = Ms - Mp
print(f"Pearson ρ = {rho:.4f} | ort |Sobel/4 − Prewitt/3| = {mad:.3f} gri düzey (ort. normalize |G| = {Ms.mean():.2f}) | "
      f"en güçlü %10 IoU = {iou:.3f}")
print(f"Fark Sobel/4 − Prewitt/3: min {D.min():.1f}, max {D.max():.1f}; |fark| > 5 olan piksel oranı %{100*(np.abs(D) > 5).mean():.2f}")
# aynı ölçüm Gauss'suz (ham gri) görüntüde: ince ayrıntılar korunduğu için farkın büyümesi beklenir
Mp0, Ms0 = prewitt_mag(gray_f, False) / 3, sobel_mag(gray_f, False) / 4
rho0 = float(np.corrcoef(Mp0.ravel(), Ms0.ravel())[0, 1])
mad0 = float(np.abs(Mp0 - Ms0).mean())
iou0 = float(((Mp0 >= np.percentile(Mp0, 90)) & (Ms0 >= np.percentile(Ms0, 90))).sum()
             / ((Mp0 >= np.percentile(Mp0, 90)) | (Ms0 >= np.percentile(Ms0, 90))).sum())
print(f"Gauss'suz görüntüde: Pearson ρ = {rho0:.4f} | ort |fark| = {mad0:.3f} (ort. normalize |G| = {Ms0.mean():.2f}) | IoU = {iou0:.3f}")
benzerlik = dict(pearson=rho, ort_mutlak_fark=mad, ort_normalize_buyukluk=float(Ms.mean()), iou_ust_yuzde10=iou,
                 gausssuz=dict(pearson=rho0, ort_mutlak_fark=mad0, ort_normalize_buyukluk=float(Ms0.mean()), iou_ust_yuzde10=iou0))

fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
ax[0].imshow(abs_olcekle(Mp), cmap="gray"); ax[0].set_title("Prewitt |G| / 3")
ax[1].imshow(abs_olcekle(Ms), cmap="gray"); ax[1].set_title("Sobel |G| / 4")
lim = float(np.percentile(np.abs(D), 99.5))
im = ax[2].imshow(D, cmap="seismic", vmin=-lim, vmax=lim); ax[2].set_title("Sobel/4 − Prewitt/3 (kırmızı: Sobel daha güçlü)")
fig.colorbar(im, ax=ax[2], fraction=0.035)
for a in ax:
    a.set_xlabel("x (piksel)"); a.set_ylabel("y (piksel)")
goster(fig, "03_sobel_vs_prewitt_fark.png")

json.dump({"gauss_etkisi_sobel": {k: dict(E=v[0], N=v[1], E_N=v[2]) for k, v in gauss_tablo.items()},
           "agirlik_frekans": agirlik_tablo, "yon": yon_tablo, "gurultu": gurultu_tablo,
           "hiz_ms": hiz_tablo, "benzerlik": benzerlik, "opencv_threads": cv2.getNumThreads()},
          open(OUT / "03_sobel_vs_prewitt.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("Ölçümler results/03_sobel_vs_prewitt.json dosyasına yazıldı.")

# %% [markdown]
# ## 7. Yorum
#
# * **Doğrulama (Madde 3):** `cv2.Sobel` ile `cv2.filter2D(S_x)`, elle NumPy kaydır-topla, elle ayrılabilir `[1 2 1]ᵀ·[-1 0 1]` ve transpoz yolu arasındaki en büyük fark 1.4·10⁻⁴ (ortalama ≤ 1.1·10⁻⁵): yalnızca float32 yuvarlaması. `cv2.getDerivKernels` çekirdeği tam olarak $S_x$'tir. Büyüklükte elle `hypot` ↔ `cv2.magnitude` farkı ≤ 9.9·10⁻⁵, yönde `arctan2` ↔ `cv2.phase` farkı ≤ 0.01°. Basamak testi beklendiği gibi: dikey 10→50 kenarı Sobel'de **160**, Prewitt'te **120**; yatay kenarda Gx = **0**; 45° kenarda Gx = Gy.
# * **Fotoğrafta:** Gx −351.6…333.3, Gy −365.2…332.1 aralığında (işaretli; `CV_32F` şart). |Gx| roket gövdesi ve kule direklerini, |Gy| platformu ve kafesin yatay çubuklarını, büyüklük ise tümünü gösterir; yön haritasında kafesin çapraz çubukları farklı renklerle ayrılır.
# * **Gauss'un etkisi:** σ_n = 15 gürültüde Sobel büyüklüğünün E/N değeri Gauss'suz **4.09**, Gauss'lu **7.45** (≈1.8 kat); gökyüzü gürültüsü 74.65 → 24.71'e (≈3 kat) inerken kenar gücü 305.5 → 184.0'a (%60) iner.
# * **Sobel ve Prewitt (ödevin 4. maddesi, ayrıntısı `SOBEL_VS_PREWITT.md`):** (1) *Ağırlık:* Sobel'in `[1 2 1]/4` yumuşatması Nyquist'te (2 px periyot) **0**, Prewitt'in `[1 1 1]/3` yumuşatması **−0.33** (en ince deseni işareti ters çevirerek geçirir). (2) *Yön doğruluğu:* sinüs ızgarasında max yön hatası λ = 4 / 6 / 10 px için Prewitt 7.64° / 2.91° / 0.98°, Sobel 3.24° / 1.36° / 0.48° — Sobel her dalga boyunda ≈2.2–2.4 kat daha doğru; yumuşak kenarlı diskte ortalama hata Prewitt 0.98°, Sobel 0.51°, büyüklüğün yöne göre değişimi %3.82'ye karşı %2.10 (Sobel daha izotrop). (3) *Gürültü:* beyaz gürültüde basamak başına normalize std Prewitt 0.815, Sobel 0.864 (teori 0.816 / 0.866) — ideal basamak için Prewitt ≈%6 daha az gürültülü; fotoğrafta da E/N Prewitt 4.28 / 7.61, Sobel 4.09 / 7.45 (Gauss yok / var). (4) *Hız:* iki operatör piksel başına aynı işi yapar (6 sıfır olmayan katsayı); Gx+Gy+|G| bu çalıştırmada 640×427'de 0.34–0.48 ms, 4K'da 42–78 ms ölçüldü; aynı kod önceki çalıştırmalarda 4K'da 30–45 ms verdi ve yöntemlerin sıralaması her çalıştırmada değişti. Yani farklar bu sanal makinenin oynamasından kaynaklanır, sistematik bir hız farkı yoktur. Elle NumPy ≈10–12 ms / ≈600 ms ile ≈10–30 kat yavaştır. (5) *Benzerlik:* Gauss'lu görüntüde normalize büyüklükler neredeyse aynı (ρ = 0.9997, en güçlü %10'da IoU 0.977); Gauss'suz görüntüde fark biraz daha büyük (ρ = 0.9945). Yani Gauss ön yumuşatmasından sonra iki operatör arasındaki seçim sonucu çok az değiştirir; yön hassasiyeti gereken yerde (ör. Canny'nin NMS adımı) Sobel tercih edilir.

# %% [markdown]
# # Hafta 4 — Görev 1: 3×3 Prewitt-x filtresi (Gauss ön yumuşatma ile)
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# **Görev metni (Madde 1):** `[[-1 0 1], [-1 0 1], [-1 0 1]]` 3×3 Prewitt filtresini gri tonlamalı bir görüntü üzerinde test ediniz. Filtreyi çalıştırmadan önce görüntüyü Gauss filtresi ile hafif yumuşatınız.
#
# | Madde | Bu notebook'ta nerede | Ne gösteriliyor |
# | --- | --- | --- |
# | 1 — Prewitt-x + Gauss | §1–§7 (tamamı) | gri görüntü → Gauss 5×5 σ=1 → Prewitt-x (`CV_32F`), elle NumPy ↔ `cv2.filter2D` doğrulaması, basamak testi, işaretli ve mutlak değerli gösterim, Gauss'lu/Gauss'suz gürültü kıyası, σ taraması, süre ölçümü |
#
# Aynı kod, notebook okunamazsa diye, düz Python dosyası olarak **`01_prewitt_x.py`** içinde de vardır (`python 01_prewitt_x.py` ile baştan sona çalışır, şekilleri `results/` klasörüne kaydeder).
#
# **İşlem hattı:** renkli görüntü → gri ton → Gauss 5×5, σ = 1 (hafif yumuşatma) → Prewitt-x korelasyonu (float32) → |yanıt| ölçekleme → kaydet/göster.

# %% [markdown]
# ## 1. Kurulum ve görüntünün yüklenmesi
#
# Test görüntüsü: fırlatma rampasındaki Falcon 9 roketi (640×427, kamu malı, kaynak kaydı `assets/sources.json`). Görüntüde güçlü **dikey** yapılar (roket gövdesi, kuleler) ve yatay/çapraz kule kafesleri vardır; bu yüzden yön seçici filtreleri sınamak için uygundur. Üst kısımdaki gökyüzü neredeyse düz bir bölgedir; gürültü ölçümünde bu bölge kullanılacaktır.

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
    """İşaretli yanıtı gösterim için 0..255'e taşır: |R|, ardından yüzdelik değere göre doğrusal ölçek.
    (Birkaç çok parlak ışık noktası maksimumu domine ettiği için maks. yerine 99.5. yüzdelik kullanılır.)"""
    A = np.abs(R)
    s = np.percentile(A, yuzdelik)
    return np.clip(A / s * 255.0, 0, 255).astype(np.uint8)


bgr = cv2.imread(str(IMG))
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
# Gri dönüşümü elle de kontrol edelim: Y = 0.299 R + 0.587 G + 0.114 B
gray_elle = np.rint(bgr[..., 2] * 0.299 + bgr[..., 1] * 0.587 + bgr[..., 0] * 0.114)
print("OpenCV", cv2.__version__, "| NumPy", np.__version__)
print("Renkli:", bgr.shape, bgr.dtype, "| Gri:", gray.shape, gray.dtype, "| aralık", gray.min(), "-", gray.max())
print("max |elle gri − cv2 gri| =", int(np.abs(gray_elle - gray).max()), "(yuvarlama farkı)")

SKY = (slice(60, 140), slice(350, 430))          # düz gökyüzü bölgesi (gürültü ölçümü için)
print("Gökyüzü bölgesi std =", round(float(gray[SKY].std()), 2), "(neredeyse düz)")

# %% [markdown]
# ## 2. Hafif Gauss yumuşatma
#
# Türev filtreleri yüksek frekansı, dolayısıyla gürültüyü büyütür. Bu yüzden önce **5×5, σ = 1** Gauss uygulanır. Bu "hafif" bir yumuşatmadır: gürültüyü bastıracak kadar büyük, ama 1–2 piksel genişliğindeki kule kafesini silmeyecek kadar küçük (σ'nın etkisi §5.2'de ölçülüyor).
#
# Gauss çekirdeği formülden üretilir: $g(x) = e^{-x^2/2\sigma^2}$, toplamı 1 olacak şekilde normalize edilir. 2B çekirdek ayrılabilir: $G = g\,g^T$. Elle yazılan ayrılabilir bulanıklaştırma `cv2.GaussianBlur` ile karşılaştırılır. Tüm işlemler **float32** üzerinde yapılır; ara sonuçlar 8 bite yuvarlanmaz.

# %%
def gauss_1b(boyut, sigma):
    r = boyut // 2
    x = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-x ** 2 / (2 * sigma ** 2))
    return g / g.sum()


def korelasyon(img, k):
    """Elle 2B korelasyon (NumPy). Kenar: yansıtma (np 'reflect' = OpenCV BORDER_REFLECT_101).
    Her çekirdek katsayısı için kaydırılmış görüntü katsayıyla çarpılıp toplanır."""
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


g5 = gauss_1b(5, 1.0)
G5 = np.outer(g5, g5)
np.set_printoptions(precision=4, suppress=True, linewidth=110)
print("1B Gauss (5, σ=1):", g5)
print("2B Gauss çekirdeği (g gᵀ), toplam =", round(G5.sum(), 6), "\n", G5)
print("max |g − cv2.getGaussianKernel| =", float(np.abs(g5 - cv2.getGaussianKernel(5, 1.0).ravel()).max()))

gray_f = gray.astype(np.float32)
blur = cv2.GaussianBlur(gray_f, (5, 5), 1.0, borderType=cv2.BORDER_REFLECT_101)
blur_elle = korelasyon(korelasyon(gray_f, g5[None, :]), g5[:, None])     # önce yatay, sonra dikey
d = np.abs(blur_elle - blur)
print(f"Elle ayrılabilir Gauss ↔ cv2.GaussianBlur: max fark = {d.max():.2e}, ortalama fark = {d.mean():.2e}")

# %% [markdown]
# ## 3. Prewitt-x çekirdeği ve doğrulama
#
# $$P_x = \begin{bmatrix}-1&0&1\\-1&0&1\\-1&0&1\end{bmatrix} = \begin{bmatrix}1\\1\\1\end{bmatrix}\begin{bmatrix}-1&0&1\end{bmatrix}$$
#
# * Satır yönünde `[-1 0 1]` **merkezi fark** → yaklaşık $\partial I/\partial x$ (×2).
# * Sütun yönünde `[1 1 1]` eşit ağırlıklı **ortalama** → dikey yönde hafif yumuşatma.
# * Katsayı toplamı 0 → düz bölgede yanıt 0. Yanıt **işaretlidir**: soldan sağa aydınlanan kenar +, kararan kenar −. Bu yüzden çıktı `CV_32F` (float) alınır.
# * Yatay türev aldığı için **dikey kenarları** (roket gövdesi, kule direkleri) bulur, yatay kenarlara kördür.
#
# `cv2.filter2D` çekirdeği olduğu gibi uygular (**korelasyon**). Konvolüsyon çekirdeği 180° çevirir; bu çekirdek için bu sadece işareti değiştirir. Aşağıda üç bağımsız uygulama karşılaştırılıyor: (a) `cv2.filter2D`, (b) elle NumPy kaydır-topla, (c) ayrılabilir hâli ve (d) küçük bir kırpıntıda piksel piksel çift döngü (tanımın kendisi).

# %%
PX = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32)
print("Prewitt-x:\n", PX, "| katsayı toplamı =", PX.sum())

R_cv = cv2.filter2D(blur, cv2.CV_32F, PX, borderType=cv2.BORDER_REFLECT_101)
R_np = korelasyon(blur, PX)
R_sep = korelasyon(korelasyon(blur, np.array([[-1, 0, 1]])), np.array([[1], [1], [1]]))
R_sep_cv = cv2.sepFilter2D(blur, cv2.CV_32F, np.array([-1, 0, 1], np.float32), np.ones(3, np.float32))


def dongu_korelasyon(img, k):
    """Tanımın birebir hâli: her (y, x) için 3×3 komşulukta Σ k[i,j]·I[y+i-1, x+j-1] (yalnız iç pikseller)."""
    H, W = img.shape
    out = np.zeros((H, W), np.float64)
    for y in range(1, H - 1):
        for x in range(1, W - 1):
            s = 0.0
            for i in range(3):
                for j in range(3):
                    s += k[i][j] * img[y + i - 1, x + j - 1]
            out[y, x] = s
    return out

kirp = blur[180:244, 290:354].astype(np.float64)          # roket gövdesini içeren 64×64 parça
R_dongu = dongu_korelasyon(kirp, PX.tolist())

tablo = [("elle NumPy (kaydır-topla)", R_np, R_cv),
         ("elle ayrılabilir [-1 0 1] × [1 1 1]ᵀ", R_sep, R_cv),
         ("cv2.sepFilter2D", R_sep_cv, R_cv),
         ("çift döngü (64×64 iç bölge)", R_dongu[1:-1, 1:-1], R_cv[180:244, 290:354][1:-1, 1:-1])]
print(f"\n{'Yöntem (cv2.filter2D ile kıyas)':40s} {'max |fark|':>11s} {'ort |fark|':>11s}")
for ad, a, b in tablo:
    f = np.abs(np.asarray(a, np.float64) - b)
    print(f"{ad:40s} {f.max():11.2e} {f.mean():11.2e}")

# korelasyon ↔ konvolüsyon: çevrilmiş çekirdek tam olarak −1 katını verir
R_konv = cv2.filter2D(blur, cv2.CV_32F, cv2.flip(PX, -1))
print("\nmax |filter2D(çevrilmiş Px) + filter2D(Px)| =", float(np.abs(R_konv + R_cv).max()), "→ konvolüsyon = −korelasyon")

# %% [markdown]
# ### 3.1 Basamak (step) testi
#
# 10 → 50 gri değerli yapay kenarlar: dikey kenar (soldan sağa 10→50), yatay kenar ve 45° çapraz kenar. Beklenen: dikey kenarda yanıt $3 \times (50-10) = 120$ (üç satırın her biri +40 katkı), yatay kenarda **0**, kenardan uzakta 0.

# %%
dikey = np.full((7, 8), 10, np.float32); dikey[:, 4:] = 50
yatay = np.full((7, 8), 10, np.float32); yatay[4:, :] = 50
yy, xx = np.mgrid[0:7, 0:8]
capraz = np.where(xx - yy > 0, 50, 10).astype(np.float32)
for ad, im in [("dikey kenar", dikey), ("yatay kenar", yatay), ("45° çapraz kenar", capraz)]:
    r = cv2.filter2D(im, cv2.CV_32F, PX, borderType=cv2.BORDER_REPLICATE)
    print(f"{ad:17s} orta satır yanıtı: {r[3].astype(int)}  | iç bölgede max |yanıt| = {np.abs(r[1:-1, 1:-1]).max():.0f}")

# %% [markdown]
# Dikey kenarda yanıt kenarı oluşturan iki sütunda tam **120**, diğer yerlerde 0; yatay kenarda her yerde **0** (Prewitt-x yatay kenarı göremez); çapraz kenarda yanıt 40–80 arasında, yani kısmen görülür. Bu, çekirdeğin yön seçiciliğini doğrular.
#
# ## 4. Fotoğrafa uygulama ve gösterim
#
# Yanıt işaretlidir. İki gösterim kullanılır: (1) **işaretli** yanıt, sıfır beyaz olacak şekilde mavi–kırmızı renk haritasıyla; (2) **mutlak değer + ölçekleme** ile 0..255 gri görüntü (kenar haritası). Ayrıca `uint8` çıkış kullanılsaydı ne kaybolacağı ölçülür: `ddepth=-1` ile OpenCV negatif değerleri 0'a kırpar.

# %%
R = R_cv
R_u8 = cv2.filter2D(blur.astype(np.uint8), -1, PX)          # YANLIŞ yol: uint8 çıkış negatifleri 0 yapar
neg_oran = float((R < -10).sum() / (np.abs(R) > 10).sum())
print(f"Yanıt aralığı: {R.min():.1f} … {R.max():.1f} | |R|>10 olan piksellerin %{100*neg_oran:.1f}'i NEGATİF")
print(f"uint8 çıkışta negatif kenarlar kayboluyor: R<−10 olan piksellerde uint8 sonucun maksimumu = {int(R_u8[R < -10].max())}")

abs_u8 = abs_olcekle(R)
cv2.imwrite(str(OUT / "01_gri.png"), gray)
cv2.imwrite(str(OUT / "01_gauss_5x5_s1.png"), np.clip(np.rint(blur), 0, 255).astype(np.uint8))
cv2.imwrite(str(OUT / "01_prewitt_x_abs.png"), abs_u8)

lim = float(np.percentile(np.abs(R), 99.5))
fig, ax = plt.subplots(2, 2, figsize=(14, 9.6))
ax[0, 0].imshow(gray, cmap="gray"); ax[0, 0].set_title("1) Gri görüntü")
ax[0, 1].imshow(blur, cmap="gray"); ax[0, 1].set_title("2) Gauss 5×5, σ = 1")
im = ax[1, 0].imshow(R, cmap="seismic", vmin=-lim, vmax=lim)
ax[1, 0].set_title("3) Prewitt-x işaretli yanıt (kırmızı +, mavi −)")
fig.colorbar(im, ax=ax[1, 0], fraction=0.035, label="yanıt (gri düzey)")
ax[1, 1].imshow(abs_u8, cmap="gray"); ax[1, 1].set_title("4) |Prewitt-x|, 99.5. yüzdeliğe göre 0–255")
for a in ax.ravel():
    a.set_xlabel("x (piksel)"); a.set_ylabel("y (piksel)")
fig.suptitle("Görev 1 — Prewitt-x işlem hattı")
goster(fig, "01_prewitt_x_islem_hatti.png")

# yatay bir profil: roket gövdesini kesen satır
satir = 250
fig, ax = plt.subplots(figsize=(12, 3.6))
ax.plot(blur[satir, 280:370], label="Gauss sonrası gri değer")
ax.plot(R[satir, 280:370], label="Prewitt-x yanıtı")
ax.axhline(0, color="k", lw=0.6)
ax.set_xlabel(f"x − 280 (satır y = {satir})"); ax.set_ylabel("değer"); ax.legend()
ax.set_title("Roket gövdesini kesen profil: aydınlanan kenarda +, kararan kenarda − tepe")
goster(fig, "01_profil.png")
i_max, i_min = int(np.argmax(R[satir, 280:370])), int(np.argmin(R[satir, 280:370]))
print(f"Profilde en büyük + tepe x={280+i_max} ({R[satir, 280+i_max]:.1f}), en büyük − tepe x={280+i_min} ({R[satir, 280+i_min]:.1f})")

# %% [markdown]
# ## 5. Gauss ön yumuşatmanın etkisi
#
# ### 5.1 Gauss'lu ve Gauss'suz, temiz ve gürültülü görüntü
#
# Görüntüye σ = 15 Gauss gürültüsü (sabit tohum) eklenir ve dört durum kıyaslanır. Ölçütler:
#
# * **E (kenar gücü):** temiz+Gauss'lu görüntüde |Prewitt-x| değeri en yüksek %2 olan sabit piksel kümesinde ortalama |yanıt|;
# * **N (gürültü):** düz gökyüzü bölgesinde yanıtın standart sapması;
# * **E/N:** kenar/gürültü oranı — büyük olan daha iyi.

# %%
rng = np.random.default_rng(4)
noisy = gray_f + rng.normal(0, 15, gray_f.shape).astype(np.float32)   # kırpmadan, saf Gauss gürültüsü
kenar_maske = np.abs(R) >= np.percentile(np.abs(R), 98)
kenar_maske[SKY] = False


def olc(Rx):
    E = float(np.abs(Rx[kenar_maske]).mean()); N = float(Rx[SKY].std())
    return E, N, E / N

durumlar = {
    "temiz, Gauss yok": cv2.filter2D(gray_f, cv2.CV_32F, PX),
    "temiz, Gauss 5×5 σ=1": R,
    "gürültülü, Gauss yok": cv2.filter2D(noisy, cv2.CV_32F, PX),
    "gürültülü, Gauss 5×5 σ=1": cv2.filter2D(cv2.GaussianBlur(noisy, (5, 5), 1.0), cv2.CV_32F, PX),
}
sonuc = {}
print(f"{'Durum':28s} {'E (kenar)':>10s} {'N (gürültü)':>12s} {'E/N':>7s}")
for ad, Rx in durumlar.items():
    E, N, en = olc(Rx); sonuc[ad] = (E, N, en)
    print(f"{ad:28s} {E:10.2f} {N:12.2f} {en:7.2f}")

fig, ax = plt.subplots(2, 2, figsize=(14, 9.4))
for a, (ad, Rx) in zip(ax.ravel(), durumlar.items()):
    a.imshow(abs_olcekle(Rx), cmap="gray")
    a.set_title(f"|Prewitt-x| — {ad} (E/N = {sonuc[ad][2]:.1f})")
    a.set_xlabel("x"); a.set_ylabel("y")
fig.suptitle("Gauss ön yumuşatmanın etkisi (σ=15 gürültü)")
goster(fig, "01_gauss_etkisi_gurultu.png")

# %% [markdown]
# ### 5.2 "Hafif" yumuşatma ne kadar olmalı? σ taraması
#
# Çekirdek boyutu $2\lceil 2\sigma\rceil+1$ (σ = 1 → 5×5). Her σ için gürültülü görüntüde E/N ve temiz görüntüde **kenar korunma oranı** (E(σ) / E(σ = 0)) ölçülür. İnce kule kafesinin korunması için ayrıca 2 piksel genişliğindeki çubukların bulunduğu sol kule bölgesindeki ortalama |yanıt| da raporlanır.

# %%
KULE = (slice(20, 300), slice(10, 90))                    # sol kule kafesi
satirlar = []
for s in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]:
    if s == 0:
        b_t, b_n = gray_f, noisy
    else:
        kb = 2 * int(np.ceil(2 * s)) + 1
        b_t = cv2.GaussianBlur(gray_f, (kb, kb), s); b_n = cv2.GaussianBlur(noisy, (kb, kb), s)
    Rt, Rn = cv2.filter2D(b_t, cv2.CV_32F, PX), cv2.filter2D(b_n, cv2.CV_32F, PX)
    satirlar.append((s, olc(Rt)[0], olc(Rn)[2], float(np.abs(Rt[KULE]).mean())))
E0, K0 = satirlar[0][1], satirlar[0][3]
print(f"{'σ':>4s} {'E temiz':>8s} {'korunan kenar':>14s} {'E/N gürültülü':>14s} {'kule |R| korunma':>17s}")
for s, Et, en, K in satirlar:
    print(f"{s:4.1f} {Et:8.2f} {100*Et/E0:13.1f}% {en:14.2f} {100*K/K0:16.1f}%")

fig, ax1 = plt.subplots(figsize=(8, 4))
ss = [r[0] for r in satirlar]
ax1.plot(ss, [r[2] for r in satirlar], "o-", label="E/N (gürültülü)")
ax1.set_xlabel("Gauss σ"); ax1.set_ylabel("E/N")
ax2 = ax1.twinx()
ax2.plot(ss, [100 * r[3] / K0 for r in satirlar], "s--", color="tab:red", label="kule kafesi |R| korunma (%)")
ax2.set_ylabel("korunma (%)")
ax1.axvline(1.0, color="gray", ls=":")
fig.legend(loc="lower center", ncol=2); ax1.set_title("σ arttıkça gürültü azalır ama ince yapılar zayıflar")
goster(fig, "01_sigma_taramasi.png")

# %% [markdown]
# ## 6. Süre ölçümü
#
# Aynı Gauss'lu float32 girdide, 3 ısınma turundan sonra 31 ölçümün medyanı.

# %%
sureler = {
    "cv2.filter2D (3×3 Prewitt-x)": sure_olc(cv2.filter2D, blur, cv2.CV_32F, PX),
    "cv2.sepFilter2D (ayrılabilir)": sure_olc(cv2.sepFilter2D, blur, cv2.CV_32F, np.array([-1, 0, 1], np.float32), np.ones(3, np.float32)),
    "elle NumPy kaydır-topla": sure_olc(korelasyon, blur, PX, tekrar=11),
    "cv2.GaussianBlur 5×5 (ön işlem)": sure_olc(cv2.GaussianBlur, gray_f, (5, 5), 1.0),
}
print(f"{'İşlem':34s} {'medyan ms':>10s}")
for k, v in sureler.items():
    print(f"{k:34s} {v:10.3f}")
json.dump({"gauss_etkisi": {k: dict(E=round(v[0], 3), N=round(v[1], 3), E_N=round(v[2], 3)) for k, v in sonuc.items()},
           "sigma_taramasi": [dict(sigma=s, E_temiz=round(e, 3), E_N=round(en, 3), kule=round(k, 3)) for s, e, en, k in satirlar],
           "sure_ms": {k: round(v, 4) for k, v in sureler.items()}},
          open(OUT / "01_olcumler.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# %% [markdown]
# ## 7. Yorum
#
# * **Doğruluk:** Elle yazılan NumPy korelasyonu, ayrılabilir uygulama, `cv2.sepFilter2D` ve piksel piksel çift döngü `cv2.filter2D` ile aynı sonucu verir (max fark 2–3.5·10⁻⁵, yalnızca float32 yuvarlaması; ortalama fark ~10⁻⁷). Basamak testinde dikey 10→50 kenarı tam **120**, yatay kenar **0**, 45° kenar en fazla **80** verdi: Prewitt-x yalnızca yatay yöndeki parlaklık değişimini, yani **dikey kenarları** ölçer; çapraz kenarları kısmen görür, yatay kenarlara kördür.
# * **İşaret ve gösterim:** Yanıt −256.9 … +248.0 aralığındadır ve |R| > 10 olan piksellerin **%51.3**'ü negatiftir. `uint8` çıkış kullanılsaydı bu kenarların tamamı 0'a kırpılacaktı (ölçülen maksimum 0). Bu yüzden hesap `CV_32F` ile yapılıp gösterim için mutlak değer alınarak ölçeklendi. Roket gövdesini kesen profilde aydınlanan sol kenar **+209.1** (x = 314), kararan sağ kenar **−93.5** (x = 335) tepe verdi.
# * **Gauss'un etkisi:** σ = 15 gürültülü görüntüde E/N Gauss'suz **5.06**, Gauss'lu **9.39** (≈1.9 kat iyileşme); temiz görüntüde 105.1 → 148.4. Yumuşatma kenar gücünü de düşürür (E 189.2 → 119.8, %63.3 korunur) ama gürültüyü çok daha fazla düşürür (N 37.48 → 12.73, ≈2.9 kat). Görsel olarak Gauss'suz gürültülü haritada gökyüzü kumlu bir dokuyla dolarken Gauss'lu haritada kule ve roket kenarları belirgin kalır.
# * **"Hafif" seçimi:** σ taramasında E/N σ = 0.5'te 6.07, σ = 1'de 9.39, σ = 2'de 14.57'dir; ama ince kule kafesindeki yanıt σ = 1'de %53.5'e, σ = 2'de %31.2'ye düşer. σ = 1 (5×5), gürültüyü belirgin biçimde bastırırken 1–2 piksellik kafes çubuklarını hâlâ görünür bırakan "hafif" bir yumuşatmadır; σ ≥ 2 artık kafesi silmeye başlar.
# * **Süre:** 640×427 float32 görüntüde `cv2.filter2D` 0.185 ms, `cv2.sepFilter2D` 0.172 ms, aynı sonucu veren elle NumPy uygulaması 3.52 ms (≈19 kat yavaş); ön işlem Gauss 0.256 ms. (Bu sanal makinede süreler çalıştırmadan çalıştırmaya %30–50 oynayabilir; sıralama ve büyüklük mertebesi değişmez.)

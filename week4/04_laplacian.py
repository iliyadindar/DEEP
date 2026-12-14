# %% [markdown]
# # Hafta 4 — Görev 5: 3×3 Laplacian ile kenar tespiti ve Sobel/Prewitt ile karşılaştırma
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# **Ödev metninin 5. maddesi (değerlendirmede Madde 4):** 3×3 boyutunda Laplacian çekirdeği ile kenarların tespitini yapınız. Filtreleri çalıştırmadan önce görüntüyü Gauss filtresi ile hafif yumuşatınız. Sonuçlarını Sobel ve Prewitt ile kıyaslayan bir karşılaştırma dokümanı hazırlayınız.
#
# | Değerlendirme maddesi | Bu notebook'ta nerede | Ne gösteriliyor |
# | --- | --- | --- |
# | 4 — Laplacian 4/8 komşu | §2–§3 | iki çekirdek, `cv2.Laplacian` / `cv2.filter2D` / elle NumPy doğrulaması, basamak ve rampa testi |
# | 4 — işaretli sonuç + eşikli sıfır geçişi | §4 | Gauss 5×5 σ=1 → Laplacian (`CV_32F`, işaretli gösterim), eşiksiz ve eşikli sıfır geçişi kenar haritaları |
# | 4 — karşılaştırma belgesi (ölçümlü) | §5 (5.1 yön bağımsızlığı, 5.2 gürültü, 5.3 çift kenar, 5.4 kenar kalınlığı ve doğruluk, 5.5 hız) | **`LAPLACIAN_VS_SOBEL_PREWITT.md`** belgesindeki tüm tablolar bu bölümün çıktılarıdır (`results/04_laplacian_olcumler.json`) |
#
# Aynı kod düz Python olarak **`04_laplacian.py`** dosyasında da vardır (`python 04_laplacian.py`).

# %% [markdown]
# ## 1. Kurulum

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
    A = np.abs(R)
    return np.clip(A / np.percentile(A, yuzdelik) * 255.0, 0, 255).astype(np.uint8)


def korelasyon(img, k):
    """Elle 2B korelasyon (NumPy kaydır-topla), kenar: BORDER_REFLECT_101."""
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
print("OpenCV", cv2.__version__, "| NumPy", np.__version__, "| görüntü", gray.shape)

# %% [markdown]
# ## 2. Laplacian çekirdekleri
#
# Laplacian ikinci türevlerin toplamıdır: $\nabla^2 I = \partial^2 I/\partial x^2 + \partial^2 I/\partial y^2$. Ayrık ikinci türev `[1 −2 1]` olduğundan:
#
# $$L_4 = \begin{bmatrix}0&1&0\\1&-4&1\\0&1&0\end{bmatrix} = D_{xx} + D_{yy},\qquad L_8 = \begin{bmatrix}1&1&1\\1&-8&1\\1&1&1\end{bmatrix} = L_4 + L_{4,\text{çapraz}}$$
#
# * **4-komşu** ($L_4$) yalnızca yatay ve dikey ikinci türevi toplar; **8-komşu** ($L_8$) çapraz yöndeki ikinci türevleri de ekler, bu yüzden 45°'lik yönlere daha az duyarsızdır (daha izotrop).
# * Katsayı toplamı 0 → düz bölgede **ve doğrusal rampada** yanıt 0 (ikinci türev). Kenarda yanıt koyu tarafta +, açık tarafta − olur; kenarın tam yeri **sıfır geçişidir**.
# * Tek bir çekirdek her yöndeki kenarı yakalar (Sobel/Prewitt'te iki çekirdek + büyüklük gerekir), ama **yön bilgisi vermez**.
# * `cv2.Laplacian(ksize=1)` tam olarak $L_4$'ü uygular. `ksize=3` ise $L_8$ **değildir**: `[[2,0,2],[0,−8,0],[2,0,2]]` çekirdeğini kullanır (aşağıda gösteriliyor).

# %%
L4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
L8 = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], np.float32)
L4_capraz = np.array([[1, 0, 1], [0, -4, 0], [1, 0, 1]], np.float32)
d2 = np.array([1, -2, 1], np.float32)
print("L4 =\n", L4, "\nL8 =\n", L8, "\nL8 == L4 + L4_çapraz:", bool(np.array_equal(L8, L4 + L4_capraz)))

# cv2.Laplacian(ksize=3) çekirdeğini birim dürtüye uygulayarak ortaya çıkar
durtu = np.zeros((5, 5), np.float32); durtu[2, 2] = 1
print("cv2.Laplacian(ksize=3) çekirdeği:\n", cv2.Laplacian(durtu, cv2.CV_32F, ksize=3)[1:4, 1:4])

kontroller = {
    "L4: cv2.filter2D ↔ cv2.Laplacian(ksize=1)": (cv2.filter2D(blur, cv2.CV_32F, L4), cv2.Laplacian(blur, cv2.CV_32F, ksize=1)),
    "L4: elle NumPy ↔ cv2.Laplacian(ksize=1)": (korelasyon(blur, L4), cv2.Laplacian(blur, cv2.CV_32F, ksize=1)),
    "L4: D_xx + D_yy (sepFilter2D) ↔ Laplacian": (cv2.sepFilter2D(blur, cv2.CV_32F, d2, np.array([0, 1, 0], np.float32))
                                                + cv2.sepFilter2D(blur, cv2.CV_32F, np.array([0, 1, 0], np.float32), d2),
                                                cv2.Laplacian(blur, cv2.CV_32F, ksize=1)),
    "L8: elle NumPy ↔ cv2.filter2D": (korelasyon(blur, L8), cv2.filter2D(blur, cv2.CV_32F, L8)),
    "L8: L4 + L4_çapraz ↔ cv2.filter2D(L8)": (cv2.filter2D(blur, cv2.CV_32F, L4) + cv2.filter2D(blur, cv2.CV_32F, L4_capraz),
                                             cv2.filter2D(blur, cv2.CV_32F, L8)),
}
print(f"\n{'Kontrol':46s} {'max |fark|':>11s} {'ort |fark|':>11s}")
for ad, (a, b) in kontroller.items():
    mx, mn = fark(a, b)
    print(f"{ad:46s} {mx:11.2e} {mn:11.2e}")

# %% [markdown]
# ## 3. Basamak ve rampa testi
#
# 10 → 50 dikey basamak: $L_4$ koyu taraftaki pikselde $+40$, açık taraftaki pikselde $-40$; $L_8$'de $\pm120$. Aynı yükseklikte ama 8 piksele yayılmış **doğrusal rampa**da Laplacian yalnızca rampanın başında ve sonunda (eğimin değiştiği yerde) yanıt verir, Sobel ise rampa boyunca sabit yanıt verir.

# %%
basamak = np.full((5, 14), 10, np.float32); basamak[:, 7:] = 50
rampa = np.tile(np.clip(10 + 5 * (np.arange(14) - 3), 10, 50), (5, 1)).astype(np.float32)
SX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
for ad, im in [("basamak", basamak), ("rampa", rampa)]:
    print(f"{ad:8s} giriş  : {im[2].astype(int)}")
    for kad, k in [("L4", L4), ("L8", L8), ("Sobel-x", SX)]:
        print(f"{'':8s} {kad:7s}: {cv2.filter2D(im, cv2.CV_32F, k, borderType=cv2.BORDER_REPLICATE)[2].astype(int)}")

# %% [markdown]
# Basamakta $L_4$: `… 0 +40 −40 0 …`, $L_8$: `… 0 +120 −120 0 …` — kenar, + ile − arasındaki **sıfır geçişindedir**, Sobel ise aynı yerde iki piksellik tek bir tepe (160) verir. Rampada Laplacian yalnızca iki "köşede" ±5 (L8'de ±15) verir, eğimin ortasında 0'dır; Sobel rampa boyunca 40 verir.
#
# ## 4. Fotoğrafa uygulama: işaretli sonuç ve sıfır geçişleri
#
# Gauss 5×5 σ=1'den sonra $L_4$ ve $L_8$ uygulanır. İşaretli sonuç mavi–kırmızı haritayla gösterilir (0 = beyaz). Kenar haritası için **sıfır geçişi** aranır: bir pikselin sağ, alt veya iki çapraz komşusundan biriyle işareti farklıysa ve iki değerin farkı $|a-b| > T$ ise sıfıra daha yakın olan piksel kenar sayılır (kenar 1 piksel incelikte kalır). Eşik $T$ olmadan düz bölgelerdeki küçük dalgalanmalar da kenar sayılır; $T$, her yanıtın $|L|$ dağılımının 95. yüzdeliği olarak seçilir (çekirdek kazancından bağımsız).

# %%
YONLER = [((slice(None), slice(None, -1)), (slice(None), slice(1, None))),        # sağ komşu
          ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),        # alt komşu
          ((slice(None, -1), slice(None, -1)), (slice(1, None), slice(1, None))), # sağ-alt çapraz
          ((slice(None, -1), slice(1, None)), (slice(1, None), slice(None, -1)))] # sol-alt çapraz


def sifir_gecisi(L, T):
    """İşaret değişimi + |a−b| > T; sıfıra yakın olan piksel işaretlenir."""
    e = np.zeros(L.shape, bool)
    for ia, ib in YONLER:
        a, b = L[ia], L[ib]
        c = (a * b < 0) & (np.abs(a - b) > T)
        yakin_a = np.abs(a) <= np.abs(b)
        e[ia] |= c & yakin_a
        e[ib] |= c & ~yakin_a
    return e


Lap4 = cv2.Laplacian(blur, cv2.CV_32F, ksize=1)
Lap8 = cv2.filter2D(blur, cv2.CV_32F, L8)
T4, T8 = float(np.percentile(np.abs(Lap4), 95)), float(np.percentile(np.abs(Lap8), 95))
zc4, zc8 = sifir_gecisi(Lap4, T4), sifir_gecisi(Lap8, T8)
zc4_esiksiz = sifir_gecisi(Lap4, 0.0)
print(f"L4 aralığı {Lap4.min():.1f} … {Lap4.max():.1f} | L8 aralığı {Lap8.min():.1f} … {Lap8.max():.1f}")
print(f"Eşiksiz sıfır geçişi (L4): piksellerin %{100*zc4_esiksiz.mean():.1f}'i, gökyüzü bölgesinin %{100*zc4_esiksiz[SKY].mean():.1f}'i")
print(f"Eşikli (T4 = {T4:.2f}): piksellerin %{100*zc4.mean():.2f}'i, gökyüzünde %{100*zc4[SKY].mean():.2f}")
print(f"Eşikli L8 (T8 = {T8:.2f}): piksellerin %{100*zc8.mean():.2f}'i, gökyüzünde %{100*zc8[SKY].mean():.2f}")
cv2.imwrite(str(OUT / "04_laplacian4_abs.png"), abs_olcekle(Lap4))
cv2.imwrite(str(OUT / "04_laplacian4_sifir_gecisi.png"), (zc4 * 255).astype(np.uint8))
cv2.imwrite(str(OUT / "04_laplacian8_sifir_gecisi.png"), (zc8 * 255).astype(np.uint8))

fig, ax = plt.subplots(2, 3, figsize=(18, 9.4))
for a, R, ad in [(ax[0, 0], Lap4, "L4 işaretli (kırmızı +, mavi −)"), (ax[0, 1], Lap8, "L8 işaretli")]:
    lim = float(np.percentile(np.abs(R), 99.5))
    im = a.imshow(R, cmap="seismic", vmin=-lim, vmax=lim); a.set_title(ad); fig.colorbar(im, ax=a, fraction=0.035)
ax[0, 2].imshow(abs_olcekle(Lap4), cmap="gray"); ax[0, 2].set_title("|L4|, 0–255 ölçekli")
ax[1, 0].imshow(zc4_esiksiz, cmap="gray"); ax[1, 0].set_title("L4 sıfır geçişleri — eşik yok")
ax[1, 1].imshow(zc4, cmap="gray"); ax[1, 1].set_title(f"L4 sıfır geçişleri — T = {T4:.1f}")
ax[1, 2].imshow(zc8, cmap="gray"); ax[1, 2].set_title(f"L8 sıfır geçişleri — T = {T8:.1f}")
for a in ax.ravel():
    a.set_xlabel("x (piksel)"); a.set_ylabel("y (piksel)")
fig.suptitle("Gauss 5×5 σ=1 + 3×3 Laplacian")
goster(fig, "04_laplacian_islem_hatti.png")

# %% [markdown]
# ## 5. Karşılaştırma ölçümleri (Laplacian ↔ Sobel ↔ Prewitt)
#
# Adil kıyas için her operatör **ideal basamak kazancına** bölünür: 1 gri düzeylik basamağa Prewitt-x 3, Sobel-x 4, $L_4$ 1, $L_8$ 3 yanıt verir. Büyüklükler (Prewitt |G|/3, Sobel |G|/4) ve Laplacian'lar (|L4|/1, |L8|/3) bu ölçekte karşılaştırılır.
#
# ### 5.1 Yön bağımsızlığı
#
# Kenarı yumuşatılmış disk (8× süper örnekleme, yarıçap 60 px, Gauss σ=1) çevresi boyunca, her 5°'lik dilimde halkadaki en büyük normalize yanıt ölçülür. Değişim = (max − min) / ortalama; 0 ideal (yönden bağımsız).

# %%
PX = np.array([[-1, 0, 1]] * 3, np.float32); PY = PX.T.copy(); SY = SX.T.copy()
SS, N, R0 = 8, 200, 60.0
yy, xx = (np.mgrid[0:N * SS, 0:N * SS] + 0.5) / SS
disk = cv2.resize((((xx - N / 2) ** 2 + (yy - N / 2) ** 2) <= R0 ** 2).astype(np.float32) * 150 + 50, (N, N),
                  interpolation=cv2.INTER_AREA)
disk = cv2.GaussianBlur(disk, (5, 5), 1.0)
cy, cx = np.mgrid[0:N, 0:N] + 0.5
halka = np.abs(np.hypot(cx - N / 2, cy - N / 2) - R0) <= 2.0
dilim = ((np.degrees(np.arctan2(cy - N / 2, cx - N / 2))[halka] + 180) // 5).astype(int)
yanitlar = {
    "Prewitt-x (tek yön)": np.abs(cv2.filter2D(disk, cv2.CV_32F, PX)) / 3,
    "Sobel-x (tek yön)": np.abs(cv2.filter2D(disk, cv2.CV_32F, SX)) / 4,
    "Prewitt |G| (iki çekirdek)": cv2.magnitude(cv2.filter2D(disk, cv2.CV_32F, PX), cv2.filter2D(disk, cv2.CV_32F, PY)) / 3,
    "Sobel |G| (iki çekirdek)": cv2.magnitude(cv2.filter2D(disk, cv2.CV_32F, SX), cv2.filter2D(disk, cv2.CV_32F, SY)) / 4,
    "Laplacian L4 (tek çekirdek)": np.abs(cv2.filter2D(disk, cv2.CV_32F, L4)),
    "Laplacian L8 (tek çekirdek)": np.abs(cv2.filter2D(disk, cv2.CV_32F, L8)) / 3,
}
yon_tablo, egriler = {}, {}
print(f"{'Operatör':30s} {'min tepe':>9s} {'max tepe':>9s} {'değişim %':>10s}")
for ad, Y in yanitlar.items():
    v = Y[halka]
    tepe = np.array([v[dilim == d].max() for d in np.unique(dilim)])
    egriler[ad] = tepe
    yon_tablo[ad] = dict(min=float(tepe.min()), max=float(tepe.max()), degisim_yuzde=float(100 * (tepe.max() - tepe.min()) / tepe.mean()))
    print(f"{ad:30s} {tepe.min():9.2f} {tepe.max():9.2f} {yon_tablo[ad]['degisim_yuzde']:10.2f}")

fig, ax = plt.subplots(figsize=(10, 4))
aci = np.arange(len(egriler["Sobel |G| (iki çekirdek)"])) * 5 - 180 + 2.5
for ad, tepe in egriler.items():
    ax.plot(aci, tepe / tepe.mean(), label=ad)
ax.set_xlabel("disk çevresindeki konum (derece)"); ax.set_ylabel("tepe yanıt / ortalama")
ax.set_title("Yön bağımsızlığı: disk çevresi boyunca normalize tepe yanıt"); ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)
goster(fig, "04_yon_bagimsizligi.png")

# %% [markdown]
# ### 5.2 Gürültü duyarlılığı
#
# (a) **Düz görüntü + beyaz gürültü** (σ_n = 10): basamak kazancına bölünmüş yanıtın standart sapması / σ_n. Teori (Gauss'suz): Prewitt-x $\sqrt6/3=0.82$, Sobel-x $\sqrt{12}/4=0.87$, $L_4$ $\sqrt{20}/1=4.47$, $L_8$ $\sqrt{72}/3=2.83$. Laplacian aynı basamak yüksekliği için gürültüyü **3–5 kat daha fazla** büyütür: ikinci türev yüksek frekansı birinci türevden daha çok kuvvetlendirir.
#
# (b) **Fotoğraf + σ_n = 15**: her operatörün E/N değeri (E: kendi temiz+Gauss'lu yanıtının en güçlü %2 pikselinde ortalama |yanıt|; N: gökyüzünde RMS) ve gökyüzünde **sahte kenar oranı** (Laplacian: §4'teki eşikle sıfır geçişi; Sobel/Prewitt: büyüklük > temiz görüntünün 95. yüzdeliği).

# %%
rng = np.random.default_rng(7)
duz = (128 + rng.normal(0, 10, (512, 512))).astype(np.float32)
OPS = {"Prewitt-x": (PX, 3.0), "Sobel-x": (SX, 4.0), "Laplacian L4": (L4, 1.0), "Laplacian L8": (L8, 3.0)}
gurultu_duz = {}
print(f"{'Operatör':14s} {'Gauss yok':>10s} {'teori':>7s} {'Gauss var':>10s}")
for ad, (k, kaz) in OPS.items():
    a = float((cv2.filter2D(duz, cv2.CV_32F, k) / kaz)[8:-8, 8:-8].std()) / 10
    b = float((cv2.filter2D(cv2.GaussianBlur(duz, (5, 5), 1.0), cv2.CV_32F, k) / kaz)[8:-8, 8:-8].std()) / 10
    gurultu_duz[ad] = dict(gausssuz=a, gauss=b, teori=float(np.sqrt((k ** 2).sum()) / kaz))
    print(f"{ad:14s} {a:10.3f} {gurultu_duz[ad]['teori']:7.3f} {b:10.3f}")

rng2 = np.random.default_rng(20242013101 % 2**32)
noisy = gray_f + rng2.normal(0, 15, gray_f.shape).astype(np.float32)


def yanit(im, ad, gauss):
    if gauss:
        im = cv2.GaussianBlur(im, (5, 5), 1.0)
    if ad == "Prewitt |G|":
        return cv2.magnitude(cv2.filter2D(im, cv2.CV_32F, PX), cv2.filter2D(im, cv2.CV_32F, PY))
    if ad == "Sobel |G|":
        return cv2.magnitude(cv2.Sobel(im, cv2.CV_32F, 1, 0), cv2.Sobel(im, cv2.CV_32F, 0, 1))
    return cv2.filter2D(im, cv2.CV_32F, L4 if ad == "Laplacian L4" else L8)


foto_tablo = {}
print(f"\n{'Operatör (σ_n=15)':16s} | {'E/N Gauss yok':>13s} {'E/N Gauss var':>13s} | {'sahte kenar gökyüzü: yok':>24s} {'var':>7s}")
for ad in ["Prewitt |G|", "Sobel |G|", "Laplacian L4", "Laplacian L8"]:
    temiz = np.abs(yanit(gray_f, ad, True))
    maske = temiz >= np.percentile(temiz, 98); maske[SKY] = False
    T = float(np.percentile(temiz, 95))
    satir = {}
    for gauss in [False, True]:
        Rn = yanit(noisy, ad, gauss)
        E = float(np.abs(Rn[maske]).mean()); Nn = float(np.sqrt((Rn[SKY].astype(np.float64) ** 2).mean()))
        kenar = sifir_gecisi(Rn, T) if ad.startswith("Laplacian") else (Rn > T)
        satir["gauss" if gauss else "gausssuz"] = dict(E_N=E / Nn, sahte_kenar_yuzde=float(100 * kenar[SKY].mean()))
    foto_tablo[ad] = satir
    print(f"{ad:16s} | {satir['gausssuz']['E_N']:13.2f} {satir['gauss']['E_N']:13.2f} | "
          f"{satir['gausssuz']['sahte_kenar_yuzde']:23.2f}% {satir['gauss']['sahte_kenar_yuzde']:6.2f}%")

# %% [markdown]
# ### 5.3 Çift kenar
#
# Laplacian kenarın iki yanında zıt işaretli **iki** tepe üretir; |L| eşiklenirse her kenar iki paralel çizgi olarak görünür. Bunu sayısal olarak göstermek için roket gövdesini kesen satırda (y = 250) ve yumuşak bir yapay basamakta |yanıt|'ın yerel maksimumları sayılır (maksimumun %30'undan büyük olanlar).

# %%
def tepe_say(p, oran=0.3):
    p = np.abs(p); esik = oran * p.max()
    return int(((p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]) & (p[1:-1] > esik)).sum())

yapay = np.full((9, 40), 50, np.float32); yapay[:, 20:] = 150
yapay = cv2.GaussianBlur(yapay, (5, 5), 1.0)
SATIR, X0, X1 = 250, 295, 350
cift_tablo = {}
print(f"{'Operatör':14s} {'yapay basamak: tepe':>20s} {'roket satırı: tepe':>19s}")
for ad, k in [("Prewitt-x", PX), ("Sobel-x", SX), ("Laplacian L4", L4), ("Laplacian L8", L8)]:
    a = tepe_say(cv2.filter2D(yapay, cv2.CV_32F, k, borderType=cv2.BORDER_REPLICATE)[4, 3:-3])
    b = tepe_say(cv2.filter2D(blur, cv2.CV_32F, k)[SATIR, X0:X1])
    cift_tablo[ad] = dict(yapay=a, roket=b)
    print(f"{ad:14s} {a:20d} {b:19d}")

xs = np.arange(X0, X1)
fig, ax = plt.subplots(1, 2, figsize=(16, 4.2))
ax[0].plot(xs, blur[SATIR, X0:X1], "k", label="Gauss sonrası gri")
ax[0].plot(xs, cv2.Sobel(blur, cv2.CV_32F, 1, 0)[SATIR, X0:X1] / 4, label="Sobel-x / 4")
ax[0].plot(xs, Lap4[SATIR, X0:X1] * 3, label="L4 × 3")
zc_x = xs[zc4[SATIR, X0:X1]]
ax[0].plot(zc_x, np.zeros_like(zc_x), "rv", ms=8, label="L4 sıfır geçişi (T)")
ax[0].axhline(0, color="gray", lw=0.6); ax[0].set_xlabel(f"x (satır y = {SATIR})"); ax[0].set_ylabel("değer")
ax[0].set_title("Roket gövdesini kesen profil: Sobel tek tepe, Laplacian ± çift tepe"); ax[0].legend(fontsize=8)
kesit = (slice(150, 330), slice(270, 380))
ust = np.percentile(np.abs(Lap4), 95)
gor = np.zeros(Lap4[kesit].shape + (3,), np.uint8)
gor[np.abs(Lap4[kesit]) > ust] = (200, 200, 200)
gor[zc4[kesit]] = (255, 0, 0)
ax[1].imshow(gor, extent=(270, 380, 330, 150)); ax[1].set_xlabel("x"); ax[1].set_ylabel("y")
ax[1].set_title("Yakın plan: gri = |L4| > T (çift çizgi), kırmızı = sıfır geçişi (tek çizgi)")
goster(fig, "04_cift_kenar.png")

# %% [markdown]
# ### 5.4 Kenar kalınlığı ve doğruluk (kenarları bilinen sentetik görüntü)
#
# 400×400 sentetik görüntü (dikdörtgen, daire, üçgen; gri düzeyler 60/140/200/100), kenar yumuşatması için 4× süper örneklemeyle çizilir ve σ_n = 8 gürültü eklenir. **Gerçek kenar**: etiketi komşusundan farklı olan pikseller (1 piksel kalınlık). Her yöntem için eşik, **en yüksek F1'i** verecek şekilde taranır (her yönteme en iyi şansı vermek için). Ölçütler:
#
# * **Kalınlık** = tespit edilen piksel sayısı / gerçek kenar piksel sayısı (≈1 ideal, 1 piksellik kenar);
# * **Precision / Recall / F1**, 1 piksel toleransla.

# %%
H = W = 400
SS4 = 4
etiket_b = np.zeros((H * SS4, W * SS4), np.uint8)
cv2.rectangle(etiket_b, (40 * SS4, 50 * SS4), (180 * SS4, 170 * SS4), 1, -1)
cv2.circle(etiket_b, (290 * SS4, 120 * SS4), 70 * SS4, 2, -1)
cv2.fillPoly(etiket_b, [np.array([[80, 360], [200, 220], [330, 350]], np.int32) * SS4], 3)
seviyeler = np.array([60, 140, 200, 100], np.float32)
temiz_s = cv2.resize(seviyeler[etiket_b], (W, H), interpolation=cv2.INTER_AREA)
etiket = etiket_b[SS4 // 2::SS4, SS4 // 2::SS4]
rng3 = np.random.default_rng(2026)
sentetik = (temiz_s + rng3.normal(0, 8, temiz_s.shape)).astype(np.float32)
gt = np.zeros((H, W), bool)
gt[:, :-1] |= etiket[:, :-1] != etiket[:, 1:]
gt[:-1, :] |= etiket[:-1, :] != etiket[1:, :]
k3 = np.ones((3, 3), np.uint8)
gt_tol = cv2.dilate(gt.astype(np.uint8), k3).astype(bool)


def skor(det):
    p = (det & gt_tol).sum() / max(1, det.sum())
    r = (gt & cv2.dilate(det.astype(np.uint8), k3).astype(bool)).sum() / max(1, gt.sum())
    return float(p), float(r), float(2 * p * r / max(1e-9, p + r))


s_blur = cv2.GaussianBlur(sentetik, (5, 5), 1.0)
yontemler = {
    "Prewitt |G| > T": ("esik", cv2.magnitude(cv2.filter2D(s_blur, cv2.CV_32F, PX), cv2.filter2D(s_blur, cv2.CV_32F, PY))),
    "Sobel |G| > T": ("esik", cv2.magnitude(cv2.Sobel(s_blur, cv2.CV_32F, 1, 0), cv2.Sobel(s_blur, cv2.CV_32F, 0, 1))),
    "|L4| > T": ("esik", np.abs(cv2.filter2D(s_blur, cv2.CV_32F, L4))),
    "|L8| > T": ("esik", np.abs(cv2.filter2D(s_blur, cv2.CV_32F, L8))),
    "L4 sıfır geçişi (T)": ("zc", cv2.filter2D(s_blur, cv2.CV_32F, L4)),
    "L8 sıfır geçişi (T)": ("zc", cv2.filter2D(s_blur, cv2.CV_32F, L8)),
}
kalinlik_tablo, haritalar = {}, {}
print(f"{'Yöntem':22s} {'kalınlık':>9s} {'Precision':>10s} {'Recall':>8s} {'F1':>7s}")
for ad, (tur, R) in yontemler.items():
    en_iyi = None
    olcek = np.percentile(np.abs(R), 99.5)
    for T in np.linspace(0.02, 0.9, 89) * olcek:
        det = sifir_gecisi(R, T) if tur == "zc" else (R > T)
        p, r, f = skor(det)
        if en_iyi is None or f > en_iyi[2]:
            en_iyi = (p, r, f, float(T), det)
    p, r, f, T, det = en_iyi
    haritalar[ad] = det
    kalinlik_tablo[ad] = dict(kalinlik=float(det.sum() / gt.sum()), precision=p, recall=r, f1=f, T=T)
    print(f"{ad:22s} {det.sum()/gt.sum():9.2f} {p:10.3f} {r:8.3f} {f:7.3f}")

fig, ax = plt.subplots(1, 4, figsize=(20, 5))
for a, (ad, im) in zip(ax, [("Sentetik (σ_n = 8)", sentetik), ("Sobel |G| > T", haritalar["Sobel |G| > T"]),
                            ("|L4| > T (çift çizgi)", haritalar["|L4| > T"]), ("L4 sıfır geçişi", haritalar["L4 sıfır geçişi (T)"])]):
    a.imshow(im[180:300, 150:270] if im.dtype == bool else im, cmap="gray")
    a.set_title(ad + (" — yakın plan" if im.dtype == bool else "")); a.set_xlabel("x"); a.set_ylabel("y")
goster(fig, "04_kalinlik_sentetik.png")

# %% [markdown]
# ### 5.5 Süre
#
# 640×427 float32, Gauss hariç; 3 ısınma + 31 ölçümün medyanı.

# %%
sure = {
    "Laplacian L4 — cv2.Laplacian(ksize=1)": sure_olc(cv2.Laplacian, blur, cv2.CV_32F),
    "Laplacian L8 — cv2.filter2D": sure_olc(cv2.filter2D, blur, cv2.CV_32F, L8),
    "Sobel Gx+Gy+|G|": sure_olc(lambda im: cv2.magnitude(cv2.Sobel(im, cv2.CV_32F, 1, 0), cv2.Sobel(im, cv2.CV_32F, 0, 1)), blur),
    "Prewitt Gx+Gy+|G|": sure_olc(lambda im: cv2.magnitude(cv2.filter2D(im, cv2.CV_32F, PX), cv2.filter2D(im, cv2.CV_32F, PY)), blur),
    "Sıfır geçişi (NumPy, 4 yön)": sure_olc(sifir_gecisi, Lap4, T4, tekrar=11),
    "Laplacian L4 — elle NumPy": sure_olc(korelasyon, blur, L4, tekrar=11),
}
print(f"{'İşlem':40s} {'medyan ms':>10s}")
for k, v in sure.items():
    print(f"{k:40s} {v:10.3f}")

json.dump({"esik": dict(T4=T4, T8=T8), "yon_bagimsizligi": yon_tablo, "gurultu_duz": gurultu_duz,
           "gurultu_foto": foto_tablo, "cift_kenar": cift_tablo, "kalinlik_dogruluk": kalinlik_tablo,
           "sure_ms": sure}, open(OUT / "04_laplacian_olcumler.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("Ölçümler results/04_laplacian_olcumler.json dosyasına yazıldı.")

# %% [markdown]
# ## 6. Yorum
#
# * **Doğrulama:** `cv2.filter2D(L4)` ile `cv2.Laplacian(ksize=1)` birebir aynı (fark 0); elle NumPy, ayrılabilir $D_{xx}+D_{yy}$ ve $L_4 + L_{4,\text{çapraz}}$ yolları ≤ 1.4·10⁻⁴ farkla (float32 yuvarlaması) tutar. `cv2.Laplacian(ksize=3)`'ün $L_8$ olmadığı, `[[2,0,2],[0,−8,0],[2,0,2]]` kullandığı da gösterildi. Basamakta $L_4$ = +40/−40, $L_8$ = +120/−120 (sıfır geçişi tam kenarda); doğrusal rampada Laplacian yalnızca iki köşede ±5 (±15) verir, Sobel rampa boyunca 40.
# * **İşaretli sonuç ve sıfır geçişi:** Gauss'lu fotoğrafta $L_4$ −73.4…77.5, $L_8$ −210.5…218.9 aralığında; sonuç işaretli olduğu için `CV_32F` ile hesaplanıp mavi–kırmızı haritayla gösterildi. Eşiksiz sıfır geçişi piksellerin **%54.6**'sını (gökyüzünün %56.1'ini) kenar sayar — işe yaramaz. $T$ = |L|'nin 95. yüzdeliği (L4: 11.24, L8: 32.12) ile kenar oranı %6.42 / %6.06'ya iner, gökyüzünde sahte kenar kalmaz; kenarlar 1 piksel incedir.
# * **Yön bağımsızlığı:** Yumuşak kenarlı diskte tek çekirdekli $L_8$'in yanıtı yöne göre yalnızca **%4.65**, $L_4$'ünki %14.03 değişir; tek yönlü Prewitt-x/Sobel-x %140'ın üzerinde değişir (kendi yönüne dik kenarı görmez). Sobel ve Prewitt'in yönden bağımsız olması için iki çekirdek + büyüklük gerekir (%2.10 / %3.82). Yani 8-komşu Laplacian, tek çekirdekle neredeyse izotroptur; 4-komşu çapraz kenarlarda zayıflar.
# * **Gürültü:** Beyaz gürültüde, basamak kazancına göre normalize yanıtın std/σ_n değeri Prewitt-x 0.815, Sobel-x 0.864, $L_4$ **4.471**, $L_8$ 2.827 (teoriyle aynı) — Laplacian gürültüyü 3.5–5.5 kat daha çok büyütür. Gauss sonrası fark kapanır (0.282 / 0.291 / 0.340 / 0.305), ama yumuşatılmış kenarda Laplacian'ın tepe yanıtı da çok düştüğünden fotoğrafta (σ_n = 15) E/N Gauss'lu durumda bile Sobel 7.45, Prewitt 7.62'ye karşı $L_4$ 4.74, $L_8$ 5.03'tür; Gauss'suz $L_4$ yalnızca 1.52. Gökyüzündeki sahte kenar oranı Gauss'la Sobel/Prewitt'te %0'a inerken $L_4$/$L_8$ sıfır geçişlerinde %19.53 / %14.45 kalır. Laplacian için Gauss ön yumuşatma bu yüzden zorunludur.
# * **Çift kenar:** Yumuşak yapay basamakta |yanıt| Sobel/Prewitt'te **1**, Laplacian'da **2** tepe verir; roket satırında 3'e karşı 7. |L| eşiklenirse her kenar iki paralel çizgi olur (yakın plan şekli); doğru kullanım |L| yerine sıfır geçişidir.
# * **Kalınlık ve doğruluk (sentetik, en iyi eşik):** Kalınlık Sobel/Prewitt eşikli büyüklükte 3.14 / 3.17 piksel, |L| eşiklemede 2.54–2.91 (çift çizgi), sıfır geçişinde **1.09–1.15** piksel. F1: Sobel 0.903, Prewitt 0.901, L8 sıfır geçişi 0.884, L4 sıfır geçişi 0.868, |L| eşikleme ≈0.77. Sıfır geçişi en ince ve en yüksek precision'lı (0.85) kenarı verir; Sobel/Prewitt kalın oldukları için precision'ı düşük (0.82) ama recall'ı 1.00'dır.
# * **Süre:** $L_4$ (`cv2.Laplacian`) 0.186 ms, $L_8$ 0.264 ms; Sobel büyüklüğü 0.389 ms, Prewitt 0.594 ms. Laplacian tek çekirdek olduğu için en hızlısıdır (≈1.5–3 kat), ama kenar haritası için gereken sıfır geçişi aramasının NumPy ile maliyeti (4.51 ms) bu kazancı fazlasıyla aşar.

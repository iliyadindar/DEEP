# %% [markdown]
# # Hafta 4 — Görev 2: 3×3 Prewitt-y filtresi (Gauss ön yumuşatma ile)
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# **Görev metni (Madde 2):** `[[-1 -1 -1], [0 0 0], [1 1 1]]` 3×3 Prewitt filtresini gri tonlamalı bir görüntü üzerinde test ediniz. Filtreyi çalıştırmadan önce görüntüyü Gauss filtresi ile hafif yumuşatınız.
#
# | Madde | Bu notebook'ta nerede | Ne gösteriliyor |
# | --- | --- | --- |
# | 2 — Prewitt-y + Gauss | §1–§8 (tamamı) | gri → Gauss 5×5 σ=1 → Prewitt-y (`CV_32F`); elle NumPy / ayrılabilir / çift döngü / transpoz ilişkisi ile `cv2.filter2D` doğrulaması; basamak testi; işaretli ve mutlak değerli gösterim; dikey profil; Gauss'lu/Gauss'suz gürültü kıyası (3 gürültü düzeyi); Prewitt-x ile birleştirilmiş gradyan büyüklüğü ve yönü; süre ölçümü |
#
# Aynı kod düz Python olarak **`02_prewitt_y.py`** dosyasında da vardır (`python 02_prewitt_y.py` baştan sona çalışır ve şekilleri `results/` klasörüne kaydeder).
#
# **İşlem hattı:** renkli → gri → Gauss 5×5, σ = 1 → Prewitt-y korelasyonu (float32) → |yanıt| ölçekleme → kaydet/göster.

# %% [markdown]
# ## 1. Kurulum, görüntü ve hafif Gauss yumuşatma
#
# Görev 1 ile aynı görüntü (Falcon 9, 640×427) ve aynı ön işlem kullanılır: **5×5, σ = 1** Gauss, float32. Gauss çekirdeğinin formülden üretilip `cv2.GaussianBlur` ile doğrulanması ve σ seçiminin gerekçesi `01_prewitt_x` §2 ve §5.2'dedir; burada aynı doğrulama kısaca tekrarlanır.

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
    """İşaretli yanıt → |R| → 99.5. yüzdeliğe göre 0..255 (birkaç çok parlak ışık noktası maksimumu domine etmesin)."""
    A = np.abs(R)
    return np.clip(A / np.percentile(A, yuzdelik) * 255.0, 0, 255).astype(np.uint8)


def gauss_1b(boyut, sigma):
    r = boyut // 2
    x = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-x ** 2 / (2 * sigma ** 2))
    return g / g.sum()


def korelasyon(img, k):
    """Elle 2B korelasyon (NumPy kaydır-topla). Kenar: np 'reflect' = OpenCV BORDER_REFLECT_101."""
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


gray = cv2.cvtColor(cv2.imread(str(IMG)), cv2.COLOR_BGR2GRAY)
gray_f = gray.astype(np.float32)
blur = cv2.GaussianBlur(gray_f, (5, 5), 1.0, borderType=cv2.BORDER_REFLECT_101)
g5 = gauss_1b(5, 1.0)
blur_elle = korelasyon(korelasyon(gray_f, g5[None, :]), g5[:, None])
print("OpenCV", cv2.__version__, "| NumPy", np.__version__, "| gri görüntü", gray.shape, gray.dtype)
print(f"Elle ayrılabilir Gauss ↔ cv2.GaussianBlur: max fark = {np.abs(blur_elle - blur).max():.2e}")
SKY = (slice(60, 140), slice(350, 430))          # düz gökyüzü bölgesi (gürültü ölçümü)

# %% [markdown]
# ## 2. Prewitt-y çekirdeği ve doğrulama
#
# $$P_y = \begin{bmatrix}-1&-1&-1\\0&0&0\\1&1&1\end{bmatrix} = \begin{bmatrix}-1\\0\\1\end{bmatrix}\begin{bmatrix}1&1&1\end{bmatrix} = P_x^{T}$$
#
# * Sütun yönünde `[-1 0 1]ᵀ` merkezi fark → yaklaşık $\partial I/\partial y$ (görüntü koordinatlarında y **aşağı** doğru artar).
# * Satır yönünde `[1 1 1]` eşit ağırlıklı ortalama → yatay yönde hafif yumuşatma.
# * Dikey yönde türev aldığı için **yatay kenarları** bulur (roketin burun–gövde geçişi, rampa platformu, kule kafesinin yatay çubukları); dikey kenarlara kördür.
# * Yanıt işaretlidir: yukarıdan aşağı aydınlanan kenar +, kararan kenar − → çıktı `CV_32F`.
#
# $P_y = P_x^T$ olduğundan $P_y * I = (P_x * I^T)^T$ olmalıdır; bu da bağımsız bir kontrol olarak ölçülür.

# %%
PY = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], np.float32)
PX = PY.T.copy()
np.set_printoptions(precision=4, suppress=True, linewidth=110)
print("Prewitt-y:\n", PY, "| katsayı toplamı =", PY.sum(), "| P_y == P_xᵀ:", bool((PY == PX.T).all()))

R_cv = cv2.filter2D(blur, cv2.CV_32F, PY, borderType=cv2.BORDER_REFLECT_101)
R_np = korelasyon(blur, PY)
R_sep = korelasyon(korelasyon(blur, np.array([[-1], [0], [1]])), np.array([[1, 1, 1]]))
R_sep_cv = cv2.sepFilter2D(blur, cv2.CV_32F, np.ones(3, np.float32), np.array([-1, 0, 1], np.float32))
R_tr = cv2.filter2D(np.ascontiguousarray(blur.T), cv2.CV_32F, PX).T      # transpoz ilişkisi


def dongu_korelasyon(img, k):
    """Tanımın birebir hâli: out[y,x] = Σ_i Σ_j k[i][j] · I[y+i−1, x+j−1] (yalnız iç pikseller)."""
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

Y0, X0 = 110, 290                                # roketin burun konisini içeren 64×64 parça
R_dongu = dongu_korelasyon(blur[Y0:Y0 + 64, X0:X0 + 64].astype(np.float64), PY.tolist())

tablo = [("elle NumPy (kaydır-topla)", R_np, R_cv),
         ("elle ayrılabilir [-1 0 1]ᵀ × [1 1 1]", R_sep, R_cv),
         ("cv2.sepFilter2D", R_sep_cv, R_cv),
         ("(P_x * Iᵀ)ᵀ transpoz ilişkisi", R_tr, R_cv),
         ("çift döngü (64×64 iç bölge)", R_dongu[1:-1, 1:-1], R_cv[Y0:Y0 + 64, X0:X0 + 64][1:-1, 1:-1])]
print(f"\n{'Yöntem (cv2.filter2D ile kıyas)':40s} {'max |fark|':>11s} {'ort |fark|':>11s}")
for ad, a, b in tablo:
    f = np.abs(np.asarray(a, np.float64) - b)
    print(f"{ad:40s} {f.max():11.2e} {f.mean():11.2e}")

# %% [markdown]
# ### 2.1 Basamak testi
#
# 10 → 50 yapay kenarlar. Beklenen: **yatay** kenarda (yukarısı 10, aşağısı 50) yanıt $3\times40 = 120$; dikey kenarda **0**; 45° kenarda kısmi yanıt. Ayrıca kenar ters çevrildiğinde (50 → 10) işaretin −120'ye döndüğü gösterilir.

# %%
yatay = np.full((8, 7), 10, np.float32); yatay[4:, :] = 50
dikey = np.full((8, 7), 10, np.float32); dikey[:, 4:] = 50
yy, xx = np.mgrid[0:8, 0:7]
capraz = np.where(yy - xx > 0, 50, 10).astype(np.float32)
for ad, im in [("yatay kenar 10→50", yatay), ("yatay kenar 50→10", 60 - yatay),
               ("dikey kenar", dikey), ("45° çapraz kenar", capraz)]:
    r = cv2.filter2D(im, cv2.CV_32F, PY, borderType=cv2.BORDER_REPLICATE)
    print(f"{ad:19s} orta sütun yanıtı: {r[:, 3].astype(int)} | iç bölgede max |yanıt| = {np.abs(r[1:-1, 1:-1]).max():.0f}")

# %% [markdown]
# Yatay kenarı oluşturan iki satırda yanıt tam **±120**, dikey kenarda her yerde **0**, çapraz kenarda en fazla 80. Prewitt-y, Prewitt-x'in 90° döndürülmüş hâlidir: aynı sayılar, yalnızca yön değişir.
#
# ## 3. Fotoğrafa uygulama ve gösterim
#
# İşaretli yanıt mavi–kırmızı renk haritasıyla (0 = beyaz), kenar haritası ise |R| alınıp 99.5. yüzdeliğe göre 0–255'e ölçeklenerek gösterilir. Roketin ortasından geçen **dikey** bir profil (x = 322), Prewitt-y'nin gördüğü yatay kenarları gösterir.

# %%
R = R_cv
neg_oran = float((R < -10).sum() / (np.abs(R) > 10).sum())
print(f"Yanıt aralığı: {R.min():.1f} … {R.max():.1f} | |R|>10 olan piksellerin %{100*neg_oran:.1f}'i negatif")
abs_u8 = abs_olcekle(R)
cv2.imwrite(str(OUT / "02_prewitt_y_abs.png"), abs_u8)

lim = float(np.percentile(np.abs(R), 99.5))
fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
ax[0].imshow(blur, cmap="gray"); ax[0].set_title("Gauss 5×5, σ = 1")
im = ax[1].imshow(R, cmap="seismic", vmin=-lim, vmax=lim)
ax[1].set_title("Prewitt-y işaretli yanıt (kırmızı +, mavi −)")
fig.colorbar(im, ax=ax[1], fraction=0.035, label="yanıt (gri düzey)")
ax[2].imshow(abs_u8, cmap="gray"); ax[2].set_title("|Prewitt-y|, 0–255 ölçekli")
for a in ax:
    a.set_xlabel("x (piksel)"); a.set_ylabel("y (piksel)")
fig.suptitle("Görev 2 — Prewitt-y işlem hattı (yatay kenarlar)")
goster(fig, "02_prewitt_y_islem_hatti.png")

SUTUN = 322
fig, ax = plt.subplots(figsize=(12, 3.6))
ys = np.arange(100, 427)
ax.plot(ys, blur[100:, SUTUN], label="Gauss sonrası gri değer")
ax.plot(ys, R[100:, SUTUN], label="Prewitt-y yanıtı")
ax.axhline(0, color="k", lw=0.6)
ax.set_xlabel(f"y (sütun x = {SUTUN})"); ax.set_ylabel("değer"); ax.legend()
ax.set_title("Roketin ekseni boyunca dikey profil: aşağı doğru aydınlanan kenarda +, kararan kenarda − tepe")
goster(fig, "02_profil.png")
p = R[100:, SUTUN]
print(f"Profil: en büyük + tepe y={100+int(np.argmax(p))} ({p.max():.1f}), en büyük − tepe y={100+int(np.argmin(p))} ({p.min():.1f})")

# yön seçiciliği: aynı görüntüde Prewitt-x ile enerji kıyası
Rx = cv2.filter2D(blur, cv2.CV_32F, PX)
print(f"Ortalama |P_y| = {np.abs(R).mean():.2f}, ortalama |P_x| = {np.abs(Rx).mean():.2f} "
      f"→ bu görüntüde dikey yapılar baskın, yatay kenar enerjisi P_x'in %{100*np.abs(R).mean()/np.abs(Rx).mean():.0f}'i")

# %% [markdown]
# ## 4. Gauss ön yumuşatmanın etkisi (gürültüyle)
#
# Görüntüye üç farklı düzeyde (σ_n = 5, 15, 30) sıfır ortalamalı Gauss gürültüsü eklenir (sabit tohum). Her düzeyde Prewitt-y, Gauss'lu ve Gauss'suz uygulanır. Ölçütler (Görev 1 ile aynı tanım):
#
# * **E:** temiz + Gauss'lu görüntüde |P_y| değeri en yüksek %2 olan sabit piksel kümesinde ortalama |yanıt| (kenar gücü);
# * **N:** düz gökyüzü bölgesinde yanıtın standart sapması (gürültü);
# * **E/N:** kenar/gürültü oranı — büyük olan daha iyi.
#
# Teorik beklenti: bağımsız gürültüde Prewitt yanıtının standart sapması $\sqrt{6}\,\sigma_n \approx 2.45\,\sigma_n$ (6 adet ±1 katsayı).

# %%
rng = np.random.default_rng(20242013101 % 2**32)
kenar_maske = np.abs(R) >= np.percentile(np.abs(R), 98)
kenar_maske[SKY] = False


def olc(Ry):
    E = float(np.abs(Ry[kenar_maske]).mean()); N = float(Ry[SKY].std())
    return E, N, E / N

satirlar, ornek = [], {}
for sn in [0, 5, 15, 30]:
    im_n = gray_f + rng.normal(0, sn, gray_f.shape).astype(np.float32) if sn else gray_f
    r_yok = cv2.filter2D(im_n, cv2.CV_32F, PY)
    r_var = cv2.filter2D(cv2.GaussianBlur(im_n, (5, 5), 1.0), cv2.CV_32F, PY)
    a, b = olc(r_yok), olc(r_var)
    satirlar.append(dict(sigma_n=sn, E_yok=a[0], N_yok=a[1], EN_yok=a[2], E_var=b[0], N_var=b[1], EN_var=b[2]))
    if sn == 15:
        ornek = {"gürültülü σ=15, Gauss yok": r_yok, "gürültülü σ=15, Gauss 5×5 σ=1": r_var}
print(f"{'σ_n':>4s} | {'Gauss yok: E':>12s} {'N':>7s} {'E/N':>7s} | {'Gauss var: E':>12s} {'N':>7s} {'E/N':>7s} | {'kazanç':>6s} | {'N teori √6σ':>11s}")
for s in satirlar:
    print(f"{s['sigma_n']:4d} | {s['E_yok']:12.2f} {s['N_yok']:7.2f} {s['EN_yok']:7.2f} | {s['E_var']:12.2f} {s['N_var']:7.2f} "
          f"{s['EN_var']:7.2f} | {s['EN_var']/s['EN_yok']:5.2f}× | {np.sqrt(6)*s['sigma_n']:11.2f}")

fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
for a, (ad, Ry) in zip(ax, ornek.items()):
    a.imshow(abs_olcekle(Ry), cmap="gray"); a.set_title(f"|Prewitt-y| — {ad} (E/N = {olc(Ry)[2]:.1f})")
    a.set_xlabel("x"); a.set_ylabel("y")
goster(fig, "02_gauss_etkisi_gurultu.png")

# %% [markdown]
# ## 5. Prewitt-x ve Prewitt-y birlikte: gradyan büyüklüğü ve yönü
#
# İki yönlü türev birleştirilince yönden bağımsız bir kenar haritası elde edilir:
# $|G| = \sqrt{G_x^2 + G_y^2}$, $\theta = \operatorname{atan2}(G_y, G_x)$. Büyüklük, `np.hypot` ve `cv2.magnitude` ile ayrı ayrı hesaplanıp karşılaştırılır. Yön, renk tonu (hue) olarak; parlaklık ise büyüklük olarak gösterilir.

# %%
M = np.hypot(Rx, R)
M_cv = cv2.magnitude(Rx, R)
print(f"max |np.hypot − cv2.magnitude| = {np.abs(M - M_cv).max():.2e}")
theta = np.degrees(np.arctan2(R, Rx))                         # −180…180
guclu = M > np.percentile(M, 90)
# yön dağılımı: |θ| mod 180 → 0° = yatay gradyan (dikey kenar), 90° = dikey gradyan (yatay kenar)
t = np.abs(theta[guclu]) % 180
t = np.minimum(t, 180 - t)
oran_dikey_kenar = float((t < 22.5).mean()); oran_yatay_kenar = float((t > 67.5).mean())
print(f"En güçlü %10 kenar pikselinde: dikey kenar (|θ|<22.5°) %{100*oran_dikey_kenar:.1f}, "
      f"yatay kenar (|θ|>67.5°) %{100*oran_yatay_kenar:.1f}, çapraz %{100*(1-oran_dikey_kenar-oran_yatay_kenar):.1f}")

hsv = np.zeros(M.shape + (3,), np.uint8)
hsv[..., 0] = ((theta + 180) / 2).astype(np.uint8) % 180
hsv[..., 1] = 255
hsv[..., 2] = abs_olcekle(M)
yon_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
cv2.imwrite(str(OUT / "02_prewitt_buyukluk.png"), abs_olcekle(M))

fig, ax = plt.subplots(2, 2, figsize=(14, 9.6))
ax[0, 0].imshow(abs_olcekle(Rx), cmap="gray"); ax[0, 0].set_title("|P_x| — dikey kenarlar")
ax[0, 1].imshow(abs_olcekle(R), cmap="gray"); ax[0, 1].set_title("|P_y| — yatay kenarlar")
ax[1, 0].imshow(abs_olcekle(M), cmap="gray"); ax[1, 0].set_title("√(P_x² + P_y²) — tüm yönler")
ax[1, 1].imshow(yon_rgb); ax[1, 1].set_title("Gradyan yönü (renk) × büyüklük (parlaklık)")
for a in ax.ravel():
    a.set_xlabel("x (piksel)"); a.set_ylabel("y (piksel)")
goster(fig, "02_x_y_buyukluk_yon.png")

# %% [markdown]
# ## 6. Süre ölçümü
#
# 640×427 float32 girdi; 3 ısınma turundan sonra 31 ölçümün medyanı (elle NumPy için 11 ölçüm).

# %%
sureler = {
    "cv2.filter2D (3×3 Prewitt-y)": sure_olc(cv2.filter2D, blur, cv2.CV_32F, PY),
    "cv2.sepFilter2D (ayrılabilir)": sure_olc(cv2.sepFilter2D, blur, cv2.CV_32F, np.ones(3, np.float32), np.array([-1, 0, 1], np.float32)),
    "elle NumPy kaydır-topla": sure_olc(korelasyon, blur, PY, tekrar=11),
    "Gauss + P_x + P_y + büyüklük": sure_olc(lambda im: cv2.magnitude(cv2.filter2D(cv2.GaussianBlur(im, (5, 5), 1.0), cv2.CV_32F, PX),
                                                                    cv2.filter2D(cv2.GaussianBlur(im, (5, 5), 1.0), cv2.CV_32F, PY)), gray_f),
}
print(f"{'İşlem':32s} {'medyan ms':>10s}")
for k, v in sureler.items():
    print(f"{k:32s} {v:10.3f}")
json.dump({"gurultu_tablosu": [{k: round(float(v), 3) for k, v in s.items()} for s in satirlar],
           "yon_dagilimi": dict(dikey_kenar=round(oran_dikey_kenar, 4), yatay_kenar=round(oran_yatay_kenar, 4)),
           "sure_ms": {k: round(v, 4) for k, v in sureler.items()}},
          open(OUT / "02_olcumler.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# %% [markdown]
# ## 7. Yorum
#
# * **Doğruluk:** Elle NumPy korelasyonu, ayrılabilir uygulama, `cv2.sepFilter2D`, transpoz ilişkisi $(P_x * I^T)^T$ ve piksel piksel çift döngü `cv2.filter2D` ile aynı sonucu verdi (max fark ≤ 1.2·10⁻⁴, ortalama ≈ 6·10⁻⁶; yalnızca float32 yuvarlaması). Basamak testinde yatay 10→50 kenarı **+120**, ters kenar **−120**, dikey kenar **0**, 45° kenar en fazla **80** verdi: Prewitt-y yalnızca dikey yöndeki parlaklık değişimini, yani **yatay kenarları** ölçer.
# * **Görüntüde:** Yanıt −271.0 … +249.2 aralığında; |R| > 10 olan piksellerin %48.3'ü negatif, bu yüzden `CV_32F` ve mutlak değer gösterimi şarttır. Roketin ekseni boyunca (x = 322) en büyük + tepe y = 154'te (+121.9; koyu logonun alt kenarı, aşağı doğru aydınlanma), en büyük − tepe y = 406'da (−117.9; beyaz platformun alt kenarı, aşağı doğru kararma). Bu görüntüde dikey yapılar baskın: ortalama |P_y| = 6.10, |P_x| = 8.31; en güçlü %10 kenar pikselinin %49.4'ü dikey, %20.4'ü yatay, %30.2'si çapraz kenar (kule kafesi). Prewitt-y haritasında kule direkleri neredeyse kaybolurken platform, kafes çubukları ve roketin bölüm geçişleri belirginleşir; iki yön birleşince (§5) tüm kenarlar görünür.
# * **Gauss'un etkisi:** Gürültüsüz görüntüde gökyüzündeki N 2.35 → 1.02'ye iner. Gürültülü görüntülerde E/N, Gauss ile σ_n = 5'te 11.07 → 20.45, σ_n = 15'te 3.93 → 7.23, σ_n = 30'da 2.02 → 3.51 olur (≈1.7–1.9 kat). Ölçülen Gauss'suz gürültü (12.72 / 36.65 / 73.70) teorik $\sqrt{6}\,\sigma_n$ değerine (12.25 / 36.74 / 73.48) çok yakındır. Gauss kenar gücünü de düşürür (E ≈ 141 → 89) ama gürültüyü yaklaşık 3 kat düşürdüğü için net kazanç vardır.
# * **Süre:** `cv2.filter2D` 0.103 ms; aynı sonucu veren elle NumPy 2.70 ms (≈26 kat yavaş). Gauss + iki Prewitt + büyüklük toplamı 0.63 ms. (Bu sanal makinede süreler çalıştırmadan çalıştırmaya %30–50 oynayabilir; sıralama değişmez.)

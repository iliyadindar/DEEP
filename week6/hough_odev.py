# %% [markdown]
# # Hafta 6 — Görev 5: Hough Dönüşümü (doğru, çember, eş merkezli çember, CUDA)
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# Bu notebook'ta Hough dönüşümü önce OpenCV fonksiyonlarıyla, sonra tamamen kendi yazdığım dedektörlerle uygulanır; son bölümde doğru oylaması CUDA C++ ile GPU'ya taşınır. Ana test görüntüsü, **doğruları ve çemberleri kesin olarak bilinen** 512×512 sentetik bir görüntüdür; böylece her yöntem gerçek değerlerle (ground truth) sayısal olarak karşılaştırılabilir. Sonda gerçek bir fotoğraf (Falcon 9 roketi) üzerinde de deneme yapılır.
#
# | Madde | Puan | Bu notebook'ta nerede | Ne gösteriliyor |
# | --- | --- | --- | --- |
# | 1 | 15 | §0.2 + §1 | Canny (50/150) → **kenar görüntüsüne median** (kalınlaştır → median → maske), `cv2.HoughLines` (sonsuz doğrular, kırmızı) ve `cv2.HoughLinesP` (parçalar, yeşil), parametrelerin açıklaması, eşik taraması, gerçek değerle karşılaştırma |
# | 2 | 15 | §2 | Kendi doğru dedektörüm: sin/cos tabloları **bir kez**, kenar pikselleri üzerinde **açık oylama döngüsü**, (ρ, θ) oylama matrisi log ölçekli resim olarak kaydedilip yorumlanır, eşik + tepe bastırma, çizim, gerçek değer ve OpenCV ile karşılaştırma |
# | 3 | 15 | §3 | Canny + median, `cv2.HoughCircles` (dp, minDist, param1, param2, minRadius, maxRadius tek tek açıklandı), çemberler **yeşil**, merkezler **kırmızı** |
# | 4 | 15 | §4 | Kendi çember dedektörüm: açı tablosu bir kez, 3B oylama matrisi `[r, b, a]`, piksel × yarıçap × açı açık döngüsü (Numba), aynı fonksiyonun saf Python hâli ve vektörize sürümle **birebir eşitlik** kanıtı, oy oranı eşiği + 3B yerel maksimum |
# | 5 | 15 | §5 | Kendi **eş merkezli** çember dedektörüm: her oy aynı döngü içinde ortak 2B merkez haritasına `1/(2πr)` ağırlıkla da eklenir (eş merkezlilik oylamanın içinde yakalanır), gruplar ayrı renklerle çizilir |
# | 6 | 25 | §6 | Hough doğru oylaması CUDA C++ (CuPy `RawModule`): kenar pikseli başına bir thread, `atomicAdd`, sin/cos `__constant__` bellekte; NVRTC derleme kontrolü, thread algoritmasının CPU emülasyonu (0 farklı hücre), CPU döngü / NumPy / GPU (kopyalı ve kopyasız) süre ölçümü |
# | ek | — | §7, §8 | Gerçek fotoğraf denemesi; OpenCV ve kendi yöntemlerin gerçek değerlere göre özet tablosu |
#
# Aynı kod, notebook okunamazsa diye, düz Python dosyası olarak **`hough_odev.py`** içinde de vardır (`python hough_odev.py` ile baştan sona çalışır, bütün şekilleri ve tabloları `results/` klasörüne kaydeder).
#
# **Not (GPU):** Bu notebook'un kayıtlı çıktıları GPU'suz bir makinede üretildi. §6'daki CUDA çekirdeği burada NVRTC ile derlenip PTX'i incelendi ve algoritması CPU'da birebir emüle edildi; GPU üzerinde gerçek çalıştırma ve süre ölçümü hücreleri, GPU yoksa kendini atlar. GPU sonuçları için notebook Colab'da (T4 GPU) çalıştırılmalıdır.

# %% [markdown]
# ## 0. Kurulum
#
# Kullanılan kütüphaneler: NumPy, OpenCV, Matplotlib, Numba (açık döngülerin hızlı çalışması için). CuPy yalnızca §6'nın GPU hücrelerinde, varsa kullanılır.

# %%
import sys, time, math, json
from pathlib import Path
import numpy as np
import cv2
import matplotlib
JUPYTER = "ipykernel" in sys.modules
if not JUPYTER:                      # düz Python olarak çalışırken pencere açma, sadece dosyaya kaydet
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numba import njit
if JUPYTER:                          # notebook dosyası çok büyümesin: satır içi şekiller JPEG ve 80 dpi
    get_ipython().run_line_magic("config", "InlineBackend.figure_formats = ['jpeg']")
    plt.rcParams["figure.dpi"] = 80

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ASSETS, OUT, CUDA_DIR = HERE / "assets", HERE / "results", HERE / "cuda"
OUT.mkdir(exist_ok=True)
CUDA_DIR.mkdir(exist_ok=True)
FOTO = ASSETS / "rocket.jpg"
if not FOTO.exists():                # Colab gibi ortamlarda görüntü yoksa kaynak adresinden indir
    import urllib.request
    ASSETS.mkdir(exist_ok=True)
    urllib.request.urlretrieve("https://raw.githubusercontent.com/scikit-image/scikit-image/"
                               "v0.25.2/skimage/data/rocket.jpg", FOTO)

print("Python", sys.version.split()[0], "| NumPy", np.__version__, "| OpenCV", cv2.__version__)


def goster(fig, dosya):
    """Şekli results/ altına kaydeder; Jupyter'de gösterir, düz Python'da kapatır."""
    fig.tight_layout()
    fig.savefig(OUT / dosya, dpi=110, bbox_inches="tight")
    if JUPYTER:
        plt.show()
    plt.close(fig)


def sure_olc(fn, *args, tekrar=7, isinma=1):
    """Isınma turlarından sonra `tekrar` ölçümün medyanı (milisaniye)."""
    for _ in range(isinma):
        fn(*args)
    t = []
    for _ in range(tekrar):
        t0 = time.perf_counter(); fn(*args); t.append(time.perf_counter() - t0)
    return 1000.0 * float(np.median(t))


def rgb(bgr):
    """OpenCV BGR görüntüsünü Matplotlib için RGB'ye çevirir."""
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


SURELER = {}       # §8 özet tablosu için ölçülen süreler (ms)
OZET = {}          # §8 özet tablosu için doğruluk sonuçları

# %% [markdown]
# ### 0.1 Sentetik test görüntüsü ve gerçek değerler
#
# 512×512 gri görüntü, koyu zemin (35) üzerine:
#
# * **Doğrular (9 adet):** dolu bir üçgen (3 kenar), −14° döndürülmüş dolu bir dikdörtgen 140×84 (4 kenar) ve 12 piksel kalınlığında eğik bir şerit (2 uzun kenar; 12 piksellik kısa uçları doğru sayılmaz).
# * **Çemberler (9 adet):** iki "hedef tahtası" (açık/koyu dönüşümlü iç içe diskler): A kümesi merkez (375, 135), yarıçaplar 86, 64, 42, 20; B kümesi merkez (118, 375), yarıçaplar 60, 39, 18; ayrıca iki tek disk: (415, 415) r = 33 ve (245, 290) r = 26.
# * Üzerine σ = 12 Gauss gürültüsü eklenir (tohum sabit, sonuçlar her çalıştırmada aynı).
#
# Bir doğrunun gerçek değeri, çizildiği poligon kenarının iki köşesinden hesaplanır: normal açısı θ ∈ [0°, 180°) ve ρ = x·cos θ + y·sin θ (ρ negatif olabilir). Görüntü koordinatlarında x sağa, y aşağıya doğrudur.

# %%
H = W = 512


def sentetik_goruntu(tohum=2026):
    """Sentetik test görüntüsünü ve gerçek doğru/çember listelerini üretir."""
    rng = np.random.default_rng(tohum)
    img = np.full((H, W), 35, np.float32)

    def doldur(koseler, deger):
        cv2.fillPoly(img, [np.array(koseler, np.int32)], deger)

    ucgen = [(40, 40), (230, 62), (85, 220)]
    doldur(ucgen, 190)
    # döndürülmüş dikdörtgen: merkez (270, 440), 140×84, açı −14°
    a = np.deg2rad(-14.0)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    dikdortgen = [tuple(int(v) for v in np.rint(R @ np.array(p) + (270, 440)))
                  for p in [(-70, -42), (70, -42), (70, 42), (-70, 42)]]
    doldur(dikdortgen, 170)
    # şerit: (300, 330) → (500, 250) ekseni etrafında ±6 piksel
    p0, p1 = np.array([300.0, 330.0]), np.array([500.0, 250.0])
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    n = np.array([-d[1], d[0]])
    serit = [tuple(int(v) for v in np.rint(p)) for p in (p0 + 6 * n, p1 + 6 * n, p1 - 6 * n, p0 - 6 * n)]
    doldur(serit, 150)

    cemberler = []
    for grup, ((cx, cy), yaricaplar) in enumerate([((375, 135), [86, 64, 42, 20]), ((118, 375), [60, 39, 18])]):
        for i, r in enumerate(yaricaplar):           # büyükten küçüğe, açık/koyu dönüşümlü dolu diskler
            cv2.circle(img, (cx, cy), r, 210 if i % 2 == 0 else 70, -1)
            cemberler.append((cx, cy, r, "AB"[grup]))
    for (cx, cy), r in [((415, 415), 33), ((245, 290), 26)]:
        cv2.circle(img, (cx, cy), r, 200, -1)
        cemberler.append((cx, cy, r, "-"))

    img += rng.normal(0.0, 12.0, img.shape)
    gri = np.clip(img, 0, 255).astype(np.uint8)

    kenarlar = [(ucgen[i], ucgen[(i + 1) % 3]) for i in range(3)]
    kenarlar += [(dikdortgen[i], dikdortgen[(i + 1) % 4]) for i in range(4)]
    kenarlar += [(serit[0], serit[1]), (serit[2], serit[3])]
    dogrular = []
    for p, q in kenarlar:
        p, q = np.array(p, float), np.array(q, float)
        dx, dy = q - p
        teta = math.atan2(dx, -dy) % math.pi          # normal vektörün açısı, [0, π)
        rho = p[0] * math.cos(teta) + p[1] * math.sin(teta)
        dogrular.append({"p": p, "q": q, "rho": rho, "teta": teta})
    return gri, dogrular, cemberler


GRI, GT_DOGRU, GT_CEMBER = sentetik_goruntu()
print(f"Gerçek doğrular ({len(GT_DOGRU)}):")
for i, g in enumerate(GT_DOGRU):
    print(f"  D{i}: ρ = {g['rho']:8.2f}  θ = {np.rad2deg(g['teta']):7.2f}°   uzunluk = {np.linalg.norm(g['q'] - g['p']):6.1f} px")
print(f"Gerçek çemberler ({len(GT_CEMBER)}): {[(c[0], c[1], c[2], c[3]) for c in GT_CEMBER]}")

# %%
def dogru_kirp(rho, teta, w=W, h=H):
    """(ρ, θ) doğrusunun görüntü dikdörtgeniyle kesişen iki uç noktasını döndürür (yoksa None)."""
    c, s = math.cos(teta), math.sin(teta)
    noktalar = []
    if abs(s) > 1e-9:                                   # x = 0 ve x = w-1 kenarları
        for x in (0.0, w - 1.0):
            y = (rho - x * c) / s
            if -1e-6 <= y <= h - 1 + 1e-6:
                noktalar.append((x, y))
    if abs(c) > 1e-9:                                   # y = 0 ve y = h-1 kenarları
        for y in (0.0, h - 1.0):
            x = (rho - y * s) / c
            if -1e-6 <= x <= w - 1 + 1e-6:
                noktalar.append((x, y))
    if len(noktalar) < 2:
        return None
    noktalar = np.array(noktalar)
    # en uzak iki noktayı seç (köşeden geçen doğrularda aynı nokta iki kez gelebilir)
    i, j = max(((i, j) for i in range(len(noktalar)) for j in range(i + 1, len(noktalar))),
               key=lambda ij: np.linalg.norm(noktalar[ij[0]] - noktalar[ij[1]]))
    return noktalar[i], noktalar[j]


def sonsuz_dogru_ciz(img, rho, teta, renk, kalinlik=1):
    uc = dogru_kirp(rho, teta, img.shape[1], img.shape[0])
    if uc is not None:
        p, q = uc
        cv2.line(img, tuple(int(round(v)) for v in p), tuple(int(round(v)) for v in q), renk, kalinlik, cv2.LINE_AA)


fig, ax = plt.subplots(1, 2, figsize=(12, 6))
ax[0].imshow(GRI, cmap="gray", vmin=0, vmax=255)
ax[0].set_title("Sentetik test görüntüsü (512×512, σ=12 gürültü)")
gt_resim = cv2.cvtColor(GRI, cv2.COLOR_GRAY2BGR) // 3
for g in GT_DOGRU:
    sonsuz_dogru_ciz(gt_resim, g["rho"], g["teta"], (0, 0, 160))
    cv2.line(gt_resim, tuple(int(v) for v in g["p"]), tuple(int(v) for v in g["q"]), (0, 0, 255), 2)
for cx, cy, r, _ in GT_CEMBER:
    cv2.circle(gt_resim, (cx, cy), r, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.drawMarker(gt_resim, (cx, cy), (255, 0, 255), cv2.MARKER_CROSS, 8, 1)
ax[1].imshow(rgb(gt_resim))
ax[1].set_title("Gerçek değerler: 9 doğru (kırmızı), 9 çember (yeşil)")
for a in ax:
    a.set_xlabel("x (piksel)"); a.set_ylabel("y (piksel)")
goster(fig, "00_sentetik_ve_gercek_degerler.png")
cv2.imwrite(str(OUT / "00_sentetik_goruntu.png"), GRI)

# %% [markdown]
# ### 0.2 Kenar çıkarma: Canny (50/150) + kenar görüntüsüne median filtre
#
# **Canny:** önce 5×5, σ = 1,2 Gauss yumuşatma (gürültünün sahte kenar üretmesini azaltır), sonra `cv2.Canny(img, 50, 150)`. 150 üst eşiktir: gradyan büyüklüğü 150'yi aşan pikseller kesin kenardır. 50 alt eşiktir: 50–150 arasındaki pikseller yalnızca kesin bir kenara bağlıysa kenar sayılır (histerezis). Sonuç **1 piksel kalınlığında** ikili bir kenar görüntüsüdür.
#
# **Median neden doğrudan uygulanmıyor?** 1 piksel kalınlığındaki düz bir kenarda 3×3 pencerenin 9 pikselinden yalnızca 3'ü beyazdır; median (5. değer) siyah çıkar ve kenar silinir. Yani kenar görüntüsüne doğrudan median uygulamak gürültüyle birlikte gerçek kenarları da yok eder (aşağıda sayısal olarak gösteriliyor).
#
# **Kullandığım yöntem (3 adım):**
# 1. Kenarları 3×3 yapı elemanıyla **kalınlaştır** (`cv2.dilate`): ince kenar 3 piksel kalınlığa çıkar.
# 2. Kalınlaştırılmış görüntüye **5×5 median** uygula: 3 piksel kalın bir çizgide 25 pikselin 15'i beyazdır → çizgi korunur; yalnız başına duran 1–2 piksellik kırıntılar ise kalınlaşınca da en fazla 12/25 beyaz olur → silinir.
# 3. Median sonucunu orijinal ince Canny kenarları için **maske** olarak kullan (`bitwise_and`): kalınlık geri ince hâle döner, Hough oylamasına yalnızca gerçek kenar pikselleri girer.
#
# Böylece median filtrenin "tuz" tipi gürültüyü temizleme özelliği korunurken ince kenarlar silinmez.

# %%
K3 = np.ones((3, 3), np.uint8)


def kenar_cikar(gri, alt=50, ust=150):
    """Gauss → Canny(alt, ust) → [kalınlaştır → 5×5 median → maske]. (yumuşak, canny, temiz) döndürür."""
    yumusak = cv2.GaussianBlur(gri, (5, 5), 1.2)
    canny = cv2.Canny(yumusak, alt, ust)
    kalin = cv2.dilate(canny, K3)                 # 1) ince kenarları 3 piksel kalınlığa çıkar
    medyan = cv2.medianBlur(kalin, 5)             # 2) 5×5 median: küçük kırıntılar silinir, çizgiler kalır
    temiz = cv2.bitwise_and(canny, medyan)        # 3) maske: yalnız ince Canny piksellerini tut
    return yumusak, canny, temiz


YUMUSAK, CANNY, KENAR = kenar_cikar(GRI)
dogrudan = cv2.medianBlur(CANNY, 3)               # karşılaştırma: kenar görüntüsüne doğrudan 3×3 median
n_canny, n_temiz, n_dogrudan = (int(np.count_nonzero(x)) for x in (CANNY, KENAR, dogrudan))
print(f"Canny kenar pikseli               : {n_canny}")
print(f"Doğrudan 3×3 median sonrası       : {n_dogrudan}  (%{100 * (1 - n_dogrudan / n_canny):.1f} kayıp)")
print(f"Kalınlaştır → median → maske sonra: {n_temiz}  (%{100 * (1 - n_temiz / n_canny):.2f} kayıp)")

# Kontrollü deney: kenar görüntüsüne yapay "tuz" gürültüsü (tek piksellik sahte kenarlar) ekle
rng = np.random.default_rng(7)
tuz = (rng.random(CANNY.shape) < 0.003) & (cv2.dilate(CANNY, np.ones((7, 7), np.uint8)) == 0)
kirli = CANNY.copy(); kirli[tuz] = 255
temizlenmis = cv2.bitwise_and(kirli, cv2.medianBlur(cv2.dilate(kirli, K3), 5))
n_tuz = int(tuz.sum())
kalan_tuz = int(np.count_nonzero(temizlenmis[tuz]))
korunan = int(np.count_nonzero(temizlenmis[CANNY > 0]))
print(f"\nYapay tuz deneyi: {n_tuz} sahte piksel eklendi → median adımından sonra {kalan_tuz} kaldı "
      f"(%{100 * (1 - kalan_tuz / n_tuz):.1f} temizlendi); gerçek kenar piksellerinin %{100 * korunan / n_canny:.2f}'i korundu.")
tuz_dogrudan = cv2.medianBlur(kirli, 3)
print(f"Aynı kirli görüntüye doğrudan 3×3 median: sahte {int(np.count_nonzero(tuz_dogrudan[tuz]))} kaldı, "
      f"gerçek kenarların yalnız %{100 * np.count_nonzero(tuz_dogrudan[CANNY > 0]) / n_canny:.1f}'i korundu.")

cv2.imwrite(str(OUT / "00_kenar_canny_median.png"), KENAR)
fig, ax = plt.subplots(1, 4, figsize=(18, 5))
for a, im, t in zip(ax, [CANNY, dogrudan, kirli[300:460, 40:200], temizlenmis[300:460, 40:200]],
                    [f"Canny 50/150 ({n_canny} px)", f"Doğrudan 3×3 median ({n_dogrudan} px)",
                     f"Kesit: Canny + yapay tuz ({n_tuz} sahte px)", "Kesit: kalınlaştır→median→maske"]):
    a.imshow(im, cmap="gray"); a.set_title(t); a.set_xlabel("x"); a.set_ylabel("y")
goster(fig, "00_kenar_median_karsilastirma.png")

# %% [markdown]
# **Yorum.** Sentetik görüntüde Canny 4451 kenar pikseli verdi. Kenar görüntüsüne doğrudan 3×3 median uygulanınca bunların %72,4'ü silindi (1227 piksel kaldı) — çizgiler kesik kesik hâle geldi; bu, Hough için felakettir. Kalınlaştır → median → maske yönteminde ise 4451 pikselin hepsi korundu (%0 kayıp). Gauss ön yumuşatma ve Canny'nin histerezisi sayesinde bu görüntüde tek başına duran kırıntı yoktu; median adımının asıl işini görmek için kenar görüntüsüne yapay "tuz" (659 tek piksellik sahte kenar) eklendi: median adımı bunların %95'ini sildi (kalan 33 piksel, iki-üç tanesi yan yana düşüp küçük bir küme oluşturan tuz taneleridir) ve gerçek kenarların %100'ünü korudu. Doğrudan median ise sahte pikselleri silerken gerçek kenarların da %72,5'ini yok etti. Bütün Hough bölümleri bu temiz kenar haritasını (`KENAR`) kullanır.

# %% [markdown]
# ## 1. Madde 1 — `cv2.HoughLines` ve `cv2.HoughLinesP`
#
# **`cv2.HoughLines(kenar, rho=1, theta=π/180, threshold=60)`** — klasik (standart) Hough:
# * `rho = 1`: ρ ekseninin çözünürlüğü 1 piksel. `theta = π/180`: θ çözünürlüğü 1°.
# * `threshold = 60`: bir (ρ, θ) hücresinin doğru sayılması için gereken en az oy (= doğrultu üzerindeki kenar pikseli sayısı). Görüntüdeki en kısa gerçek doğru dikdörtgenin 84 piksellik kısa kenarıdır (≈ 75–80 oy); çemberlerin teğet yaylarından gelen sahte oylar 50'nin altında kalır. 60 bu ikisinin arasındadır.
# * Çıktı (ρ, θ) çiftleridir, yani **sonsuz doğrulardır**; uç noktası yoktur. Görüntünün kenarlarına kadar uzatılarak **kırmızı** çizilir.
#
# **`cv2.HoughLinesP(kenar, 1, π/180, threshold=40, minLineLength=30, maxLineGap=5)`** — olasılıksal (progressive probabilistic) Hough:
# * Kenar piksellerinin rastgele bir alt kümesiyle oylama yapar, eşiği geçen her doğrultu boyunca kenar piksellerini takip ederek **doğru parçası** (x1, y1, x2, y2) çıkarır; böylece hem daha hızlıdır hem de uç noktaları verir.
# * `threshold = 40`: parça aramaya başlamak için gereken oy. `minLineLength = 30`: 30 pikselden kısa parçalar atılır (çember yayları ve kırıntılar elenir). `maxLineGap = 5`: aynı doğrultudaki parçalar arasında 5 piksele kadar boşluk varsa birleştirilir.
# * Parçalar **yeşil** çizilir.
#
# **Gerçek değerle eşleştirme:** bir tespit, gerçek kenarın iki uç noktası ve orta noktası tespit edilen doğruya en fazla 3 piksel uzaklıkta ve açı farkı ≤ 2° ise o kenarla eşleşmiş sayılır. Aynı kenara ikinci kez eşleşen tespit **tekrar**, hiçbir kenarla eşleşmeyen tespit **yanlış** sayılır.

# %%
def aci_farki(t1, t2):
    """İki doğru normalinin (mod 180°) açı farkı, derece."""
    return abs((np.rad2deg(t1 - t2) + 90.0) % 180.0 - 90.0)


def nokta_dogru_uzaklik(p, rho, teta):
    return abs(p[0] * math.cos(teta) + p[1] * math.sin(teta) - rho)


def dogru_eslestir(tespitler, gt=GT_DOGRU, tol_px=3.0, tol_aci=2.0):
    """tespitler: [(ρ, θ), ...]. Her tespit için eşleştiği gerçek doğrunun indeksi (yoksa -1) ve özet."""
    atama = []
    for rho, teta in tespitler:
        en_iyi, en_iyi_d = -1, 1e9
        for j, g in enumerate(gt):
            if aci_farki(teta, g["teta"]) > tol_aci:
                continue
            d = max(nokta_dogru_uzaklik(p, rho, teta) for p in (g["p"], g["q"], (g["p"] + g["q"]) / 2))
            if d <= tol_px and d < en_iyi_d:
                en_iyi, en_iyi_d = j, d
        atama.append(en_iyi)
    bulunan = sorted(set(a for a in atama if a >= 0))
    tekrar = sum(1 for a in atama if a >= 0) - len(bulunan)
    yanlis = sum(1 for a in atama if a < 0)
    # her bulunan gerçek doğru için ilk (en çok oylu) tespitin açı ve orta nokta hatası
    hata_aci, hata_px = [], []
    for j in bulunan:
        k = atama.index(j)
        rho, teta = tespitler[k]
        g = gt[j]
        hata_aci.append(aci_farki(teta, g["teta"]))
        hata_px.append(nokta_dogru_uzaklik((g["p"] + g["q"]) / 2, rho, teta))
    return atama, {"bulunan": len(bulunan), "gt": len(gt), "tekrar": tekrar, "yanlis": yanlis,
                   "ort_aci": float(np.mean(hata_aci)) if hata_aci else float("nan"),
                   "ort_px": float(np.mean(hata_px)) if hata_px else float("nan")}


def parca_eslestir(parcalar, gt=GT_DOGRU, tol_px=3.0, tol_aci=3.0):
    """HoughLinesP parçaları: iki ucu da gerçek doğruya ≤ tol_px ve açı farkı ≤ tol_aci ise eşleşir.
    Her gerçek doğru için kapsama oranı = parçaların doğru üzerindeki izdüşümlerinin birleşim uzunluğu / kenar uzunluğu."""
    atama = []
    for x1, y1, x2, y2 in parcalar:
        teta = math.atan2(x2 - x1, -(y2 - y1)) % math.pi
        en_iyi = -1
        for j, g in enumerate(gt):
            if aci_farki(teta, g["teta"]) <= tol_aci and max(
                    nokta_dogru_uzaklik((x1, y1), g["rho"], g["teta"]),
                    nokta_dogru_uzaklik((x2, y2), g["rho"], g["teta"])) <= tol_px:
                en_iyi = j; break
        atama.append(en_iyi)
    kapsama = []
    for j, g in enumerate(gt):
        u = (g["q"] - g["p"]) / np.linalg.norm(g["q"] - g["p"]); L = np.linalg.norm(g["q"] - g["p"])
        araliklar = sorted(tuple(sorted((float(np.dot(np.array(p[:2]) - g["p"], u)), float(np.dot(np.array(p[2:]) - g["p"], u)))))
                           for p, a in zip(parcalar, atama) if a == j)
        toplam, son = 0.0, -1e9
        for a0, a1 in araliklar:                         # aralıkların birleşim uzunluğu
            a0, a1 = max(a0, 0.0, son), min(a1, L)
            if a1 > a0:
                toplam += a1 - a0; son = a1
        kapsama.append(toplam / L)
    return atama, {"bulunan": len({a for a in atama if a >= 0}), "gt": len(gt), "parca": len(parcalar),
                   "yanlis": sum(1 for a in atama if a < 0), "kapsama": float(np.mean(kapsama))}


# --- OpenCV standart Hough ---
CV_ESIK = 60
cv_lines = cv2.HoughLines(KENAR, 1, np.pi / 180, CV_ESIK)
cv_lines = [] if cv_lines is None else [tuple(map(float, l)) for l in cv_lines.reshape(-1, 2)]
cv_atama, cv_ozet = dogru_eslestir(cv_lines)
# --- OpenCV olasılıksal Hough ---
cvp = cv2.HoughLinesP(KENAR, 1, np.pi / 180, threshold=40, minLineLength=30, maxLineGap=5)
cvp = [] if cvp is None else [tuple(int(v) for v in s) for s in cvp.reshape(-1, 4)]
cvp_atama, cvp_ozet = parca_eslestir(cvp)

print(f"cv2.HoughLines  (eşik {CV_ESIK}): {len(cv_lines)} doğru → gerçek {cv_ozet['bulunan']}/{cv_ozet['gt']} bulundu, "
      f"{cv_ozet['tekrar']} tekrar, {cv_ozet['yanlis']} yanlış; ort. açı hatası {cv_ozet['ort_aci']:.2f}°, "
      f"orta nokta uzaklığı {cv_ozet['ort_px']:.2f} px")
print(f"cv2.HoughLinesP : {cvp_ozet['parca']} parça → gerçek {cvp_ozet['bulunan']}/{cvp_ozet['gt']} doğruda parça var, "
      f"{cvp_ozet['yanlis']} yanlış parça; kenarların ortalama kapsanma oranı %{100 * cvp_ozet['kapsama']:.1f}")

print("\nEşik taraması (cv2.HoughLines):")
print(f"{'eşik':>5} | {'doğru':>5} | {'bulunan':>7} | {'tekrar':>6} | {'yanlış':>6}")
for esik in [40, 50, 60, 70, 80, 100, 120]:
    l = cv2.HoughLines(KENAR, 1, np.pi / 180, esik)
    l = [] if l is None else [tuple(map(float, v)) for v in l.reshape(-1, 2)]
    _, o = dogru_eslestir(l)
    print(f"{esik:>5} | {len(l):>5} | {o['bulunan']:>5}/9 | {o['tekrar']:>6} | {o['yanlis']:>6}")

SURELER["cv2.HoughLines"] = sure_olc(cv2.HoughLines, KENAR, 1, np.pi / 180, CV_ESIK, tekrar=21)
SURELER["cv2.HoughLinesP"] = sure_olc(lambda: cv2.HoughLinesP(KENAR, 1, np.pi / 180, threshold=40, minLineLength=30, maxLineGap=5), tekrar=21)
OZET["cv2.HoughLines"] = cv_ozet; OZET["cv2.HoughLinesP"] = cvp_ozet
print(f"\nSüre: HoughLines {SURELER['cv2.HoughLines']:.2f} ms, HoughLinesP {SURELER['cv2.HoughLinesP']:.2f} ms")

# %%
taban = cv2.cvtColor(GRI, cv2.COLOR_GRAY2BGR) // 2
r1 = taban.copy()
for rho, teta in cv_lines:
    sonsuz_dogru_ciz(r1, rho, teta, (0, 0, 255), 1)          # sonsuz doğrular: kırmızı
r2 = taban.copy()
for x1, y1, x2, y2 in cvp:
    cv2.line(r2, (x1, y1), (x2, y2), (0, 255, 0), 2, cv2.LINE_AA)   # parçalar: yeşil
    cv2.circle(r2, (x1, y1), 3, (0, 200, 255), -1); cv2.circle(r2, (x2, y2), 3, (0, 200, 255), -1)
cv2.imwrite(str(OUT / "01_houghlines_kirmizi.png"), r1)
cv2.imwrite(str(OUT / "01_houghlinesP_yesil.png"), r2)
fig, ax = plt.subplots(1, 3, figsize=(18, 6))
ax[0].imshow(KENAR, cmap="gray"); ax[0].set_title("Canny + median kenar haritası")
ax[1].imshow(rgb(r1)); ax[1].set_title(f"cv2.HoughLines (eşik {CV_ESIK}): {len(cv_lines)} sonsuz doğru (kırmızı)")
ax[2].imshow(rgb(r2)); ax[2].set_title(f"cv2.HoughLinesP: {len(cvp)} parça (yeşil, uçlar turuncu)")
for a in ax:
    a.set_xlabel("x (piksel)"); a.set_ylabel("y (piksel)")
goster(fig, "01_opencv_dogrular.png")

# %% [markdown]
# **Yorum.** (Sayılar yukarıdaki çıktıdan.) `cv2.HoughLines` eşik 60 ile 9 gerçek doğrunun hepsini buldu ama toplam 19 doğru döndürdü: 8'i aynı kenarın komşu (ρ, θ) hücrelerinden gelen **tekrarlar**, 2'si hiçbir kenara 3 pikselden yakın oturmayan, aynı kenarın daha eğik yan tepeleridir. Bunun sebebi, OpenCV'nin bir hücreyi yalnızca 4 komşusundan büyükse doğru kabul etmesidir; θ'daki 1°'lik değişim, orijinden uzak bir kenarda ρ'yu ≈ 9 piksel kaydırdığı için aynı kenar ρ ekseninde birbirinden uzak birkaç yerel maksimum üretir. Eşik taraması bunu gösteriyor: eşik 70'te yanlışlar kayboluyor ama hâlâ 5 tekrar var; eşik 80'de dikdörtgenin 84 piksellik kısa kenarları kayboluyor (7/9) ve 3 tekrar sürüyor; 120'de tekrar kalmıyor ama yalnızca 4/9 doğru bulunuyor. Yani tek bir eşikle hem tam hem tekrarsız sonuç alınamıyor. `HoughLinesP` ise doğruları **parça** olarak verir: 14 parça ile 9 kenarın hepsinde en az bir parça var, sahte parça yok ve kenar uzunluklarının ortalama %96'sı kapsanıyor; bazı kenarlar köşe yuvarlanmaları ve rastgele örnekleme yüzünden birden fazla parçaya bölünüyor. Sonsuz doğru ile parça arasındaki fark resimlerde açıkça görülüyor: kırmızı doğrular görüntüyü baştan sona keserken yeşil parçalar yalnızca gerçek kenarın üzerinde duruyor.

# %% [markdown]
# ## 2. Madde 2 — Kendi Hough doğru dedektörüm
#
# **Parametrizasyon:** ρ = x·cos θ + y·sin θ, θ ∈ {0°, 1°, …, 179°} (180 sütun), ρ ∈ [−ρ_max, ρ_max], ρ_max = ⌈√(H² + W²)⌉ = 725 (1451 satır, 1 piksel adım). θ yalnızca [0°, 180°) aralığındadır çünkü (ρ, θ) ile (−ρ, θ+180°) aynı doğrudur; ρ'nun negatif olabilmesi bu yüzden gereklidir.
#
# **Algoritma:**
# 1. `cos θ` ve `sin θ` tabloları **bir kez** hesaplanır (180'er değer); döngünün içinde trigonometrik fonksiyon çağrılmaz.
# 2. **Açık oylama döngüsü:** her kenar pikseli (x, y) için her θ sütununda ρ = x·cos θ + y·sin θ hesaplanır, en yakın tamsayıya yuvarlanır (`floor(v + 0.5)`) ve `A[ρ + ρ_max, θ]` hücresine 1 oy eklenir. Döngü saf Python'dur (hiçbir vektörleştirme yok); oylama matrisi satır öncelikli düz bir dizi olarak tutulur — §6'daki GPU çekirdeği de tam olarak bu düzeni kullanır.
# 3. Eşik: oyu `ESIK = 60`'ı geçen hücreler aday olur (OpenCV ile aynı eşik, adil karşılaştırma için).
# 4. **Tepe bastırma:** adaylar oy sayısına göre büyükten küçüğe dolaşılır; önce 3×3 komşuluğunda yerel maksimum olmayanlar atılır, sonra daha önce kabul edilmiş bir doğruyla **aynı kenarı** temsil eden aday bastırılır. "Aynı kenar" ölçütü (ρ, θ) uzayında değil görüntüde tanımlıdır: açı farkı ≤ 3° **ve** iki doğrunun görüntü içindeki en kısa uzaklığı ≤ 6 piksel (görüntü içinde kesişiyorlarsa bu uzaklık 0'dır). Böylece θ'daki 1°'lik farkın ρ'yu 9 piksel kaydırdığı uzak kenarlar da doğru bastırılır, ama 12 piksel aralıklı paralel şerit kenarları ayrı kalır.

# %%
N_TETA = 180
TETA = np.deg2rad(np.arange(N_TETA, dtype=np.float64))
COS_T = np.cos(TETA)                   # tablolar bir kez hesaplanır
SIN_T = np.sin(TETA)
RHO_MAX = int(math.ceil(math.hypot(H, W)))
N_RHO = 2 * RHO_MAX + 1


def hough_dogru_dongu(kenar, rho_max=None):
    """AÇIK oylama döngüsü (saf Python). Dönüş: A[ρ + rho_max, θ_indeksi] (int64, (2·rho_max+1) × N_TETA).
    rho_max verilmezse görüntünün köşegeninden hesaplanır (sentetik görüntüde 725)."""
    h, w = kenar.shape
    if rho_max is None:
        rho_max = int(math.ceil(math.hypot(h, w)))
    n_rho = 2 * rho_max + 1
    ys, xs = np.nonzero(kenar)
    cos_l, sin_l = COS_T.tolist(), SIN_T.tolist()       # tablolar (Python float = float64)
    A = [0] * (n_rho * N_TETA)                          # satır öncelikli düz oylama matrisi
    floor = math.floor
    for x, y in zip(xs.tolist(), ys.tolist()):          # her kenar pikseli
        for t in range(N_TETA):                         # her θ
            v = x * cos_l[t] + y * sin_l[t]             # ρ = x cos θ + y sin θ
            r = floor(v + 0.5) + rho_max                # en yakın tamsayı ρ, negatif ρ için kaydırma
            A[r * N_TETA + t] += 1                      # oy
    return np.array(A, dtype=np.int64).reshape(n_rho, N_TETA)


def hough_dogru_numpy(kenar):
    """Aynı oylamanın vektörize NumPy hâli (doğrulama ve süre karşılaştırması için)."""
    ys, xs = np.nonzero(kenar)
    v = xs[:, None].astype(np.float64) * COS_T[None, :] + ys[:, None].astype(np.float64) * SIN_T[None, :]
    r = np.floor(v + 0.5).astype(np.int64) + RHO_MAX
    idx = (r * N_TETA + np.arange(N_TETA)[None, :]).ravel()
    return np.bincount(idx, minlength=N_RHO * N_TETA).reshape(N_RHO, N_TETA)


AKU = hough_dogru_dongu(KENAR)
AKU_NP = hough_dogru_numpy(KENAR)
n_kenar = int(np.count_nonzero(KENAR))
print(f"Kenar pikseli: {n_kenar}, toplam oy: {AKU.sum()} (= {n_kenar} × {N_TETA}), matris {AKU.shape}, en büyük hücre {AKU.max()}")
print(f"Döngü ↔ NumPy: farklı hücre = {int((AKU != AKU_NP).sum())}, en büyük |fark| = {int(np.abs(AKU - AKU_NP).max())}")

# OpenCV ile hücre hücre doğrulama: HoughLinesWithAccumulator her doğru için oy sayısını da döndürür
cv_aku = cv2.HoughLinesWithAccumulator(KENAR, 1, np.pi / 180, 30).reshape(-1, 3)
fark = np.array([AKU[int(round(r)) + RHO_MAX, int(round(np.rad2deg(t))) % N_TETA] - v for r, t, v in cv_aku])
print(f"OpenCV'nin oy verdiği {len(fark)} hücre (oy ≥ 30) ile karşılaştırma: en büyük |fark| = {np.abs(fark).max():.0f}, "
      f"ortalama |fark| = {np.abs(fark).mean():.4f}, farklı hücre = {int((fark != 0).sum())}")


# %%
def ayni_kenar_mi(l1, l2, boyut=(H, W), aci_tol=3.0, px_tol=6.0):
    """Açı farkı küçük VE iki doğru görüntü içinde birbirine px_tol'den yakın (veya kesişiyor) mu?"""
    if aci_farki(l1[1], l2[1]) > aci_tol:
        return False
    uc = dogru_kirp(l1[0], l1[1], boyut[1], boyut[0])
    if uc is None:
        return False
    # l1'in görüntü içindeki parçası boyunca l2'ye işaretli uzaklık doğrusal değişir → uçlara bakmak yeterli
    d = [p[0] * math.cos(l2[1]) + p[1] * math.sin(l2[1]) - l2[0] for p in uc]
    return (d[0] * d[1] <= 0) or min(abs(d[0]), abs(d[1])) <= px_tol


def dogru_tepeleri(A, esik, boyut=(H, W), en_fazla=50):
    """Eşik + yerel maksimum + geometrik tepe bastırma. [(ρ, θ, oy), ...] (oya göre azalan).
    boyut: kenar görüntüsünün (yükseklik, genişlik); ρ_max matrisin satır sayısından okunur."""
    n_rho = A.shape[0]
    rho_max = (n_rho - 1) // 2
    rr, tt = np.nonzero(A >= esik)
    oylar = A[rr, tt]
    sira = np.argsort(-oylar, kind="stable")
    kabul = []
    for k in sira:
        r, t = rr[k], tt[k]
        # 3×3 yerel maksimum (θ ekseninde 0° ile 179° komşudur ve ρ işaret değiştirir)
        komsu = []
        for dr in (-1, 0, 1):
            for dt in (-1, 0, 1):
                t2, r2 = t + dt, r + dr
                if t2 < 0 or t2 >= N_TETA:
                    t2 %= N_TETA; r2 = 2 * rho_max - r2
                if 0 <= r2 < n_rho:
                    komsu.append(A[r2, t2])
        if A[r, t] < max(komsu):
            continue
        aday = (float(r - rho_max), float(TETA[t]))
        if any(ayni_kenar_mi(aday, (k2[0], k2[1]), boyut) for k2 in kabul):
            continue
        kabul.append((aday[0], aday[1], int(A[r, t])))
        if len(kabul) >= en_fazla:
            break
    return kabul


ESIK = 60
TEPELER = dogru_tepeleri(AKU, ESIK)
benim = [(r, t) for r, t, _ in TEPELER]
ben_atama, ben_ozet = dogru_eslestir(benim)
print(f"Eşik {ESIK}: {int((AKU >= ESIK).sum())} aday hücre → tepe bastırma sonrası {len(TEPELER)} doğru")
print(f"{'#':>2} | {'ρ':>6} | {'θ (°)':>6} | {'oy':>4} | eşleşen gerçek doğru (ρ, θ)")
for i, ((r, t, v), a) in enumerate(zip(TEPELER, ben_atama)):
    g = f"D{a}: ({GT_DOGRU[a]['rho']:7.2f}, {np.rad2deg(GT_DOGRU[a]['teta']):6.2f}°)" if a >= 0 else "YOK"
    print(f"{i:>2} | {r:6.0f} | {np.rad2deg(t):6.0f} | {v:4d} | {g}")
print(f"\nKendi dedektörüm: gerçek {ben_ozet['bulunan']}/9, tekrar {ben_ozet['tekrar']}, yanlış {ben_ozet['yanlis']}, "
      f"ort. açı hatası {ben_ozet['ort_aci']:.2f}°, orta nokta uzaklığı {ben_ozet['ort_px']:.2f} px")
print(f"Aynı eşikte cv2.HoughLines: gerçek {cv_ozet['bulunan']}/9, tekrar {cv_ozet['tekrar']}, yanlış {cv_ozet['yanlis']}")
SURELER["Kendi doğru (Python döngüsü)"] = sure_olc(hough_dogru_dongu, KENAR, tekrar=5)
SURELER["Kendi doğru (NumPy)"] = sure_olc(hough_dogru_numpy, KENAR, tekrar=21)
SURELER["Tepe bulma"] = sure_olc(dogru_tepeleri, AKU, ESIK, tekrar=5)
OZET["Kendi doğru dedektörü"] = ben_ozet
print(f"Süre: oylama döngüsü {SURELER['Kendi doğru (Python döngüsü)']:.0f} ms, NumPy {SURELER['Kendi doğru (NumPy)']:.1f} ms, "
      f"tepe bulma {SURELER['Tepe bulma']:.1f} ms")

# %%
# Oylama matrisi: log ölçekli resim olarak kaydet (tam çözünürlük, her θ sütunu 4 piksel genişlikte)
log_aku = np.log1p(AKU.astype(np.float64))
gor = (255 * log_aku / log_aku.max()).astype(np.uint8)
gor = cv2.applyColorMap(np.repeat(gor, 4, axis=1), cv2.COLORMAP_INFERNO)
cv2.imwrite(str(OUT / "02_akumulator_log.png"), gor)

fig, ax = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.25, 1]})
im = ax[0].imshow(log_aku, cmap="inferno", aspect="auto", extent=[-0.5, 179.5, RHO_MAX + 0.5, -RHO_MAX - 0.5])
fig.colorbar(im, ax=ax[0], label="log(1 + oy)")
ax[0].scatter([np.rad2deg(g["teta"]) for g in GT_DOGRU], [g["rho"] for g in GT_DOGRU], s=160,
              facecolors="none", edgecolors="cyan", linewidths=1.5, label="gerçek doğrular")
ax[0].scatter([np.rad2deg(t) for _, t, _ in TEPELER], [r for r, _, _ in TEPELER], marker="x", c="lime", s=50,
              label="bulunan tepeler")
ax[0].set_xlabel("θ (derece)"); ax[0].set_ylabel("ρ (piksel)")
ax[0].set_title("(ρ, θ) oylama matrisi — log ölçek"); ax[0].legend(loc="lower left")
# yakın plan: dikdörtgenin kısa kenarları ve şeridin iki paralel kenarı
ax[1].imshow(log_aku[RHO_MAX + 380:RHO_MAX + 560, 55:85], cmap="inferno", aspect="auto",
             extent=[54.5, 84.5, 560 + 0.5, 380 - 0.5])
for g in GT_DOGRU:
    if 380 < g["rho"] < 560 and 55 < np.rad2deg(g["teta"]) < 85:
        ax[1].scatter(np.rad2deg(g["teta"]), g["rho"], s=200, facecolors="none", edgecolors="cyan", linewidths=1.5)
ax[1].set_xlabel("θ (derece)"); ax[1].set_ylabel("ρ (piksel)")
ax[1].set_title("Yakın plan: θ 55–85°, ρ 380–560\n(şeridin iki paralel kenarı ve dikdörtgenin uzun kenarları)")
goster(fig, "02_akumulator_yorumlu.png")

r3 = taban.copy()
for (rho, teta, _), a in zip(TEPELER, ben_atama):
    sonsuz_dogru_ciz(r3, rho, teta, (255, 128, 0) if a >= 0 else (0, 0, 255), 1)
cv2.imwrite(str(OUT / "02_kendi_dogrular.png"), r3)
fig, ax = plt.subplots(1, 2, figsize=(13, 6.5))
ax[0].imshow(rgb(r1)); ax[0].set_title(f"cv2.HoughLines, eşik {ESIK}: {len(cv_lines)} doğru ({cv_ozet['tekrar']} tekrar)")
ax[1].imshow(rgb(r3)); ax[1].set_title(f"Kendi dedektörüm, eşik {ESIK}: {len(TEPELER)} doğru ({ben_ozet['tekrar']} tekrar)")
for a in ax:
    a.set_xlabel("x (piksel)"); a.set_ylabel("y (piksel)")
goster(fig, "02_kendi_vs_opencv.png")

# %% [markdown]
# **Oylama matrisinin yorumu.** Her kenar pikseli (ρ, θ) düzleminde bir sinüs eğrisi çizer (ρ = x cos θ + y sin θ = √(x²+y²)·cos(θ − φ)); aynı doğru üzerindeki piksellerin eğrileri tek bir noktada kesişir ve orada parlak bir tepe oluşur. Resimde:
# * Dokuz parlak nokta dokuz gerçek doğrudur (camgöbeği halkalar gerçek değerler, yeşil çarpılar bulunan tepeler — üst üste oturuyorlar). Her tepe θ yönünde "kelebek" biçiminde yayılır: kenar ne kadar uzunsa tepe o kadar keskin ve parlaktır.
# * Yakın planda θ ≈ 68°'de, ρ ≈ 412 ve ρ ≈ 425'te yan yana iki tepe görülüyor: bunlar şeridin 12 piksel aralıklı iki **paralel** kenarıdır (aynı θ, farklı ρ). θ ≈ 76°'deki iki tepe dikdörtgenin uzun kenarlarıdır (84 piksel aralık).
# * Çemberler tek bir noktada toplanmaz: her çember, sinüslerin zarfı olan iki geniş, parlak bant oluşturur (merkezin sinüsü ± yarıçap). Bu bantlar "sahte doğru" oylarının kaynağıdır ama en yüksek değerleri 50'nin altında kaldığı için eşik 60 onları eler.
# * Matrisin üst ve alt köşeleri boştur: |ρ| hiçbir θ için görüntü köşegenini aşamaz.
#
# **Karşılaştırma.** Kendi dedektörüm 9 gerçek doğrunun 9'unu **tekrarsız ve yanlışsız** buldu (33 aday hücreden 9 doğru); ortalama açı hatası 0,24°, gerçek kenarın orta noktasının bulunan doğruya ortalama uzaklığı 0,37 piksel. Aynı eşikteki `cv2.HoughLines` de 9'u buluyor ama 8 tekrar ve 2 yanlış üretiyor. Fark, oylamadan değil tepe seçiminden geliyor: oylama matrisim OpenCV'ninkiyle hücre hücre karşılaştırıldığında (`HoughLinesWithAccumulator`) yalnızca birkaç hücrede ±1 fark var (OpenCV sin/cos tablolarını `float` ile tutuyor, ben `double`). Saf Python döngüsü (≈ 130–165 ms) NumPy'dan (≈ 8–13 ms) 10–20 kat yavaş ama birebir aynı matrisi veriyor (0 farklı hücre).

# %% [markdown]
# ## 3. Madde 3 — `cv2.HoughCircles`
#
# **Kenar aşaması (Canny + median):** §0.2'deki Canny 50/150 + median kenar haritası çemberleri açıkça gösteriyor (yukarıdaki şekiller). Ancak `cv2.HoughCircles(HOUGH_GRADIENT)` girdi olarak **gri görüntü** ister: kendi içinde Canny uygular ve merkez oylaması için her kenar pikselinin **Sobel gradyan yönünü** kullanır (merkez, kenarın normali üzerindedir). İkili kenar haritasında gradyan yönü bilgisi bozulur (ince bir çizginin iki yanında ters yönlü gradyanlar oluşur). Bu yüzden HoughCircles'a görüntünün **median ile yumuşatılmış** hâli (`cv2.medianBlur(gri, 5)`) verilir; median kenarları keskin tutarken gürültüyü bastırır. Karşılaştırma için aynı fonksiyon ikili kenar haritasına da uygulanıp sonuç tabloda gösteriliyor.
#
# **Parametreler:**
# * `method = cv2.HOUGH_GRADIENT`: gradyan yönlü 2 aşamalı Hough (önce 2B merkez oylaması, sonra her merkez için yarıçap).
# * `dp = 1`: merkez oylama matrisinin çözünürlüğü görüntüyle aynı (dp = 2 olsaydı matris yarı çözünürlükte olurdu; daha hızlı ama merkez daha kaba).
# * `minDist = 50`: bulunan iki çemberin merkezleri arasında olması gereken en küçük uzaklık; daha yakın merkezlerden yalnızca en güçlüsü tutulur. Görüntüde birbirinden ayrı iki nesnenin merkezleri en az 148 piksel uzaktır. minDist = 20 iken eş merkezli halkaların arasındaki gri bantlarda gerçek merkezden 20–30 piksel uzakta sahte merkezler beliriyor (aşağıdaki tablo); 50 bunları bastırır. Önemli sonuç: **eş merkezli çemberlerin merkezi aynı olduğu için bu fonksiyon bir merkezde yalnızca bir çember döndürebilir.**
# * `param1 = 150`: içerideki Canny'nin üst eşiği (alt eşik otomatik olarak param1/2 = 75).
# * `param2 = 20`: merkez oylama matrisindeki eşik (birikmiş oy). Küçükse sahte çember artar, büyükse zayıf (küçük) çemberler kaybolur; aşağıdaki taramada minDist = 50 ile 16–22 arası aynı sonucu verdi, 25 ve üstünde r = 26'lık küçük disk kayboldu. 20 seçildi.
# * `minRadius = 12`, `maxRadius = 92`: aranan yarıçap aralığı (gerçek yarıçaplar 18–86).
#
# Çizim: çemberler **yeşil**, merkezler **kırmızı** (farklı renk).

# %%
def cember_eslestir(tespitler, gt=GT_CEMBER, tol_merkez=3.0, tol_r=3.0):
    """tespitler: [(x, y, r), ...]. Her gerçek çembere en yakın uygun tespit atanır."""
    kullanildi = set()
    hata_m, hata_r = [], []
    bulunan = 0
    for cx, cy, r, _ in gt:
        en_iyi, en_iyi_d = -1, 1e9
        for k, (x, y, rr) in enumerate(tespitler):
            dm = math.hypot(x - cx, y - cy)
            if dm <= tol_merkez and abs(rr - r) <= tol_r and dm + abs(rr - r) < en_iyi_d and k not in kullanildi:
                en_iyi, en_iyi_d = k, dm + abs(rr - r)
        if en_iyi >= 0:
            kullanildi.add(en_iyi); bulunan += 1
            x, y, rr = tespitler[en_iyi]
            hata_m.append(math.hypot(x - cx, y - cy)); hata_r.append(abs(rr - r))
    return {"bulunan": bulunan, "gt": len(gt), "yanlis": len(tespitler) - len(kullanildi),
            "ort_merkez": float(np.mean(hata_m)) if hata_m else float("nan"),
            "ort_r": float(np.mean(hata_r)) if hata_r else float("nan")}


GRI_MEDYAN = cv2.medianBlur(GRI, 5)


def opencv_cember(girdi, param2, min_dist=50):
    c = cv2.HoughCircles(girdi, cv2.HOUGH_GRADIENT, dp=1, minDist=min_dist, param1=150, param2=param2,
                         minRadius=12, maxRadius=92)
    return [] if c is None else [tuple(map(float, v)) for v in c.reshape(-1, 3)]


print(f"{'girdi':>14} | {'minDist':>7} | {'param2':>6} | {'çember':>6} | {'doğru':>5} | {'yanlış':>6}")
for ad, girdi, md in [("median gri", GRI_MEDYAN, 20), ("median gri", GRI_MEDYAN, 50), ("kenar haritası", KENAR, 50)]:
    for p2 in [16, 20, 22, 25, 30]:
        c = opencv_cember(girdi, p2, md)
        o = cember_eslestir(c)
        print(f"{ad:>14} | {md:>7} | {p2:>6} | {len(c):>6} | {o['bulunan']:>3}/9 | {o['yanlis']:>6}")

P2, MIN_DIST = 20, 50
CV_CEMBER = opencv_cember(GRI_MEDYAN, P2, MIN_DIST)
cvc_ozet = cember_eslestir(CV_CEMBER)
print(f"\nSeçilen minDist = {MIN_DIST}, param2 = {P2}: {len(CV_CEMBER)} çember, gerçek {cvc_ozet['bulunan']}/9, yanlış {cvc_ozet['yanlis']}, "
      f"ort. merkez hatası {cvc_ozet['ort_merkez']:.2f} px, ort. |Δr| {cvc_ozet['ort_r']:.2f} px")
for x, y, r in CV_CEMBER:
    print(f"   merkez ({x:6.1f}, {y:6.1f})  r = {r:5.1f}")
c1 = opencv_cember(GRI_MEDYAN, P2, min_dist=1)
o1 = cember_eslestir(c1)
print(f"minDist = 1 yapılırsa: {len(c1)} çember, gerçek {o1['bulunan']}/9 eşleşiyor ama {o1['yanlis']} yanlış çemberin arasında "
      f"(merkezler halkaların arasına dağılıyor) — kullanılabilir bir sonuç değil.")
SURELER["cv2.HoughCircles"] = sure_olc(opencv_cember, GRI_MEDYAN, P2, tekrar=21)
OZET["cv2.HoughCircles"] = cvc_ozet

r4 = taban.copy()
for x, y, r in CV_CEMBER:
    cv2.circle(r4, (int(round(x)), int(round(y))), int(round(r)), (0, 255, 0), 2, cv2.LINE_AA)     # çember: yeşil
    cv2.circle(r4, (int(round(x)), int(round(y))), 3, (0, 0, 255), -1)                              # merkez: kırmızı
cv2.imwrite(str(OUT / "03_houghcircles.png"), r4)
fig, ax = plt.subplots(1, 2, figsize=(13, 6.5))
ax[0].imshow(GRI_MEDYAN, cmap="gray"); ax[0].set_title("HoughCircles girdisi: 5×5 median gri görüntü")
ax[1].imshow(rgb(r4)); ax[1].set_title(f"cv2.HoughCircles (minDist={MIN_DIST}, param2={P2}): {len(CV_CEMBER)} çember\nçember yeşil, merkez kırmızı")
for a in ax:
    a.set_xlabel("x (piksel)"); a.set_ylabel("y (piksel)")
goster(fig, "03_opencv_cemberler.png")

# %% [markdown]
# **Yorum.** Tarama tablosu iki parametrenin etkisini açıkça gösteriyor: minDist = 20 iken param2 küçüldükçe eş merkezli kümelerin halkaları arasında sahte merkezler beliriyor (param2 = 16'da 12 yanlış); minDist = 50 bunların hepsini bastırıyor; param2 ≥ 25 ise r = 26'lık küçük diski kaybettiriyor. Seçilen değerlerle `HoughCircles` dört ayrı merkezin dördünü de buldu, yanlış yok (ortalama merkez hatası 0,71 px, yarıçap hatası 0,27 px), ama 9 çemberden yalnızca **4**'ünü döndürdü: her eş merkezli kümeden sadece bir halka (A kümesinde r ≈ 64, B kümesinde r ≈ 60). Sebep algoritmanın yapısıdır: önce 2B merkez bulunur, `minDist` aynı noktadaki ikinci merkezi engeller ve her merkez için yalnızca en çok desteklenen **tek yarıçap** seçilir. `minDist = 1` denemesinde iç halkaların çoğu listeye girse de (8/9) 371 sahte çemberin arasında kalıyor; yani eş merkezli halkalar bu fonksiyonla güvenilir biçimde ayrılamıyor. İkili kenar haritasını doğrudan girdi yapmak ise (tablodaki son blok) gradyan yönleri bozulduğu için daha az doğru ve daha çok sahte çember veriyor. Eş merkezli halkaları bulmak için §4 ve §5'teki 3B oylama gerekiyor.

# %% [markdown]
# ## 4. Madde 4 — Kendi Hough çember dedektörüm (3B oylama matrisi)
#
# **Parametrizasyon:** merkezi (a, b), yarıçapı r olan çember: x = a + r cos α, y = b + r sin α. Bir kenar pikseli (x, y) ve bir r için olası merkezler, (x, y) etrafında r yarıçaplı bir çemberdir: (a, b) = (x − r cos α, y − r sin α). Oylama matrisi 3 boyutludur: **`A[r, b, a]`** (yarıçap × satır × sütun).
#
# **Algoritma:**
# 1. **Açı tablosu bir kez:** α = 0, 0,5°, …, 359,5° (720 açı) için cos α ve sin α bir kez hesaplanır.
# 2. Her yarıçap için **oy şablonu**: (round(r cos α), round(r sin α)) kaydırmalarının tekrarsız kümesi. Tekilleştirme sayesinde bir piksel aynı (r, a, b) hücresine iki kez oy veremez. Şablon büyüklüğü T(r) ≈ 7·r'dir (yarıçap r'deki dijital çemberin hücre sayısı).
# 3. **Oylama:** her kenar pikseli × her yarıçap × şablondaki her kaydırma için `A[r, y − dy, x − dx] += 1`. Bu üçlü döngü açıkça yazılmıştır ve Numba ile derlenir (aynı kod `py_func` ile saf Python olarak da çalıştırılıp birebir aynı sonucu verdiği gösterilir). Aynı oylama ayrıca her yarıçap için `np.bincount` ile vektörize edilmiştir; iki sürümün matrisleri tamamen eşittir.
# 4. **Oy oranı eşiği:** oran = A[r, b, a] / T(r) = "bu çemberin ne kadarının kenar olarak görüldüğü". Yarıçaptan bağımsızdır; tam görülen bir çemberde ≈ 0,85 çıkar. Eşik: **0,5** (çemberin en az yarısı).
# 5. **3B yerel maksimum:** eşiği geçen hücre, r ± 2, b ± 3, a ± 3 komşuluğundaki oranların en büyüğü olmalıdır; düzlük (eşit tepe) durumları için ayrıca merkezi ≤ 4 px ve yarıçapı ≤ 4 px yakın olan daha zayıf adaylar bastırılır.

# %%
N_ACI = 720
ACI = np.arange(N_ACI, dtype=np.float64) * (2.0 * np.pi / N_ACI)
COS_A, SIN_A = np.cos(ACI), np.sin(ACI)            # açı tablosu: bir kez
YARICAPLAR = np.arange(12, 93)                      # 12 … 92 piksel, 81 yarıçap


def sablon_olustur(yaricaplar):
    """Her yarıçap için tekrarsız (dx, dy) kaydırmaları; düz dizilerde art arda, BAS[k]:BAS[k+1] aralığında."""
    dxl, dyl, bas = [], [], [0]
    for r in yaricaplar:
        k = np.unique(np.stack([np.rint(r * COS_A), np.rint(r * SIN_A)], axis=1).astype(np.int32), axis=0)
        dxl.append(k[:, 0]); dyl.append(k[:, 1]); bas.append(bas[-1] + len(k))
    return np.concatenate(dxl), np.concatenate(dyl), np.array(bas, dtype=np.int64)


@njit(cache=False)
def hough_cember_dongu(xs, ys, DX, DY, BAS, h, w):
    """AÇIK üçlü oylama döngüsü: kenar pikseli × yarıçap × şablondaki açı. Dönüş A[r, b, a] (int32)."""
    n_r = BAS.shape[0] - 1
    A = np.zeros((n_r, h, w), np.int32)
    for i in range(xs.shape[0]):                 # her kenar pikseli
        x = xs[i]; y = ys[i]
        for k in range(n_r):                     # her yarıçap
            for j in range(BAS[k], BAS[k + 1]):  # şablondaki her (r cos α, r sin α)
                a = x - DX[j]
                b = y - DY[j]
                if a >= 0 and a < w and b >= 0 and b < h:
                    A[k, b, a] += 1
    return A


def hough_cember_vektor(xs, ys, DX, DY, BAS, h, w):
    """Aynı oylama, her yarıçap için tek bir np.bincount ile (vektörize)."""
    n_r = len(BAS) - 1
    A = np.zeros((n_r, h, w), np.int32)
    for k in range(n_r):
        dx, dy = DX[BAS[k]:BAS[k + 1]], DY[BAS[k]:BAS[k + 1]]
        a = xs[:, None] - dx[None, :]
        b = ys[:, None] - dy[None, :]
        m = (a >= 0) & (a < w) & (b >= 0) & (b < h)
        A[k] = np.bincount((b[m] * w + a[m]).astype(np.int64), minlength=h * w).reshape(h, w)
    return A


DX, DY, BAS = sablon_olustur(YARICAPLAR)
T_R = np.diff(BAS)
print("Şablon büyüklüğü T(r): " + ", ".join(f"r={r}: {t}" for r, t in zip(YARICAPLAR[[0, 20, 40, 60, 80]], T_R[[0, 20, 40, 60, 80]]))
      + f"  (T/r ≈ {np.mean(T_R / YARICAPLAR):.2f})")
ys_k, xs_k = np.nonzero(KENAR)
xs_k, ys_k = xs_k.astype(np.int32), ys_k.astype(np.int32)

# 1) Doğruluk kanıtı A: aynı fonksiyonun saf Python hâli (py_func) ile Numba hâli küçük bir kesitte birebir aynı mı?
kesit = KENAR[250:335, 200:290]                     # (245, 290) r = 26 diskini içeren kesit
yk, xk = np.nonzero(kesit)
dx_s, dy_s, bas_s = sablon_olustur(np.arange(22, 31))
t0 = time.perf_counter()
A_py = hough_cember_dongu.py_func(xk.astype(np.int32), yk.astype(np.int32), dx_s, dy_s, bas_s, *kesit.shape)
t_py = time.perf_counter() - t0
A_nb = hough_cember_dongu(xk.astype(np.int32), yk.astype(np.int32), dx_s, dy_s, bas_s, *kesit.shape)
print(f"Kesit testi ({len(xk)} kenar pikseli, 9 yarıçap): saf Python {1000 * t_py:.0f} ms; "
      f"Python ↔ Numba farklı hücre = {int((A_py != A_nb).sum())}, en çok oy {A_py.max()} "
      f"(r = {22 + np.unravel_index(A_py.argmax(), A_py.shape)[0]})")

# 2) Tüm görüntü: Numba döngüsü ve vektörize sürüm
A3 = hough_cember_dongu(xs_k, ys_k, DX, DY, BAS, H, W)
A3_vek = hough_cember_vektor(xs_k.astype(np.int64), ys_k.astype(np.int64), DX, DY, BAS, H, W)
print(f"Tam görüntü: A{A3.shape} ({A3.nbytes / 2**20:.0f} MB), toplam oy {int(A3.sum(dtype=np.int64)):,}; "
      f"döngü ↔ vektörize farklı hücre = {int((A3 != A3_vek).sum())}")
del A3_vek
SURELER["Kendi çember (Numba döngüsü)"] = sure_olc(hough_cember_dongu, xs_k, ys_k, DX, DY, BAS, H, W, tekrar=3)
SURELER["Kendi çember (vektörize)"] = sure_olc(hough_cember_vektor, xs_k.astype(np.int64), ys_k.astype(np.int64),
                                               DX, DY, BAS, H, W, tekrar=1, isinma=0)
print(f"Süre: Numba döngüsü {SURELER['Kendi çember (Numba döngüsü)']:.0f} ms, vektörize {SURELER['Kendi çember (vektörize)']:.0f} ms")


# %%
def cember_tepeleri(A, T, yaricaplar, oran_esik=0.5, pr=2, pxy=3, bastir=4.0):
    """Oy oranı eşiği + 3B yerel maksimum + yakın tepe bastırma. [(a, b, r, oran), ...]"""
    esik_oy = np.ceil(oran_esik * T).astype(np.int64)
    adaylar = np.argwhere(A >= esik_oy[:, None, None])               # (k, b, a)
    n_r, h, w = A.shape
    sonuc = []
    for k, b, a in adaylar:
        oran = A[k, b, a] / T[k]
        k0, k1 = max(k - pr, 0), min(k + pr + 1, n_r)
        b0, b1 = max(b - pxy, 0), min(b + pxy + 1, h)
        a0, a1 = max(a - pxy, 0), min(a + pxy + 1, w)
        komsu = A[k0:k1, b0:b1, a0:a1] / T[k0:k1, None, None]
        if oran >= komsu.max():                                       # 3B yerel maksimum
            sonuc.append((int(a), int(b), int(yaricaplar[k]), float(oran)))
    sonuc.sort(key=lambda c: -c[3])
    kabul = []
    for c in sonuc:                                                   # eşit tepeleri (düzlükleri) tekle
        if all(math.hypot(c[0] - d[0], c[1] - d[1]) > bastir or abs(c[2] - d[2]) > bastir for d in kabul):
            kabul.append(c)
    return kabul, len(adaylar)


ORAN_ESIK = 0.5
CEMBERLER, n_aday = cember_tepeleri(A3, T_R, YARICAPLAR, ORAN_ESIK)
ben_c_ozet = cember_eslestir([(a, b, r) for a, b, r, _ in CEMBERLER])
print(f"Oran ≥ {ORAN_ESIK}: {n_aday} aday hücre → yerel maksimum + bastırma sonrası {len(CEMBERLER)} çember")
print(f"{'a':>4} {'b':>4} {'r':>3} | {'oran':>5} | en yakın gerçek çember")
for a, b, r, o in CEMBERLER:
    g = min(GT_CEMBER, key=lambda g: math.hypot(g[0] - a, g[1] - b) + abs(g[2] - r))
    print(f"{a:>4} {b:>4} {r:>3} | {o:5.3f} | ({g[0]}, {g[1]}) r={g[2]} küme {g[3]}  → merkez hatası "
          f"{math.hypot(g[0] - a, g[1] - b):.1f} px, Δr = {r - g[2]:+d}")
print(f"\nKendi 3B dedektörüm: gerçek {ben_c_ozet['bulunan']}/9, yanlış {ben_c_ozet['yanlis']}, "
      f"ort. merkez hatası {ben_c_ozet['ort_merkez']:.2f} px, ort. |Δr| {ben_c_ozet['ort_r']:.2f} px")
gt_disi = A3 / T_R[:, None, None].astype(np.float32)
for cx, cy, r, _ in GT_CEMBER:                     # gerçek çemberlerin ±3 komşuluğunu dışarıda bırak
    k = r - YARICAPLAR[0]
    gt_disi[max(k - 3, 0):k + 4, cy - 3:cy + 4, cx - 3:cx + 4] = 0
print(f"Gerçek çemberlerin komşulukları dışındaki en yüksek oran: {gt_disi.max():.3f} (eşik {ORAN_ESIK})")
del gt_disi
SURELER["Tepe bulma (çember)"] = sure_olc(cember_tepeleri, A3, T_R, YARICAPLAR, ORAN_ESIK, tekrar=3)
OZET["Kendi 3B çember dedektörü"] = ben_c_ozet

# %%
r5 = taban.copy()
for a, b, r, _ in CEMBERLER:
    cv2.circle(r5, (a, b), r, (0, 255, 255), 2, cv2.LINE_AA)        # çember: sarı
    cv2.circle(r5, (a, b), 3, (255, 0, 255), -1)                    # merkez: mor
cv2.imwrite(str(OUT / "04_kendi_cemberler.png"), r5)

fig = plt.figure(figsize=(18, 10))
g = fig.add_gridspec(2, 4)
ax0 = fig.add_subplot(g[:, :2]); ax0.imshow(rgb(r5))
ax0.set_title(f"Kendi 3B Hough çember dedektörüm: {len(CEMBERLER)} çember (sarı), merkezler (mor)")
ax0.set_xlabel("x (piksel)"); ax0.set_ylabel("y (piksel)")
for i, r in enumerate([20, 33, 64]):
    ax = fig.add_subplot(g[0, 2 + i % 2] if i < 2 else g[1, 2])
    im = ax.imshow(A3[r - YARICAPLAR[0]] / T_R[r - YARICAPLAR[0]], cmap="viridis", vmin=0, vmax=0.9)
    ax.set_title(f"Oylama dilimi A[r={r}] / T(r)"); ax.set_xlabel("a (merkez x)"); ax.set_ylabel("b (merkez y)")
    fig.colorbar(im, ax=ax, fraction=0.046)
ax = fig.add_subplot(g[1, 3])
for (cx, cy), et in [((375, 135), "A kümesi merkezi"), ((118, 375), "B kümesi merkezi"), ((415, 415), "tek disk (415,415)")]:
    ax.plot(YARICAPLAR, A3[:, cy, cx] / T_R, label=et)
ax.axhline(ORAN_ESIK, color="k", ls="--", lw=1, label="eşik 0,5")
ax.set_xlabel("r (piksel)"); ax.set_ylabel("oy oranı A / T(r)"); ax.set_title("Merkez hücresinde yarıçap profili")
ax.legend(fontsize=8)
goster(fig, "04_kendi_cemberler_ve_dilimler.png")

# %% [markdown]
# **Yorum.** 3B oylama 9 gerçek çemberin **9'unu** da buldu, yanlış tespit yok; merkez ve yarıçap hataları bu görüntüde 0 pikseldir (eşleştirme toleransı 3 piksel olduğu hâlde). Gerçek çemberlerde oy oranı 0,81–0,91; gerçek çemberlerin komşulukları dışındaki en yüksek oran ise 0,28, yani eşik 0,5 iki tarafa da geniş pay bırakıyor. Yarıçap profili grafiği yöntemin neden eş merkezli halkaları ayırabildiğini gösteriyor: A kümesinin merkez hücresinde r = 20, 42, 64, 86'da dört ayrı keskin tepe var; `HoughCircles` ise her merkez için tek yarıçap seçtiğinden bunların yalnızca birini döndürebiliyordu. Dilimlerde (A[r]/T(r)) doğru yarıçaplı çemberin merkezi parlak bir nokta, yanlış yarıçaplı çemberler ise merkez etrafında halka şeklinde dağınık oylar olarak görünüyor. Bedeli bellek ve zamandır: 81 × 512 × 512 hücrelik matris 81 MB'tır ve 123 milyon oyluk oylama Numba ile bile ≈ 0,7–0,9 s sürer — `HoughCircles`'ın birkaç milisaniyesinden yüzlerce kat yavaş (vektörize NumPy sürümü ≈ 2,5–2,8 s). Numba döngüsü, saf Python hâli ve vektörize sürüm birebir aynı matrisi verdi (0 farklı hücre).

# %% [markdown]
# ## 5. Madde 5 — Kendi eş merkezli çember dedektörüm (eş merkezlilik oylamanın içinde)
#
# Eş merkezli çemberleri "önce çemberleri bul, sonra merkezlerine göre grupla" şeklinde sonradan değil, **oylama sırasında** yakalıyorum:
#
# 1. **Gradyan yönlü oylama:** bir kenar pikselinin ait olduğu çemberin merkezi, o pikseldeki gradyan doğrultusu (kenarın normali) üzerindedir. Gradyan açısı φ, Sobel ile bulunur ve 720'lik açı tablosunda en yakın indekse k₀ yuvarlanır. Piksel, her r için yalnızca α ∈ [k₀ − 4, k₀ + 4] (±2°) açılarında **ve** bunların 180° tersinde oy verir; çünkü hedef tahtasındaki halkalar dönüşümlü açık/koyu olduğu için gradyan bazı halkalarda merkeze, bazılarında dışarı doğrudur.
# 2. **Aynı döngüde iki matris:** her oy hem 3B matrise `A[r, b, a] += 1` hem de **ortak 2B merkez haritasına** `C[b, a] += 1 / (2πr)` eklenir. 2πr, r yarıçaplı tam bir çemberin çevresidir; bu ağırlık sayesinde her tam halka merkeze **yarıçapından bağımsız olarak aynı katkıyı** yapar. Bir noktada C'nin değeri, o noktayı merkez kabul eden halkaların sayısıyla orantılı büyür — eş merkezlilik ölçüsü budur ve hiçbir sonradan gruplama gerektirmez.
# 3. **Halka birimi:** Kenar konumu ve gradyan açısındaki ±1 piksellik dağılma yüzünden bir halkanın katkısı tek hücrede değil 3×3 komşulukta toplanır; bu yüzden `C3` = C'nin 3×3 toplamı kullanılır. Tek bir halkanın C3'e katkısını ölçmek için (birim) aynı boru hattı, 256×256'lık tek diskli kalibrasyon görüntülerinde (r = 18, 30, 45, 60, 86) çalıştırılır; birim bunların medyanıdır. Böylece C3 / birim ≈ "bu noktayı paylaşan halka sayısı" olur.
# 4. **Küme bulma:** C3 / birim ≥ **1,7** (en az iki halka; kalibrasyonda tek bir halka bu ölçekte ≈ 0,9–1,3 verir) ve 31×31 komşulukta yerel maksimum olan noktalar eş merkezli küme merkezleridir.
# 5. **Halkaların yarıçapları:** merkezde, aynı döngünün doldurduğu `A`'dan yarıçap profili P(r) = Σ₃ₓ₃ A[r] / (2πr) okunur (Σ_r P(r) = C3 olduğuna dikkat: profil, C3'ün yarıçaplara ayrışmış hâlidir). P(r)'nin ±3 içinde yerel maksimum olan ve tek-halka kalibrasyonundaki tepe değerinin yarısını geçen yarıçapları halkalardır.

# %%
@njit(cache=False)
def es_merkezli_oyla(xs, ys, k0, COS, SIN, yaricaplar, w_aci, h, w):
    """Gradyan yönlü oylama. AYNI döngüde: A[r,b,a] += 1 ve C[b,a] += 1/(2πr)."""
    n_r = yaricaplar.shape[0]
    n_aci = COS.shape[0]
    A = np.zeros((n_r, h, w), np.int32)
    C = np.zeros((h, w), np.float64)              # ortak merkez haritası
    for i in range(xs.shape[0]):                  # her kenar pikseli
        x = xs[i]; y = ys[i]
        for k in range(n_r):                      # her yarıçap
            r = yaricaplar[k]
            agirlik = 1.0 / (2.0 * np.pi * r)
            for yon in range(2):                  # gradyan yönü ve tersi
                onceki_a = -1; onceki_b = -1
                for d in range(-w_aci, w_aci + 1):
                    j = (k0[i] + yon * (n_aci // 2) + d) % n_aci
                    a = x + int(np.rint(r * COS[j]))
                    b = y + int(np.rint(r * SIN[j]))
                    if a == onceki_a and b == onceki_b:   # küçük r'de komşu açılar aynı hücreye düşer: bir kez say
                        continue
                    onceki_a = a; onceki_b = b
                    if a >= 0 and a < w and b >= 0 and b < h:
                        A[k, b, a] += 1
                        C[b, a] += agirlik           # eş merkezlilik: aynı oy, ortak merkez haritasına
    return A, C


W_ACI = 4          # ±4 tablo adımı = ±2°


def gradyan_indeksi(yumusak, kenar):
    gx = cv2.Sobel(yumusak, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(yumusak, cv2.CV_64F, 0, 1, ksize=3)
    ys, xs = np.nonzero(kenar)
    phi = np.arctan2(gy[ys, xs], gx[ys, xs])
    k0 = np.rint(phi / (2 * np.pi) * N_ACI).astype(np.int64) % N_ACI
    return xs.astype(np.int64), ys.astype(np.int64), k0


# Kalibrasyon: tek diskli görüntülerde bir halkanın C3 ve P(r) katkısı
kal_c3, kal_p = [], []
for r in [18, 30, 45, 60, 86]:
    rng = np.random.default_rng(100 + r)
    im = np.full((256, 256), 35, np.float32)
    cv2.circle(im, (128, 128), r, 200, -1)
    im = np.clip(im + rng.normal(0, 12, im.shape), 0, 255).astype(np.uint8)
    yum, _, ken = kenar_cikar(im)
    xx, yy, kk = gradyan_indeksi(yum, ken)
    Ak, Ck = es_merkezli_oyla(xx, yy, kk, COS_A, SIN_A, YARICAPLAR, W_ACI, 256, 256)
    kal_c3.append(cv2.boxFilter(Ck, -1, (3, 3), normalize=False)[127:130, 127:130].max())
    kal_p.append((Ak[:, 127:130, 127:130].sum(axis=(1, 2)) / (2 * np.pi * YARICAPLAR)).max())
BIRIM = float(np.median(kal_c3))
P_ESIK = 0.5 * float(np.median(kal_p))
print("Kalibrasyon (tek halka): C3 = " + ", ".join(f"{v:.2f}" for v in kal_c3)
      + f" → birim = {BIRIM:.2f};  P(r) tepesi = " + ", ".join(f"{v:.2f}" for v in kal_p) + f" → P eşiği = {P_ESIK:.2f}")

xs_g, ys_g, k0_g = gradyan_indeksi(YUMUSAK, KENAR)
t0 = time.perf_counter()
A5, C5 = es_merkezli_oyla(xs_g, ys_g, k0_g, COS_A, SIN_A, YARICAPLAR, W_ACI, H, W)
print(f"Oylama: {len(xs_g)} kenar pikseli, {(time.perf_counter() - t0) * 1000:.0f} ms (ilk çağrı derleme dahil)")
SURELER["Kendi eş merkezli (Numba)"] = sure_olc(es_merkezli_oyla, xs_g, ys_g, k0_g, COS_A, SIN_A, YARICAPLAR, W_ACI, H, W, tekrar=5)
tutarlilik = np.abs(C5 - (A5 / (2 * np.pi * YARICAPLAR[:, None, None])).sum(axis=0)).max()
print(f"Tutarlılık: C ile Σ_r A[r]/(2πr) arasındaki en büyük fark = {tutarlilik:.1e} (aynı oylar)")

C3 = cv2.boxFilter(C5, -1, (3, 3), normalize=False)
HALKA = C3 / BIRIM                                   # halka eşdeğeri
KUME_ESIK = 1.7
yerel_max = (C3 == cv2.dilate(C3, np.ones((31, 31), np.uint8))) & (HALKA >= KUME_ESIK)
merkezler = sorted([(int(x), int(y)) for y, x in np.argwhere(yerel_max)], key=lambda p: -HALKA[p[1], p[0]])

KUMELER = []
for x, y in merkezler:
    P = A5[:, y - 1:y + 2, x - 1:x + 2].sum(axis=(1, 2)) / (2 * np.pi * YARICAPLAR)
    halkalar = [int(YARICAPLAR[k]) for k in range(len(P))
                if P[k] >= P_ESIK and P[k] == P[max(k - 3, 0):k + 4].max()]
    KUMELER.append({"merkez": (x, y), "halka_es": float(HALKA[y, x]), "yaricaplar": halkalar, "P": P})

print(f"\nKüme eşiği: C3/birim ≥ {KUME_ESIK}")
for i, kum in enumerate(KUMELER):
    x, y = kum["merkez"]
    g = [c for c in GT_CEMBER if math.hypot(c[0] - x, c[1] - y) <= 3]
    print(f"Küme {i + 1}: merkez ({x}, {y}), C3/birim = {kum['halka_es']:.2f} → bulunan yarıçaplar {kum['yaricaplar']}"
          f" | gerçek: {sorted(c[2] for c in g)}")
for cx, cy, r, k in GT_CEMBER:
    if k == "-":
        print(f"Tek disk ({cx}, {cy}) r={r}: C3/birim = {HALKA[cy - 1:cy + 2, cx - 1:cx + 2].max():.2f} < {KUME_ESIK} → eş merkezli değil (doğru)")
maske = np.ones_like(HALKA, bool)
for cx, cy, _, _ in GT_CEMBER:
    maske[cy - 15:cy + 16, cx - 15:cx + 16] = False
print(f"Gerçek merkezlerin ±15 px dışındaki en yüksek C3/birim = {HALKA[maske].max():.2f}")

es_tespit = [(kum["merkez"][0], kum["merkez"][1], r) for kum in KUMELER for r in kum["yaricaplar"]]
es_gt = [c for c in GT_CEMBER if c[3] != "-"]
es_ozet = cember_eslestir(es_tespit, gt=es_gt)
es_ozet["kume"] = f"{len(KUMELER)}/2"
print(f"\nEş merkezli dedektör: {len(KUMELER)} küme (gerçek 2), halka {es_ozet['bulunan']}/{len(es_gt)}, yanlış halka "
      f"{es_ozet['yanlis']}, ort. merkez hatası {es_ozet['ort_merkez']:.2f} px, ort. |Δr| {es_ozet['ort_r']:.2f} px")
OZET["Kendi eş merkezli dedektör"] = es_ozet

# %%
renkler = [(0, 165, 255), (255, 255, 0), (255, 0, 255), (0, 255, 0)]
r6 = taban.copy()
for i, kum in enumerate(KUMELER):
    x, y = kum["merkez"]
    for r in kum["yaricaplar"]:
        cv2.circle(r6, (x, y), r, renkler[i % len(renkler)], 2, cv2.LINE_AA)
    cv2.drawMarker(r6, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
    cv2.putText(r6, f"kume {i + 1}: {len(kum['yaricaplar'])} halka", (max(x - 70, 5), max(y - max(kum['yaricaplar']) - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, renkler[i % len(renkler)], 1, cv2.LINE_AA)
cv2.imwrite(str(OUT / "05_es_merkezli_kumeler.png"), r6)

fig, ax = plt.subplots(1, 3, figsize=(19, 6.2))
im = ax[0].imshow(HALKA, cmap="magma"); fig.colorbar(im, ax=ax[0], fraction=0.046, label="C3 / birim (halka eşdeğeri)")
ax[0].set_title("Ortak merkez haritası C (3×3 toplam, halka biriminde)"); ax[0].set_xlabel("a"); ax[0].set_ylabel("b")
ax[1].imshow(rgb(r6)); ax[1].set_title("Eş merkezli kümeler (her küme ayrı renk, merkez kırmızı)")
ax[1].set_xlabel("x (piksel)"); ax[1].set_ylabel("y (piksel)")
for i, kum in enumerate(KUMELER):
    b, gg, r_ = renkler[i % len(renkler)]
    ax[2].plot(YARICAPLAR, kum["P"], color=(r_ / 255, gg / 255, b / 255), label=f"küme {i + 1} {kum['merkez']}")
ax[2].axhline(P_ESIK, color="k", ls="--", lw=1, label="P eşiği")
ax[2].set_xlabel("r (piksel)"); ax[2].set_ylabel("P(r) = Σ₃ₓ₃ A[r] / (2πr)"); ax[2].set_title("Küme merkezlerinde yarıçap profili")
ax[2].legend()
goster(fig, "05_es_merkezli.png")

# %% [markdown]
# **Yorum.** Ortak merkez haritasında iki parlak nokta öne çıkıyor: A kümesinin merkezi C3/birim = 3,89 (gerçekte 4 halka) ve B kümesinin merkezi 3,06 (gerçekte 3 halka) — harita, hiçbir sonradan gruplama yapmadan, bir noktayı paylaşan halka sayısını doğrudan veriyor. Tek diskler haritada soluk birer nokta (1,34 ve 1,23 halka eşdeğeri) olarak görünüyor ve 1,7 eşiğinin altında kaldıkları için doğru biçimde "eş merkezli değil" sayılıyor; gerçek merkezlerden 15 pikselden uzakta harita en fazla 0,72. İki kümenin 7 halkasının hepsi bulundu, yanlış halka yok: merkez ve yarıçap hataları 0 piksel. Yöntemin ayırt edici noktası, C'nin sonradan hesaplanmaması: her oy aynı döngü içinde C'ye eklendi; C'nin Σ_r A[r]/(2πr) ile makine hassasiyetinde (≈ 1e-14) eşit çıkması da iki matrisin aynı oylardan oluştuğunu gösteriyor. Gradyan yönlü oylama sayesinde her piksel tam çember yerine yalnızca 2 × 9 açı için oy verdiğinden bu oylama (≈ 0,15–0,18 s) §4'teki tam 3B oylamadan (≈ 0,7–0,9 s) da 4–5 kat hızlıdır.

# %% [markdown]
# ## 6. Madde 6 — Hough doğru oylaması CUDA C++ ile (GPU)
#
# §2'deki açık oylama döngüsünün dış döngüsü (kenar pikselleri) birbirinden bağımsızdır; bu yüzden GPU'da **her kenar pikseline bir thread** atanır. Her thread kendi pikseli için 180 θ'yı dolaşır ve oyunu `atomicAdd` ile ortak oylama matrisine ekler: binlerce thread aynı hücreye aynı anda yazabildiği için atomik toplama şarttır (yoksa yarış durumu oyları kaybettirir).
#
# **Çekirdeğin tasarımı:**
# * `c_cos[180]`, `c_sin[180]` tabloları **`__constant__` bellekte**: bir warp'taki 32 thread aynı t adımında aynı adresi okuduğu için sabit bellek önbelleği bu okumayı tek işlemde herkese yayınlar.
# * **CPU ile birebir aynı sonuç** için: tablolar CPU'daki `float64` dizilerden aynen kopyalanır, hesap `double` ile yapılır ve çarpma/toplama `__dmul_rn` / `__dadd_rn` ile açıkça ayrı yuvarlanır. Derleyici normalde `x*c + y*s` ifadesini tek bir FMA (fused multiply-add) komutuna çevirebilir; FMA ara çarpımı yuvarlamadığı için sınırdaki bir ρ değeri (…,5) komşu hücreye düşebilirdi. Yuvarlama iki tarafta da `floor(v + 0.5)`.
# * Oylama matrisi CPU'dakiyle aynı düzende (satır öncelikli, `r * 180 + t`) `unsigned int` dizidir.
#
# Çekirdek CuPy `RawModule` ile yüklenir. Bu makinede GPU olmadığı için: (1) çekirdek NVRTC ile derlenip üretilen PTX incelenir, (2) thread algoritması CPU'da birebir emüle edilip §2'nin matrisiyle karşılaştırılır. GPU varsa (Colab T4) gerçek çalıştırma ve süre ölçümü yapılır.

# %%
CUDA_KAYNAK = r"""
#define N_TETA 180
extern "C" {

__constant__ double c_cos[N_TETA];   // cos θ tablosu (sabit bellek)
__constant__ double c_sin[N_TETA];   // sin θ tablosu (sabit bellek)

// Her thread bir kenar pikselinin 180 oyunu verir.
__global__ void hough_dogru_oyla(const int* __restrict__ xs, const int* __restrict__ ys,
                                 const int n_kenar, const int rho_ofset,
                                 unsigned int* __restrict__ akumulator)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // thread -> kenar pikseli
    if (i >= n_kenar) return;
    const double x = (double)xs[i];
    const double y = (double)ys[i];
    for (int t = 0; t < N_TETA; ++t) {
        // rho = x cos t + y sin t ; FMA kullanmadan, CPU (NumPy/Python) ile aynı yuvarlama
        const double v = __dadd_rn(__dmul_rn(x, c_cos[t]), __dmul_rn(y, c_sin[t]));
        const int r = (int)floor(v + 0.5) + rho_ofset;
        atomicAdd(&akumulator[r * N_TETA + t], 1u);       // yarış durumuna karşı atomik oy
    }
}

}  // extern "C"
"""
(CUDA_DIR / "hough_dogru_oyla.cu").write_text(CUDA_KAYNAK.lstrip(), encoding="utf-8")
print("Çekirdek kaynağı kaydedildi:", (CUDA_DIR / "hough_dogru_oyla.cu").relative_to(HERE))

# %% [markdown]
# ### 6.1 Derleme kontrolü (NVRTC) ve PTX incelemesi
#
# CuPy `RawModule` de çekirdeği NVRTC ile derler; burada aynı derlemeyi `cuda-python` üzerinden doğrudan yapıp (T4'ün mimarisi `compute_75`) üretilen PTX'te hangi komutların bulunduğuna bakıyoruz: `atom.global.add.u32` (atomik oy), `ld.const` (sabit bellek okuması), `mul.rn.f64` / `add.rn.f64` (ayrı yuvarlanan çarpma/toplama) ve **hiç `fma` olmaması**.

# %%
import re
try:
    from cuda.bindings import nvrtc

    def nvrtc_derle(kaynak, secenekler=(b"--gpu-architecture=compute_75", b"-std=c++17")):
        _, prog = nvrtc.nvrtcCreateProgram(kaynak.encode(), b"hough_dogru_oyla.cu", 0, [], [])
        (sonuc,) = nvrtc.nvrtcCompileProgram(prog, len(secenekler), list(secenekler))
        _, n = nvrtc.nvrtcGetProgramLogSize(prog)
        log = b" " * n; nvrtc.nvrtcGetProgramLog(prog, log)
        ptx = ""
        if sonuc == nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, n = nvrtc.nvrtcGetPTXSize(prog)
            p = b" " * n; nvrtc.nvrtcGetPTX(prog, p); ptx = p.decode(errors="ignore")
        return sonuc, log.decode(errors="ignore").strip("\x00 \n"), ptx

    sonuc, log, PTX = nvrtc_derle(CUDA_KAYNAK)
    print("NVRTC derleme sonucu:", sonuc.name, "| log:", log if log else "(boş — uyarı yok)")
    komutlar = sorted(set(re.findall(r"\b(atom\.[\w.]+|ld\.const\.[\w.]+|mul\.rn\.f64|add\.rn\.f64|fma\.[\w.]+)", PTX)))
    print("PTX'teki ilgili komutlar:", komutlar)
    print("FMA var mı?", any(k.startswith("fma") for k in komutlar), "| sabit bellek tabloları:",
          re.findall(r"\.const \.align \d+ \.b8 (c_\w+\[\d+\])", PTX))
    (CUDA_DIR / "hough_dogru_oyla.ptx").write_text(PTX, encoding="utf-8")
except ImportError:
    print("cuda-python (NVRTC) kurulu değil — derleme kontrolü atlandı; GPU hücresi RawModule ile derler.")

# %% [markdown]
# ### 6.2 Thread algoritmasının CPU emülasyonu
#
# GPU olmadan çekirdeğin **mantığını** doğrulamak için thread başına algoritmayı Numba ile birebir taklit ediyorum: aynı indeksleme (`i = blockIdx.x · blockDim.x + threadIdx.x`, `i ≥ n` ise thread hiçbir şey yapmaz), aynı ρ hesabı ve yuvarlama, aynı düz dizi adresi (`r · 180 + t`). `atomicAdd` tamsayı toplamasıdır ve toplama sırası sonucu değiştirmez; bunu göstermek için blokları GPU'daki gibi **belirsiz (karışık) bir sırada** çalıştırıyorum ve iki farklı sırayla aynı sonucun çıktığını kontrol ediyorum.

# %%
@njit(cache=False)
def cekirdek_emulasyonu(xs, ys, n_kenar, rho_ofset, c_cos, c_sin, blok_boyutu, blok_sirasi, akumulator):
    for blockIdx in blok_sirasi:                         # blokların çalışma sırası GPU'da belirsizdir
        for threadIdx in range(blok_boyutu):
            i = blockIdx * blok_boyutu + threadIdx
            if i >= n_kenar:                             # 'return'
                continue
            x = float(xs[i]); y = float(ys[i])
            for t in range(c_cos.shape[0]):
                v = x * c_cos[t] + y * c_sin[t]          # Numba (fastmath kapalı) FMA kullanmaz
                r = int(math.floor(v + 0.5)) + rho_ofset
                akumulator[r * c_cos.shape[0] + t] += 1  # atomicAdd(&akumulator[...], 1u)


ys6, xs6 = np.nonzero(KENAR)
xs6, ys6 = xs6.astype(np.int32), ys6.astype(np.int32)
BLOK = 256
IZGARA = (len(xs6) + BLOK - 1) // BLOK
sonuclar = []
for tohum in (1, 2):
    sira = np.random.default_rng(tohum).permutation(IZGARA).astype(np.int64)
    aku_em = np.zeros(N_RHO * N_TETA, np.uint32)
    cekirdek_emulasyonu(xs6, ys6, len(xs6), RHO_MAX, COS_T, SIN_T, BLOK, sira, aku_em)
    sonuclar.append(aku_em.reshape(N_RHO, N_TETA).astype(np.int64))
print(f"Izgara: {IZGARA} blok × {BLOK} thread = {IZGARA * BLOK} thread ({len(xs6)} kenar pikseli, {IZGARA * BLOK - len(xs6)} boşta)")
print(f"Emülasyon (sıra 1) ↔ §2 Python döngüsü: farklı hücre = {int((sonuclar[0] != AKU).sum())}")
print(f"Emülasyon (sıra 2) ↔ §2 Python döngüsü: farklı hücre = {int((sonuclar[1] != AKU).sum())}")
print(f"Emülasyon ↔ NumPy: farklı hücre = {int((sonuclar[0] != AKU_NP).sum())}")
sira = np.arange(IZGARA, dtype=np.int64)


def emulasyon_calistir():
    a = np.zeros(N_RHO * N_TETA, np.uint32)
    cekirdek_emulasyonu(xs6, ys6, len(xs6), RHO_MAX, COS_T, SIN_T, BLOK, sira, a)
    return a


SURELER["CPU Numba (tek çekirdek, emülasyon)"] = sure_olc(emulasyon_calistir, tekrar=21)

# %% [markdown]
# ### 6.3 GPU'da çalıştırma ve süre ölçümü (CuPy `RawModule`)
#
# Bu hücre yalnızca `cupy` kurulu ve bir NVIDIA GPU varsa çalışır (Colab: *Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU*). Ölçülenler:
# * **Yalnız çekirdek:** CUDA olaylarıyla (`cp.cuda.Event`) yalnızca çekirdek çalışması; veri zaten GPU'da, matris her seferinde sıfırlanır (sıfırlama ölçüme dahil değil).
# * **Kopyalar dahil:** kenar koordinatlarının CPU → GPU kopyası + matrisi sıfırlama + çekirdek + 1451×180 matrisin GPU → CPU kopyası (`time.perf_counter`).
# * Her ikisinde ısınma turlarından sonra tekrarların medyanı.

# %%
GPU_VAR = False
try:
    import cupy as cp
    GPU_VAR = cp.cuda.runtime.getDeviceCount() > 0
except Exception as hata:          # cupy yok ya da sürücü/GPU yok
    print("CuPy/GPU kullanılamıyor:", type(hata).__name__)

if not GPU_VAR:
    print("GPU bulunamadı — bu bölüm Colab T4 üzerinde çalıştırılmalı")
else:
    ozellik = cp.cuda.runtime.getDeviceProperties(0)
    print("GPU:", ozellik["name"].decode(), "| compute capability", f"{ozellik['major']}.{ozellik['minor']}",
          "| CuPy", cp.__version__)
    modul = cp.RawModule(code=CUDA_KAYNAK, options=("-std=c++17",))
    cekirdek = modul.get_function("hough_dogru_oyla")
    for ad, tablo in (("c_cos", COS_T), ("c_sin", SIN_T)):          # tabloları __constant__ belleğe yükle
        cp.ndarray((N_TETA,), dtype=cp.float64, memptr=modul.get_global(ad)).set(tablo)

    xs_d, ys_d = cp.asarray(xs6), cp.asarray(ys6)
    aku_d = cp.zeros(N_RHO * N_TETA, dtype=cp.uint32)
    n6 = np.int32(len(xs6))

    def gpu_cekirdek():
        cekirdek((IZGARA,), (BLOK,), (xs_d, ys_d, n6, np.int32(RHO_MAX), aku_d))

    gpu_cekirdek(); cp.cuda.Device().synchronize()
    AKU_GPU = aku_d.get().reshape(N_RHO, N_TETA).astype(np.int64)
    print(f"GPU ↔ CPU (§2 Python döngüsü): farklı hücre = {int((AKU_GPU != AKU).sum())}, "
          f"en büyük |fark| = {int(np.abs(AKU_GPU - AKU).max())}, toplam oy GPU {AKU_GPU.sum()} / CPU {AKU.sum()}")

    # yalnız çekirdek (CUDA olaylarıyla)
    bas, son = cp.cuda.Event(), cp.cuda.Event()
    for _ in range(5):
        aku_d.fill(0); gpu_cekirdek()
    cp.cuda.Device().synchronize()
    t = []
    for _ in range(200):
        aku_d.fill(0)
        bas.record(); gpu_cekirdek(); son.record(); son.synchronize()
        t.append(cp.cuda.get_elapsed_time(bas, son))
    SURELER["GPU (yalnız çekirdek)"] = float(np.median(t))

    # kopyalar dahil
    def gpu_kopyali():
        xd, yd = cp.asarray(xs6), cp.asarray(ys6)
        ad = cp.zeros(N_RHO * N_TETA, dtype=cp.uint32)
        cekirdek((IZGARA,), (BLOK,), (xd, yd, n6, np.int32(RHO_MAX), ad))
        return ad.get()                                   # .get() senkronize eder
    SURELER["GPU (kopyalar dahil)"] = sure_olc(gpu_kopyali, tekrar=51, isinma=5)
    print(f"GPU yalnız çekirdek: {SURELER['GPU (yalnız çekirdek)']:.3f} ms | kopyalar dahil: {SURELER['GPU (kopyalar dahil)']:.3f} ms")

# %% [markdown]
# ### 6.4 Süre karşılaştırması

# %%
satirlar = [("CPU saf Python döngüsü (§2)", SURELER["Kendi doğru (Python döngüsü)"]),
            ("CPU NumPy vektörize", SURELER["Kendi doğru (NumPy)"]),
            ("CPU Numba (tek çekirdek, emülasyon)", SURELER["CPU Numba (tek çekirdek, emülasyon)"]),
            ("cv2.HoughLines (oylama + tepe seçimi)", SURELER["cv2.HoughLines"])]
if GPU_VAR:
    satirlar += [("GPU kopyalar dahil", SURELER["GPU (kopyalar dahil)"]),
                 ("GPU yalnız çekirdek", SURELER["GPU (yalnız çekirdek)"])]
taban_sure = satirlar[0][1]
print(f"Oylama: {len(xs6)} kenar pikseli × {N_TETA} θ = {len(xs6) * N_TETA:,} oy\n")
print(f"{'Yöntem':<40} | {'süre (ms)':>10} | {'Python döngüsüne göre':>21}")
print("-" * 78)
for ad, s in satirlar:
    print(f"{ad:<40} | {s:>10.3f} | {taban_sure / s:>20.1f}×")
if not GPU_VAR:
    print("\n(GPU satırları yok: GPU bulunamadı — bu bölüm Colab T4 üzerinde çalıştırılmalı)")

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.barh([a for a, _ in satirlar][::-1], [s for _, s in satirlar][::-1],
        color=["#4C72B0" if "GPU" not in a else "#55A868" for a, _ in satirlar][::-1])
ax.set_xscale("log"); ax.set_xlabel("süre (ms, log ölçek)")
ax.set_title(f"Hough doğru oylaması süreleri ({len(xs6)} kenar pikseli × 180 θ)" + ("" if GPU_VAR else " — GPU ölçümü yok"))
for i, (a, s) in enumerate(satirlar[::-1]):
    ax.text(s, i, f" {s:.3g} ms", va="center")
goster(fig, "06_sureler.png")

# %% [markdown]
# **Yorum.** Thread algoritmasının emülasyonu, iki farklı blok sırasıyla da §2'deki saf Python döngüsüyle **0 farklı hücre** verdi; yani çekirdeğin indekslemesi, ρ yuvarlaması ve düz dizi adreslemesi CPU'yla birebir aynı ve atomik toplamanın sırası sonucu değiştirmiyor. NVRTC derlemesi uyarısız geçti ve PTX'te `atom.global.add.u32`, sabit bellekten okuma ve FMA'sız `mul.rn.f64`/`add.rn.f64` komutları görülüyor; bu, GPU matrisinin de CPU matrisiyle aynı çıkması için gereken koşuldur. CPU tarafında NumPy saf Python döngüsünden 10–20 kat, tek çekirdekli derlenmiş döngü (Numba) 45–65 kat hızlıdır (bu makinede ≈ 130–165 ms → ≈ 8–13 ms → ≈ 2,5–3 ms; ölçümler çalıştırmadan çalıştırmaya oynar, bu çalıştırmanın değerleri tabloda). GPU'da her piksel ayrı bir thread olduğu için oylama birkaç yüz mikrosaniyeye iner; ancak bu boyuttaki bir görüntüde kopya ve çekirdek başlatma maliyeti toplam sürenin büyük kısmını oluşturur — GPU'nun asıl kazancı büyük görüntülerde ve "kopyalar hariç" süredir. GPU satırlarının sayıları ancak notebook bir GPU'da (Colab T4) çalıştırıldığında oluşur.

# %% [markdown]
# ## 7. Gerçek fotoğraf: Falcon 9 roketi ve fırlatma kulesi
#
# Aynı boru hattı (Gauss → Canny 50/150 → kalınlaştır/median/maske) gerçek bir fotoğrafa uygulanır (640×427, kamu malı, `assets/sources.json`). Fotoğrafta güçlü dikey yapılar (roket gövdesi, kule direkleri) ve kule kafesinde çapraz/yatay çubuklar vardır. Gerçek değer bilinmediği için burada değerlendirme görseldir. Kendi dedektörümde eşik, en güçlü tepenin %35'i olarak göreli seçilir ve en fazla 15 doğru çizilir.

# %%
foto = cv2.imread(str(FOTO))
foto_gri = cv2.cvtColor(foto, cv2.COLOR_BGR2GRAY)
_, foto_canny, foto_kenar = kenar_cikar(foto_gri)
n0, n1 = np.count_nonzero(foto_canny), np.count_nonzero(foto_kenar)
nc0 = cv2.connectedComponentsWithStats((foto_canny > 0).astype(np.uint8), connectivity=8)[2][1:, 4]
nc1 = cv2.connectedComponentsWithStats((foto_kenar > 0).astype(np.uint8), connectivity=8)[2][1:, 4]
print(f"Fotoğraf {foto.shape[1]}×{foto.shape[0]}: Canny {n0} px ({len(nc0)} parça, ≤2 px'lik {int((nc0 <= 2).sum())}) → "
      f"median sonrası {n1} px ({len(nc1)} parça, ≤2 px'lik {int((nc1 <= 2).sum())}); silinen {n0 - n1} px")
foto_dogrudan = np.count_nonzero(cv2.medianBlur(foto_canny, 3))
print(f"Karşılaştırma: doğrudan 3×3 median {foto_dogrudan} px bırakırdı (%{100 * (1 - foto_dogrudan / n0):.0f} kayıp)")

FOTO_H, FOTO_W = foto_gri.shape
t0 = time.perf_counter()
FOTO_AKU = hough_dogru_dongu(foto_kenar)          # §2'deki açık döngünün aynısı; ρ_max = ⌈köşegen⌉
t_foto = time.perf_counter() - t0
esik_foto = int(0.35 * FOTO_AKU.max())
foto_tepe = dogru_tepeleri(FOTO_AKU, esik_foto, boyut=(FOTO_H, FOTO_W), en_fazla=15)
foto_cv = cv2.HoughLines(foto_kenar, 1, np.pi / 180, esik_foto)
foto_cv = [] if foto_cv is None else [tuple(map(float, v)) for v in foto_cv.reshape(-1, 2)]
foto_p = cv2.HoughLinesP(foto_kenar, 1, np.pi / 180, threshold=60, minLineLength=60, maxLineGap=4)
foto_p = [] if foto_p is None else [tuple(int(v) for v in s) for s in foto_p.reshape(-1, 4)]
print(f"Fotoğraf oylaması (saf Python döngüsü): {n1} kenar pikseli, {1000 * t_foto:.0f} ms; matris {FOTO_AKU.shape} "
      f"(ρ_max = {(FOTO_AKU.shape[0] - 1) // 2}); en güçlü tepe {FOTO_AKU.max()} oy, eşik {esik_foto}")
print(f"Kendi dedektörüm: {len(foto_tepe)} doğru | cv2.HoughLines (aynı eşik): {len(foto_cv)} doğru | HoughLinesP: {len(foto_p)} parça")
dikey = sum(1 for _, t, _ in foto_tepe if aci_farki(t, 0.0) <= 10)
yatay = sum(1 for _, t, _ in foto_tepe if aci_farki(t, np.pi / 2) <= 10)
print(f"Kendi dedektörümün doğruları: dikeye yakın (|θ| ≤ 10°, roket gövdesi ve kule bacakları) = {dikey}, "
      f"yataya yakın (ufuk ve rampa) = {yatay}, diğer = {len(foto_tepe) - dikey - yatay}")

f1, f2, f3 = foto.copy(), foto.copy(), foto.copy()
for rho, teta in foto_cv:
    sonsuz_dogru_ciz(f1, rho, teta, (0, 0, 255), 1)
for x1, y1, x2, y2 in foto_p:
    cv2.line(f2, (x1, y1), (x2, y2), (0, 255, 0), 2, cv2.LINE_AA)
for rho, teta, _ in foto_tepe:
    sonsuz_dogru_ciz(f3, rho, teta, (255, 128, 0), 1)
cv2.imwrite(str(OUT / "07_foto_kendi_dogrular.png"), f3)
fig, ax = plt.subplots(2, 2, figsize=(15, 10.5))
ax[0, 0].imshow(foto_kenar, cmap="gray"); ax[0, 0].set_title(f"Canny 50/150 + median ({n1} kenar pikseli)")
ax[0, 1].imshow(rgb(f1)); ax[0, 1].set_title(f"cv2.HoughLines, eşik {esik_foto}: {len(foto_cv)} doğru (kırmızı)")
ax[1, 0].imshow(rgb(f2)); ax[1, 0].set_title(f"cv2.HoughLinesP: {len(foto_p)} parça (yeşil)")
ax[1, 1].imshow(rgb(f3)); ax[1, 1].set_title(f"Kendi dedektörüm, eşik {esik_foto}: {len(foto_tepe)} doğru (mavi)")
for a in ax.ravel():
    a.set_xlabel("x (piksel)"); a.set_ylabel("y (piksel)")
goster(fig, "07_foto_dogrular.png")

# %% [markdown]
# **Yorum.** Fotoğraf alacakaranlıkta çekildiği için kontrast düşük; Canny 50/150 yalnızca güçlü kenarları (roket gövdesi, kule bacakları, ışık parlamaları, rampa) yakalıyor: 7499 piksel. Median adımı burada yalnızca 9 piksel sildi; Gauss + Canny histerezisi zaten neredeyse hiç tek başına kırıntı bırakmıyor ve kalan ≤ 2 piksellik 11 parça başka kenarların hemen yanında olduğu için (kalınlaştırınca onlarla birleşiyor) korunuyor. Önemli olan, doğrudan 3×3 median'ın kenarların %81'ini silecek olmasına karşın bu yöntemin kenarları korumasıdır. Göreli eşikte (en güçlü tepenin %35'i = 78 oy) kendi dedektörüm 13 doğru buldu: roket gövdesinin iki yanı ve perspektif yüzünden hafif eğik görünen kule bacakları (7 dikeye yakın doğru) ile ufuk/rampa boyunca uzanan 6 yataya yakın doğru. `cv2.HoughLines` aynı eşikte 76 doğru çiziyor: aynı kenarlar için çok sayıda neredeyse paralel tekrar ve ışık parlamalarının ışınlarından gelen yataya yakın sahte doğrular. `HoughLinesP` ise yalnızca 11 parça veriyor ve bunlar gerçek yapıların (kule bacakları, roket gövdesi, rampa kenarı) üzerinde oturuyor; gerçek fotoğraflarda sonsuz doğru gösterimi görüntüyü baştan sona kestiği için yorumu zorlaştırır, parça gösterimi daha kullanışlıdır.

# %% [markdown]
# ## 8. Özet tablo: OpenCV ve kendi uygulamalarım, gerçek değerlere göre
#
# Eşleştirme ölçütleri: doğrularda uç ve orta noktalar ≤ 3 px, açı ≤ 2° (parçalarda ≤ 3°); çemberlerde merkez ≤ 3 px, |Δr| ≤ 3 px. Süreler bu makinenin 4 çekirdekli CPU'sunda, ısınmadan sonra medyan.

# %%
satir = []
o = OZET["cv2.HoughLines"]
satir.append(("Doğru", "cv2.HoughLines (eşik 60)", f"{o['bulunan']}/{o['gt']}", o["tekrar"], o["yanlis"],
              f"{o['ort_aci']:.2f}° / {o['ort_px']:.2f} px", SURELER["cv2.HoughLines"]))
o = OZET["cv2.HoughLinesP"]
satir.append(("Doğru", "cv2.HoughLinesP", f"{o['bulunan']}/{o['gt']}", f"{o['parca']} parça", o["yanlis"],
              f"kapsama %{100 * o['kapsama']:.0f}", SURELER["cv2.HoughLinesP"]))
o = OZET["Kendi doğru dedektörü"]
satir.append(("Doğru", "Kendi (Python döngüsü + tepe bastırma)", f"{o['bulunan']}/{o['gt']}", o["tekrar"], o["yanlis"],
              f"{o['ort_aci']:.2f}° / {o['ort_px']:.2f} px", SURELER["Kendi doğru (Python döngüsü)"] + SURELER["Tepe bulma"]))
satir.append(("Doğru", "Kendi, CUDA çekirdeği (emülasyon = aynı matris)", f"{o['bulunan']}/{o['gt']}", o["tekrar"], o["yanlis"],
              "matris CPU ile 0 fark", SURELER.get("GPU (kopyalar dahil)", float("nan"))))
o = OZET["cv2.HoughCircles"]
satir.append(("Çember", f"cv2.HoughCircles (minDist={MIN_DIST}, param2={P2})", f"{o['bulunan']}/{o['gt']}", "—", o["yanlis"],
              f"{o['ort_merkez']:.2f} px / {o['ort_r']:.2f} px", SURELER["cv2.HoughCircles"]))
o = OZET["Kendi 3B çember dedektörü"]
satir.append(("Çember", "Kendi 3B [r,b,a] (Numba döngüsü)", f"{o['bulunan']}/{o['gt']}", "—", o["yanlis"],
              f"{o['ort_merkez']:.2f} px / {o['ort_r']:.2f} px",
              SURELER["Kendi çember (Numba döngüsü)"] + SURELER["Tepe bulma (çember)"]))
o = OZET["Kendi eş merkezli dedektör"]
satir.append(("Eş merkezli", "Kendi (oylama içinde C haritası)", f"{o['bulunan']}/{o['gt']} halka, {o['kume']} küme", "—",
              o["yanlis"], f"{o['ort_merkez']:.2f} px / {o['ort_r']:.2f} px", SURELER["Kendi eş merkezli (Numba)"]))

baslik = "| Tür | Yöntem | Bulunan / gerçek | Tekrar | Yanlış | Hata (açı / uzaklık veya merkez / yarıçap) | Süre (ms) |"
md = [baslik, "| --- | --- | --- | --- | --- | --- | --- |"]
for t, y, b, tk, yn, h, s in satir:
    md.append(f"| {t} | {y} | {b} | {tk} | {yn} | {h} | {'GPU yok' if s != s else f'{s:.1f}'} |")
tablo = "\n".join(md)
(OUT / "08_ozet_tablo.md").write_text(tablo + "\n", encoding="utf-8")
print(tablo)
(OUT / "sureler.json").write_text(json.dumps(SURELER, indent=2, ensure_ascii=False), encoding="utf-8")

# %% [markdown]
# **Genel değerlendirme.**
# * **Doğrular:** Oylama aşamasında kendi uygulamam OpenCV ile aynı matrisi üretiyor (birkaç hücrede ±1). Fark tepe seçiminde: OpenCV'nin 4-komşuluk yerel maksimum kuralı aynı kenar için tekrarlı doğrular verirken, görüntü uzayında tanımladığım "aynı kenar" bastırması 9 doğruyu tekrarsız buluyor. `HoughLinesP` uç noktaları da verdiği için gerçek fotoğraflarda en kullanışlı sonuç.
# * **Çemberler:** `HoughCircles` hızlı ve merkezleri doğru buluyor ama yapısı gereği bir merkezde tek çember döndürdüğü için 9 çemberin yalnızca 4'ünü verebiliyor. Kendi 3B oylamam 9/9, eş merkezli dedektörüm iki kümenin 7 halkasının 7'sini buluyor; bedeli 81 MB'lık 3B matris ve daha uzun süre.
# * **CUDA:** Oylama dış döngüsü bağımsız olduğu için GPU'ya doğal olarak taşınıyor; `atomicAdd` ve FMA'sız `double` aritmetik ile GPU matrisi CPU matrisiyle birebir aynı olacak şekilde tasarlandı ve bu, thread emülasyonuyla 0 farklı hücre olarak doğrulandı.

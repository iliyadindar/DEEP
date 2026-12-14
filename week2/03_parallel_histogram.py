# %% [markdown]
# # Görev 1 — Madde 4 ve 5: Thread'lerle Paralel Histogram Hesabı ve Süre Karşılaştırması
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# **Ders:** EBLG351 Görüntü İşleme — Görev 1: Quantizasyon ve Histogram
#
# | Madde | Puan | Bu dosyada karşılayan bölüm |
# |---|---|---|
# | Madde 4 — histogramı thread'lerle paralel hesaplama: görüntü **4 parçaya** bölünür, **her thread kendi 256 kutulu yerel histogramını açık bir sayma döngüsüyle** sayar (Numba `@njit(nogil=True)` → thread'ler gerçekten paralel), yerel histogramlar **toplanarak birleştirilir**; `np.bincount` ve `cv2.calcHist` ile doğrulama (fark 0); grafik | 20 | Bölüm 3 – Bölüm 6 |
# | Madde 5 — histogram süresi **1 thread ↔ 4 thread** (medyan, hızlanma tablosu, yorum); orijinal görüntüler + 4096×4096 büyük görüntü | 15 | Bölüm 7 – Bölüm 10 |
# | Madde 1 | 15 | `01_quantization_6bit.ipynb` |
# | Madde 2–3 | 35 | `02_quadrant_threads.ipynb` |
# | Madde 6 | 15 | `04_linear_transforms.ipynb` |
#
# > Bu not defterindeki kodun aynısı düz Python dosyası olarak **`03_parallel_histogram.py`** içinde de vardır
# > (`python 03_parallel_histogram.py` ile baştan sona çalışır, şekilleri ve tabloları `results/` klasörüne kaydeder).

# %% [markdown]
# ## Bölüm 1 — Kurulum: kütüphaneler, yollar, işlemci bilgisi

# %%
import sys, os, json, hashlib, platform, threading, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cv2
import numba
from numba import njit
import matplotlib
if "ipykernel" not in sys.modules:          # düz .py olarak çalışırken pencere açma
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

def hafta_klasoru() -> Path:
    """assets/ klasörünü içeren hafta klasörünü bulur (.py ve .ipynb için ortak)."""
    adaylar = []
    if "__file__" in globals():
        adaylar.append(Path(__file__).resolve().parent)
    adaylar += [Path.cwd(), Path.cwd() / "week2"]
    for a in adaylar:
        if (a / "assets" / "astronaut.png").exists():
            return a
    raise FileNotFoundError("assets/astronaut.png bulunamadı")

KLASOR = hafta_klasoru()
ASSETS = KLASOR / "assets"
SONUC = KLASOR / "results"
SONUC.mkdir(exist_ok=True)

def goster(fig, dosya_adi):
    """Şekli results/ içine tam çözünürlüklü PNG olarak kaydeder. Jupyter'de not defterinin boyutu küçük kalsın diye
    daha düşük çözünürlüklü bir JPEG kopyasını gösterir; düz .py çalıştırmada yalnızca kaydedip kapatır."""
    fig.savefig(SONUC / dosya_adi, dpi=110, bbox_inches="tight")
    print(f"[kaydedildi] results/{dosya_adi}")
    if "ipykernel" in sys.modules:
        import io
        from IPython.display import Image, display
        tampon = io.BytesIO()
        fig.savefig(tampon, format="jpeg", dpi=75, bbox_inches="tight", pil_kwargs={"quality": 85})
        display(Image(data=tampon.getvalue(), format="jpeg"))
    plt.close(fig)

def islemci_modeli() -> str:
    try:
        for satir in open("/proc/cpuinfo", encoding="utf-8"):
            if satir.startswith("model name"):
                return satir.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "bilinmiyor"

CEKIRDEK = os.cpu_count()
KULLANILABILIR = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else CEKIRDEK
print("Python   :", platform.python_version(), "| NumPy", np.__version__, "| OpenCV", cv2.__version__,
      "| Numba", numba.__version__)
print("İşlemci  :", islemci_modeli())
print(f"Çekirdek : os.cpu_count() = {CEKIRDEK}, bu sürecin kullanabildiği = {KULLANILABILIR}; "
      f"OpenCV'nin iç thread sayısı cv2.getNumThreads() = {cv2.getNumThreads()}")
print("Klasör   :", KLASOR)

# %% [markdown]
# ## Bölüm 2 — Görüntüleri gri seviye okuma ve büyük test görüntüsü
#
# `astronaut` (512×512) ve `coffee` (400×600) gri seviye okunur. Süre ölçümü için astronaut `INTER_CUBIC` ile
# **4096×4096** boyutuna büyütülür. Ayrıca tek sayılı boyutların testi için 511×509 kesit kullanılır.

# %%
kaynaklar = {k["name"]: k for k in json.loads((ASSETS / "sources.json").read_text(encoding="utf-8"))}
gri = {}
for ad in ["astronaut", "coffee"]:
    yol = ASSETS / f"{ad}.png"
    assert hashlib.sha256(yol.read_bytes()).hexdigest() == kaynaklar[ad]["sha256"], f"{ad}: SHA-256 uyuşmuyor"
    gri[ad] = cv2.imread(str(yol), cv2.IMREAD_GRAYSCALE)
    assert gri[ad] is not None and gri[ad].dtype == np.uint8 and gri[ad].ndim == 2
tek_boyut = gri["astronaut"][:511, :509].copy()
buyuk = cv2.resize(gri["astronaut"], (4096, 4096), interpolation=cv2.INTER_CUBIC)
for ad, img in [("astronaut", gri["astronaut"]), ("coffee", gri["coffee"]),
                ("astronaut_511x509", tek_boyut), ("astronaut_4096", buyuk)]:
    print(f"{ad:18s} boyut={img.shape}  piksel={img.size:>10,d}")

# %% [markdown]
# ## Bölüm 3 — Madde 4: yerel histogram çekirdeği ve paralel yapı
#
# **Fikir (böl – say – birleştir):**
#
# 1. **Böl:** Görüntü 4 parçaya ayrılır. Varsayılan bölme **4 yatay şerittir** (satırlar `⌊k·H/4⌋` sınırlarından
#    bölünür; her şerit bellekte bitişik olduğu için önbellek dostudur). Madde 2'deki **4 çeyrek** bölmesi de
#    desteklenir ve aynı sonucu verdiği gösterilir. `H`, `W` tek sayı olsa da parçalar görüntüyü boşluksuz kaplar.
# 2. **Say:** Her parça **kendi thread'inde**, `yerel_histogram` fonksiyonu ile sayılır. Bu fonksiyon her piksel için
#    `h[değer] += 1` yapan **açık bir sayma döngüsüdür**. `@njit(nogil=True)` ile makine koduna derlenir ve çalışırken
#    **GIL'i bırakır**, böylece 4 thread aynı anda 4 çekirdekte sayım yapabilir.
# 3. **Birleştir:** Her thread yalnızca **kendi** 256 kutulu dizisine yazar (4×256'lık tablonun kendi satırı). Ortak
#    tek bir histograma aynı anda yazılsaydı `h[v] += 1` işlemi atomik olmadığı için **yarış durumu** oluşur ve sayımlar
#    kaybolabilirdi; yerel histogram yaklaşımı kilit (lock) gerektirmez. Tüm thread'ler `join()` ile bittikten sonra ana
#    thread dört yerel histogramı **kutu kutu toplar**: `H[v] = h0[v] + h1[v] + h2[v] + h3[v]`.

# %%
def _yerel_histogram_dongu(parca, h):
    """Açık sayma döngüsü: h[v] += 1. parca: 2B uint8 (görünüm olabilir), h: int64[256] (sıfırlanır)."""
    for k in range(256):
        h[k] = 0
    satir, sutun = parca.shape
    for i in range(satir):
        for j in range(sutun):
            h[parca[i, j]] += 1

yerel_histogram = njit(nogil=True)(_yerel_histogram_dongu)        # GIL'i bırakan sürüm (asıl yöntem)
yerel_histogram_gil = njit(nogil=False)(_yerel_histogram_dongu)   # aynı kod, GIL'i tutan sürüm (deney için)

def seritler(h: int, w: int, n: int = 4):
    """n yatay şerit: (ad, satır_dilimi, sütun_dilimi). Sınırlar ⌊k·h/n⌋."""
    s = [(k * h) // n for k in range(n + 1)]
    return [(f"Şerit {k}", slice(s[k], s[k + 1]), slice(0, w)) for k in range(n)]

def ceyrekler(h: int, w: int):
    """Madde 2 ile aynı 4 çeyrek; tek boyutlarda fazlalık alt/sağ çeyreğe gider."""
    h2, w2 = h // 2, w // 2
    return [("Sol üst", slice(0, h2), slice(0, w2)), ("Sağ üst", slice(0, h2), slice(w2, w)),
            ("Sol alt", slice(h2, h), slice(0, w2)), ("Sağ alt", slice(h2, h), slice(w2, w))]

BOLMELER = {"şerit": seritler, "çeyrek": ceyrekler}

def _thread_baslat_bekle(isler):
    """isler: [(isim, fonksiyon, argümanlar)] → her biri ayrı threading.Thread; hepsi start, sonra join.
    Thread içindeki hata ana thread'de yeniden fırlatılır."""
    hatalar = []
    def sarmal(fn, args):
        try:
            fn(*args)
        except BaseException as e:
            hatalar.append(e)
    th = [threading.Thread(target=sarmal, args=(fn, args), name=isim) for isim, fn, args in isler]
    for t in th:
        t.start()
    for t in th:
        t.join()
    if hatalar:
        raise hatalar[0]

def paralel_histogram(img, bolme="şerit", kernel=yerel_histogram, yerel=None, kayit=None):
    """4 thread: her thread kendi parçasının yerel histogramını sayar; ana thread toplar.
    Dönen: (birleşik histogram int64[256], yerel histogramlar int64[4,256])."""
    parcalar = BOLMELER[bolme](*img.shape)
    yerel = np.empty((len(parcalar), 256), np.int64) if yerel is None else yerel
    def is_parcacigi(k, sr, sc):
        kernel(img[sr, sc], yerel[k])
        if kayit is not None:
            kayit[k] = (threading.current_thread().name, threading.get_native_id())
    _thread_baslat_bekle([(f"H{k}-{ad}", is_parcacigi, (k, sr, sc)) for k, (ad, sr, sc) in enumerate(parcalar)])
    return yerel.sum(axis=0), yerel          # birleştirme: kutu kutu toplama

def tek_thread_histogram(img, h=None):
    """1 thread: tüm görüntü tek çağrıda aynı sayma döngüsüyle."""
    h = np.empty(256, np.int64) if h is None else h
    yerel_histogram(img, h)
    return h

def sirali_parcalar(img, bolme="şerit", yerel=None):
    """1 thread: 4 parça sırayla sayılır, sonra toplanır (bölmenin kendi maliyetini gösteren referans)."""
    parcalar = BOLMELER[bolme](*img.shape)
    yerel = np.empty((len(parcalar), 256), np.int64) if yerel is None else yerel
    for k, (_, sr, sc) in enumerate(parcalar):
        yerel_histogram(img[sr, sc], yerel[k])
    return yerel.sum(axis=0)

# JIT derlemesini ölçümlerin dışına almak için her imza bir kez çağrılır (bitişik ve bitişik olmayan diziler)
_k = np.zeros((4, 6), np.uint8); _h = np.empty(256, np.int64)
yerel_histogram(_k, _h); yerel_histogram(_k[:, :3], _h)
yerel_histogram_gil(_k, _h); yerel_histogram_gil(_k[:, :3], _h)
print("Numba çekirdekleri derlendi.")

# %% [markdown]
# ## Bölüm 4 — Madde 4: doğrulama (`np.bincount` ve `cv2.calcHist` ile)
#
# Her görüntü ve her bölme biçimi için:
# * paralel histogram ile `np.bincount(img.ravel(), minlength=256)` ve `cv2.calcHist([img], [0], None, [256], [0, 256])`
#   arasındaki **maksimum mutlak fark** (0 olmalı),
# * histogram toplamı = piksel sayısı, her yerel histogramın toplamı = o parçanın piksel sayısı,
# * dört parçanın gerçekten **dört farklı işletim sistemi thread'inde** sayıldığı (`native_id`).

# %%
sonuc4 = {}
print(f"{'görüntü':18s} {'bölme':7s} {'parça boyutları':38s} {'toplam':>9s} {'|Δ bincount| maks':>18s} "
      f"{'|Δ calcHist| maks':>18s} {'thread':>7s}")
for ad_img, img in [("astronaut", gri["astronaut"]), ("coffee", gri["coffee"]),
                    ("astronaut_511x509", tek_boyut), ("astronaut_4096", buyuk)]:
    ref_np = np.bincount(img.ravel(), minlength=256).astype(np.int64)
    ref_cv = cv2.calcHist([img], [0], None, [256], [0, 256]).ravel().astype(np.int64)
    for bolme in BOLMELER:
        kayit = {}
        H, yerel = paralel_histogram(img, bolme, kayit=kayit)
        parcalar = BOLMELER[bolme](*img.shape)
        boyutlar = [(sr.stop - sr.start) * (sc.stop - sc.start) for _, sr, sc in parcalar]
        assert np.array_equal(yerel.sum(axis=1), boyutlar)              # her thread kendi parçasını tam saydı
        assert H.sum() == img.size
        d_np, d_cv = int(np.abs(H - ref_np).max()), int(np.abs(H - ref_cv).max())
        assert d_np == 0 and d_cv == 0
        assert np.array_equal(tek_thread_histogram(img), H) and np.array_equal(sirali_parcalar(img, bolme), H)
        n_thread = len({v[1] for v in kayit.values()})
        assert n_thread == 4
        if bolme == "şerit":
            sonuc4[ad_img] = (H, yerel.copy(), ref_cv)
        print(f"{ad_img:18s} {bolme:7s} {str([f'{sr.stop - sr.start}×{sc.stop - sc.start}' for _, sr, sc in parcalar]):38s} "
              f"{int(H.sum()):9d} {d_np:18d} {d_cv:18d} {n_thread:7d}")

# Uç ve tek sayılı boyutlar (rastgele görüntüler): 1 satırlı görüntüde bazı parçalar boş kalır
rng = np.random.default_rng(7)
for (h, w) in [(1, 1), (1, 9), (3, 1), (5, 7), (13, 29), (401, 599)]:
    r = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    for bolme in BOLMELER:
        assert np.array_equal(paralel_histogram(r, bolme)[0], np.bincount(r.ravel(), minlength=256))
print("Uç boyut testleri (1×1, 1×9, 3×1, 5×7, 13×29, 401×599) iki bölme biçiminde de geçti.")
print("Sonuç: paralel histogram, np.bincount ve cv2.calcHist ile tüm görüntülerde BİREBİR aynı (maks. fark 0).")

# %% [markdown]
# ### Yarış durumu neden yok? (kısa gösterim)
#
# Karşılaştırma için, dört thread'in **tek bir ortak** histograma kilitsiz yazdığı hatalı bir sürüm de denenir.
# `h[v] += 1` aslında "oku → 1 ekle → yaz" üç adımıdır; iki thread aynı kutuyu aynı anda artırırsa bir artış kaybolur.
# Sonucun doğru çıkması garanti değildir (zamanlamaya bağlıdır); kaybolan sayım görülürse bu, yerel histogram
# yönteminin neden gerekli olduğunu gösterir.

# %%
@njit(nogil=True)
def ortak_histograma_yaz(parca, h_ortak):
    """HATALI yöntem (yalnızca gösterim): sıfırlamadan, paylaşılan diziye kilitsiz yazar."""
    satir, sutun = parca.shape
    for i in range(satir):
        for j in range(sutun):
            h_ortak[parca[i, j]] += 1

h_ortak = np.zeros(256, np.int64)
ortak_histograma_yaz(gri["coffee"][:2, :2], h_ortak)        # derleme
kayip = []
for deneme in range(5):
    h_ortak[:] = 0
    _thread_baslat_bekle([(f"R{k}", ortak_histograma_yaz, (buyuk[sr, sc], h_ortak))
                          for k, (_, sr, sc) in enumerate(seritler(*buyuk.shape))])
    kayip.append(int(buyuk.size - h_ortak.sum()))
print("Ortak histogram + kilitsiz 4 thread (4096×4096), 5 denemede kaybolan sayım:", kayip)
print("Yerel histogram yönteminde kaybolan sayım: 0 (Bölüm 4'te toplam = piksel sayısı doğrulandı)")

# %% [markdown]
# ## Bölüm 5 — Madde 4: grafikler
#
# * Üst satır: her görüntünün histogramı; çubuklar **dört thread'in yerel histogramlarının üst üste yığılmış** hâlidir
#   (her renk bir thread'in katkısı), siyah çizgi `cv2.calcHist` referansıdır — yığılmış çubukların tepesi çizgiyle çakışır.
# * Alt satır: dört yerel histogram ayrı ayrı (her şeridin parlaklık dağılımı farklıdır).

# %%
renk = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
x = np.arange(256)
goster_listesi = ["astronaut", "coffee"]
fig, eksen = plt.subplots(2, 2, figsize=(16, 9))
for j, ad_img in enumerate(goster_listesi):
    H, yerel, ref_cv = sonuc4[ad_img]
    alt = np.zeros(256)
    for k in range(4):
        eksen[0, j].bar(x, yerel[k], bottom=alt, width=1.0, color=renk[k], label=f"thread {k} (şerit {k})")
        alt += yerel[k]
    eksen[0, j].plot(x, ref_cv, color="black", lw=1.0, label="cv2.calcHist (referans)")
    baslik = f"{ad_img}: paralel histogram = 4 yerel histogramın toplamı"
    if H.max() > 3 * np.percentile(H, 99):            # tek bir çok yüksek tepe (ör. siyah = 0) ölçeği bozmasın
        ust = 1.3 * np.percentile(H, 99)
        eksen[0, j].set_ylim(0, ust)
        eksen[1, j].set_ylim(0, ust)
        tepe = int(np.argmax(H))
        baslik += f"\n(y ekseni kesildi; {tepe} değerindeki tepe = {int(H[tepe]):,d} piksel)"
    eksen[0, j].set_title(baslik)
    eksen[0, j].set_xlabel("gri değer")
    eksen[0, j].set_ylabel("piksel sayısı")
    eksen[0, j].set_xlim(-1, 256)
    eksen[0, j].legend(fontsize=8)
    for k in range(4):
        eksen[1, j].plot(x, yerel[k], color=renk[k], lw=1.2, label=f"thread {k}: {int(yerel[k].sum()):,d} piksel")
    eksen[1, j].set_title(f"{ad_img}: thread başına yerel histogramlar")
    eksen[1, j].set_xlabel("gri değer")
    eksen[1, j].set_ylabel("piksel sayısı")
    eksen[1, j].set_xlim(-1, 256)
    eksen[1, j].legend(fontsize=8)
    for e in eksen[:, j]:
        e.grid(alpha=0.3)
fig.suptitle("Madde 4 — Thread'lerle paralel histogram (4 parça, yerel histogram + toplama)", fontsize=14)
fig.tight_layout()
goster(fig, "m4_paralel_histogram.png")

# Parçaları görüntü üzerinde göster
fig, eksen = plt.subplots(1, 2, figsize=(13, 5))
for e, ad_img in zip(eksen, goster_listesi):
    img = gri[ad_img]
    e.imshow(img, cmap="gray", vmin=0, vmax=255)
    for k, (_, sr, sc) in enumerate(seritler(*img.shape)):
        e.add_patch(plt.Rectangle((-0.5, sr.start - 0.5), img.shape[1], sr.stop - sr.start, fill=False,
                                  edgecolor=renk[k], lw=2.5))
        e.text(8, (sr.start + sr.stop) / 2, f"thread {k}", color=renk[k], fontsize=12, weight="bold", va="center",
               bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"))
    e.set_title(f"{ad_img}: 4 şerit → 4 thread")
    e.set_xlabel("sütun (x)")
    e.set_ylabel("satır (y)")
fig.tight_layout()
goster(fig, "m4_seritler.png")

# %% [markdown]
# ### Yorum (Madde 4)
#
# * Paralel histogram, dört farklı thread'de sayılan yerel histogramların toplamıdır ve `np.bincount` ile
#   `cv2.calcHist` sonuçlarıyla **tüm görüntülerde ve her iki bölme biçiminde (şerit/çeyrek) birebir aynıdır**
#   (maksimum mutlak fark 0, toplam = piksel sayısı). Tek sayılı (511×509) ve uç (1×1, 1×9 …) boyutlar da doğru sayılır.
# * Toplama işlemi sırası değiştirilebilir (değişme ve birleşme özelliği) olduğu için parçaların hangi sırayla
#   bittiği sonucu etkilemez; bu da histogramı paralelleştirmeye çok uygun kılar.
# * Ortak dizi + kilitsiz yazma denemesi, yarış durumunda sayımların kaybolabileceğini gösterir (yukarıdaki çıktı);
#   yerel histogram yöntemi bu sorunu kilit maliyeti olmadan çözer. Birleştirme maliyeti yalnızca 4×256 toplama
#   işlemidir, görüntü boyutundan bağımsızdır.
# * Yerel histogramlar görüntünün farklı bölgelerinin farklı dağılımlarını da gösterir (ör. astronaut'ta alt şeritlerde
#   koyu kask nedeniyle 0'a yakın değerler yoğunlaşır).

# %% [markdown]
# ## Bölüm 6 — Madde 5: süre ölçüm yöntemi
#
# * `time.perf_counter_ns()`, her yöntem için 5 ısınma turu, ardından küçük görüntülerde 300, büyük görüntüde 30
#   tekrar; **medyan** (ve 25./75. yüzdelik) raporlanır. Yerel histogram tamponları önceden ayrılır.
# * Yöntemler (hepsi aynı sayma döngüsünü kullanır, yalnızca thread düzeni değişir):
#   1. **1 thread – tüm görüntü**: tek çağrıda bütün görüntü,
#   2. **1 thread – 4 şerit sırayla**: referans,
#   3. **4 thread – yeni Thread'ler**: her çağrıda 4 `threading.Thread` oluşturulur/başlatılır/beklenir (Madde 4 yapısı),
#   4. **4 thread – hazır havuz**: önceden oluşturulmuş `ThreadPoolExecutor(4)`.
# * Kütüphane referansları: `np.bincount` (tek thread, C) ve `cv2.calcHist` (OpenCV, kendi içinde paralel olabilir).
# * Görüntüler: astronaut, coffee, 4096×4096 büyütülmüş astronaut ve ek olarak 4096×4096 **rastgele gürültü**
#   (içeriğin sayma hızına etkisini göstermek için).
# * **Kontrol deneyi:** paylaşılan sanal makinede 4 thread'in gerçekte kaç kat hızlanma verebildiği, önbellekte duran
#   küçük veriyle tamamen hesap-yoğun bir testle ölçülür (pratik tavan).

# %%
HAVUZ = ThreadPoolExecutor(max_workers=4, thread_name_prefix="havuz")

def havuz_histogram(img, yerel):
    parcalar = seritler(*img.shape)
    isler = [HAVUZ.submit(yerel_histogram, img[sr, sc], yerel[k]) for k, (_, sr, sc) in enumerate(parcalar)]
    for f in isler:
        f.result()
    return yerel.sum(axis=0)

def olc(fn, tekrar, isinma=5):
    """(medyan, p25, p75) milisaniye."""
    for _ in range(isinma):
        fn()
    t = np.empty(tekrar, np.int64)
    for k in range(tekrar):
        t0 = time.perf_counter_ns()
        fn()
        t[k] = time.perf_counter_ns() - t0
    return np.median(t) / 1e6, np.percentile(t, 25) / 1e6, np.percentile(t, 75) / 1e6

t_bos4 = olc(lambda: _thread_baslat_bekle([(f"b{k}", lambda: None, ()) for k in range(4)]), 300)[0]
print(f"4 boş Thread oluştur+başlat+bekle: medyan {t_bos4 * 1e3:.1f} µs")

@njit(nogil=True)
def tekrarla(parca, h, n):
    for _ in range(n):
        yerel_histogram(parca, h)

_a = gri["astronaut"]; _y = np.empty((4, 256), np.int64)
_isler = [(_a[sr, sc], _y[k], 100) for k, (_, sr, sc) in enumerate(seritler(*_a.shape))]
tekrarla(*_isler[0][:2], 1)
t_hesap1 = olc(lambda: [tekrarla(*x) for x in _isler], 9, 2)[0]
t_hesap4 = olc(lambda: _thread_baslat_bekle([(f"h{k}", tekrarla, x) for k, x in enumerate(_isler)]), 9, 2)[0]
PARALEL_TAVAN = t_hesap1 / t_hesap4
print(f"Hesap-yoğun kontrol (önbellekte, 4×100 sayım): 1 thread {t_hesap1:.1f} ms, 4 thread {t_hesap4:.1f} ms "
      f"→ makinenin sağladığı paralel hızlanma ≈ {PARALEL_TAVAN:.2f}× (ideal {min(4, KULLANILABILIR)}×)")
if hasattr(os, "getloadavg"):
    print("Sistem yük ortalaması (1/5/15 dk):", tuple(round(v, 2) for v in os.getloadavg()))

# %% [markdown]
# ## Bölüm 7 — Madde 5: ölçümler

# %%
# Ek: aynı boyutta düzgün dağılımlı rastgele gürültü görüntüsü — içeriğin (ardışık aynı değerlerin) sayma hızına
# etkisini görmek için. Büyütülmüş astronaut'ta komşu pikseller çoğunlukla aynı kutuya düşer.
gurultu = np.random.default_rng(0).integers(0, 256, size=(4096, 4096), dtype=np.uint8)
olcum_goruntuleri = {"astronaut 512×512": gri["astronaut"], "coffee 400×600": gri["coffee"],
                     "büyük 4096×4096": buyuk, "gürültü 4096×4096": gurultu}
TEKRAR = {"astronaut 512×512": 300, "coffee 400×600": 300, "büyük 4096×4096": 30, "gürültü 4096×4096": 30}
ayni_komsu = {ad: float(np.mean(img[:, 1:] == img[:, :-1])) for ad, img in olcum_goruntuleri.items()}
for ad, oran in ayni_komsu.items():
    print(f"{ad:18s}: yatay komşusuyla aynı değere sahip piksel oranı = {oran:.3f}")
satirlar5 = []
for ad_img, img in olcum_goruntuleri.items():
    beklenen = np.bincount(img.ravel(), minlength=256)
    h1 = np.empty(256, np.int64)
    yerel = np.empty((4, 256), np.int64)
    yontemler = {
        "1 thread – tüm görüntü": lambda: tek_thread_histogram(img, h1),
        "1 thread – 4 şerit sırayla": lambda: sirali_parcalar(img, "şerit", yerel),
        "4 thread – yeni Thread'ler": lambda: paralel_histogram(img, "şerit", yerel_histogram, yerel)[0],
        "4 thread – hazır havuz": lambda: havuz_histogram(img, yerel),
        "ref: np.bincount": lambda: np.bincount(img.ravel(), minlength=256),
        "ref: cv2.calcHist": lambda: cv2.calcHist([img], [0], None, [256], [0, 256]),
    }
    for yontem, fn in yontemler.items():
        sonuc = np.asarray(fn()).ravel().astype(np.int64)
        assert np.array_equal(sonuc, beklenen), yontem          # ölçülen her yöntem doğru mu?
        med, p25, p75 = olc(fn, TEKRAR[ad_img])
        satirlar5.append({"görüntü": ad_img, "yöntem": yontem, "medyan_ms": med, "p25_ms": p25, "p75_ms": p75,
                          "piksel": img.size})
for r in satirlar5:
    taban = next(x for x in satirlar5 if x["görüntü"] == r["görüntü"] and x["yöntem"] == "1 thread – tüm görüntü")
    r["hızlanma"] = taban["medyan_ms"] / r["medyan_ms"]
    r["ns_piksel"] = r["medyan_ms"] * 1e6 / r["piksel"]

print(f"Çekirdek sayısı: {CEKIRDEK} (kullanılabilir {KULLANILABILIR}); ısınma 5; tekrar 300 / 300 / 30 / 30")
print(f"{'görüntü':18s} {'yöntem':28s} {'medyan ms':>10s} {'p25–p75 ms':>17s} {'hızlanma':>9s} {'ns/piksel':>10s}")
for r in satirlar5:
    print(f"{r['görüntü']:18s} {r['yöntem']:28s} {r['medyan_ms']:10.3f} {r['p25_ms']:8.3f}–{r['p75_ms']:<8.3f} "
          f"{r['hızlanma']:8.2f}× {r['ns_piksel']:10.3f}")
(SONUC / "m5_histogram_sureleri.json").write_text(json.dumps(
    {"cpu_count": CEKIRDEK, "kullanilabilir": KULLANILABILIR, "islemci": islemci_modeli(),
     "paralel_tavan": PARALEL_TAVAN, "olcumler": satirlar5}, ensure_ascii=False, indent=1), encoding="utf-8")
print("[kaydedildi] results/m5_histogram_sureleri.json")

# %% [markdown]
# ### GIL deneyi: aynı sayma döngüsü GIL'i tutarsa
#
# `yerel_histogram_gil`, Bölüm 3'teki ile **aynı** derlenmiş döngüdür; tek farkı `nogil=False` olmasıdır. Bu durumda
# 4 thread aynı anda çalışamaz, sırayla GIL'i beklerler.

# %%
yerel = np.empty((4, 256), np.int64)
gil_sonuc = {}
for etiket, kernel in [("nogil=True ", yerel_histogram), ("nogil=False", yerel_histogram_gil)]:
    t1 = olc(lambda: [kernel(buyuk[sr, sc], yerel[k]) for k, (_, sr, sc) in enumerate(seritler(*buyuk.shape))], 30)[0]
    t4 = olc(lambda: paralel_histogram(buyuk, "şerit", kernel, yerel), 30)[0]
    assert np.array_equal(paralel_histogram(buyuk, "şerit", kernel, yerel)[0], np.bincount(buyuk.ravel(), minlength=256))
    gil_sonuc[etiket] = (t1, t4)
    print(f"Numba {etiket}  4096×4096: 1 thread {t1:7.3f} ms | 4 thread {t4:7.3f} ms | hızlanma {t1 / t4:.2f}×")

# %% [markdown]
# ## Bölüm 8 — Madde 5: grafik

# %%
yontem_sirasi = ["1 thread – tüm görüntü", "1 thread – 4 şerit sırayla", "4 thread – yeni Thread'ler",
                 "4 thread – hazır havuz", "ref: np.bincount", "ref: cv2.calcHist"]
etiketler = ["1T tüm", "1T sıralı\nşerit", "4T yeni\nThread", "4T havuz", "np.bincount", "cv2.calcHist"]
renkler = ["tab:gray", "tab:blue", "tab:red", "tab:orange", "tab:purple", "tab:green"]
fig, eksen = plt.subplots(1, 4, figsize=(22, 5))
for e, ad_img in zip(eksen, olcum_goruntuleri):
    rs = [next(r for r in satirlar5 if r["görüntü"] == ad_img and r["yöntem"] == y) for y in yontem_sirasi]
    med = [r["medyan_ms"] for r in rs]
    hata = [[r["medyan_ms"] - r["p25_ms"] for r in rs], [r["p75_ms"] - r["medyan_ms"] for r in rs]]
    cub = e.bar(range(len(rs)), med, yerr=hata, color=renkler, capsize=4)
    for c, r in zip(cub, rs):
        e.text(c.get_x() + c.get_width() / 2, c.get_height(), f"{r['hızlanma']:.2f}×", ha="center", va="bottom",
               fontsize=9)
    e.set_xticks(range(len(rs)), etiketler, fontsize=8)
    e.set_ylabel("medyan süre (ms)")
    e.set_title(ad_img)
    e.grid(axis="y", alpha=0.3)
fig.suptitle(f"Madde 5 — Histogram süresi: 1 thread ↔ 4 thread (çubuk üstü: 1T tüm görüntüye göre hızlanma; "
             f"{CEKIRDEK} çekirdek)", fontsize=13)
fig.tight_layout()
goster(fig, "m5_histogram_sure.png")

# %% [markdown]
# ## Bölüm 9 — Yorum (Madde 5)
#
# Aşağıdaki hücre yorumdaki sayıları bu çalıştırmanın ölçümlerinden yazdırır; metin, kaydedilen çalıştırmadaki
# (4 çekirdekli Intel Xeon, paylaşılan KVM sanal makinesi) değerlere dayanır.

# %%
def bul(g, y):
    return next(r for r in satirlar5 if r["görüntü"] == g and r["yöntem"] == y)
print(f"{'görüntü':18s} {'1T tüm ms':>10s} {'4T yeni ms':>11s} {'hızlanma':>9s} {'4T havuz ms':>12s} {'hızlanma':>9s} "
      f"{'bincount ms':>12s} {'calcHist ms':>12s}")
for g in olcum_goruntuleri:
    a, b, c = bul(g, "1 thread – tüm görüntü"), bul(g, "4 thread – yeni Thread'ler"), bul(g, "4 thread – hazır havuz")
    print(f"{g:18s} {a['medyan_ms']:10.3f} {b['medyan_ms']:11.3f} {b['hızlanma']:8.2f}× {c['medyan_ms']:12.3f} "
          f"{c['hızlanma']:8.2f}× {bul(g, 'ref: np.bincount')['medyan_ms']:12.3f} "
          f"{bul(g, 'ref: cv2.calcHist')['medyan_ms']:12.3f}")
print(f"Thread maliyeti ≈ {t_bos4 * 1e3:.0f} µs; makinenin hesap-yoğun paralel tavanı ≈ {PARALEL_TAVAN:.2f}×")

# %% [markdown]
# **Gözlemler ve açıklamalar** (kaydedilen çalıştırmadaki sayılarla):
#
# 1. **Küçük görüntülerde 4 thread daha yavaştır:** astronaut 1 thread **0,161 ms**, 4 yeni thread **0,535 ms (0,30×)**,
#    hazır havuz 0,375 ms (0,43×); coffee 0,154 → 0,696 ms (0,22×). 4 thread'i oluşturup beklemek tek başına ≈ **409 µs**
#    sürdüğü için, ≈ 0,15 ms'lik sayım işini bölmenin faydası olamaz.
# 2. **Büyük görüntüde 4 thread hızlandırır:** büyütülmüş astronaut 4096×4096 için 1 thread **14,070 ms** → 4 yeni thread
#    **9,642 ms (1,46×)**, hazır havuz **8,212 ms (1,71×)**. Rastgele gürültü 4096×4096: 10,400 → 8,068 ms (1,29×), havuz
#    6,082 ms (1,71×). Sıralı 4 şerit (13,399 ms) tek çağrıyla neredeyse aynıdır; yani bölmenin kendisi maliyetsizdir,
#    kazanç tamamen eşzamanlı çalışmadan gelir.
# 3. **GIL'in etkisi:** aynı sayma döngüsü `nogil=True` ile 15,414 → 9,577 ms (**1,61×**), `nogil=False` ile 16,673 → 15,371 ms
#    (**1,08×**, pratikte kazanç yok). GIL'i tutan kodda thread'ler sırayla çalışmak zorundadır; bu yüzden Madde 4'te sayma
#    döngüsü `@njit(nogil=True)` ile derlenmiştir.
# 4. **Neden 4× değil?** Histogram, parlaklık işleminden farklı olarak bellek değil **hesap/gecikme** sınırlıdır: piksel başına
#    0,5–0,8 ns, yani yalnızca ≈ 1,2–2 GB/s okuma hızı (salt kopyanın ≈ 29 GB/s'sinin çok altında). Bu tür bir iş çekirdek
#    sayısıyla iyi ölçeklenmelidir; burada sınırlayan, paylaşımlı sanal makinenin verdiği paralelliktir (ölçüm sırasında yük
#    ortalaması 2,2; kısa kontrol deneyi 1,24×, `02` not defterindeki aynı türden kontrol 1,68× verdi). Ayrıca `h[v] += 1`
#    aynı kutuya art arda yazıldığında her artış bir öncekinin bitmesini bekler: büyütülmüş astronaut'ta piksellerin %56,8'i
#    yatay komşusuyla aynı değerdedir ve tek thread **0,839 ns/piksel** sürer; gürültüde bu oran %0,4 ve süre **0,620 ns/piksel**
#    olur. Yani histogram süresi görüntünün **içeriğine** de bağlıdır.
# 5. **Kütüphanelerle karşılaştırma:** `np.bincount` 4096×4096'da ≈ **90,6 ms** sürdü (tek thread Numba döngüsünden ≈ 6 kat
#    yavaş), çünkü `uint8` girdiyi önce 8 baytlık tamsayı dizisine çevirir (≈ 134 MB geçici dizi). `cv2.calcHist` ise
#    elle optimize edilmiş ve OpenCV'nin kendi thread havuzunu kullanan (`cv2.getNumThreads() = 4`) bir uygulamadır:
#    büyük görüntüde 8,590 ms (bizim 4 thread havuz sürümümüz 8,212 ms ile aynı düzeyde), gürültüde 3,914 ms.
# 6. **Birleştirme maliyeti** yalnızca 4 × 256 = 1024 toplama işlemidir ve görüntü boyutundan bağımsızdır; yerel histogram
#    yöntemi hem doğru (Madde 4'te fark 0) hem de kilitsiz olduğu için ölçeklenmeye engel değildir. Sonuç olarak: küçük
#    görüntüde tek thread, büyük görüntüde (ve özellikle çok çekirdekli, boş bir makinede) 4 thread tercih edilmelidir.

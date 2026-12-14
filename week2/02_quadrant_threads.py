# %% [markdown]
# # Görev 1 — Madde 2 ve 3: Çeyreklere Bölme, Her Çeyreğe Ayrı Thread ile Farklı Parlaklık ve Süre Ölçümü
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# **Ders:** EBLG351 Görüntü İşleme — Görev 1: Quantizasyon ve Histogram
#
# | Madde | Puan | Bu dosyada karşılayan bölüm |
# |---|---|---|
# | Madde 2 — görüntüyü 4 çeyreğe bölme, **her çeyrek kendi thread'inde**, her çeyreğe **farklı parlaklık** (+60, −40, +30, −70; 0–255 kırpma), birleştirme, tek/çift olmayan boyutlar, sonuç gösterimi, tek thread'li referansla doğrulama | 20 | Bölüm 2 – Bölüm 6 |
# | Madde 3 — parlaklık işleminin süresi: **tüm görüntü 1 thread** ↔ **çeyrekler 4 thread** (+ sıralı çeyrekler referansı); `perf_counter_ns`, ısınma, çok tekrar, medyan; oran ve yorum (thread maliyeti, GIL, bellek bant genişliği, görüntü boyutu); orijinal + 4096×4096 büyük görüntü | 15 | Bölüm 7 – Bölüm 11 |
# | Madde 1 | 15 | `01_quantization_6bit.ipynb` |
# | Madde 4–5 | 35 | `03_parallel_histogram.ipynb` |
# | Madde 6 | 15 | `04_linear_transforms.ipynb` |
#
# > Bu not defterindeki kodun aynısı düz Python dosyası olarak **`02_quadrant_threads.py`** içinde de vardır
# > (`python 02_quadrant_threads.py` ile baştan sona çalışır, şekilleri ve tabloları `results/` klasörüne kaydeder).

# %% [markdown]
# ## Bölüm 1 — Kurulum: kütüphaneler, yollar, işlemci bilgisi
#
# Süre ölçümleri işlemci çekirdek sayısına çok bağlı olduğu için, ölçümün yapıldığı makinenin
# **mantıksal çekirdek sayısı** ve bu sürecin kullanabildiği çekirdek sayısı (`sched_getaffinity`) yazdırılır.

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
print(f"Çekirdek : os.cpu_count() = {CEKIRDEK}, bu sürecin kullanabildiği = {KULLANILABILIR}")
print("Klasör   :", KLASOR)

# %% [markdown]
# ## Bölüm 2 — Görüntüleri gri seviye okuma, tek boyutlu (odd) örnek ve büyük test görüntüsü
#
# * `astronaut` (512×512) ve `coffee` (400×600) `cv2.IMREAD_GRAYSCALE` ile tek kanallı `uint8` olarak okunur.
# * Tek sayılı boyutların doğru işlendiğini göstermek için astronaut'tan **511×509** boyutunda bir kesit alınır.
# * Madde 3'teki süre ölçümü için astronaut, `cv2.resize(..., INTER_CUBIC)` ile **4096×4096** (≈16,8 milyon piksel)
#   boyutuna büyütülür. Büyük görüntü, thread'lerin kendi maliyetinin iş miktarı yanında küçük kaldığı durumu temsil eder.

# %%
kaynaklar = {k["name"]: k for k in json.loads((ASSETS / "sources.json").read_text(encoding="utf-8"))}
gri = {}
for ad in ["astronaut", "coffee"]:
    yol = ASSETS / f"{ad}.png"
    assert hashlib.sha256(yol.read_bytes()).hexdigest() == kaynaklar[ad]["sha256"], f"{ad}: SHA-256 uyuşmuyor"
    gri[ad] = cv2.imread(str(yol), cv2.IMREAD_GRAYSCALE)
    assert gri[ad] is not None and gri[ad].dtype == np.uint8 and gri[ad].ndim == 2

tek_boyut = gri["astronaut"][:511, :509].copy()                     # 511×509: iki boyut da tek sayı
buyuk = cv2.resize(gri["astronaut"], (4096, 4096), interpolation=cv2.INTER_CUBIC)

for ad, img in [("astronaut", gri["astronaut"]), ("coffee", gri["coffee"]),
                ("astronaut_511x509", tek_boyut), ("astronaut_4096", buyuk)]:
    print(f"{ad:18s} boyut={img.shape}  piksel={img.size:>10,d}  dtype={img.dtype}  "
          f"bellek={img.nbytes / 2**20:7.2f} MiB")

# %% [markdown]
# ## Bölüm 3 — Çeyreklere bölme (tek sayılı boyutlar dahil) ve parlaklık değerleri
#
# Görüntü yüksekliği `H`, genişliği `W` olsun. Bölme noktaları `h2 = H // 2`, `w2 = W // 2`:
#
# | Çeyrek | Satırlar | Sütunlar | Parlaklık `b` |
# |---|---|---|---|
# | Sol üst | `0 … h2−1` | `0 … w2−1` | **+60** |
# | Sağ üst | `0 … h2−1` | `w2 … W−1` | **−40** |
# | Sol alt | `h2 … H−1` | `0 … w2−1` | **+30** |
# | Sağ alt | `h2 … H−1` | `w2 … W−1` | **−70** |
#
# `H` veya `W` tek sayı olduğunda fazladan kalan satır/sütun **alt/sağ** çeyreklere eklenir; böylece dört çeyrek
# görüntüyü **boşluksuz ve örtüşmesiz** kaplar (aşağıda her piksel tam 1 kez sayılarak kontrol edilir).
#
# Parlaklık işlemi: `s = clip(p + b, 0, 255)`. Toplama `uint8` içinde yapılırsa taşma (ör. 250 + 60 = 54) olur,
# bu yüzden ara hesap daha geniş tamsayı (`int32`/`int16`) ile yapılıp sonra 0–255 aralığına kırpılır.

# %%
PARLAKLIK = {"Sol üst": +60, "Sağ üst": -40, "Sol alt": +30, "Sağ alt": -70}

def ceyrekler(h: int, w: int):
    """(ad, satır_dilimi, sütun_dilimi) listesi. Tek boyutlarda fazlalık alt/sağ çeyreğe gider."""
    h2, w2 = h // 2, w // 2
    return [("Sol üst", slice(0, h2), slice(0, w2)),
            ("Sağ üst", slice(0, h2), slice(w2, w)),
            ("Sol alt", slice(h2, h), slice(0, w2)),
            ("Sağ alt", slice(h2, h), slice(w2, w))]

# Kaplama kontrolü: her piksel tam bir kez bir çeyreğe düşmeli (çeşitli tek/çift ve uç boyutlar)
for (h, w) in [(1, 1), (1, 7), (6, 1), (2, 2), (3, 5), (511, 509), (400, 600)]:
    sayac = np.zeros((h, w), np.int32)
    for _, sr, sc in ceyrekler(h, w):
        sayac[sr, sc] += 1
    assert np.all(sayac == 1), (h, w)
print("Kaplama kontrolü geçti: tüm boyutlarda her piksel tam olarak 1 çeyreğe ait.")
for ad, sr, sc in ceyrekler(*tek_boyut.shape):
    print(f"  511×509 → {ad:8s} satır {sr.start:3d}–{sr.stop - 1:3d}, sütun {sc.start:3d}–{sc.stop - 1:3d} "
          f"→ boyut {sr.stop - sr.start}×{sc.stop - sc.start}, b = {PARLAKLIK[ad]:+d}")

# %% [markdown]
# ## Bölüm 4 — Parlaklık çekirdekleri (kernel) ve 4 thread'li işleyici
#
# Aynı işlem iki farklı biçimde yazılmıştır; ikisi de çalışırken Python'un **GIL**'ini (Global Interpreter Lock)
# bırakabilir, böylece 4 thread gerçekten aynı anda 4 çekirdekte çalışabilir:
#
# 1. **`parlaklik_nb`** — Numba ile makine koduna derlenen açık döngü, `@njit(nogil=True)`. Fonksiyon
#    çağrıldığında GIL bırakılır; döngünün tamamı GIL olmadan yürür.
# 2. **`parlaklik_np`** — NumPy ufunc'ları (`astype`, `+=`, `np.clip`, atama). NumPy her ufunc'ın iç döngüsünde
#    GIL'i bırakır; ancak ufunc'lar arasındaki Python satırları GIL'i tekrar alır.
#
# **Thread yapısı (`dort_thread_parcala_birlestir`)**: her çeyrek için ayrı bir `threading.Thread` oluşturulur.
# Her thread yalnızca kendi çeyreğini okur ve sonucu kendi çıktısına yazar (paylaşılan yazma yok → kilit gerekmez).
# Ana thread `join()` ile hepsini bekler ve dört parçayı `np.vstack/np.hstack` ile **birleştirir**.
# Süre ölçümünde kullanılan `dort_thread` ise parçaları doğrudan önceden ayrılmış çıktı dizisinin ilgili
# **görünümüne (view)** yazar; bu da birleştirme işini kopyasız yapar. İki sürümün aynı sonucu verdiği kontrol edilir.
#
# Thread içinde oluşan bir hata `threading.Thread` tarafından sessizce yutulmasın diye hatalar toplanıp ana thread'de
# yeniden fırlatılır.

# %%
def _parlaklik_dongu(src, dst, b):
    """Açık döngü: dst = clip(src + b, 0, 255). src/dst: 2B uint8 (görünüm olabilir)."""
    h, w = src.shape
    for i in range(h):
        for j in range(w):
            v = np.int32(src[i, j]) + b
            if v < 0:
                v = 0
            elif v > 255:
                v = 255
            dst[i, j] = v

parlaklik_nb = njit(nogil=True)(_parlaklik_dongu)        # GIL'i bırakan derlenmiş sürüm
parlaklik_nb_gil = njit(nogil=False)(_parlaklik_dongu)   # aynı kod, GIL'i TUTAN sürüm (Bölüm 10 deneyi için)

@njit(nogil=True)
def parlaklik_nb_tum(src, dst, h2, w2, b_su, b_sau, b_sa, b_saa):
    """TEK çağrıda tüm görüntü (tek thread, GIL bir kez bırakılır): dört bölge derlenmiş kod içinde sırayla
    işlenir, araya Python yorumlayıcısı girmez."""
    parlaklik_nb(src[:h2, :w2], dst[:h2, :w2], b_su)
    parlaklik_nb(src[:h2, w2:], dst[:h2, w2:], b_sau)
    parlaklik_nb(src[h2:, :w2], dst[h2:, :w2], b_sa)
    parlaklik_nb(src[h2:, w2:], dst[h2:, w2:], b_saa)

def parlaklik_np(src, dst, b):
    """NumPy sürümü: int16'da topla, 0–255'e kırp, uint8 çıktıya yaz."""
    ara = src.astype(np.int16)
    ara += b
    np.clip(ara, 0, 255, out=ara)
    dst[...] = ara

def parlaklik_python(src, dst, b):
    """Saf Python döngüsü (yalnızca GIL deneyi için; çok yavaştır)."""
    h, w = src.shape
    for i in range(h):
        for j in range(w):
            v = int(src[i, j]) + b
            dst[i, j] = 0 if v < 0 else (255 if v > 255 else v)

def _thread_baslat_bekle(isler):
    """isler: [(isim, fonksiyon, argümanlar)] → her biri ayrı threading.Thread; hepsi start, sonra join."""
    hatalar = []
    def sarmal(fn, args):
        try:
            fn(*args)
        except BaseException as e:          # thread içindeki hatayı ana thread'e taşı
            hatalar.append(e)
    th = [threading.Thread(target=sarmal, args=(fn, args), name=isim) for isim, fn, args in isler]
    for t in th:
        t.start()
    for t in th:
        t.join()
    if hatalar:
        raise hatalar[0]

def dort_thread(img, kernel=parlaklik_nb, out=None):
    """4 thread; her thread kendi çeyreğini çıktı dizisinin kendi görünümüne yazar (kopyasız birleştirme).
    out verilirse önceden ayrılmış çıktı tamponu kullanılır (süre ölçümünde bellek ayırma maliyetini dışlamak için)."""
    out = np.empty_like(img) if out is None else out
    _thread_baslat_bekle([(f"T{k}-{ad}", kernel, (img[sr, sc], out[sr, sc], PARLAKLIK[ad]))
                          for k, (ad, sr, sc) in enumerate(ceyrekler(*img.shape))])
    return out

def dort_thread_parcala_birlestir(img, kernel=parlaklik_nb, kayit=None):
    """Madde 2 gösterimi: 4 thread ayrı parça üretir, ana thread parçaları açıkça birleştirir."""
    parcalar = {}
    def is_parcacigi(ad, sr, sc):
        t = threading.current_thread()
        parca = np.empty((sr.stop - sr.start, sc.stop - sc.start), np.uint8)
        t0 = time.perf_counter_ns()
        kernel(img[sr, sc], parca, PARLAKLIK[ad])
        if kayit is not None:
            kayit[ad] = {"thread": t.name, "native_id": threading.get_native_id(),
                         "sure_us": (time.perf_counter_ns() - t0) / 1e3}
        parcalar[ad] = parca
    _thread_baslat_bekle([(f"T{k}-{ad}", is_parcacigi, (ad, sr, sc))
                          for k, (ad, sr, sc) in enumerate(ceyrekler(*img.shape))])
    ust = np.hstack([parcalar["Sol üst"], parcalar["Sağ üst"]])
    alt = np.hstack([parcalar["Sol alt"], parcalar["Sağ alt"]])
    return np.vstack([ust, alt])

def sirali_ceyrekler(img, kernel=parlaklik_nb, out=None):
    """1 thread (ana thread): dört çeyrek sırayla işlenir."""
    out = np.empty_like(img) if out is None else out
    for ad, sr, sc in ceyrekler(*img.shape):
        kernel(img[sr, sc], out[sr, sc], PARLAKLIK[ad])
    return out

def tum_goruntu_nb(img, out=None):
    """1 thread: tüm görüntü tek fonksiyon çağrısında."""
    out = np.empty_like(img) if out is None else out
    h, w = img.shape
    b = PARLAKLIK
    parlaklik_nb_tum(img, out, h // 2, w // 2, b["Sol üst"], b["Sağ üst"], b["Sol alt"], b["Sağ alt"])
    return out

def tum_goruntu_np(img, out=None):
    """1 thread, NumPy: tüm görüntü bir kez int16'ya çevrilir, b değerleri ilgili bölgelere eklenir,
    tüm görüntü tek seferde kırpılır ve uint8'e çevrilir."""
    ara = img.astype(np.int16)
    for ad, sr, sc in ceyrekler(*img.shape):
        ara[sr, sc] += PARLAKLIK[ad]
    np.clip(ara, 0, 255, out=ara)
    if out is None:
        return ara.astype(np.uint8)
    out[...] = ara
    return out

# Numba derlemesini (JIT) ölçümlerin dışına almak için her imza bir kez çağrılır
_k = np.zeros((4, 6), np.uint8)
_ = tum_goruntu_nb(_k); _ = sirali_ceyrekler(_k); _ = dort_thread(_k)
parlaklik_nb_gil(_k[:2, :3], np.empty((2, 3), np.uint8), 5)
parlaklik_nb_gil(_k, np.empty_like(_k), 5)
print("Numba çekirdekleri derlendi.")

# %% [markdown]
# ## Bölüm 5 — Madde 2: dört görüntüde 4 thread ile çalıştırma ve tek thread'li referansla doğrulama
#
# Her görüntü için:
# * 4 thread'li sonuç (`dort_thread_parcala_birlestir`), her çeyreği hangi thread'in işlediği (isim + işletim sistemi
#   thread kimliği `native_id`) ile birlikte üretilir;
# * **Referans 1 (tek thread, bağımsız kod):** her çeyrek ana thread'de NumPy `int16` toplama + `np.clip` ile hesaplanır;
# * **Referans 2 (OpenCV):** `b > 0` için `cv2.add`, `b < 0` için `cv2.subtract` (OpenCV `uint8` işlemlerinde
#   0–255 doygunluğu/kırpması otomatik yapılır);
# * her çeyrek için **maksimum ve ortalama mutlak fark** yazdırılır (hepsi 0 olmalı), ayrıca kırpmaya uğrayan piksel sayısı.

# %%
def referans_numpy(img):
    out = np.empty_like(img)
    for ad, sr, sc in ceyrekler(*img.shape):
        out[sr, sc] = np.clip(img[sr, sc].astype(np.int16) + PARLAKLIK[ad], 0, 255).astype(np.uint8)
    return out

def referans_opencv(img):
    out = np.empty_like(img)
    for ad, sr, sc in ceyrekler(*img.shape):
        b = PARLAKLIK[ad]
        parca = np.ascontiguousarray(img[sr, sc])
        if parca.size == 0:                 # 1 satırlı görüntüde üst çeyrekler boştur
            continue
        sabit = np.full_like(parca, abs(b))  # skaler yerine aynı boyutlu dizi: küçük dizilerde belirsizliği önler
        out[sr, sc] = cv2.add(parca, sabit) if b >= 0 else cv2.subtract(parca, sabit)
    return out

ornekler = {"astronaut": gri["astronaut"], "coffee": gri["coffee"], "astronaut_511x509": tek_boyut}
sonuclar2 = {}
for ad_img, img in ornekler.items():
    kayit = {}
    sonuc = dort_thread_parcala_birlestir(img, parlaklik_nb, kayit)
    sonuclar2[ad_img] = sonuc
    ref_np, ref_cv = referans_numpy(img), referans_opencv(img)
    assert sonuc.shape == img.shape and sonuc.dtype == np.uint8
    print(f"\n=== {ad_img}  {img.shape[0]}×{img.shape[1]} ===")
    print(f"{'çeyrek':8s} {'b':>4s} {'boyut':>9s} {'thread':>12s} {'native_id':>10s} {'ort.önce':>8s} {'ort.sonra':>9s} "
          f"{'kırpılan':>8s} {'|Δ ref| maks/ort':>16s} {'|Δ OpenCV| maks/ort':>19s}")
    for ad, sr, sc in ceyrekler(*img.shape):
        p, s = img[sr, sc], sonuc[sr, sc]
        b = PARLAKLIK[ad]
        kirpilan = int(np.count_nonzero(p.astype(np.int16) + b > 255) +
                       np.count_nonzero(p.astype(np.int16) + b < 0))
        d1 = np.abs(s.astype(np.int16) - ref_np[sr, sc])
        d2 = np.abs(s.astype(np.int16) - ref_cv[sr, sc])
        assert d1.max() == 0 and d2.max() == 0
        print(f"{ad:8s} {b:+4d} {s.shape[0]:>4d}×{s.shape[1]:<4d} {kayit[ad]['thread']:>12s} "
              f"{kayit[ad]['native_id']:>10d} {p.mean():8.2f} {s.mean():9.2f} {kirpilan:8d} "
              f"{int(d1.max()):>8d}/{d1.mean():.1f} {int(d2.max()):>12d}/{d2.mean():.1f}")
    farkli_thread = len({v["native_id"] for v in kayit.values()})
    print(f"Farklı işletim sistemi thread'i sayısı: {farkli_thread} (4 olmalı)")
    assert farkli_thread == 4
    # Kopyasız (görünüme yazan) sürüm ve tek geçişli sürüm de aynı sonucu vermeli
    assert np.array_equal(dort_thread(img, parlaklik_nb), sonuc)
    assert np.array_equal(dort_thread(img, parlaklik_np), sonuc)
    assert np.array_equal(tum_goruntu_nb(img), sonuc)
    assert np.array_equal(tum_goruntu_np(img), sonuc)
print("\nTüm görüntülerde 4 thread'li sonuç; NumPy referansı, OpenCV referansı, kopyasız 4-thread, "
      "NumPy 4-thread ve tek geçişli sürümlerle piksel piksel AYNI (maks. fark 0).")

# %% [markdown]
# ### Tek sayılı ve uç boyutlarda ek test
#
# Rastgele görüntülerde (1×1, 1×7, 6×1, 3×5, 401×599 …) 4 thread'li sonuç referansla karşılaştırılır. 1 satırlı bir
# görüntüde üst çeyrekler **boş** (0 satır) olur; kod bu durumda da hatasız çalışmalıdır.

# %%
rng = np.random.default_rng(2026)
for (h, w) in [(1, 1), (1, 7), (6, 1), (2, 3), (3, 5), (17, 31), (401, 599), (511, 509)]:
    r = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    a = dort_thread_parcala_birlestir(r)
    assert np.array_equal(a, referans_numpy(r)) and np.array_equal(a, referans_opencv(r))
    assert np.array_equal(dort_thread(r, parlaklik_np), a)
    print(f"  {h:>3d}×{w:<3d} geçti  (çeyrek boyutları: "
          + ", ".join(f"{s.stop - s.start}×{c.stop - c.start}" for _, s, c in ceyrekler(h, w)) + ")")

# %% [markdown]
# ## Bölüm 6 — Madde 2 sonuçlarının gösterimi
#
# Her satırda: orijinal (çeyrek sınırları kesikli çizgi), 4 thread ile işlenmiş sonuç (her çeyreğin `b` değeri yazılı)
# ve fark görüntüsü `sonuç − orijinal`. Fark haritasında her çeyrek kendi `b` değerinin sabit rengini taşır; renk
# yalnızca kırpmanın olduğu piksellerde (çok parlak yerlerde +60/+30, çok koyu yerlerde −40/−70) sıfıra doğru kayar.

# %%
fig, eksen = plt.subplots(3, 3, figsize=(15, 14))
for i, (ad_img, img) in enumerate(ornekler.items()):
    sonuc = sonuclar2[ad_img]
    h, w = img.shape
    fark = sonuc.astype(np.int16) - img.astype(np.int16)
    eksen[i, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
    eksen[i, 0].set_title(f"{ad_img}: orijinal ({h}×{w})")
    eksen[i, 1].imshow(sonuc, cmap="gray", vmin=0, vmax=255)
    eksen[i, 1].set_title("4 thread, çeyrek başına farklı parlaklık")
    im = eksen[i, 2].imshow(fark, cmap="coolwarm", vmin=-75, vmax=75)
    eksen[i, 2].set_title("Fark: sonuç − orijinal")
    fig.colorbar(im, ax=eksen[i, 2], fraction=0.046, pad=0.04, label="gri seviye farkı")
    for e in eksen[i]:
        e.axhline(h // 2 - 0.5, color="yellow", ls="--", lw=1)
        e.axvline(w // 2 - 0.5, color="yellow", ls="--", lw=1)
        e.set_xlabel("sütun (x)")
        e.set_ylabel("satır (y)")
    for ad, sr, sc in ceyrekler(h, w):
        eksen[i, 1].text((sc.start + sc.stop) / 2, (sr.start + sr.stop) / 2, f"{PARLAKLIK[ad]:+d}",
                         color="yellow", fontsize=16, ha="center", va="center", weight="bold")
fig.suptitle("Madde 2 — Her çeyrek ayrı thread'de: +60 / −40 / +30 / −70 (0–255 kırpma)", fontsize=14)
fig.tight_layout()
goster(fig, "m2_ceyrek_parlaklik_4thread.png")
for ad_img in ornekler:
    cv2.imwrite(str(SONUC / f"m2_{ad_img}_4thread_sonuc.png"), sonuclar2[ad_img])
print("Sonuç görüntüleri results/ içine yazıldı.")

# %% [markdown]
# ### Yorum (Madde 2)
#
# * Dört çeyrek dört **ayrı işletim sistemi thread'inde** işlendi (yukarıdaki tabloda dört farklı `native_id`).
#   Her thread yalnızca kendi bölgesini okuyup kendi çıktısına yazdığı için **yarış durumu (race condition) yoktur**
#   ve kilit (lock) gerekmez; birleştirme ana thread'de `join()` sonrasında yapılır.
# * Sonuç, tek thread'de çalışan bağımsız NumPy referansıyla ve OpenCV'nin doygun (`saturate`) `cv2.add/cv2.subtract`
#   işlemleriyle **tüm çeyreklerde piksel piksel aynıdır** (maksimum ve ortalama mutlak fark 0).
# * Tek sayılı boyutlarda (511×509) fazla satır/sütun alt/sağ çeyreklere verilir (255×254, 255×255, 256×254, 256×255);
#   1×1 gibi uç durumlarda bazı çeyrekler boş olur ve kod yine doğru çalışır.
# * Kırpma etkisi: astronaut'un sağ altındaki siyah kask ve arka plan bölgesinde −70 parlaklık **42 397** pikseli 0'a
#   indirir (coffee'de sağ alt çeyrekte 19 317 piksel); sol üstte +60, astronaut'ta 7 199 pikseli 255'e taşır. Kırpılan
#   piksellerde gerçek fark `|b|`'den küçüktür, bu yüzden fark görüntüsü orada beyaza/açık renge döner.
# * Çeyrek ortalamaları beklendiği gibi yaklaşık `b` kadar kayar (ör. astronaut sol üst 124,01 → 182,77, yani +58,8;
#   kırpma nedeniyle tam +60 değil).

# %% [markdown]
# ## Bölüm 7 — Madde 3: süre ölçüm yöntemi
#
# * Zaman ölçümü: `time.perf_counter_ns()` (monoton, nanosaniye çözünürlüklü sayaç).
# * Her yöntem önce **ısınma** turlarıyla çalıştırılır (Numba derlemesi zaten yapıldı; ısınma önbellekleri ve bellek
#   sayfalarını hazırlar), sonra **çok sayıda tekrar** yapılır ve **medyan** raporlanır (medyan, arka plandaki işletim
#   sistemi kesintilerinden kaynaklanan aykırı değerlere ortalamadan daha dayanıklıdır). Ayrıca 25. ve 75. yüzdelik verilir.
# * Karşılaştırılan yöntemler (hepsi aynı çıktıyı üretir, Bölüm 5'te doğrulandı):
#   1. **1 thread – tüm görüntü**: tüm görüntü tek bir fonksiyon çağrısında, tek thread'de işlenir (ödevin "tek thread"
#      durumu; Numba'da dört bölge derlenmiş kod içinde dolaşılır, NumPy'da görüntü bir kez `int16`'ya çevrilip tek
#      seferde kırpılır),
#   2. **1 thread – 4 çeyrek sırayla**: referans; bölmenin kendisinin maliyetini gösterir,
#   3. **4 thread – çeyrekler paralel**: her çağrıda 4 yeni `threading.Thread` oluşturulur, başlatılır ve beklenir
#      (thread oluşturma maliyeti ölçüme dahildir — ödevdeki "her çeyrek kendi thread'inde" yapısı),
#   4. **4 thread – hazır havuz**: önceden oluşturulmuş `ThreadPoolExecutor(4)`; oluşturma maliyeti olmadan.
# * Tüm yöntemler çıktıyı önceden ayrılmış aynı tampona yazar; böylece ölçülen süre yalnızca hesap + thread yönetimidir.
# * Ayrıca **etkin bant genişliği** = (okunan + yazılan bayt) / süre hesaplanır ve salt bellek kopyası (`np.copyto`)
#   ile karşılaştırılır: bu, işlemin hesap değil **bellek** sınırlı olup olmadığını gösterir.
# * Her yöntem iki çekirdekle ölçülür: **Numba `nogil=True`** (asıl yöntem) ve **NumPy ufunc**.
# * Görüntüler: astronaut 512×512, coffee 400×600 ve **4096×4096** büyük görüntü.
# * **Kontrol deneyi:** ölçümler paylaşılan bir sanal makinede yapıldığı için, önce önbellekte duran küçük bir veri
#   üzerinde tamamen hesap-yoğun bir testle makinenin *o anda* 4 thread'e gerçekte kaç kat paralellik verdiği ölçülür.
#   Parlaklık işleminin 4 thread hızlanması bu tavanla karşılaştırılarak yorumlanır.

# %%
HAVUZ = ThreadPoolExecutor(max_workers=4, thread_name_prefix="havuz")

def havuz_4thread(img, kernel=parlaklik_nb, out=None):
    out = np.empty_like(img) if out is None else out
    isler = [HAVUZ.submit(kernel, img[sr, sc], out[sr, sc], PARLAKLIK[ad]) for ad, sr, sc in ceyrekler(*img.shape)]
    for f in isler:
        f.result()
    return out

def olc(fn, tekrar, isinma=5):
    """fn'yi isinma kez boşa, tekrar kez ölçerek çalıştırır; (medyan, p25, p75) milisaniye döndürür."""
    for _ in range(isinma):
        fn()
    t = np.empty(tekrar, np.int64)
    for k in range(tekrar):
        t0 = time.perf_counter_ns()
        fn()
        t[k] = time.perf_counter_ns() - t0
    return np.median(t) / 1e6, np.percentile(t, 25) / 1e6, np.percentile(t, 75) / 1e6

# Yalnızca thread oluşturma + başlatma + bekleme maliyeti (boş iş)
bos = lambda: None
t_bos4 = olc(lambda: _thread_baslat_bekle([(f"b{k}", bos, ()) for k in range(4)]), tekrar=300)
t_bos_havuz = olc(lambda: [f.result() for f in [HAVUZ.submit(bos) for _ in range(4)]], tekrar=300)
print(f"4 boş Thread oluştur+başlat+bekle : medyan {t_bos4[0] * 1e3:7.1f} µs")
print(f"4 boş iş, hazır havuza gönder+bekle: medyan {t_bos_havuz[0] * 1e3:7.1f} µs")

# Kontrol deneyi: makine şu anda gerçekte kaç kat paralellik sağlıyor?
# Önbellekte duran küçük bir çeyrek (256×256 = 64 KiB) üzerinde aynı çekirdek 300 kez çalıştırılır: bellek trafiği
# önemsizdir, iş tamamen hesaptır. Bu testteki 4 thread hızlanması, bu makinede ulaşılabilecek pratik TAVANDIR.
@njit(nogil=True)
def tekrarla(src, dst, b, n):
    for _ in range(n):
        parlaklik_nb(src, dst, b)

_a = gri["astronaut"]; _o = np.empty_like(_a)
_isler = [(_a[sr, sc], _o[sr, sc], PARLAKLIK[ad], 300) for ad, sr, sc in ceyrekler(*_a.shape)]
tekrarla(*_isler[0][:3], 1)
t_hesap1 = olc(lambda: [tekrarla(*x) for x in _isler], tekrar=9, isinma=2)[0]
t_hesap4 = olc(lambda: _thread_baslat_bekle([(f"h{k}", tekrarla, x) for k, x in enumerate(_isler)]), tekrar=9, isinma=2)[0]
PARALEL_TAVAN = t_hesap1 / t_hesap4
print(f"Hesap-yoğun kontrol (önbellekte, 4×300 çağrı): 1 thread {t_hesap1:.1f} ms, 4 thread {t_hesap4:.1f} ms "
      f"→ makinenin sağladığı paralel hızlanma ≈ {PARALEL_TAVAN:.2f}× (ideal: {min(4, KULLANILABILIR)}×)")
if hasattr(os, "getloadavg"):
    print("Sistem yük ortalaması (1/5/15 dk):", tuple(round(x, 2) for x in os.getloadavg()),
          "— başka süreçler çekirdekleri paylaşıyorsa thread hızlanması düşer")

# %% [markdown]
# ## Bölüm 8 — Madde 3: ölçümler (Numba `nogil=True` ve NumPy, üç görüntü)

# %%
olcum_goruntuleri = {"astronaut 512×512": gri["astronaut"], "coffee 400×600": gri["coffee"],
                     "büyük 4096×4096": buyuk}
TEKRAR = {"astronaut 512×512": 300, "coffee 400×600": 300, "büyük 4096×4096": 30}

satirlar3 = []
for ad_img, img in olcum_goruntuleri.items():
    beklenen = referans_numpy(img)
    o = np.zeros_like(img)          # önceden ayrılmış çıktı tamponu: bellek ayırma maliyeti ölçüme girmez
    yontemler = {
        ("Numba", "1 thread – tüm görüntü"): lambda: tum_goruntu_nb(img, o),
        ("Numba", "1 thread – 4 çeyrek sırayla"): lambda: sirali_ceyrekler(img, parlaklik_nb, o),
        ("Numba", "4 thread – yeni Thread'ler"): lambda: dort_thread(img, parlaklik_nb, o),
        ("Numba", "4 thread – hazır havuz"): lambda: havuz_4thread(img, parlaklik_nb, o),
        ("NumPy", "1 thread – tüm görüntü"): lambda: tum_goruntu_np(img, o),
        ("NumPy", "1 thread – 4 çeyrek sırayla"): lambda: sirali_ceyrekler(img, parlaklik_np, o),
        ("NumPy", "4 thread – yeni Thread'ler"): lambda: dort_thread(img, parlaklik_np, o),
        ("NumPy", "4 thread – hazır havuz"): lambda: havuz_4thread(img, parlaklik_np, o),
    }
    for (cekirdek, yontem), fn in yontemler.items():
        assert np.array_equal(fn(), beklenen)                 # ölçülen her yöntem doğru sonuç veriyor mu?
        med, p25, p75 = olc(fn, TEKRAR[ad_img])
        satirlar3.append({"görüntü": ad_img, "çekirdek": cekirdek, "yöntem": yontem,
                          "medyan_ms": med, "p25_ms": p25, "p75_ms": p75, "piksel": img.size})

# Hızlanma = (1 thread – tüm görüntü) / (bu yöntem); ayrıca sıralı çeyrek referansına göre hızlanma
for r in satirlar3:
    def _taban(y):
        return next(x for x in satirlar3 if x["görüntü"] == r["görüntü"] and x["çekirdek"] == r["çekirdek"]
                    and x["yöntem"] == y)["medyan_ms"]
    r["hızlanma"] = _taban("1 thread – tüm görüntü") / r["medyan_ms"]
    r["hızlanma_sirali"] = _taban("1 thread – 4 çeyrek sırayla") / r["medyan_ms"]
    r["bant_GBs"] = 2 * r["piksel"] / (r["medyan_ms"] / 1e3) / 1e9     # okunan + yazılan bayt / süre

print(f"Çekirdek sayısı: {CEKIRDEK} (kullanılabilir {KULLANILABILIR}); tekrar: küçük görüntüler 300, büyük 30; ısınma 5")
print(f"{'görüntü':18s} {'çekirdek':7s} {'yöntem':30s} {'medyan ms':>10s} {'p25–p75 ms':>17s} "
      f"{'hız(1T tüm)':>11s} {'hız(1T sıralı)':>14s} {'etkin GB/s':>10s}")
for r in satirlar3:
    print(f"{r['görüntü']:18s} {r['çekirdek']:7s} {r['yöntem']:30s} {r['medyan_ms']:10.3f} "
          f"{r['p25_ms']:8.3f}–{r['p75_ms']:<8.3f} {r['hızlanma']:10.2f}× {r['hızlanma_sirali']:13.2f}× "
          f"{r['bant_GBs']:10.2f}")
(SONUC / "m3_sure_olcumleri.json").write_text(json.dumps(
    {"cpu_count": CEKIRDEK, "kullanilabilir": KULLANILABILIR, "islemci": islemci_modeli(), "olcumler": satirlar3},
    ensure_ascii=False, indent=1), encoding="utf-8")
print("[kaydedildi] results/m3_sure_olcumleri.json")

# Bellek bant genişliği referansı: aynı miktarda veriyi (16 MiB oku + 16 MiB yaz) yalnızca kopyalamak ne kadar sürer?
o = np.zeros_like(buyuk)
t_kopya1 = olc(lambda: np.copyto(o, buyuk), 30)[0]
t_kopya4 = olc(lambda: [f.result() for f in [HAVUZ.submit(np.copyto, o[sr, sc], buyuk[sr, sc])
                                                for _, sr, sc in ceyrekler(*buyuk.shape)]], 30)[0]
print(f"Salt kopya 4096×4096, 1 thread : {t_kopya1:.3f} ms → {2 * buyuk.size / t_kopya1 / 1e6:.2f} GB/s")
print(f"Salt kopya 4096×4096, 4 thread : {t_kopya4:.3f} ms → {2 * buyuk.size / t_kopya4 / 1e6:.2f} GB/s "
      f"(kopya için 4 thread hızlanması {t_kopya1 / t_kopya4:.2f}×)")

# %% [markdown]
# ## Bölüm 9 — Madde 3: grafik

# %%
yontem_sirasi = ["1 thread – tüm görüntü", "1 thread – 4 çeyrek sırayla",
                 "4 thread – yeni Thread'ler", "4 thread – hazır havuz"]
renk = ["tab:gray", "tab:blue", "tab:red", "tab:orange"]
fig, eksen = plt.subplots(2, 3, figsize=(17, 9))
for j, ad_img in enumerate(olcum_goruntuleri):
    for i, cekirdek in enumerate(["Numba", "NumPy"]):
        e = eksen[i, j]
        rs = [next(r for r in satirlar3 if r["görüntü"] == ad_img and r["çekirdek"] == cekirdek
                   and r["yöntem"] == y) for y in yontem_sirasi]
        med = [r["medyan_ms"] for r in rs]
        hata = [[r["medyan_ms"] - r["p25_ms"] for r in rs], [r["p75_ms"] - r["medyan_ms"] for r in rs]]
        cub = e.bar(range(4), med, yerr=hata, color=renk, capsize=4)
        for c, r in zip(cub, rs):
            e.text(c.get_x() + c.get_width() / 2, c.get_height(), f"{r['hızlanma']:.2f}×",
                   ha="center", va="bottom", fontsize=9)
        e.set_xticks(range(4), ["1T tüm", "1T sıralı\nçeyrek", "4T yeni\nThread", "4T havuz"])
        e.set_ylabel("medyan süre (ms)")
        e.set_title(f"{ad_img} — {cekirdek}")
        e.grid(axis="y", alpha=0.3)
fig.suptitle(f"Madde 3 — Parlaklık işlemi: 1 thread ↔ 4 thread (çubuk üstü: 1T tüm görüntüye göre hızlanma; "
             f"{CEKIRDEK} çekirdek)", fontsize=13)
fig.tight_layout()
goster(fig, "m3_sure_karsilastirma.png")

# %% [markdown]
# ## Bölüm 10 — GIL deneyi: aynı iş, GIL'i bırakan ve tutan çekirdekler
#
# Thread'lerin hızlandırmasının **GIL'in bırakılmasından** geldiğini göstermek için:
# * **Numba `nogil=False`**: Bölüm 4'teki ile *aynı* derlenmiş döngü, ancak çalışırken GIL'i tutar → 4 thread sırayla
#   çalışmak zorunda kalır (büyük görüntü üzerinde).
# * **Saf Python döngüsü**: her piksel için yorumlayıcı çalışır ve GIL'i tutar (çok yavaş olduğu için 128×128 kesitte).

# %%
kesit = gri["astronaut"][192:320, 192:320].copy()
gil_satir = []
for etiket, kernel, img, tekrar in [("Numba nogil=True ", parlaklik_nb, buyuk, 30),
                                    ("Numba nogil=False", parlaklik_nb_gil, buyuk, 30),
                                    ("Saf Python döngüsü", parlaklik_python, kesit, 7)]:
    assert np.array_equal(dort_thread(img, kernel), referans_numpy(img))
    t1 = olc(lambda: sirali_ceyrekler(img, kernel), tekrar, isinma=2)[0]
    t4 = olc(lambda: dort_thread(img, kernel), tekrar, isinma=2)[0]
    gil_satir.append((etiket, f"{img.shape[0]}×{img.shape[1]}", t1, t4, t1 / t4))
print(f"{'çekirdek':20s} {'görüntü':>10s} {'1 thread (ms)':>14s} {'4 thread (ms)':>14s} {'hızlanma':>9s}")
for s in gil_satir:
    print(f"{s[0]:20s} {s[1]:>10s} {s[2]:14.3f} {s[3]:14.3f} {s[4]:8.2f}×")

# %% [markdown]
# ## Bölüm 11 — Yorum (Madde 3)
#
# Aşağıdaki hücre, yorumda kullanılan sayıları **bu çalıştırmanın ölçümlerinden** yazdırır; ardından gelen metin,
# bu not defterinin kaydedilen çalıştırmasındaki (4 çekirdekli Intel Xeon, KVM sanal makinesi) değerlere dayanır.
# Başka bir makinede çalıştırıldığında sayılar değişir, fakat eğilimler aynı kalmalıdır.

# %%
def bul(g, c, y):
    return next(r for r in satirlar3 if r["görüntü"] == g and r["çekirdek"] == c and r["yöntem"] == y)
for g in olcum_goruntuleri:
    for c in ["Numba", "NumPy"]:
        a = bul(g, c, "1 thread – tüm görüntü")
        s = bul(g, c, "1 thread – 4 çeyrek sırayla")
        b = bul(g, c, "4 thread – yeni Thread'ler")
        h = bul(g, c, "4 thread – hazır havuz")
        print(f"{g:18s} {c:6s}: 1T tüm {a['medyan_ms']:8.3f} ms | 1T sıralı {s['medyan_ms']:8.3f} ms | "
              f"4T yeni {b['medyan_ms']:8.3f} ms (1T tüm/4T = {b['hızlanma']:.2f}, 1T sıralı/4T = {b['hızlanma_sirali']:.2f}) | "
              f"4T havuz {h['medyan_ms']:8.3f} ms ({h['hızlanma']:.2f}×)")
print(f"Thread maliyeti: 4 boş Thread ≈ {t_bos4[0] * 1e3:.0f} µs, havuzla ≈ {t_bos_havuz[0] * 1e3:.0f} µs; "
      f"hesap-yoğun paralel tavan ≈ {PARALEL_TAVAN:.2f}×; salt kopya {2 * buyuk.size / t_kopya1 / 1e6:.1f} GB/s")

# %% [markdown]
# **Gözlemler ve açıklamalar** (kaydedilen çalıştırmadaki sayılarla):
#
# 1. **Küçük görüntülerde (512×512, 400×600) 4 thread daha YAVAŞTIR.** Numba ile astronaut'un tamamı tek thread'de
#    **0,049 ms** (≈ 49 µs) sürdü; 4 yeni thread ile **0,643 ms** (oran 1T/4T = **0,08**, yani ≈ 13 kat yavaş), hazır havuzla
#    0,373 ms. Coffee'de de 0,044 ms → 0,521 ms. Sebep **thread maliyetidir**: yalnızca 4 boş thread'i oluşturup başlatıp
#    beklemek **≈ 371 µs**, hazır havuza 4 iş gönderip beklemek **≈ 210 µs** tuttu; oysa her thread'in asıl işi yalnızca
#    ≈ 12 µs'dir (49 µs / 4). Sabit maliyet işi yutar. NumPy sürümünde de durum aynıdır (0,161 → 1,039 ms).
# 2. **Büyük görüntüde (4096×4096 ≈ 16,8 M piksel) 4 thread KAZANÇLIDIR.** Numba: 1 thread **3,488 ms** → 4 yeni thread
#    **2,478 ms (1,41×)**, hazır havuz **2,150 ms (1,62×)**. NumPy: 11,678 ms → 4,947 ms (**2,36×**; sıralı çeyrek
#    referansına göre 1,53×), havuzla 4,458 ms (2,62×). İş süresi thread maliyetinin (0,2–0,4 ms) yaklaşık 10 katına çıkınca
#    paralellik kendini amorti eder: **görüntü boyutu**, thread kullanmanın kârlı olup olmadığını belirleyen ana etkendir.
# 3. **Neden 4× değil?**
#    * **Paylaşımlı sanal makine:** Kontrol deneyinde, önbellekte duran ve tamamen hesap-yoğun bir işte bile 4 thread yalnızca
#      **1,68×** hızlanma verdi; ölçüm sırasında sistem yük ortalaması 1,7 idi (aynı makinede başka süreçler de çalışıyordu).
#      Yani bu ortamda pratik tavan ≈ 1,7×'tir ve büyük görüntüdeki 1,41–1,62× (Numba) bu tavana yakındır. Adanmış
#      4 çekirdekli bir bilgisayarda daha yüksek hızlanma beklenir.
#    * **Bellek bant genişliği:** Parlaklık işlemi piksel başına 1 bayt okuyup 1 bayt yazar ve neredeyse hiç hesap yapmaz.
#      Tek thread Numba ≈ **9,6 GB/s** etkin hızla çalıştı. Salt kopya (`np.copyto`) tek thread'de 28,7 GB/s verdi, ancak 4
#      thread'e bölündüğünde hiç hızlanmadı (**0,76×**): veri taşıma tarafı çekirdek sayısıyla ölçeklenmiyor, çekirdekler
#      aynı bellek/önbellek yolunu paylaşıyor. Hesabı az olan işlemler bu yüzden çekirdek sayısı kadar hızlanamaz.
#    * **Thread oluşturma maliyeti:** Her çağrıda yeni `Thread` kuran sürüm, büyük görüntüde de ≈ 0,3–0,4 ms kaybeder; hazır
#      havuz (`ThreadPoolExecutor`) bu maliyeti yaklaşık yarıya indirir (2,478 → 2,150 ms).
# 4. **GIL:** Python thread'leri ancak çalışan kod GIL'i bırakırsa gerçekten paralel çalışır. Bölüm 10'da *aynı* derlenmiş
#    döngü `nogil=False` ile: 1 thread 3,524 ms, 4 thread **4,570 ms (0,77× — yavaşladı)**; saf Python döngüsü 3,793 → 5,105 ms
#    (**0,74×**). `nogil=True` ile aynı kod **1,43×** hızlandı. GIL tutulduğunda thread'ler sırayla çalışır, üstüne GIL'in
#    thread'ler arasında el değiştirme maliyeti eklenir. NumPy ufunc'ları iç döngülerinde GIL'i bıraktığı için NumPy sürümü de
#    paralelleşir; ayrıca NumPy her adımda geçici dizi ayırıp birkaç geçiş yaptığından tek thread'de daha yavaştır ve
#    göreli olarak thread'lerden daha çok kazanır (2,36×).
# 5. **Tüm görüntü ↔ sıralı çeyrekler (ikisi de 1 thread):** Numba'da 3,488 ve 3,535 ms — bölmenin kendisinin maliyeti yoktur
#    (iş aynı, yalnızca 4 ayrı çağrı). NumPy'da tüm görüntü sürümü (11,678 ms) sıralı çeyreklerden (7,571 ms) yavaştır:
#    tüm görüntü sürümü her çağrıda 32 MiB'lık tek bir `int16` geçici dizi ayırır; bu büyüklükte bellek büyük olasılıkla her seferinde işletim
#    sisteminden yeni sayfalar olarak alınır (sayfa hatası maliyeti), çeyrek başına 8 MiB'lık geçici diziler ise ayırıcı
#    tarafından daha ucuza yeniden kullanılabilir. Bu nedenle NumPy için adil paralel kazanç, sıralı çeyreğe göre olan
#    **1,53×** değeridir.
# 6. **Sonuç:** Piksel başına az hesap yapan nokta işlemlerinde thread kullanmak yalnızca **büyük görüntülerde** ve **GIL'i
#    bırakan** çekirdeklerle (Numba `nogil=True`, NumPy, OpenCV) anlamlıdır; küçük görüntülerde tek thread açıkça daha
#    hızlıdır. Thread'leri her seferinde yeniden oluşturmak yerine bir havuzu yeniden kullanmak sabit maliyeti azaltır.
#    Hızlanmanın üst sınırını hem makinenin gerçekten verebildiği paralellik hem de bellek bant genişliği belirler.

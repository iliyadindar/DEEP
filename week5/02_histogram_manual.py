# %% [markdown]
# # Hafta 5 · Görev 4 (Renk Uzayları) — Madde 2: Histogramı kendimiz hesaplamak
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# | Değerlendirme maddesi | Bu dosyadaki bölüm |
# | --- | --- |
# | Madde 2 — genel `calc_hist(img, channel, bins=256, value_range=(0,256), mask=None)`, açık döngü ve sayaçlarla | §1 |
# | Madde 2 — her kanal için ayrı çalıştırma ve çizim | §2 |
# | Madde 2 — `cv2.calcHist` ile eşitliğin kanıtı (fark 0): 256 kutu, başka kutu sayıları/aralıklar, maske, uç durumlar | §3 |
# | Madde 2 — kutu sınırı hesabının neden OpenCV ile aynı yapıldığı (tam sayı formülüyle farkı) | §4 |
# | Yorum | §5 |
#
# Aynı kod **`02_histogram_manual.py`** dosyasında da birebir bulunur.
#
# **Ne isteniyor?** Histogram hazır fonksiyon kullanılmadan, pikseller tek tek dolaşılarak ve sayaçlar artırılarak hesaplanacak. Fonksiyon genel olmalı: kanal seçimi, kutu sayısı, değer aralığı ve maske parametreleri desteklenmeli. Burada `cv2.calcHist` yalnızca **sonucu doğrulamak** için çağrılır; asıl sayım bizim döngümüzdedir.

# %%
import sys
import time
import math
from pathlib import Path

import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["figure.dpi"] = 80          # notebook içi gösterim çözünürlüğü (kaydedilen dosyalar savefig dpi ile)
import numpy as np
import cv2


def goster():
    """Jupyter içinde şekli gösterir, betik olarak çalışırken şekli kapatır."""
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
    """rocket.jpg'yi repo kökünden veya week5/ içinden bulur; repo dışında ise kamu malı kopyayı indirir."""
    for p in [HAFTA.parent / "week4" / "assets" / "rocket.jpg",
              Path("../week4/assets/rocket.jpg"), Path("week4/assets/rocket.jpg")]:
        if p.exists():
            return p
    import urllib.request
    hedef = Path("/tmp/rocket.jpg")
    urllib.request.urlretrieve(YEDEK_URL, hedef)
    return hedef


img = cv2.imread(str(goruntu_yolu()), cv2.IMREAD_COLOR)   # BGR
assert img is not None
H, W, _ = img.shape
print(f"Görüntü: {W}x{H}, {H*W:,} piksel, BGR sırası (0=B, 1=G, 2=R)")

# %% [markdown]
# ## §1 `calc_hist` fonksiyonu
#
# Fonksiyon iki aşamalıdır:
#
# 1. **Kutu tablosu (256 elemanlı):** 8 bitlik bir pikselin alabileceği yalnızca 256 değer vardır. Her `v` değeri için hangi kutuya düştüğü bir kez, açık bir döngüyle hesaplanır (aralık dışıysa `-1`). Kutu indeksi OpenCV'nin tekdüze (uniform) histogram formülüyle bulunur:
#    `t = bins / (üst − alt)`, `kutu = ⌊v·t − alt·t⌋`, sonra `[0, bins−1]` aralığına sıkıştırılır; `alt ≤ v < üst` değilse piksel sayılmaz.
# 2. **Sayım:** görüntünün her satırı ve her sütunu iki iç içe `for` döngüsüyle dolaşılır; maske verilmişse maskesi 0 olan pikseller atlanır, değilse ilgili kutunun sayacı 1 artırılır.
#
# Sonuç, `cv2.calcHist` ile aynı biçimde olsun diye `float32` dizi olarak döndürülür (sayaçların kendisi Python tam sayılarıdır).

# %%
def kutu_tablosu(bins, value_range):
    """Her olası 8 bit değer (0..255) için kutu indeksini döndürür; aralık dışı = -1.

    OpenCV, aralık sınırlarını float32 olarak saklar ve ölçeği double hesaplar; aynısı yapılır.
    """
    alt = float(np.float32(value_range[0]))
    ust = float(np.float32(value_range[1]))
    if not (bins >= 1 and ust > alt):
        raise ValueError("bins >= 1 ve value_range[1] > value_range[0] olmalı")
    t = bins / (ust - alt)           # kutu başına düşen değer genişliğinin tersi
    kaydirma = -t * alt
    tablo = []
    for v in range(256):
        if alt <= v < ust:
            k = math.floor(v * t + kaydirma)
            k = min(max(k, 0), bins - 1)   # kayan nokta taşmasına karşı sıkıştırma
        else:
            k = -1                          # aralık dışı: sayılmaz
        tablo.append(k)
    return tablo


def calc_hist(img, channel, bins=256, value_range=(0, 256), mask=None):
    """Tek kanallı histogram; piksel piksel döngü ve sayaçlarla.

    img        : HxW (gri) veya HxWxC uint8 görüntü (renkliyse OpenCV sırası BGR)
    channel    : kanal indeksi (gri görüntüde 0)
    bins       : kutu sayısı
    value_range: (alt, üst) yarı açık aralık [alt, üst)
    mask       : None veya HxW uint8; yalnızca maskesi 0 olmayan pikseller sayılır
    """
    if img.dtype != np.uint8:
        raise TypeError("Bu fonksiyon 8 bit (uint8) görüntü bekler")
    if img.ndim == 2:
        if channel != 0:
            raise ValueError("Gri görüntüde yalnızca channel=0 geçerli")
        kanal = img
    else:
        if not 0 <= channel < img.shape[2]:
            raise ValueError("Geçersiz kanal indeksi")
        kanal = img[:, :, channel]
    if mask is not None and mask.shape != kanal.shape:
        raise ValueError("Maske görüntüyle aynı boyutta olmalı")

    tablo = kutu_tablosu(bins, value_range)
    sayac = [0] * bins
    satirlar = kanal.tolist()                               # Python listesi: döngü hızlı olsun diye
    maske_satirlari = mask.tolist() if mask is not None else None
    for y in range(len(satirlar)):                          # her satır
        satir = satirlar[y]
        msatir = maske_satirlari[y] if maske_satirlari is not None else None
        for x in range(len(satir)):                         # her sütun
            if msatir is not None and msatir[x] == 0:
                continue                                    # maske dışı piksel
            k = tablo[satir[x]]
            if k >= 0:
                sayac[k] += 1                               # sayaç artırımı
    return np.array(sayac, dtype=np.float32)


# Elle doğrulanabilir küçük örnek: 2x3 görüntü
ornek = np.array([[0, 0, 5], [255, 5, 5]], np.uint8)
h_ornek = calc_hist(ornek, 0)
print("Küçük örnek: sıfırdan farklı kutular ->", {i: int(c) for i, c in enumerate(h_ornek) if c})
assert h_ornek[0] == 2 and h_ornek[5] == 3 and h_ornek[255] == 1 and h_ornek.sum() == 6
print("4 kutu, [0,256):", calc_hist(ornek, 0, bins=4).tolist(), "(0–63 kutusunda 0,0,5,5,5 = 5 piksel; 192–255 kutusunda 255 = 1 piksel; beklenen [5, 0, 0, 1])")
assert calc_hist(ornek, 0, bins=4).tolist() == [5.0, 0.0, 0.0, 1.0]

# %% [markdown]
# ## §2 Her kanal için ayrı hesaplama ve çizim
#
# Fonksiyon kanal kanal üç kez çağrılır (0 = B, 1 = G, 2 = R) ve süre ölçülür. Ardından her kanal kendi renginde, ayrı ayrı ve üst üste çizilir.

# %%
KANALLAR = ["B", "G", "R"]
RENKLER = ["tab:blue", "tab:green", "tab:red"]
ADLAR = ["Mavi (B)", "Yeşil (G)", "Kırmızı (R)"]

kendi = {}
for i, k in enumerate(KANALLAR):
    t0 = time.perf_counter()
    kendi[k] = calc_hist(img, i)
    sure = time.perf_counter() - t0
    print(f"{k}: toplam={int(kendi[k].sum()):,} piksel, en sık değer={int(kendi[k].argmax())} "
          f"({int(kendi[k].max()):,} piksel), süre={sure*1000:.0f} ms (saf Python döngüsü)")

x = np.arange(256)
fig, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for i, k in enumerate(KANALLAR):
    ax[i].bar(x, kendi[k], width=1.0, color=RENKLER[i])
    ax[i].set_title(f"{ADLAR[i]} — kendi calc_hist")
    ax[i].set_xlabel("Piksel değeri (0–255)")
    ax[i].set_xlim(0, 255)
    ax[i].grid(alpha=0.3)
ax[0].set_ylabel("Piksel sayısı")
fig.suptitle("Madde 2 — Döngü ve sayaçlarla hesaplanan histogramlar (256 kutu)")
fig.tight_layout()
fig.savefig(SONUC / "m2_kendi_histogram_ayri.png", dpi=110)
goster()

fig, ax = plt.subplots(figsize=(10, 4.2))
for i, k in enumerate(KANALLAR):
    ax.plot(x, kendi[k], color=RENKLER[i], label=ADLAR[i])
    ax.fill_between(x, kendi[k], color=RENKLER[i], alpha=0.15)
ax.set_xlabel("Piksel değeri (0–255)")
ax.set_ylabel("Piksel sayısı")
ax.set_xlim(0, 255)
ax.set_title("Madde 2 — Kendi calc_hist, üç kanal üst üste")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(SONUC / "m2_kendi_histogram_ust_uste.png", dpi=110)
goster()

# %% [markdown]
# ## §3 `cv2.calcHist` ile karşılaştırma
#
# Önce varsayılan ayarlarla (256 kutu, `[0, 256)`) üç kanal kutu kutu karşılaştırılır. Sonra fonksiyonun genelliği sınanır: farklı kutu sayıları (aralığa tam bölünmeyenler dahil), farklı ve kesirli aralıklar, dairesel maske ve rastgele maske, ayrıca tamamen 0 / tamamen 255 / rastgele görüntüler gibi uç durumlar. Her durumda **en büyük kutu farkı** ve **mutlak farklar toplamı** yazdırılır.

# %%
def karsilastir(img_, ch, bins=256, value_range=(0, 256), mask=None):
    benim = calc_hist(img_, ch, bins, value_range, mask)
    ocv = cv2.calcHist([img_], [ch], mask, [bins], list(value_range)).ravel()
    fark = np.abs(benim.astype(np.float64) - ocv)
    return benim, ocv, fark.max(), fark.sum()


print("Varsayılan ayar (256 kutu, [0,256)):")
for i, k in enumerate(KANALLAR):
    _, ocv, mx, top = karsilastir(img, i)
    print(f"  {k}: en büyük kutu farkı = {mx:.0f}, farklar toplamı = {top:.0f}, OpenCV toplamı = {int(ocv.sum()):,}")
    assert mx == 0

# Maskeler: görüntü merkezinde daire ve sabit tohumlu rastgele maske
daire = np.zeros((H, W), np.uint8)
cv2.circle(daire, (W // 2, H // 2), min(H, W) // 3, 255, -1)
rastgele_maske = (np.random.default_rng(7).random((H, W)) < 0.3).astype(np.uint8) * 255

senaryolar = [
    (256, (0, 256), None, "varsayılan"),
    (128, (0, 256), None, "128 kutu"),
    (32, (0, 256), None, "32 kutu"),
    (10, (0, 256), None, "10 kutu (256'ya bölünmez)"),
    (7, (0, 256), None, "7 kutu (256'ya bölünmez)"),
    (1, (0, 256), None, "tek kutu"),
    (256, (0, 255), None, "[0,255): 255 dışarıda"),
    (100, (0, 255), None, "100 kutu, [0,255)"),
    (50, (50, 200), None, "[50,200), 50 kutu"),
    (64, (10.5, 240.3), None, "kesirli aralık"),
    (300, (0, 256), None, "kutu sayısı > 256"),
    (256, (0, 256), daire, "dairesel maske"),
    (40, (20, 180), daire, "maske + 40 kutu + [20,180)"),
    (256, (0, 256), rastgele_maske, "rastgele maske (%30)"),
]
print(f"\n{'senaryo':<30}{'kanal':>6}{'kutu':>6}{'aralık':>16}{'maske':>8}{'maks fark':>11}{'fark top.':>11}{'sayılan':>10}")
tum_maks = 0
for bins, rng_, m, ad in senaryolar:
    for i, k in enumerate(KANALLAR):
        benim, ocv, mx, top = karsilastir(img, i, bins, rng_, m)
        tum_maks = max(tum_maks, mx)
        print(f"{ad:<30}{k:>6}{bins:>6}{str(rng_):>16}{'var' if m is not None else 'yok':>8}"
              f"{mx:>11.0f}{top:>11.0f}{int(benim.sum()):>10,}")
print(f"\nTüm senaryolarda en büyük kutu farkı: {tum_maks:.0f}")
assert tum_maks == 0

# Uç durumlar
rng = np.random.default_rng(2026)
ucler = {
    "tamamen 0": np.zeros((50, 60, 3), np.uint8),
    "tamamen 255": np.full((50, 60, 3), 255, np.uint8),
    "rastgele 200x300": rng.integers(0, 256, (200, 300, 3), dtype=np.uint8),
    "gri (2 boyutlu)": rng.integers(0, 256, (120, 90), dtype=np.uint8),
}
for ad, u in ucler.items():
    kanallar = [0] if u.ndim == 2 else [0, 1, 2]
    mx = max(karsilastir(u, c, 256)[2] for c in kanallar)
    mx2 = max(karsilastir(u, c, 13, (5, 250))[2] for c in kanallar)
    print(f"Uç durum {ad:<18}: 256 kutu maks fark = {mx:.0f} | 13 kutu [5,250) maks fark = {mx2:.0f}")
    assert mx == 0 and mx2 == 0

# Kutu sayısı 1..300 ve 6 aralık için tüm 0..255 değerlerini içeren görüntüde kapsamlı tarama
tum_degerler = np.arange(256, dtype=np.uint8).reshape(16, 16)
aralik_listesi = [(0, 256), (0, 255), (10, 200), (0.5, 250.5), (17, 93), (-10, 300)]
hatali = 0
toplam_test = 0
for rr in aralik_listesi:
    for bb in range(1, 301):
        toplam_test += 1
        if karsilastir(tum_degerler, 0, bb, rr)[2] != 0:
            hatali += 1
print(f"\nKapsamlı tarama: {toplam_test} (kutu, aralık) çifti, OpenCV'den farklı çıkan: {hatali}")
assert hatali == 0

# %% [markdown]
# Aşağıda iki örnek karşılaştırma çizilmiştir: 32 kutulu histogram ve dairesel maskeli 256 kutulu histogram. Kendi sonucumuz çubuk, OpenCV sonucu siyah nokta olarak gösterilir; alt satır kutu farkıdır (her yerde 0).

# %%
fig, ax = plt.subplots(2, 3, figsize=(16, 7), gridspec_kw={"height_ratios": [3, 1]})
# (a) 32 kutu, R kanalı
benim, ocv, _, _ = karsilastir(img, 2, 32, (0, 256))
merk = np.arange(32) * 8 + 4
ax[0, 0].bar(merk, benim, width=8, color="tab:red", alpha=0.7, label="kendi calc_hist")
ax[0, 0].plot(merk, ocv, "k.", label="cv2.calcHist")
ax[0, 0].set_title("R kanalı, 32 kutu")
ax[1, 0].bar(merk, benim - ocv, width=8, color="gray")
# (b) dairesel maske, B kanalı
benim2, ocv2, _, _ = karsilastir(img, 0, 256, (0, 256), daire)
ax[0, 1].bar(x, benim2, width=1, color="tab:blue", alpha=0.7, label="kendi (maskeli)")
ax[0, 1].plot(x, ocv2, "k.", ms=2, label="cv2.calcHist (maskeli)")
ax[0, 1].plot(x, kendi["B"], color="navy", lw=0.8, alpha=0.6, label="maskesiz B")
ax[0, 1].set_title("B kanalı, dairesel maske")
ax[1, 1].bar(x, benim2 - ocv2, width=1, color="gray")
for j in range(2):
    ax[0, j].set_ylabel("Piksel sayısı")
    ax[0, j].legend()
    ax[0, j].grid(alpha=0.3)
    ax[1, j].set_ylabel("Fark (kendi − OpenCV)")
    ax[1, j].set_xlabel("Piksel değeri (0–255)")
    ax[1, j].set_ylim(-1, 1)
    ax[1, j].grid(alpha=0.3)
# (c) maske görüntüsü
maskeli = cv2.bitwise_and(img, img, mask=daire)
ax[0, 2].imshow(cv2.cvtColor(maskeli, cv2.COLOR_BGR2RGB))
ax[0, 2].set_title("Kullanılan dairesel maske")
ax[0, 2].set_xlabel("x (sütun)")
ax[0, 2].set_ylabel("y (satır)")
ax[1, 2].axis("off")
fig.suptitle("Madde 2 — Genel parametrelerle karşılaştırma (alt satır: fark = 0)")
fig.tight_layout()
fig.savefig(SONUC / "m2_kutu_maske_karsilastirma.png", dpi=110)
goster()

print(f"Dairesel maske içindeki piksel sayısı: {int(np.count_nonzero(daire)):,} "
      f"(%{100*np.count_nonzero(daire)/(H*W):.1f}); maskeli B ortalaması "
      f"{float((benim2*x).sum()/benim2.sum()):.2f}, maskesiz {float((kendi['B']*x).sum()/kendi['B'].sum()):.2f}")

# %% [markdown]
# ## §4 Kutu sınırı neden OpenCV formülüyle hesaplandı?
#
# Kutu indeksini tam sayılarla `k = (v − alt)·bins // (üst − alt)` diye hesaplamak matematiksel olarak "kesin" görünür. Ancak OpenCV ölçeği `t = bins/(üst−alt)` olarak **double** hesaplar ve `⌊v·t − alt·t⌋` alır. `t` ikili sistemde tam gösterilemiyorsa (ör. 255'e bölünen aralıklar) bir kutu sınırına tam denk gelen değer, yuvarlama yüzünden bir alt kutuya düşebilir. Aşağıda iki formül tüm (kutu, aralık) çiftlerinde karşılaştırılmıştır. Ödevde istenen OpenCV ile eşitlik olduğu için fonksiyonumuzda OpenCV'nin formülü kullanıldı.

# %%
def tamsayi_tablosu(bins, alt, ust):
    return [((v - alt) * bins) // (ust - alt) if alt <= v < ust else -1 for v in range(256)]


farkli_cift = 0
ornekler = []
for alt, ust in [(0, 256), (0, 255), (10, 200), (17, 93), (1, 256)]:
    for bb in range(1, 301):
        a = kutu_tablosu(bb, (alt, ust))
        b = tamsayi_tablosu(bb, alt, ust)
        fark_v = [v for v in range(256) if a[v] != b[v]]
        if fark_v:
            farkli_cift += 1
            if len(ornekler) < 3:
                v = fark_v[0]
                ornekler.append((bb, (alt, ust), v, a[v], b[v], v * (bb / (ust - alt)) - alt * (bb / (ust - alt))))
print(f"Tam sayı formülünün OpenCV'den farklı kutu verdiği (kutu, aralık) çifti: {farkli_cift} / {5*300}")
for bb, rr, v, ko, kt, ham in ornekler:
    print(f"  bins={bb}, aralık={rr}, değer={v}: OpenCV kutusu {ko}, tam sayı kutusu {kt}, double ara değer = {ham!r}")

# %% [markdown]
# ## §5 Yorum
#
# * Kendi `calc_hist` fonksiyonumuz üç kanalda da `cv2.calcHist` ile **kutu kutu aynı** sonucu verdi: varsayılan ayarda en büyük fark **0**, her kanalın toplamı **273.280** piksel. 14 senaryo × 3 kanal (32, 10, 7, 1, 300 kutu; `[0,255)`, `[50,200)`, kesirli `[10.5, 240.3)` aralıkları; dairesel ve rastgele maske) ve 1.800 (kutu, aralık) çiftlik kapsamlı taramada da fark **0** çıktı. Tamamen 0, tamamen 255, rastgele ve iki boyutlu (gri) görüntüler de geçti.
# * Fonksiyon geneldir: kanal indeksi, kutu sayısı, yarı açık `[alt, üst)` aralığı ve maske parametre olarak verilir. `[0,255)` aralığında 255 değerli pikseller bilinçli olarak sayılmaz (OpenCV de saymaz); bu yüzden o senaryoda sayılan piksel sayısı 273.280'den biraz azdır.
# * Maskeli örnekte yalnızca görüntü merkezindeki daire (roket gövdesi ve çevresindeki gökyüzü) sayıldı; maske içinde 63.305 piksel (%23,2) kaldı ve B kanalının ortalaması 82,27'den 100,48'e çıktı, çünkü dairenin içinde parlak roket gövdesi ve gökyüzünün daha açık orta bölgesi daha büyük pay tutar.
# * §4'teki karşılaştırma, kutu sınırı hesabındaki küçük bir ayrıntının sonucu değiştirebileceğini gösterir: tam sayı formülü bazı (kutu, aralık) çiftlerinde OpenCV'den farklı kutu verir; 1.500 çiftin 141'inde fark çıktı; örneğin `bins=147, [0,255)` için `v=85` değerinde double ara değer 48,99999999999999 olduğundan OpenCV 48. kutuyu, tam sayı formülü 49. kutuyu seçer. OpenCV ile birebir eşitlik için onun formülünü taklit etmek gerekir.
# * Hız: saf Python döngüsü kayıtlı çalıştırmada kanal başına 21–26 ms sürdü; `cv2.calcHist` ise optimize C++ kodudur ve çok daha hızlıdır. Bu bölümün amacı hız değil, algoritmayı açıkça göstermektir; hızlı sürüm Madde 6'da CUDA ile yazılmıştır.

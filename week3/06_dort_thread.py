# %% [markdown]
# # Hafta 3 · Ek ödev (a) — Beş görevin 4 thread'li sürümleri (Madde 6a)
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# **Ders:** EBLG351 Görüntü İşleme · **Görev 2:** Uzamsal Filtreler (teslim: 12.10.2026)
#
# > *Ek ödev: Beş görevi 4 thread kullanacak şekilde paralelleştiriniz; sonuçların tek thread'li sürüm ve OpenCV ile aynı olduğunu gösteriniz, 1 thread ve 4 thread sürelerini karşılaştırınız.*
#
# | Değerlendirme maddesi | İstenen | Bu notebook'taki bölüm |
# | --- | --- | --- |
# | Madde 6a | Paralelleştirme yöntemi: 4 satır bandı, Numba `prange`, 4 thread | §1 |
# | Madde 6a | Görev 1: min/max (thread başına yerel min/max + birleştirme) ve ölçekleme | §2 |
# | Madde 6a | Görev 2: histogram (**thread başına yerel sayım + birleştirme**), CDF/LUT, LUT uygulama | §3 |
# | Madde 6a | Görev 3: CLAHE (karolar paralel, ara değerleme bantlarla) | §4 |
# | Madde 6a | Görev 4: 3×3 ortalama konvolüsyon (bantlar) | §5 |
# | Madde 6a | Görev 5: 5×5 medyan (bantlar, thread başına pencere dizisi) | §6 |
# | Madde 6a | 1 thread ↔ 4 thread ↔ OpenCV eşitlik tablosu | §7 |
# | Madde 6a | 1 thread / 4 thread süre ve hızlanma tablosu + yorum | §8, §9 |
#
# Aynı kod `06_dort_thread.py` dosyasında da vardır (`python 06_dort_thread.py` ile baştan sona çalışır). Notebook'taki kod ile .py dosyasındaki kod birebir aynıdır.

# %% [markdown]
# ## 0. Kurulum
#
# `ortak.py` yalnızca yol, görüntü üretimi, grafik ve ölçüt yardımcılarını içerir; ödevin istediği bütün algoritmalar aşağıda bu notebook'ta yazılıdır. Hücre, notebook `week3/` içinden ya da repo kökünden açılsa da `ortak.py`'yi bulur.

# %%
import os
import sys


def _hafta_klasorunu_bul():
    """ortak.py'nin bulunduğu week3 klasörünü bulur (week3/, repo kökü ya da Colab)."""
    adaylar = []
    if "__file__" in globals():
        adaylar.append(os.path.dirname(os.path.abspath(__file__)))
    cwd = os.getcwd()
    adaylar += [cwd, os.path.join(cwd, "week3"), "/content/DEEP/week3"]
    for a in adaylar:
        if os.path.isfile(os.path.join(a, "ortak.py")):
            return a
    if "google.colab" in sys.modules:  # Colab'da repo bir kez indirilir
        os.system("git clone -q https://github.com/iliyadindar/DEEP /content/DEEP")
        return "/content/DEEP/week3"
    raise FileNotFoundError("ortak.py bulunamadı: week3/ klasöründen ya da repo kökünden çalıştırın.")


HAFTA = _hafta_klasorunu_bul()
sys.path.insert(0, HAFTA)

import time
import numpy as np
import cv2
import numba
from numba import njit, prange
import matplotlib.pyplot as plt

import ortak
from ortak import goster, kaydet, fark, sure_olc, tablo_yaz

print("Python", sys.version.split()[0], "| NumPy", np.__version__, "| OpenCV", cv2.__version__,
      "| Numba", numba.__version__)


# %% [markdown]
# ## 1. Paralelleştirme yöntemi
#
# * Görüntü satırlara göre **4 yatay banda** bölünür: `t.` bant `[H·t/4, H·(t+1)/4)` satırlarını kapsar. Bantlar `numba.prange` döngüsüyle paralel çalışır; `numba.set_num_threads(4)` ile en fazla 4 thread kullanılır. Her bant yalnızca **kendi satırlarına** yazar, okuma ise paylaşılan girdi görüntüsünden yapılır; bu yüzden yazma çakışması (yarış durumu) olmaz.
# * Paylaşılan bir sayacı birden çok thread'in artırdığı işlemlerde (histogram, min/max) her thread **kendi yerel** sayacını tutar; paralel döngü bittikten sonra 4 yerel sonuç tek thread'de birleştirilir.
# * **1 thread ↔ 4 thread** karşılaştırması için *aynı* derlenmiş fonksiyon `numba.set_num_threads(1)` ve `numba.set_num_threads(4)` ile çalıştırılır. 1 thread'de dört bant sırayla işlenir, yani algoritma ve sonuç aynıdır; yalnızca eş zamanlılık değişir.
# * Algoritmalar Görev 1–5'teki elle yazılmış döngülerin aynısıdır; tek fark dış döngünün bantlara bölünmesidir.

# %%
BANT = 4
DORT = min(4, numba.config.NUMBA_NUM_THREADS)   # makinede 4'ten az çekirdek varsa uyar
if DORT < 4:
    print(f"UYARI: bu makinede Numba en fazla {DORT} thread kullanabiliyor; '4 thread' ölçümleri {DORT} thread ile yapılır.")
numba.set_num_threads(DORT)
print(f"CPU çekirdeği (os.cpu_count) = {os.cpu_count()}, Numba thread üst sınırı = {numba.config.NUMBA_NUM_THREADS}, "
      f"kullanılan = {numba.get_num_threads()}, bant sayısı = {BANT}")


def thread_sayisi(n):
    numba.set_num_threads(min(n, numba.config.NUMBA_NUM_THREADS))


# %% [markdown]
# ## 2. Görev 1 — min/max ve doğrusal ölçekleme (4 bant)
#
# Her bant kendi satırlarındaki en küçük/en büyük değeri `yerel_min[t]`, `yerel_max[t]` dizilerine yazar; ardından 4 değer birleştirilir. Ölçekleme piksel başına bağımsız olduğundan doğrudan bantlara bölünür. `max == min` koruması aynıdır.

# %%
@njit(parallel=True, cache=True)
def min_max_4(img):
    H, W = img.shape
    yerel_min = np.empty(BANT, np.int64)
    yerel_max = np.empty(BANT, np.int64)
    for t in prange(BANT):
        y0, y1 = H * t // BANT, H * (t + 1) // BANT
        mn, mx = 255, 0
        for y in range(y0, y1):
            for x in range(W):
                v = img[y, x]
                if v < mn:
                    mn = v
                if v > mx:
                    mx = v
        yerel_min[t] = mn
        yerel_max[t] = mx
    mn, mx = 255, 0                       # birleştirme (tek thread)
    for t in range(BANT):
        if yerel_max[t] < yerel_min[t]:   # boş bant (H < 4 olabilir)
            continue
        mn = min(mn, yerel_min[t])
        mx = max(mx, yerel_max[t])
    return mn, mx


@njit(parallel=True, cache=True)
def olcekle_4(img, mn, mx):
    H, W = img.shape
    out = np.empty((H, W), np.uint8)
    olcek = 255.0 / (mx - mn) if mx != mn else 0.0
    for t in prange(BANT):
        for y in range(H * t // BANT, H * (t + 1) // BANT):
            for x in range(W):
                if mx == mn:                  # koruma: sabit görüntü
                    out[y, x] = img[y, x]
                else:
                    r = round((float(img[y, x]) - mn) * olcek)
                    out[y, x] = min(max(r, 0), 255)
    return out


def gorev1_4(img):
    mn, mx = min_max_4(img)
    return olcekle_4(img, mn, mx)


# %% [markdown]
# ## 3. Görev 2 — histogram eşitleme (thread başına yerel histogram)
#
# Tek bir paylaşılan histograma birden çok thread aynı anda `h[v] += 1` yazarsa "oku → artır → yaz" adımları iç içe geçer ve bazı artışlar kaybolur (yarış durumu). Bunun yerine `yerel[t, :]` satırları kullanılır: her bant yalnız kendi satırını artırır, döngüden sonra 4 satır toplanır. CDF ve LUT yalnızca 256 elemanlıdır ve sırayla hesaplanır; LUT'un uygulanması yine bantlara bölünür. LUT formülü ve sabit görüntü koruması Görev 2 ile aynıdır.

# %%
@njit(parallel=True, cache=True)
def histogram_4(img):
    H, W = img.shape
    yerel = np.zeros((BANT, 256), np.int64)        # thread (bant) başına yerel sayım
    for t in prange(BANT):
        for y in range(H * t // BANT, H * (t + 1) // BANT):
            for x in range(W):
                yerel[t, img[y, x]] += 1
    h = np.zeros(256, np.int64)                     # birleştirme
    for t in range(BANT):
        for k in range(256):
            h[k] += yerel[t, k]
    return h


@njit(cache=True)
def esitleme_lut(h, N):
    cdf = np.zeros(256, np.int64)
    s = 0
    for k in range(256):
        s += h[k]
        cdf[k] = s
    cdf_min = 0
    for k in range(256):
        if cdf[k] > 0:
            cdf_min = cdf[k]
            break
    lut = np.empty(256, np.uint8)
    for k in range(256):
        if N == cdf_min:                             # koruma: sabit görüntü
            lut[k] = k
        else:
            lut[k] = min(max(round((cdf[k] - cdf_min) / (N - cdf_min) * 255.0), 0), 255)
    return lut


@njit(parallel=True, cache=True)
def lut_uygula_4(img, lut):
    H, W = img.shape
    out = np.empty((H, W), np.uint8)
    for t in prange(BANT):
        for y in range(H * t // BANT, H * (t + 1) // BANT):
            for x in range(W):
                out[y, x] = lut[img[y, x]]
    return out


def gorev2_4(img):
    return lut_uygula_4(img, esitleme_lut(histogram_4(img), img.size))


@njit(parallel=True, cache=True)
def histogram_yaris_durumlu(img):
    """YANLIŞ örnek: 4 thread aynı histograma yazar (yalnızca gösterim için)."""
    H, W = img.shape
    h = np.zeros(256, np.int64)
    for t in prange(BANT):
        for y in range(H * t // BANT, H * (t + 1) // BANT):
            for x in range(W):
                h[img[y, x]] += 1
    return h


# %% [markdown]
# ## 4. Görev 3 — CLAHE (karolar paralel, ara değerleme bantlarla)
#
# İki aşamanın ikisi de paraleldir:
#
# 1. **Karo LUT'ları:** `gx·gy` karonun her biri bağımsızdır (kendi histogramı, kırpması, LUT'u); `prange` karo dizini üzerinde döner, her karonun histogramı o iterasyonun yerel dizisidir.
# 2. **Ara değerleme:** her çıkış pikseli yalnız girdi ve LUT tablosunu okur; satır bantlarına bölünür.
#
# OpenCV ile birebir aynı sonuç için kenar genişletme (`REFLECT_101`), kırpma sınırı, artık dağıtma adımı ve `float32` ara değerleme Görev 3'teki gibidir.

# %%
@njit(cache=True)
def yansit101(i, n):
    if n == 1:
        return 0
    while i < 0 or i >= n:
        if i < 0:
            i = -i
        if i >= n:
            i = 2 * (n - 1) - i
    return i


@njit(cache=True)
def karo_geometrisi(H, W, gx, gy):
    if H % gy == 0 and W % gx == 0:
        return H // gy, W // gx
    return (H + gy - H % gy) // gy, (W + gx - W % gx) // gx


@njit(parallel=True, cache=True)
def clahe_lutlari_4(img, clip_limit, gx, gy):
    H, W = img.shape
    th, tw = karo_geometrisi(H, W, gx, gy)
    alan = th * tw
    sinir = max(int(clip_limit * alan / 256), 1) if clip_limit > 0 else 0
    olcek = np.float32(255.0) / np.float32(alan)
    luts = np.empty((gy, gx, 256), np.uint8)
    for kar in prange(gx * gy):                     # karolar thread'lere dağıtılır
        ty, tx = kar // gx, kar % gx
        hist = np.zeros(256, np.int64)              # bu iterasyona yerel
        for y in range(ty * th, (ty + 1) * th):
            yy = yansit101(y, H)
            for x in range(tx * tw, (tx + 1) * tw):
                hist[img[yy, yansit101(x, W)]] += 1
        if sinir > 0:                               # kırpma + yeniden dağıtma
            kesilen = 0
            for i in range(256):
                if hist[i] > sinir:
                    kesilen += hist[i] - sinir
                    hist[i] = sinir
            toplu = kesilen // 256
            artik = kesilen - toplu * 256
            for i in range(256):
                hist[i] += toplu
            if artik != 0:
                adim = max(256 // artik, 1)
                i = 0
                while i < 256 and artik > 0:
                    hist[i] += 1
                    i += adim
                    artik -= 1
        toplam = 0                                  # karo LUT'u
        for k in range(256):
            toplam += hist[k]
            luts[ty, tx, k] = min(max(round(np.float32(toplam) * olcek), 0), 255)
    return luts


@njit(parallel=True, cache=True)
def clahe_ara_degerle_4(img, luts, th, tw):
    H, W = img.shape
    gy, gx = luts.shape[0], luts.shape[1]
    out = np.empty((H, W), np.uint8)
    ters_w = np.float32(1.0) / np.float32(tw)
    ters_h = np.float32(1.0) / np.float32(th)
    for t in prange(BANT):
        for y in range(H * t // BANT, H * (t + 1) // BANT):
            tyf = np.float32(y) * ters_h - np.float32(0.5)
            ty1 = int(np.floor(tyf))
            b = tyf - np.float32(ty1)
            b1 = np.float32(1.0) - b
            ty2 = min(ty1 + 1, gy - 1)
            ty1 = max(ty1, 0)
            for x in range(W):
                txf = np.float32(x) * ters_w - np.float32(0.5)
                tx1 = int(np.floor(txf))
                a = txf - np.float32(tx1)
                a1 = np.float32(1.0) - a
                tx2 = min(tx1 + 1, gx - 1)
                tx1 = max(tx1, 0)
                v = img[y, x]
                r = ((np.float32(luts[ty1, tx1, v]) * a1 + np.float32(luts[ty1, tx2, v]) * a) * b1
                     + (np.float32(luts[ty2, tx1, v]) * a1 + np.float32(luts[ty2, tx2, v]) * a) * b)
                out[y, x] = min(max(round(r), 0), 255)
    return out


def gorev3_4(img, clip_limit=2.0, gx=8, gy=8):
    th, tw = karo_geometrisi(img.shape[0], img.shape[1], gx, gy)
    return clahe_ara_degerle_4(img, clahe_lutlari_4(img, clip_limit, gx, gy), th, tw)


# %% [markdown]
# ## 5. Görev 4 — 3×3 ortalama, gerçek konvolüsyon (4 bant)
#
# Kenar doldurma (`reflect101`) ve konvolüsyon ayrı ayrı bantlara bölünür. Çekirdek Görev 4'teki gibi 180° çevrilerek uygulanır.

# %%
@njit(parallel=True, cache=True)
def doldur_reflect101_4(img, r):
    H, W = img.shape
    Hp = H + 2 * r
    out = np.empty((Hp, W + 2 * r), img.dtype)
    for t in prange(BANT):
        for y in range(Hp * t // BANT, Hp * (t + 1) // BANT):
            yy = yansit101(y - r, H)
            for x in range(W + 2 * r):
                out[y, x] = img[yy, yansit101(x - r, W)]
    return out


@njit(parallel=True, cache=True)
def konvolusyon_4(img, k):
    r = k.shape[0] // 2
    H, W = img.shape
    p = doldur_reflect101_4(img, r)
    out = np.empty((H, W), np.uint8)
    for t in prange(BANT):
        for y in range(H * t // BANT, H * (t + 1) // BANT):
            for x in range(W):
                s = 0.0
                for i in range(2 * r + 1):
                    for j in range(2 * r + 1):
                        s += k[2 * r - i, 2 * r - j] * p[y + i, x + j]   # çevrilmiş çekirdek
                out[y, x] = min(max(round(s), 0), 255)
    return out


ORTALAMA_3x3 = np.full((3, 3), 1.0 / 9.0)


def gorev4_4(img):
    return konvolusyon_4(img, ORTALAMA_3x3)


# %% [markdown]
# ## 6. Görev 5 — 5×5 medyan (4 bant, thread başına pencere)
#
# 25 elemanlı pencere dizisi **her bantta ayrı** oluşturulur; paylaşılan tek bir pencere kullanılsaydı thread'ler birbirinin değerlerini bozardı. Sıralama yine kendi yazdığımız eklemeli sıralamadır; kenar doldurma `replicate`'tir.

# %%
@njit(cache=True)
def eklemeli_sirala(a, n):
    for i in range(1, n):
        anahtar = a[i]
        j = i - 1
        while j >= 0 and a[j] > anahtar:
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = anahtar


@njit(parallel=True, cache=True)
def medyan5_4(img):
    r = 2
    H, W = img.shape
    out = np.empty((H, W), np.uint8)
    for t in prange(BANT):
        pencere = np.empty(25, np.uint8)            # bu thread'e (banda) özel
        for y in range(H * t // BANT, H * (t + 1) // BANT):
            for x in range(W):
                n = 0
                for i in range(-r, r + 1):
                    yy = min(max(y + i, 0), H - 1)    # replicate
                    for j in range(-r, r + 1):
                        pencere[n] = img[yy, min(max(x + j, 0), W - 1)]
                        n += 1
                eklemeli_sirala(pencere, 25)
                out[y, x] = pencere[12]
    return out


def gorev5_4(img):
    return medyan5_4(img)


# %% [markdown]
# ## 7. Doğrulama: 1 thread ↔ 4 thread ↔ OpenCV
#
# Girdiler Görev 1–5'teki ile aynı şekilde üretilir. Her görev 1 thread ve 4 thread ile çalıştırılır; iki sonucun birbirine ve OpenCV'ye maksimum ve ortalama mutlak farkı yazdırılır. (Görev 1–5'teki tek thread'li elle sürümlerin OpenCV ile birebir aynı olduğu o notebook'larda gösterildi; burada OpenCV ortak referanstır.)

# %%
astro = ortak.astronot_gri()
girdiler = {
    1: ortak.dusuk_kontrast(astro, alt=95, ust=172),
    2: ortak.dusuk_kontrast(astro, alt=95, ust=172),
    3: ortak.dusuk_kontrast(astro, alt=80, ust=150, aydinlatma=70),
    4: ortak.gauss_gurultu(astro, sigma=20.0),
    5: ortak.tuz_biber(astro, oran=0.10),
}
gorevler = {
    1: ("Görev 1 · doğrusal ölçekleme", gorev1_4, lambda im: cv2.normalize(im, None, 0, 255, cv2.NORM_MINMAX)),
    2: ("Görev 2 · histogram eşitleme", gorev2_4, cv2.equalizeHist),
    3: ("Görev 3 · CLAHE (2.0, 8×8)", gorev3_4, lambda im: cv2.createCLAHE(2.0, (8, 8)).apply(im)),
    4: ("Görev 4 · 3×3 ortalama", gorev4_4, lambda im: cv2.blur(im, (3, 3))),
    5: ("Görev 5 · 5×5 medyan", gorev5_4, lambda im: cv2.medianBlur(im, 5)),
}


def esitlik_tablosu(girdi_sozlugu, baslik):
    satirlar = []
    for no, (ad, f, ref) in gorevler.items():
        im = girdi_sozlugu[no]
        thread_sayisi(1)
        bir = f(im)
        thread_sayisi(4)
        dort = f(im)
        ocv = ref(im)
        f14, f4c = fark(bir, dort), fark(dort, ocv)
        satirlar.append([ad, f"{im.shape[0]}×{im.shape[1]}", f14[0], f"{f14[1]:.4f}", f4c[0], f"{f4c[1]:.4f}"])
    print(baslik)
    tablo_yaz(["görev", "boyut", "1↔4 maks", "1↔4 ort.", "4↔OpenCV maks", "4↔OpenCV ort."], satirlar)


esitlik_tablosu(girdiler, "512×512 girdiler:")
print("Numba thread katmanı:", numba.threading_layer())

# %% [markdown]
# Banda bölmenin kenar durumlarında da doğru çalıştığını görmek için 4'e bölünmeyen ve çok küçük boyutlar (ör. 3 satırlık görüntüde bir bant boştur) ile sabit görüntü de denenir:

# %%
rng = np.random.default_rng(ortak.TOHUM)
satirlar = []
for boyut in [(3, 7), (5, 5), (257, 131), (101, 99)]:
    im = rng.integers(30, 200, boyut).astype(np.uint8)
    for no, (ad, f, ref) in gorevler.items():
        if no == 3 and min(boyut) < 16:
            continue                              # 8×8 ızgara için çok küçük
        satirlar.append([f"{boyut[0]}×{boyut[1]}", ad, fark(f(im), ref(im))[0]])
sabit = np.full((10, 13), 128, np.uint8)
satirlar.append(["10×13 sabit=128", "Görev 1 (koruma: değişmez)", fark(gorev1_4(sabit), sabit)[0]])
satirlar.append(["10×13 sabit=128", "Görev 2 · histogram eşitleme", fark(gorev2_4(sabit), cv2.equalizeHist(sabit))[0]])
tablo_yaz(["boyut", "görev", "referansa maks fark"], satirlar)

thread_sayisi(4)
kayip = [astro.size - int(histogram_yaris_durumlu(girdiler[2]).sum()) for _ in range(5)]
print(f"Yarış durumu gösterimi (paylaşılan tek histogram, 4 thread, 5 deneme): kaybolan sayım = {kayip} "
      f"| yerel histogramlı sürüm: toplam = {histogram_4(girdiler[2]).sum()} = N = {astro.size}")

# %% [markdown]
# ## 8. Süre ölçümü: 1 thread ↔ 4 thread
#
# Her süre 2 ısınma + 7 ölçümün ortancasıdır (`time.perf_counter`). İki boyut ölçülür: 512×512 ve aynı girdilerin 4 kat büyütülmüşü 2048×2048 (`cv2.resize`, en yakın komşu). Son sütun karşılaştırma için OpenCV'nin süresidir (OpenCV kendi iç paralelliğini kullanır).
#
# **Not:** 4 thread'li ölçüm ancak 4 çekirdek gerçekten boşsa anlamlıdır. Makinede başka işlemler çalışırken bir thread işlemciden düşürülürse paralel bölgenin sonunda diğer üç thread onu bekler ve süre bir zamanlayıcı dilimi (≈ 10–20 ms) kadar uzayabilir. Bu yüzden ölçümden önce ve sonra sistem yükü (`os.getloadavg`) yazdırılır; yük 1'in üstündeyse süreler güvenilir değildir.

# %%
def sure_tablosu(girdi_sozlugu, hizlanmalar):
    satirlar = []
    for no, (ad, f, ref) in gorevler.items():
        im = girdi_sozlugu[no]
        thread_sayisi(1)
        t1 = sure_olc(f, im)
        thread_sayisi(4)
        t4 = sure_olc(f, im)
        tc = sure_olc(ref, im)
        hizlanmalar.append(t1 / t4)
        satirlar.append([ad, f"{t1:.3f}", f"{t4:.3f}", f"{t1 / t4:.2f}×", f"{tc:.3f}"])
    return satirlar


basliklar = ["görev", "1 thread (ms)", f"{DORT} thread (ms)", "hızlanma", "OpenCV (ms)"]
hiz_kucuk, hiz_buyuk = [], []
print("Ölçüm anındaki sistem yükü (1/5/15 dk ortalaması):", tuple(round(v, 2) for v in os.getloadavg()))
print("512×512:")
tablo_yaz(basliklar, sure_tablosu(girdiler, hiz_kucuk))

buyuk = {no: cv2.resize(im, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST) for no, im in girdiler.items()}
esitlik_tablosu(buyuk, "\n2048×2048 girdiler (eşitlik):")
print("\n2048×2048:")
tablo_yaz(basliklar, sure_tablosu(buyuk, hiz_buyuk))
print("Ölçüm sonundaki sistem yükü:", tuple(round(v, 2) for v in os.getloadavg()))
thread_sayisi(4)

fig, ax = plt.subplots(figsize=(10, 4.5))
x = np.arange(5)
ax.bar(x - 0.2, hiz_kucuk, 0.4, label="512×512")
ax.bar(x + 0.2, hiz_buyuk, 0.4, label="2048×2048")
ax.axhline(DORT, color="gray", ls=":", label=f"ideal ({DORT}×)")
ax.axhline(1, color="black", lw=0.8)
ax.set_xticks(x, [f"Görev {i}" for i in range(1, 6)])
ax.set_ylabel(f"hızlanma (1 thread süresi / {DORT} thread süresi)")
ax.set_title(f"Madde 6a — {DORT} thread hızlanması")
ax.legend()
goster(fig, "06_hizlanma.png")

# %% [markdown]
# ## 9. Yorum
#
# * **Eşitlik:** Beş görevin 4 thread'li sürümü hem 512×512 hem 2048×2048 girdide 1 thread'li çalıştırmayla ve OpenCV ile **piksel piksel aynı** (bütün satırlarda maks fark 0, §7). 4'e bölünmeyen ve çok küçük boyutlarda (3×7'de bantlardan biri boş kalıyor), sabit görüntüde de fark 0.
# * **Neden yerel histogram?** Dört thread'in tek bir paylaşılan histograma yazdığı yanlış sürümde 5 denemenin her birinde 262144 sayımın 85767–103923'ü (yaklaşık %33–40'ı) kayboldu ve sonuç her çalıştırmada farklıydı. Thread başına yerel sayım + birleştirme yapan sürümün toplamı her zaman N = 262144.
# * **Hızlanma:** 2048×2048'de 4 thread 2.86× (5×5 medyan) ile 4.08× (3×3 ortalama) arasında hızlanma verdi; ölçekleme 3.80×, histogram eşitleme 3.65×, CLAHE 3.51× (§8 ve şekil). 512×512'de hızlanma daha düşük ve dağınık: 1.89× (histogram eşitleme) – 3.66× (medyan). Küçük görüntüde ölçekleme ve histogram işleri 0.1–0.3 ms sürdüğü için thread'leri uyandırma ve paralel bölge sonunda bekleme maliyeti (onlarca mikrosaniye) işin kendisiyle aynı mertebede kalıyor; seri kalan kısımlar (yerel sonuçların birleştirilmesi, 256 elemanlı CDF/LUT) da oransal olarak büyüyor. İş büyüdükçe bu sabit maliyet önemsizleşiyor ve hızlanma 4'e yaklaşıyor. Medyan bu çalıştırmada istisna (512×512'de 3.66×, 2048×2048'de 2.86×). Olası nedenler: eklemeli sıralamanın süresi veriye bağlı olduğu için sabit 4 bant arasında iş yükü dengesizliği ve ölçüm dalgalanması (aynı ölçüm daha önceki bir çalıştırmada 3.55× çıkmıştı). 3×3 ortalamadaki 4'ün biraz üstündeki değer ölçüm dalgalanmasıdır (aşağıya bakınız); 4 çekirdekte gerçek hızlanma en fazla 4×'tür.
# * **OpenCV ile kıyas:** 4 thread'li ölçekleme, histogram eşitleme ve CLAHE OpenCV ile aynı mertebeye geldi (2048×2048 CLAHE 6.24 ms ↔ OpenCV 7.18 ms; 512×512 CLAHE 0.43 ms ↔ 0.64 ms). Ortalama ve medyanda ise 4 thread de OpenCV'nin çok gerisinde (2048×2048: 17.7 ms ↔ 1.2 ms ve 125.2 ms ↔ 5.4 ms); fark paralellikten değil algoritmadan geliyor: OpenCV kutu filtresini ayrılabilir kayan toplamlarla, 5×5 medyanı SIMD sıralama ağıyla hesaplıyor; biz ödevin istediği doğrudan döngüleri (9 çarpma, 25 elemanlı eklemeli sıralama) koruduk.
# * **Ölçüm koşulu ve dalgalanma:** Kaydedilen ölçümler sistem yükü 0.36–0.46 iken alındı (tablonun üstündeki ve altındaki satırlar). Bu makine paylaşımlı bir sanal makine olduğu için aynı ölçüm çalıştırmadan çalıştırmaya %20–30 kadar değişebiliyor. Başka işlemler çalışırken yapılan ilk denemelerde 4 thread'li her paralel bölge ≈ 16 ms'ye çıkmış ve hızlanma 1'in altına düşmüştü: thread'lerden biri işlemciden düşürülünce diğerleri onu bir zamanlayıcı dilimi boyunca bekliyor. 4 thread sonuçları yalnızca boş bir makinede anlamlıdır.

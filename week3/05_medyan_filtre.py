# %% [markdown]
# # Hafta 3 · Görev 5 — 5×5 medyan filtre (Madde 5)
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# **Ders:** EBLG351 Görüntü İşleme · **Görev 2:** Uzamsal Filtreler (teslim: 12.10.2026)
#
# > *Tuz-biber gürültülü bir görüntüye `cv2.medianBlur(img, 5)` uygulayınız. Ardından 5×5 medyan filtreyi elle yazınız: her piksel için 25 komşuyu toplayıp kendi yazdığınız bir sıralama algoritmasıyla sıralayınız ve ortadaki değeri alınız. Sonuçları sayısal olarak karşılaştırınız.*
#
# | Değerlendirme maddesi | İstenen | Bu notebook'taki bölüm |
# | --- | --- | --- |
# | Madde 5 (15 p) | Tuz-biber gürültülü görüntü | §1 Girdi |
# | Madde 5 | `cv2.medianBlur(img, 5)` | §2 OpenCV |
# | Madde 5 | `replicate` kenar doldurma | §3.1 |
# | Madde 5 | 25 komşunun toplanması, **kendi sıralamamız** (eklemeli sıralama / insertion sort), ortanca = 13. eleman | §3.2, §3.3 |
# | Madde 5 | OpenCV ile sayısal fark (hedef 0) | §4 Doğrulama |
# | Madde 5 | PSNR | §5 PSNR |
# | — | Görsel karşılaştırma, süre ölçümü, yorum | §6, §7, §8 |
#
# Aynı kod `05_medyan_filtre.py` dosyasında da vardır (`python 05_medyan_filtre.py` ile baştan sona çalışır). Notebook'taki kod ile .py dosyasındaki kod birebir aynıdır.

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
from numba import njit
import matplotlib.pyplot as plt

import ortak
from ortak import goster, kaydet, fark, sure_olc, tablo_yaz

print("Python", sys.version.split()[0], "| NumPy", np.__version__, "| OpenCV", cv2.__version__,
      "| Numba", numba.__version__)


# %% [markdown]
# ## 1. Girdi: tuz-biber gürültülü görüntü
#
# Temiz referans astronot fotoğrafının gri hâlidir (512×512). Piksellerin **%10**'u rastgele seçilir: yarısı 0 (biber), yarısı 255 (tuz) yapılır (sabit tohum). Görüntüler diske yazılıp `cv2.imread` ile okunur.

# %%
ORAN = 0.10
kaydet("05_girdi_temiz.png", ortak.astronot_gri())
kaydet("05_girdi_tuz_biber.png", ortak.tuz_biber(ortak.astronot_gri(), oran=ORAN))
temiz = cv2.imread(os.path.join(ortak.SONUC, "05_girdi_temiz.png"), cv2.IMREAD_GRAYSCALE)
gurultulu = cv2.imread(os.path.join(ortak.SONUC, "05_girdi_tuz_biber.png"), cv2.IMREAD_GRAYSCALE)
bozuk = gurultulu != temiz
print(f"boyut={gurultulu.shape}, değişen piksel oranı={bozuk.mean():.4f}, "
      f"0 olan={np.count_nonzero(gurultulu == 0)}, 255 olan={np.count_nonzero(gurultulu == 255)}")

# %% [markdown]
# ## 2. OpenCV: `cv2.medianBlur(img, 5)`
#
# `ksize = 5`, 5×5 = 25 pikselli kare pencere demektir (tek sayı olmalı). OpenCV kenarlarda `BORDER_REPLICATE` kullanır: kenar pikseli dışarıya doğru tekrarlanır.

# %%
cikti_cv = cv2.medianBlur(gurultulu, 5)
kaydet("05_cikti_opencv_medianblur5.png", cikti_cv)

# %% [markdown]
# ## 3. Elle 5×5 medyan filtre
#
# ### 3.1 `replicate` kenar doldurma
#
# Görüntü her yönden `r = 2` piksel genişletilir; dışarıdaki her piksel en yakın kenar pikselinin kopyasıdır (`aaa | a b c … x y z | zzz`), yani dizin `[0, n−1]` aralığına kısılır. Konvolüsyondaki gibi yalnızca özgün konumlar hesaplandığından çıkış boyutu korunur.

# %%
@njit(cache=True)
def kenar_doldur_replicate(img, r):
    H, W = img.shape
    out = np.empty((H + 2 * r, W + 2 * r), img.dtype)
    for y in range(H + 2 * r):
        yy = min(max(y - r, 0), H - 1)
        for x in range(W + 2 * r):
            out[y, x] = img[yy, min(max(x - r, 0), W - 1)]
    return out


print("cv2.copyMakeBorder(BORDER_REPLICATE) ile aynı:",
      np.array_equal(kenar_doldur_replicate(gurultulu, 2), cv2.copyMakeBorder(gurultulu, 2, 2, 2, 2, cv2.BORDER_REPLICATE)))

# %% [markdown]
# ### 3.2 Kendi sıralamamız: eklemeli sıralama (insertion sort)
#
# Dizi soldan sağa gezilir; her eleman, solundaki **sıralı** kısımda kendisinden büyük olanlar bir sağa kaydırılarak doğru yerine yerleştirilir. En kötü durumda `n(n−1)/2` karşılaştırma yapar (25 eleman için 300); küçük diziler için basit ve hızlıdır. `np.sort`, `sorted` ya da `np.median` **kullanılmaz** (yalnızca kontrol için).

# %%
@njit(cache=True)
def eklemeli_sirala(a, n):
    """a[0:n] dizisini yerinde (in-place) küçükten büyüğe sıralar."""
    for i in range(1, n):
        anahtar = a[i]
        j = i - 1
        while j >= 0 and a[j] > anahtar:
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = anahtar


ornek = np.array([200, 3, 77, 77, 0, 255, 12], np.uint8)
eklemeli_sirala(ornek, len(ornek))
print("örnek sıralama:", ornek, "| np.sort ile aynı:", np.array_equal(ornek, np.sort(ornek)))

# %% [markdown]
# ### 3.3 25 komşuyu toplama ve ortanca
#
# Her piksel için 5×5 penceredeki 25 değer bir diziye kopyalanır, eklemeli sıralama ile sıralanır ve **ortanca = sıralı dizinin 13. elemanı** (sıfırdan sayınca dizin 12) alınır. 25 tek sayı olduğundan ortanca tektir; ortalama almaya gerek yoktur.

# %%
@njit(cache=True)
def medyan_filtre_5x5(img):
    r = 2
    H, W = img.shape
    p = kenar_doldur_replicate(img, r)
    out = np.empty((H, W), np.uint8)
    pencere = np.empty(25, np.uint8)
    for y in range(H):
        for x in range(W):
            n = 0
            for i in range(5):                 # 25 komşuyu topla
                for j in range(5):
                    pencere[n] = p[y + i, x + j]
                    n += 1
            eklemeli_sirala(pencere, 25)        # kendi sıralamamız
            out[y, x] = pencere[12]             # ortanca (13. eleman)
    return out


cikti_elle = medyan_filtre_5x5(gurultulu)
kaydet("05_cikti_elle_medyan5.png", cikti_elle)
print(f"giriş boyutu {gurultulu.shape} -> çıkış boyutu {cikti_elle.shape}")

# %% [markdown]
# ## 4. OpenCV ile sayısal karşılaştırma
#
# Ana görüntüye ek olarak rastgele gürültü görüntüsü, tek satır, çok küçük görüntü (3×4, pencereden küçük), sabit görüntü ve kenar pikselleri ayrıca denetlenir. Saf Python sürümü (`.py_func`) yavaş olduğundan 128×128'lik bir kırpıntıda karşılaştırılır.

# %%
def saf_python_medyan(img):
    """Aynı algoritma, derlenmemiş saf Python döngüleriyle."""
    r = 2
    H, W = img.shape
    p = kenar_doldur_replicate.py_func(img, r)
    out = np.empty((H, W), np.uint8)
    pencere = np.empty(25, np.uint8)
    for y in range(H):
        for x in range(W):
            n = 0
            for i in range(5):
                for j in range(5):
                    pencere[n] = p[y + i, x + j]
                    n += 1
            eklemeli_sirala.py_func(pencere, 25)
            out[y, x] = pencere[12]
    return out


mxd, ortd, n = fark(cikti_elle, cikti_cv)
print(f"Ana görüntü: elle 5×5 medyan − cv2.medianBlur(5): maks fark = {mxd}, ortalama fark = {ortd:.6f}, farklı piksel = {n}")
kenar = np.ones_like(cikti_elle, bool)
kenar[2:-2, 2:-2] = False
print(f"Yalnız kenar şeridi (2 piksel, {kenar.sum()} piksel): maks fark = {int(np.abs(cikti_elle[kenar].astype(int) - cikti_cv[kenar]).max())}")

rng = np.random.default_rng(ortak.TOHUM)
testler = {
    "rastgele 97×131": rng.integers(0, 256, (97, 131)).astype(np.uint8),
    "tek satır 1×50": rng.integers(0, 256, (1, 50)).astype(np.uint8),
    "küçük 3×4": rng.integers(0, 256, (3, 4)).astype(np.uint8),
    "sabit 7×7 (=99)": np.full((7, 7), 99, np.uint8),
    "saf Python, 128×128 kırpıntı": gurultulu[100:228, 150:278].copy(),
}
satirlar = []
for ad, im in testler.items():
    sonuc = saf_python_medyan(im) if ad.startswith("saf") else medyan_filtre_5x5(im)
    mxd, ortd, _ = fark(sonuc, cv2.medianBlur(im, 5))
    satirlar.append([ad, mxd, f"{ortd:.6f}"])
tablo_yaz(["test", "cv2.medianBlur'a maks fark", "ort. fark"], satirlar)

# %% [markdown]
# ## 5. PSNR
#
# Temiz referansa göre MSE / PSNR. Karşılaştırma için aynı gürültüye 5×5 **ortalama** filtre (`cv2.blur`) ve 3×3 medyan da uygulanmıştır. Son sütun, gürültünün **dokunmadığı** piksellerde filtrenin yaptığı ortalama mutlak değişikliktir (ayrıntı kaybının bir ölçüsü).

# %%
adaylar = [
    ("tuz-biber (filtresiz)", gurultulu),
    ("elle 5×5 medyan (bu çalışma)", cikti_elle),
    ("cv2.medianBlur 5", cikti_cv),
    ("cv2.medianBlur 3 (karşılaştırma)", cv2.medianBlur(gurultulu, 3)),
    ("cv2.blur 5×5 ortalama (karşılaştırma)", cv2.blur(gurultulu, (5, 5))),
]
tablo_yaz(["görüntü", "MSE", "PSNR (dB)", "sağlam piksellerde ort. mutlak değişim"],
          [[ad, f"{ortak.mse(temiz, g):.2f}", f"{ortak.psnr(temiz, g):.2f}",
            f"{np.abs(g[~bozuk].astype(int) - temiz[~bozuk]).mean():.2f}"] for ad, g in adaylar])

# %% [markdown]
# ## 6. Görsel karşılaştırma

# %%
y0, x0 = 40, 170
paneller = [("temiz referans", temiz), (f"tuz-biber (%{ORAN * 100:.0f})", gurultulu),
            ("elle 5×5 medyan", cikti_elle), ("cv2.blur 5×5 ortalama", cv2.blur(gurultulu, (5, 5)))]
fig, eks = plt.subplots(2, 4, figsize=(18, 9))
for j, (bas, g) in enumerate(paneller):
    eks[0, j].imshow(g, cmap="gray", vmin=0, vmax=255)
    eks[0, j].set_title(f"{bas}\nPSNR = {ortak.psnr(temiz, g):.2f} dB" if j else bas)
    eks[0, j].axis("off")
    eks[1, j].imshow(g[y0:y0 + 128, x0:x0 + 128], cmap="gray", vmin=0, vmax=255)
    eks[1, j].set_title(f"{bas} (yakın)")
    eks[1, j].axis("off")
fig.suptitle("Madde 5 — 5×5 medyan filtre (replicate kenar, eklemeli sıralama)")
fig.tight_layout()
goster(fig, "05_karsilastirma.png")

# %% [markdown]
# ## 7. Süre ölçümü (512×512)
#
# Saf Python sürümü 512×512'de çok yavaş olduğundan 128×128 kırpıntıda ölçülüp piksel başına süre verilir.

# %%
kirp = testler["saf Python, 128×128 kırpıntı"]
t_saf = sure_olc(saf_python_medyan, kirp, tekrar=1, isinma=0)
tablo_yaz(["işlem", "süre (ms, ortanca)"], [
    ["5×5 medyan — saf Python döngüsü, 128×128", f"{t_saf:.1f} (≈ {t_saf * 16:.0f} ms 512×512 için tahmini)"],
    ["5×5 medyan — Numba döngüsü, 512×512", f"{sure_olc(medyan_filtre_5x5, gurultulu):.2f}"],
    ["cv2.medianBlur 5, 512×512", f"{sure_olc(cv2.medianBlur, gurultulu, 5):.3f}"],
])

# %% [markdown]
# ## 8. Yorum
#
# * **Doğruluk:** Elle 5×5 medyan (25 komşu, eklemeli sıralama, 13. eleman) `cv2.medianBlur(img, 5)` ile **piksel piksel aynı**: maks fark 0, ortalama fark 0; 2 piksellik kenar şeridinde de fark 0, yani `replicate` kenar doldurma OpenCV ile aynı (§4). Rastgele, tek satırlık, pencereden küçük (3×4) ve sabit görüntülerde ve saf Python sürümünde de fark 0.
# * **Gürültü giderme:** Piksellerin %9.43'ü bozuldu (seçilen %10'un bir kısmı zaten 0 olan koyu arka plana denk geldi). PSNR **14.74 dB → 27.78 dB**, MSE 2183.95 → 108.34 (§5).
# * **Ortalama filtre ile karşılaştırma:** Aynı gürültüye 5×5 ortalama yalnızca 23.19 dB veriyor; ortalama 0 ve 255 uç değerlerini silmek yerine komşulara yayıyor ve gürültüsüz piksellerde de ortalama 12.31 gri seviye değişiklik yapıyor. Medyan bu piksellerde ortalama 4.07 değiştiriyor: uç değerler sıralamada pencerenin başına/sonuna gittiği için ortancayı etkilemiyor, kenarlar korunuyor.
# * **Pencere boyutu:** %10 yoğunlukta 3×3 medyan (30.66 dB) 5×5'ten daha iyi sonuç verdi; 9 piksellik pencerede bozuk piksellerin çoğunluğu oluşturması zaten nadir, daha küçük pencere daha az ayrıntı siliyor. 5×5'in avantajı gürültü yoğunluğu arttığında (bozuk pikseller kümelendiğinde) ortaya çıkar.
# * **Süre:** Numba döngüsü 512×512'de 80 ms sürüyor; saf Python 128×128'lik kırpıntıda 692 ms, bu da 512×512 için yaklaşık 11 s'ye (tahmini) karşılık geliyor; `cv2.medianBlur` 0.67 ms (§7). Piksel başına 25 elemanlık eklemeli sıralama en kötü durumda 300 karşılaştırma yapıyor; OpenCV 5×5 için SIMD ile çalışan sabit bir sıralama ağı (sorting network) kullanıyor.

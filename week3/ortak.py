"""Hafta 3 (Uzamsal Filtreler) için ortak yardımcılar.

Bu modülde YALNIZCA test görüntüsü üretimi, dosya yolları, grafik gösterme,
hata ölçütleri (MSE/PSNR, fark) ve süre ölçümü vardır. Ödevin istediği
algoritmaların (min/max, ölçekleme, histogram, CDF, CLAHE, konvolüsyon,
medyan) tamamı her notebook'un kendi içinde, döngülerle yazılmıştır.

Hazırlayan: Iliya Dindar (20242013101)
"""
import os
import sys
import time

import numpy as np
import cv2
import matplotlib

# Jupyter dışında (python NN_ad.py) pencere açılmasın diye Agg arka ucu.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

HAFTA = os.path.dirname(os.path.abspath(__file__))
SONUC = os.path.join(HAFTA, "results")
ASSETS = os.path.join(HAFTA, "assets")
os.makedirs(SONUC, exist_ok=True)

TOHUM = 20242013  # bütün rastgele işlemler için sabit tohum (tekrarlanabilirlik)


# ---------------------------------------------------------------- gösterim
def goster(fig, dosya_adi=None):
    """Şekli results/ altına kaydeder; Jupyter'de gösterir, betikte kapatır."""
    if dosya_adi:
        yol = os.path.join(SONUC, dosya_adi)
        fig.savefig(yol, dpi=110, bbox_inches="tight")
        print("kaydedildi:", os.path.relpath(yol, HAFTA))
    if "ipykernel" in sys.modules:
        plt.show()
    else:
        plt.close(fig)


def kaydet(dosya_adi, img):
    """uint8 görüntüyü results/ altına PNG olarak yazar."""
    yol = os.path.join(SONUC, dosya_adi)
    if not cv2.imwrite(yol, img):
        raise IOError(yol + " yazılamadı")
    print("kaydedildi:", os.path.relpath(yol, HAFTA))


# ---------------------------------------------------------------- test görüntüleri
def sentetik_sahne(h=384, w=512):
    """Gürültüsüz, 'fotoğraf benzeri' tek kanallı sentetik sahne (uint8).

    Yumuşak aydınlatma gradyanı + daireler + ince çizgili doku + dama tahtası
    + yazı. Filtrelerin kenar/doku davranışı rahat görülsün diye tasarlandı.
    """
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    img = 90 + 60 * (xx / w) + 30 * np.sin(yy / h * np.pi)          # aydınlatma
    img += 50 * np.exp(-((xx - 0.3 * w) ** 2 + (yy - 0.35 * h) ** 2) / (2 * 60.0 ** 2))
    img = img.astype(np.float32)
    cv2.circle(img, (int(0.72 * w), int(0.30 * h)), 55, 215, -1)
    cv2.circle(img, (int(0.72 * w), int(0.30 * h)), 30, 40, -1)
    cv2.rectangle(img, (30, int(0.62 * h)), (200, h - 30), 35, -1)
    # ince yatay çizgiler (yüksek frekans)
    bant = (yy > 0.62 * h) & (yy < h - 30) & (xx > 230) & (xx < 330)
    img[bant] = (150 + 70 * np.sign(np.sin(yy / 1.6)))[bant]
    # dama tahtası
    dama = ((xx // 12).astype(int) + (yy // 12).astype(int)) % 2
    m = (xx > 350) & (xx < w - 20) & (yy > 0.6 * h) & (yy < h - 20)
    img[m] = (70 + 120 * dama)[m]
    yazi = np.zeros((h, w), np.uint8)  # putText yalnızca uint8 kabul eder
    cv2.putText(yazi, "EBLG351", (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 255, 4)
    img[yazi > 0] = 235
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def dusuk_kontrast(img, alt=70, ust=150, aydinlatma=0.0):
    """Görüntüyü [alt, ust] aralığına sıkıştırarak kontrastını düşürür.

    aydinlatma > 0 ise soldan sağa artan bir parlaklık eğimi eklenir; bu,
    global yöntemlerin yetersiz kaldığı (CLAHE'nin işe yaradığı) bir durum
    oluşturur.
    """
    f = img.astype(np.float64) / 255.0
    out = alt + (ust - alt) * f
    if aydinlatma:
        w = img.shape[1]
        out = out + aydinlatma * (np.arange(w)[None, :] / (w - 1) - 0.5)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def astronot_gri():
    """assets/astronaut.png (NASA, kamu malı) -> tek kanallı uint8."""
    yol = os.path.join(ASSETS, "astronaut.png")
    img = cv2.imread(yol, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(yol)
    return img


def gauss_gurultu(img, sigma=20.0, tohum=TOHUM):
    rng = np.random.default_rng(tohum)
    n = img.astype(np.float64) + rng.normal(0.0, sigma, img.shape)
    return np.clip(np.rint(n), 0, 255).astype(np.uint8)


def tuz_biber(img, oran=0.10, tohum=TOHUM):
    """Piksellerin `oran` kadarı yarı yarıya 0 (biber) ve 255 (tuz) olur."""
    rng = np.random.default_rng(tohum)
    out = img.copy()
    r = rng.random(img.shape)
    out[r < oran / 2] = 0
    out[(r >= oran / 2) & (r < oran)] = 255
    return out


# ---------------------------------------------------------------- ölçütler
def fark(a, b):
    """(maksimum mutlak fark, ortalama mutlak fark, farklı piksel sayısı)."""
    d = np.abs(a.astype(np.int32) - b.astype(np.int32))
    return int(d.max()), float(d.mean()), int(np.count_nonzero(d))


def mse(a, b):
    d = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(d * d))


def psnr(a, b, tepe=255.0):
    m = mse(a, b)
    return float("inf") if m == 0 else float(10.0 * np.log10(tepe * tepe / m))


# ---------------------------------------------------------------- süre ölçümü
def sure_olc(f, *args, tekrar=7, isinma=2):
    """f(*args) için ısınma çalıştırmalarından sonra `tekrar` ölçümün
    ortancasını (medyanını) milisaniye olarak döndürür."""
    for _ in range(isinma):
        f(*args)
    t = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        f(*args)
        t.append(time.perf_counter() - t0)
    return 1000.0 * float(np.median(t))


def tablo_yaz(basliklar, satirlar):
    """Basit hizalı metin tablosu (Markdown uyumlu) yazdırır."""
    gen = [len(b) for b in basliklar]
    for s in satirlar:
        for i, h in enumerate(s):
            gen[i] = max(gen[i], len(str(h)))
    print("| " + " | ".join(str(b).ljust(gen[i]) for i, b in enumerate(basliklar)) + " |")
    print("|" + "|".join("-" * (g + 2) for g in gen) + "|")
    for s in satirlar:
        print("| " + " | ".join(str(h).ljust(gen[i]) for i, h in enumerate(s)) + " |")

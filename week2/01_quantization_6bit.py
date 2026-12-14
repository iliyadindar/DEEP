# %% [markdown]
# # Görev 1 — Madde 1: Gri Seviye Görüntünün 6 Bit (64 Seviye) Kuantizasyonu
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# **Ders:** EBLG351 Görüntü İşleme — Görev 1: Quantizasyon ve Histogram
#
# | Madde | Puan | Bu dosyada karşılayan bölüm |
# |---|---|---|
# | Madde 1 — görüntüyü gri seviye okuma, 6 bit (64 seviye) kuantizasyon `q = floor(x / w) * w`, `w = 256/64 = 4`, önce/sonra farklı değer sayısı, yan yana gösterim, açıklama | 15 | Bölüm 1 → Bölüm 6 (tamamı) |
# | Madde 2–3 | 35 | `02_quadrant_threads.ipynb` |
# | Madde 4–5 | 35 | `03_parallel_histogram.ipynb` |
# | Madde 6 | 15 | `04_linear_transforms.ipynb` |
#
# > Bu not defterindeki kodun aynısı düz Python dosyası olarak **`01_quantization_6bit.py`** içinde de vardır
# > (`python 01_quantization_6bit.py` ile baştan sona çalışır, şekilleri `results/` klasörüne kaydeder).

# %% [markdown]
# ## Bölüm 1 — Kurulum: kütüphaneler, yollar ve yardımcı fonksiyonlar
#
# * Görüntüler `assets/` klasöründen okunur; dosyaların SHA-256 özetleri `assets/sources.json` ile karşılaştırılır
#   (yanlış/bozuk dosya ile çalışılmadığından emin olmak için).
# * `goster()` yardımcı fonksiyonu her şekli `results/` klasörüne PNG olarak kaydeder; Jupyter içindeyse ekranda da gösterir.

# %%
import sys, os, json, hashlib, platform
from pathlib import Path

import numpy as np
import cv2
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

print("Python :", platform.python_version())
print("NumPy  :", np.__version__)
print("OpenCV :", cv2.__version__)
print("Klasör :", KLASOR)

# %% [markdown]
# ## Bölüm 2 — Görüntüleri gri seviye (grayscale) olarak okuma
#
# `cv2.imread(yol, cv2.IMREAD_GRAYSCALE)` renkli PNG dosyasını okurken doğrudan tek kanallı, 8 bitlik
# (`uint8`, 0–255 arası) gri seviye görüntüye çevirir. OpenCV bu dönüşümde
# `Y = 0.299·R + 0.587·G + 0.114·B` ağırlıklarını kullanır. 8 bit, en fazla 2⁸ = 256 farklı gri seviye demektir.

# %%
kaynaklar = {k["name"]: k for k in json.loads((ASSETS / "sources.json").read_text(encoding="utf-8"))}

gri = {}
for ad in ["astronaut", "coffee"]:
    yol = ASSETS / f"{ad}.png"
    ozet = hashlib.sha256(yol.read_bytes()).hexdigest()
    assert ozet == kaynaklar[ad]["sha256"], f"{ad}: SHA-256 uyuşmuyor"
    img = cv2.imread(str(yol), cv2.IMREAD_GRAYSCALE)
    assert img is not None and img.ndim == 2 and img.dtype == np.uint8
    gri[ad] = img
    print(f"{ad:10s} boyut={img.shape} (yükseklik×genişlik)  dtype={img.dtype}  "
          f"min={img.min()} max={img.max()}  SHA-256 doğrulandı")

# %% [markdown]
# ## Bölüm 3 — 6 bit kuantizasyon fonksiyonu
#
# **İstenen:** 8 bitlik (256 seviyeli) görüntüyü **6 bit = 2⁶ = 64 seviyeye** indirmek.
#
# * Adım genişliği (bin genişliği): `w = 256 / 64 = 4`
# * Formül: `q = floor(x / w) · w`
#
# Yani 0–3 arası değerler 0'a, 4–7 → 4'e, 8–11 → 8'e, …, 252–255 → 252'ye eşlenir. Çıkışta yalnızca
# `{0, 4, 8, …, 252}` kümesinden (64 eleman) değerler bulunabilir. Her pikselde yapılan hata
# `x − q ∈ {0, 1, 2, 3}` olduğundan **en büyük mutlak hata w − 1 = 3** gri seviyedir.
#
# Formülü üç farklı biçimde hesaplayıp sonuçların birebir aynı olduğunu doğruluyoruz:
#
# 1. `kuantize_et()` — formülün doğrudan karşılığı (tam sayı bölme `//` = negatif olmayan sayılarda `floor`).
# 2. `np.floor(x / w) * w` — kayan noktalı (float) bölme ile formülün harfiyen uygulanışı.
# 3. **OpenCV** `cv2.bitwise_and(x, 0b11111100)` — `w = 4 = 2²` olduğu için `floor(x/4)·4`, en düşük 2 bitin
#    sıfırlanmasıyla aynıdır (bağımsız bir kütüphane ile çapraz kontrol).

# %%
BIT = 6
SEVIYE = 2 ** BIT            # 64
W = 256 // SEVIYE            # 4

def kuantize_et(x: np.ndarray, seviye: int = SEVIYE) -> np.ndarray:
    """q = floor(x / w) * w ; w = 256 / seviye. Giriş/çıkış uint8."""
    w = 256 // seviye
    return ((x // w) * w).astype(np.uint8)

print(f"Bit sayısı = {BIT}, seviye sayısı = {SEVIYE}, adım genişliği w = 256/{SEVIYE} = {W}")

# Tüm olası 256 giriş değeri için kuantizasyon tablosu (transfer fonksiyonu)
tum_x = np.arange(256, dtype=np.uint8)
tablo = kuantize_et(tum_x)
print("İlk 12 giriş :", tum_x[:12].tolist())
print("İlk 12 çıkış :", tablo[:12].tolist())
print("Son 6 giriş  :", tum_x[-6:].tolist(), "→ çıkış:", tablo[-6:].tolist())
print("Tablodaki farklı çıkış değeri sayısı:", np.unique(tablo).size)

# %% [markdown]
# ## Bölüm 4 — İki görüntüye uygulama, farklı değer sayısı (önce / sonra) ve doğrulama
#
# Her görüntü için:
# * kuantizasyon öncesi ve sonrası **farklı (benzersiz) gri değer sayısı** (`np.unique`) — sonrası **≤ 64** olmalı,
# * çıkış değerlerinin hepsinin 4'ün katı ve ≤ 252 olduğu,
# * üç yöntemin (formül / float floor / OpenCV) **piksel piksel aynı** olduğu (maks. ve ort. mutlak fark = 0),
# * kuantizasyon hatası: maksimum (≤ 3 olmalı), ortalama, MSE ve PSNR (`cv2.PSNR`).

# %%
kuant = {}
satirlar = []
for ad, img in gri.items():
    q = kuantize_et(img)
    q_float = (np.floor(img.astype(np.float64) / W) * W).astype(np.uint8)
    q_cv = cv2.bitwise_and(img, np.full_like(img, 0b11111100))
    kuant[ad] = q

    once = np.unique(img).size
    sonra = np.unique(q).size
    assert sonra <= SEVIYE
    assert np.all(q % W == 0) and q.max() <= 252
    fark_float = np.abs(q.astype(int) - q_float.astype(int))
    fark_cv = np.abs(q.astype(int) - q_cv.astype(int))
    assert fark_float.max() == 0 and fark_cv.max() == 0

    hata = img.astype(np.int16) - q.astype(np.int16)        # her zaman 0..3
    mse = float(np.mean(hata.astype(np.float64) ** 2))
    psnr = cv2.PSNR(img, q)
    satirlar.append((ad, once, sonra, int(hata.max()), float(hata.mean()), mse, psnr,
                     int(fark_float.max()), float(fark_cv.mean()), int(fark_cv.max())))

print(f"{'görüntü':10s} {'önce':>5s} {'sonra':>6s} {'maks.hata':>9s} {'ort.hata':>9s} {'MSE':>7s} "
      f"{'PSNR(dB)':>9s} {'|formül-float| maks':>20s} {'|formül-OpenCV| ort/maks':>25s}")
for r in satirlar:
    print(f"{r[0]:10s} {r[1]:5d} {r[2]:6d} {r[3]:9d} {r[4]:9.3f} {r[5]:7.3f} {r[6]:9.2f} "
          f"{r[7]:20d} {r[8]:18.1f} / {r[9]:d}")
print("\nTüm kontroller geçti: çıkışta ≤ 64 farklı değer, değerler 4'ün katı, üç yöntem birebir aynı, maks. hata ≤ 3.")

# %% [markdown]
# **Not (ek bilgi):** Tablodaki ortalama hata 1,3–1,5 civarındadır, çünkü `floor` her zaman aşağı yuvarlar
# (hata 0, 1, 2 veya 3). Ödevde istenen formül budur. Yeniden oluşturmada bin ortası (`q + w/2`) kullanılsaydı
# ortalama sapma sıfıra yaklaşırdı; ancak ödev `q = floor(x/w)·w` istediği için çıktı bu formülle üretilmiştir.

# %% [markdown]
# ## Bölüm 5 — Orijinal ve kuantize görüntüleri yan yana gösterme
#
# Her satırda: (a) orijinal 8 bit görüntü, (b) 6 bit kuantize görüntü, (c) fark görüntüsü `x − q`
# (0–3 aralığında olduğu için görünür olsun diye ×85 ile 0–255'e büyütülmüştür) ve (d) yumuşak geçişli bir
# bölgenin 4× büyütülmüş kesiti (soldaki orijinal, sağdaki kuantize).

# %%
kesitler = {"astronaut": (20, 20, 120, 120),   # (satır, sütun, yükseklik, genişlik): arka plandaki yumuşak geçiş
            "coffee": (10, 380, 100, 150)}       # sağ üstteki ahşap masa yüzeyi

fig, eksen = plt.subplots(2, 4, figsize=(17, 8.5))
for i, ad in enumerate(gri):
    img, q = gri[ad], kuant[ad]
    eksen[i, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
    eksen[i, 0].set_title(f"{ad}: orijinal 8 bit\n{np.unique(img).size} farklı değer")
    eksen[i, 1].imshow(q, cmap="gray", vmin=0, vmax=255)
    eksen[i, 1].set_title(f"{ad}: 6 bit kuantize (w = 4)\n{np.unique(q).size} farklı değer")
    fark = (img.astype(np.int16) - q).astype(np.uint8) * 85
    eksen[i, 2].imshow(fark, cmap="gray", vmin=0, vmax=255)
    eksen[i, 2].set_title("Fark x − q (×85 büyütülmüş)\n0 = siyah, 3 = beyaz")
    r, c, h, w = kesitler[ad]
    kesit = np.hstack([img[r:r+h, c:c+w], np.full((h, 3), 255, np.uint8), q[r:r+h, c:c+w]])
    eksen[i, 3].imshow(cv2.resize(kesit, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST),
                       cmap="gray", vmin=0, vmax=255)
    eksen[i, 3].set_title("Yakın plan (4×): sol orijinal | sağ 6 bit")
    for e in eksen[i]:
        e.axis("off")
fig.suptitle("Madde 1 — 8 bit (256 seviye) → 6 bit (64 seviye) kuantizasyon", fontsize=14)
fig.tight_layout()
goster(fig, "m1_yan_yana_orijinal_6bit.png")

# Kuantize görüntüleri ayrıca dosya olarak da kaydet
for ad in gri:
    cv2.imwrite(str(SONUC / f"m1_{ad}_gri_8bit.png"), gri[ad])
    cv2.imwrite(str(SONUC / f"m1_{ad}_kuantize_6bit.png"), kuant[ad])
print("Görüntü dosyaları results/ içine yazıldı.")

# %% [markdown]
# ## Bölüm 6 — Transfer fonksiyonu ve histogramlar (önce / sonra)
#
# * Sol: kuantizasyonun giriş→çıkış eğrisi. 4 genişliğinde 64 basamaklı bir merdivendir; köşegenin
#   (`q = x`) en fazla 3 birim altında kalır.
# * Orta ve sağ: her görüntünün histogramı. Orijinalde komşu değerlere yayılmış sayımlar, kuantizasyondan sonra
#   yalnızca 0, 4, 8, …, 252 değerlerinde toplanır; her çubuk orijinaldeki 4 komşu çubuğun toplamıdır.

# %%
fig, eksen = plt.subplots(1, 3, figsize=(17, 4.6))
eksen[0].step(tum_x, tablo, where="post", label="q = floor(x/4)·4")
eksen[0].plot([0, 255], [0, 255], "--", color="gray", label="q = x (kuantizasyonsuz)")
eksen[0].set_xlabel("Giriş gri değeri x")
eksen[0].set_ylabel("Çıkış gri değeri q")
eksen[0].set_title("6 bit kuantizasyon transfer fonksiyonu (64 basamak)")
eksen[0].legend()
eksen[0].grid(alpha=0.3)
for e, ad in zip(eksen[1:], gri):
    h_once = np.bincount(gri[ad].ravel(), minlength=256)
    h_sonra = np.bincount(kuant[ad].ravel(), minlength=256)
    e.bar(np.arange(256), h_once, width=1.0, color="tab:blue", alpha=0.55, label="orijinal (256 seviye)")
    e.bar(np.arange(256), h_sonra, width=1.6, color="tab:red", alpha=0.8, label="6 bit (64 seviye)")
    e.set_xlim(-2, 258)
    e.set_xlabel("Gri değer")
    e.set_ylabel("Piksel sayısı")
    e.set_title(f"{ad}: histogram önce / sonra")
    e.legend()
    assert h_sonra.sum() == h_once.sum()
    # Her 6 bitlik çubuk = orijinaldeki 4 komşu çubuğun toplamı
    assert np.array_equal(h_sonra[::4], h_once.reshape(64, 4).sum(axis=1))
fig.tight_layout()
goster(fig, "m1_transfer_ve_histogram.png")
print("Kontrol: her kuantize histogram çubuğu, orijinaldeki 4 komşu çubuğun toplamına eşit.")

# %% [markdown]
# ## Yorum (Madde 1)

# %%
for r in satirlar:
    print(f"- {r[0]}: kuantizasyon öncesi {r[1]} farklı gri değer, sonrası {r[2]} farklı değer "
          f"(üst sınır 64). Maks. hata {r[3]}, ort. hata {r[4]:.3f}, PSNR {r[6]:.2f} dB.")

# %% [markdown]
# * **Seviye sayısı:** 8 bitlik görüntüler 256 seviyeye kadar değer taşıyabilir; 6 bit kuantizasyondan sonra
#   değer kümesi `{0, 4, …, 252}` ile sınırlıdır. Yukarıdaki çıktıda her iki görüntüde de sonuç **64 veya daha az**
#   farklı değerdir. Bir görüntüde orijinal histogramın kapsamadığı aralıklar varsa (ör. hiç 0–3 arası piksel
#   yoksa) sonuç 64'ten küçük olabilir.
# * **Görsel etki:** 64 seviye, insan gözünün tipik ekranda ayırt edebildiği gri ton sayısına yakın olduğu
#   için iki görüntü yan yana neredeyse aynı görünür; PSNR değerinin her iki görüntüde de ≈ 43 dB (43,25 ve 42,74 dB) çıkması bunu doğrular (≈ 40 dB üstü
#   genellikle gözle fark edilmez kabul edilir). Fark sadece yumuşak geçişli bölgelerde (astronaut arka planı, ahşap masa)
#   yakından bakınca hafif **bantlaşma (false contouring)** olarak ortaya çıkabilir.
# * **Hata:** `floor` kullanıldığı için hata her zaman 0–3 arasındadır ve ortalaması ölçümde 1,33 (astronaut) ve 1,48 (coffee) çıkmıştır; yani görüntü
#   ortalamada yaklaşık 1,3–1,5 gri seviye koyulaşır. Bu, formülün sistematik (tek yönlü) bir yanlılığıdır.
# * **Depolama:** Piksel başına 8 yerine 6 bit yeterli hale gelir (%25 daha az ham veri); kayıp, ölçülen
#   küçük hata kadardır. Doğrulama: formül, float `floor` versiyonu ve OpenCV `bitwise_and` sonuçları
#   tüm piksellerde birebir aynıdır (maksimum mutlak fark 0).

# %% [markdown]
# <a href="https://colab.research.google.com/github/iliyadindar/DEEP/blob/main/week13/week13.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

# %% [markdown]
# # Hafta 13 — Öznitelik Vektörü Oluşturma
#
# Ders: EBLG351 Görüntü İşleme (Nişantaşı Üniversitesi)
#
# Görevler:
# 1. Bir ROI'nin (ilgi bölgesi) renk histogramını öznitelik vektörüne dönüştürmek
# 2. ROI'nin LBP histogramı, HoG ve diğer öznitelikleriyle öznitelik vektörleri oluşturmak
# 3. İki öznitelik vektörü arasındaki yakınlık ölçüsünü yazmak ve gerçeklemek
#
# Bütün öznitelikler ve ölçüler **NumPy ile kendimiz yazdık** (kütüphanenin hazır LBP/HOG/histogram fonksiyonları kullanılmadı). Görüntü okuma/yazma ve şekiller için yalnızca Pillow kullanılır, yani notebook OpenCV veya scikit-image kurulu olmadan da çalışır.
#
# **Veri:** Hafta 10'da kullandığımız Middlebury **Tsukuba** stereo çiftinin 1. ve 3. görüntüsü ile 3. görüntü için verilen gerçek fark (disparity) haritası. Bu çifti bilerek seçtik: aynı sahne iki farklı kameradan çekildiği için, 3. görüntüden alınan bir ROI'nin 1. görüntüdeki **gerçek karşılığını** fark haritasından biliyoruz. Böylece 3. görevdeki yakınlık ölçüsünü "doğru eşi en yakın buluyor mu?" sorusuyla sayısal olarak sınayabiliyoruz.

# %%
import os
import json
import time
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFont

np.set_printoptions(precision=4, suppress=True)

ASSET_ADLARI = ["tsukuba_col1.png", "tsukuba_col3.png", "tsukuba_truedisp_col3.png"]
GITHUB_HAM = "https://raw.githubusercontent.com/iliyadindar/DEEP/main/week10/assets/"


def klasor_bul():
    """week13 klasörünü bulur: notebook week13/ içinden, repo kökünden veya Colab'dan açılabilir."""
    for aday in (".", "week13", os.path.join("..", "week13")):
        if all(os.path.exists(os.path.join(aday, "assets", ad)) for ad in ASSET_ADLARI):
            return aday
    # Repo dışında (ör. Colab) açıldıysa aynı dosyaları GitHub'dan indir
    hedef = "week13"
    os.makedirs(os.path.join(hedef, "assets"), exist_ok=True)
    for ad in ASSET_ADLARI:
        yol = os.path.join(hedef, "assets", ad)
        if not os.path.exists(yol):
            urllib.request.urlretrieve(GITHUB_HAM + ad, yol)
    return hedef


KLASOR = klasor_bul()
ASSETS = os.path.join(KLASOR, "assets")
SONUC = os.path.join(KLASOR, "results")
os.makedirs(SONUC, exist_ok=True)

sol = np.array(Image.open(os.path.join(ASSETS, "tsukuba_col1.png")).convert("RGB"))   # 1. kamera (solda)
sag = np.array(Image.open(os.path.join(ASSETS, "tsukuba_col3.png")).convert("RGB"))   # 3. kamera (referans)
gercek_fark = np.array(Image.open(os.path.join(ASSETS, "tsukuba_truedisp_col3.png"))).astype(np.float64)
# Hafta 10'daki gibi: col1 ile col3 arasında iki kamera adımı var -> fark = truedisp / 16 * 2 piksel
fark_px = gercek_fark / 8.0
print("Görüntü boyutu:", sag.shape, "| gerçek fark aralığı:", fark_px[fark_px > 0].min(), "-", fark_px.max(), "px")

# %% [markdown]
# ### Şekil yardımcıları
#
# Şekilleri Pillow ile çiziyoruz (matplotlib gerekmesin diye). `goster()` Jupyter/Colab'da resmi hücrenin altında gösterir, düz Python'da yalnızca kaydedilen dosyanın yolunu yazar.

# %%
def yazi_tipi(boyut=14, kalin=False):
    ad = "DejaVuSans-Bold.ttf" if kalin else "DejaVuSans.ttf"
    klasorler = ["/usr/share/fonts/truetype/dejavu"]
    try:
        import matplotlib
        klasorler.append(os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf"))
    except ImportError:
        pass
    for k in klasorler:
        yol = os.path.join(k, ad)
        if os.path.exists(yol):
            return ImageFont.truetype(yol, boyut)
    try:
        return ImageFont.truetype(ad, boyut)
    except OSError:
        return ImageFont.load_default(size=boyut)


F_KUCUK, F_NORMAL, F_BASLIK = yazi_tipi(11), yazi_tipi(13), yazi_tipi(15, kalin=True)


def goster(yol):
    try:
        from IPython.display import Image as IPyImage, display
        display(IPyImage(filename=yol))
    except ImportError:
        print("[şekil kaydedildi]", yol)


def basliklı(img, baslik, olcek=1):
    """Resmin üstüne başlık şeridi ekler (gerekirse en yakın komşu ile büyütür)."""
    im = Image.fromarray(img) if isinstance(img, np.ndarray) else img
    if olcek != 1:
        im = im.resize((im.width * olcek, im.height * olcek), Image.NEAREST)
    tuval = Image.new("RGB", (im.width, im.height + 24), "white")
    tuval.paste(im.convert("RGB"), (0, 24))
    ImageDraw.Draw(tuval).text((4, 4), baslik, fill="black", font=F_NORMAL)
    return tuval


def yan_yana(resimler, bosluk=10, arka="white"):
    h = max(r.height for r in resimler)
    w = sum(r.width for r in resimler) + bosluk * (len(resimler) - 1)
    tuval = Image.new("RGB", (w, h), arka)
    x = 0
    for r in resimler:
        tuval.paste(r, (x, 0))
        x += r.width + bosluk
    return tuval


def alt_alta(resimler, bosluk=10, arka="white"):
    w = max(r.width for r in resimler)
    h = sum(r.height for r in resimler) + bosluk * (len(resimler) - 1)
    tuval = Image.new("RGB", (w, h), arka)
    y = 0
    for r in resimler:
        tuval.paste(r, (0, y))
        y += r.height + bosluk
    return tuval


def cubuk_grafik(v, baslik, renkler=None, w=560, h=200, x_etiketleri=None, y_etiketi=""):
    """Bir öznitelik vektörünü çubuk grafik olarak çizer."""
    v = np.asarray(v, dtype=np.float64)
    tuval = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(tuval)
    sol_k, sag_k, ust_k, alt_k = 52, 10, 26, 30
    pw, ph = w - sol_k - sag_k, h - ust_k - alt_k
    ymax = v.max() if v.max() > 0 else 1.0
    n = len(v)
    for i, deger in enumerate(v):
        x0 = sol_k + pw * i / n
        x1 = sol_k + pw * (i + 1) / n - (1 if n < 120 else 0)
        y0 = ust_k + ph * (1 - deger / ymax)
        renk = tuple(int(c) for c in renkler[i]) if renkler is not None else (60, 110, 190)
        if x1 - x0 < 1:
            x1 = x0 + 1
        d.rectangle([x0, y0, x1, ust_k + ph], fill=renk, outline=(90, 90, 90) if n <= 80 else None)
    d.line([(sol_k, ust_k), (sol_k, ust_k + ph), (sol_k + pw, ust_k + ph)], fill="black")
    d.text((4, ust_k - 6), f"{ymax:.3f}", fill="black", font=F_KUCUK)
    d.text((30, ust_k + ph - 8), "0", fill="black", font=F_KUCUK)
    d.text((sol_k, 4), baslik, fill="black", font=F_NORMAL)
    if y_etiketi:
        d.text((4, ust_k + 14), y_etiketi, fill=(90, 90, 90), font=F_KUCUK)
    if x_etiketleri:
        for i, etiket in x_etiketleri:
            x = sol_k + pw * (i + 0.5) / n
            d.text((x - 8, ust_k + ph + 6), etiket, fill="black", font=F_KUCUK)
    return tuval


def isi_tablosu(M, satirlar, sutunlar, baslik, hucre=(70, 26), en_iyi="max"):
    """Benzerlik matrisi: hücre rengi değere göre, satırın en iyisi kırmızı çerçeveli."""
    M = np.asarray(M, dtype=np.float64)
    sol_k, ust_k = 120, 56
    w, h = sol_k + hucre[0] * M.shape[1] + 10, ust_k + hucre[1] * M.shape[0] + 10
    tuval = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(tuval)
    d.text((6, 4), baslik, fill="black", font=F_NORMAL)
    mn, mx = M.min(), M.max()
    for j, ad in enumerate(sutunlar):
        d.text((sol_k + j * hucre[0] + 3, ust_k - 20), ad, fill="black", font=F_KUCUK)
    for i, ad in enumerate(satirlar):
        d.text((6, ust_k + i * hucre[1] + 6), ad, fill="black", font=F_KUCUK)
        en = np.argmax(M[i]) if en_iyi == "max" else np.argmin(M[i])
        for j in range(M.shape[1]):
            t = (M[i, j] - mn) / (mx - mn + 1e-12)
            if en_iyi == "min":
                t = 1 - t
            renk = (int(255 - 190 * t), int(255 - 120 * t), 255)
            x0, y0 = sol_k + j * hucre[0], ust_k + i * hucre[1]
            d.rectangle([x0, y0, x0 + hucre[0] - 2, y0 + hucre[1] - 2], fill=renk)
            if j == en:
                d.rectangle([x0, y0, x0 + hucre[0] - 2, y0 + hucre[1] - 2], outline=(220, 0, 0), width=2)
            d.text((x0 + 10, y0 + 6), f"{M[i, j]:.3f}", fill="black", font=F_KUCUK)
    return tuval


# %% [markdown]
# ## ROI'ler (ilgi bölgeleri)
#
# Referans görüntü 3. kameradır (gerçek fark haritası bu görüntü için verildi). Sahnede belirgin yedi nesneden 48 × 48 piksellik birer ROI seçtik. Her ROI'nin 1. görüntüdeki karşılığı, ROI içindeki gerçek farkın medyanı kadar sağa kaydırılarak bulunur ($x_{1} = x_{3} + d$).

# %%
ROI_BOYUTU = 48
ROILER = {               # ad: (x, y) sol üst köşe, 3. görüntü koordinatlarında
    "lamba":   (205, 120),
    "heykel":  (130, 150),
    "kamera":  (64, 56),
    "kutu":    (100, 238),
    "teneke":  (190, 66),
    "poster":  (310, 45),
    "masa":    (262, 196),
}


def roi_kes(img, x, y, boyut=ROI_BOYUTU):
    return img[y:y + boyut, x:x + boyut]


def karsilik_kaydirma(x, y, boyut=ROI_BOYUTU):
    bolge = fark_px[y:y + boyut, x:x + boyut]
    bilinen = bolge[bolge > 0]
    return int(round(np.median(bilinen))) if bilinen.size else None


roi_sag, roi_sol, kaydirmalar = {}, {}, {}
for ad, (x, y) in ROILER.items():
    d = karsilik_kaydirma(x, y)
    kaydirmalar[ad] = d
    roi_sag[ad] = roi_kes(sag, x, y)
    roi_sol[ad] = roi_kes(sol, x + d, y)
    fark = np.abs(roi_sag[ad].astype(int) - roi_sol[ad].astype(int)).mean()
    fark_kaymasiz = np.abs(roi_sag[ad].astype(int) - roi_kes(sol, x, y).astype(int)).mean()
    print(f"{ad:7s} x={x:3d} y={y:3d}  kaydırma d={d:2d} px | ortalama mutlak fark: karşılık {fark:5.1f}, kaydırmasız {fark_kaymasiz:5.1f}")


def roileri_ciz(img, kaydir=False, renk=(255, 255, 0)):
    im = Image.fromarray(img).copy()
    d = ImageDraw.Draw(im)
    for ad, (x, y) in ROILER.items():
        x2 = x + (kaydirmalar[ad] if kaydir else 0)
        d.rectangle([x2, y, x2 + ROI_BOYUTU - 1, y + ROI_BOYUTU - 1], outline=renk, width=2)
        d.text((x2 + 2, y + 2), ad, fill=renk, font=F_KUCUK)
    return im


sekil = yan_yana([basliklı(roileri_ciz(sag), "3. görüntü (referans) ve ROI'ler"),
                  basliklı(roileri_ciz(sol, kaydir=True), "1. görüntü: aynı ROI'lerin gerçek karşılığı")])
sekil.save(os.path.join(SONUC, "roiler.png"))
goster(os.path.join(SONUC, "roiler.png"))

# %% [markdown]
# Her ROI'nin 1. görüntüdeki karşılığıyla ortalama mutlak farkı, kaydırmasız (aynı x) bölgeye göre çok daha küçük: karşılıklar doğru bulunuyor. Bu karşılıkları 3. görevde "doğru eş" olarak kullanacağız.

# %% [markdown]
# ## Görev 1: ROI'nin renk histogramından öznitelik vektörü
#
# Renk histogramı, ROI'deki piksellerin renk uzayındaki kutulara (bin) dağılımıdır. Üç kanalı **birlikte** (ortak, 3B histogram) kutuluyoruz: her kanal $b$ eşit aralığa bölünür, bir pikselin kutu numarası
#
# $$k = q_1 \cdot b_2 b_3 + q_2 \cdot b_3 + q_3, \qquad q_c = \left\lfloor \frac{c \cdot b_c}{c_{\max}} \right\rfloor$$
#
# olur. Kutulardaki sayılar piksel sayısına bölünerek (L1 normalizasyonu, toplam = 1) **öznitelik vektörü** elde edilir. Normalizasyon sayesinde farklı boyutlu ROI'lerin vektörleri karşılaştırılabilir.
#
# İki renk uzayında vektör çıkarıyoruz:
# - **RGB**, her kanal 4 kutu → $4^3 = 64$ boyutlu vektör
# - **HSV**, H 8 kutu (45°), S 3 kutu, V 3 kutu → 72 boyutlu vektör. Ton (H) ayrıntılı, parlaklık (V) kaba kutulandığı için ışık değişimine RGB'den daha az duyarlıdır.
#
# Kanalları ayrı ayrı (3 × 16 kutu) kutulamak da mümkündür, ama o zaman "kırmızı + mavi" ile "mor" ayırt edilemez; ortak histogram renklerin birlikte görülmesini korur.

# %%
def rgb_hsv(rgb):
    """uint8 RGB -> H [0, 360), S [0, 1], V [0, 1] (kendi dönüşümümüz)."""
    x = rgb.astype(np.float64) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(axis=-1), x.min(axis=-1)
    delta = mx - mn
    h = np.zeros_like(mx)
    m = delta > 0
    rm = m & (mx == r)
    gm = m & (mx == g) & ~rm
    bm = m & ~rm & ~gm
    h[rm] = ((g[rm] - b[rm]) / delta[rm]) % 6
    h[gm] = (b[gm] - r[gm]) / delta[gm] + 2
    h[bm] = (r[bm] - g[bm]) / delta[bm] + 4
    h *= 60.0
    s = np.where(mx > 0, delta / np.where(mx > 0, mx, 1), 0.0)
    return np.stack([h, s, mx], axis=-1)


def renk_histogrami(roi, uzay="rgb", kutular=(4, 4, 4)):
    """ROI'nin ortak (3B) renk histogramı, L1 normalize -> öznitelik vektörü."""
    if uzay == "rgb":
        c = roi.astype(np.float64) / 256.0                 # [0, 1)
    elif uzay == "hsv":
        hsv = rgb_hsv(roi)
        c = np.stack([hsv[..., 0] / 360.0, np.minimum(hsv[..., 1], 0.999999), np.minimum(hsv[..., 2], 0.999999)], -1)
    else:
        raise ValueError(uzay)
    b = np.array(kutular)
    q = np.minimum((c * b).astype(np.int64), b - 1)        # her kanalın kutu numarası
    k = (q[..., 0] * b[1] + q[..., 1]) * b[2] + q[..., 2]  # ortak kutu numarası
    h = np.bincount(k.ravel(), minlength=int(b.prod())).astype(np.float64)
    return h / h.sum()


def kutu_renkleri(uzay="rgb", kutular=(4, 4, 4)):
    """Grafikte her çubuğu kendi kutusunun merkez rengiyle boyamak için."""
    b = kutular
    renkler = []
    for i in range(b[0]):
        for j in range(b[1]):
            for k in range(b[2]):
                if uzay == "rgb":
                    renkler.append([(i + 0.5) * 256 / b[0], (j + 0.5) * 256 / b[1], (k + 0.5) * 256 / b[2]])
                else:
                    h, s, v = (i + 0.5) / b[0] * 360, (j + 0.5) / b[1], (k + 0.5) / b[2]
                    c = v * s
                    x = c * (1 - abs((h / 60) % 2 - 1))
                    m = v - c
                    r, g, bb = [(c, x, 0), (x, c, 0), (0, c, x), (0, x, c), (x, 0, c), (c, 0, x)][int(h // 60) % 6]
                    renkler.append([(r + m) * 255, (g + m) * 255, (bb + m) * 255])
    return np.array(renkler)


HSV_KUTU = (8, 3, 3)
vek_rgb = {ad: renk_histogrami(r, "rgb", (4, 4, 4)) for ad, r in roi_sag.items()}
vek_hsv = {ad: renk_histogrami(r, "hsv", HSV_KUTU) for ad, r in roi_sag.items()}

for ad in ROILER:
    v = vek_rgb[ad]
    print(f"{ad:7s} RGB vektörü: boyut {v.size}, toplam {v.sum():.3f}, dolu kutu {np.count_nonzero(v):2d}, "
          f"en yoğun kutu {np.argmax(v):2d} (%{100 * v.max():.0f})")
print("\nÖrnek — lamba ROI'sinin RGB vektörünün ilk 16 elemanı:\n", vek_rgb["lamba"][:16])

satirlar = []
for ad in ["lamba", "heykel", "poster"]:
    satirlar.append(yan_yana([
        basliklı(roi_sag[ad], ad, olcek=3),
        cubuk_grafik(vek_rgb[ad], f"{ad}: RGB 4x4x4 = 64 boyutlu vektör", kutu_renkleri("rgb", (4, 4, 4)), w=460, h=168),
        cubuk_grafik(vek_hsv[ad], f"{ad}: HSV 8x3x3 = 72 boyutlu vektör", kutu_renkleri("hsv", HSV_KUTU), w=460, h=168),
    ]))
sekil = alt_alta(satirlar)
sekil.save(os.path.join(SONUC, "gorev1_renk_histogrami.png"))
goster(os.path.join(SONUC, "gorev1_renk_histogrami.png"))

# %% [markdown]
# Grafikte her çubuk, kendi kutusunun merkez rengiyle boyandı. Turuncu lamba ROI'sinde kütle kırmızı/turuncu kutularda, beyaz heykelde açık gri–beyaz kutularda, posterde ise açık ve düşük doygunluklu kutularda toplanıyor. Vektör, ROI'nin "hangi renklerden ne oranda oluştuğunu" söylüyor; pikselin **nerede** olduğu bilgisi ise kayboluyor.

# %% [markdown]
# ## Görev 2: LBP histogramı, HoG ve diğer öznitelikler
#
# ### 2a. LBP (Yerel İkili Desen) histogramı
#
# Her piksel, 8 komşusuyla karşılaştırılır; komşu ≥ merkez ise 1, değilse 0 yazılır ve 8 bit bir kod oluşur:
#
# $$\mathrm{LBP}(x, y) = \sum_{p=0}^{7} s(g_p - g_c)\, 2^p, \qquad s(t) = \begin{cases}1 & t \ge 0\\ 0 & t < 0\end{cases}$$
#
# 256 kodun çoğu gürültüdür. Dairesel olarak en fazla 2 kez 0↔1 geçişi olan **"uniform"** kodlar (kenar, köşe, düz bölge gibi yapılar) 58 tanedir; her birine ayrı kutu, geri kalan bütün kodlara tek ortak kutu verilir → **59 boyutlu** LBP histogram vektörü (L1 normalize). Kod merkez piksele göre hesaplandığı için ROI'ye eklenen sabit parlaklık değişimi LBP'yi değiştirmez.

# %%
KOMSULAR = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]   # sol üstten saat yönünde


def gri_yap(rgb):
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114           # BT.601


def lbp_kodlari(gri):
    g = gri.astype(np.float64)
    p = np.pad(g, 1, mode="edge")
    h, w = g.shape
    kod = np.zeros((h, w), dtype=np.uint8)
    for bit, (dy, dx) in enumerate(KOMSULAR):
        komsu = p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        kod |= (komsu >= g).astype(np.uint8) << bit
    return kod


def uniform_tablosu(P=8):
    tablo = np.full(2 ** P, -1, dtype=np.int64)
    etiket = 0
    for kod in range(2 ** P):
        bitler = [(kod >> i) & 1 for i in range(P)]
        gecis = sum(bitler[i] != bitler[(i + 1) % P] for i in range(P))
        if gecis <= 2:
            tablo[kod] = etiket
            etiket += 1
    tablo[tablo < 0] = etiket            # uniform olmayan bütün kodlar -> son kutu
    return tablo


UNIFORM = uniform_tablosu()
LBP_BOYUT = UNIFORM.max() + 1


def lbp_histogrami(roi_rgb):
    kod = lbp_kodlari(gri_yap(roi_rgb))
    h = np.bincount(UNIFORM[kod].ravel(), minlength=LBP_BOYUT).astype(np.float64)
    return h / h.sum()


print("Uniform kod sayısı:", int((UNIFORM < UNIFORM.max()).sum()), "-> LBP vektör boyutu:", LBP_BOYUT)
vek_lbp = {ad: lbp_histogrami(r) for ad, r in roi_sag.items()}
for ad in ROILER:
    v = vek_lbp[ad]
    print(f"{ad:7s} LBP: en yoğun kutu {np.argmax(v):2d} (%{100 * v.max():.0f}), uniform olmayan kodların payı %{100 * v[-1]:.0f}")

lbp_tum = lbp_kodlari(gri_yap(sag))
satirlar = [yan_yana([basliklı(Image.fromarray(gri_yap(sag).astype(np.uint8)), "3. görüntü (gri)"),
                      basliklı(Image.fromarray(lbp_tum), "LBP kod resmi (0-255)")])]
for ad in ["heykel", "kutu", "poster"]:
    satirlar.append(yan_yana([basliklı(roi_sag[ad], ad, olcek=3),
                              basliklı(Image.fromarray(lbp_kodlari(gri_yap(roi_sag[ad]))), "LBP", olcek=3),
                              cubuk_grafik(vek_lbp[ad], f"{ad}: 59 boyutlu uniform LBP histogramı", w=480, h=168,
                                           x_etiketleri=[(0, "0"), (29, "29"), (58, "58")])]))
sekil = alt_alta(satirlar)
sekil.save(os.path.join(SONUC, "gorev2a_lbp.png"))
goster(os.path.join(SONUC, "gorev2a_lbp.png"))

# %% [markdown]
# LBP kod resminde düz bölgeler (heykel yüzeyi, poster zemini) gürültülü, kenarlar ve yazılar ise düzenli desenler veriyor. Her ROI'de en dolu kutu, uniform olmayan kodların ortak kutusu (58): 8 bitlik tam sayı karşılaştırmasında 1–2 gri seviyelik gürültü bile bitleri değiştirdiği için düz bölgelerde çok sayıda "düzensiz" kod çıkıyor. Bu, 3. görevde LBP'nin gürültüye neden en duyarlı öznitelik olduğunu da açıklıyor.

# %% [markdown]
# ### 2b. HoG (Yönlü Gradyan Histogramı)
#
# Adımlar (Dalal–Triggs düzeni, kendi kodumuzla):
# 1. ROI gri yapılıp **64 × 64**'e ölçeklenir (her ROI'den aynı uzunlukta vektör çıksın diye).
# 2. Gradyan: $g_x = I(x+1, y) - I(x-1, y)$, $g_y = I(x, y+1) - I(x, y-1)$; büyüklük $m = \sqrt{g_x^2 + g_y^2}$, yön $\theta = \operatorname{atan2}(g_y, g_x) \bmod 180°$ (işaretsiz).
# 3. Görüntü 8 × 8 piksellik **hücrelere** bölünür; her hücrede 9 kutulu (20°) yön histogramı tutulur. Her piksel büyüklüğüyle oy verir, oyu komşu iki kutu arasında doğrusal paylaştırılır.
# 4. 2 × 2 hücrelik **bloklar** (1 hücre adımla kayan) L2-Hys ile normalize edilir: L2 normu 1 yapılır, 0,2'den büyük değerler 0,2'ye kırpılır, tekrar normalize edilir. Bu adım yerel kontrast farklarını giderir.
# 5. Bütün blok vektörleri art arda eklenir: $7 \times 7 \text{ blok} \times 4 \text{ hücre} \times 9 \text{ yön} = $ **1764 boyutlu** HoG vektörü.

# %%
def gradyan(g):
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    return gx, gy


def hog_vektoru(roi_rgb, boyut=64, hucre=8, blok=2, yon=9):
    g = np.array(Image.fromarray(gri_yap(roi_rgb).astype(np.float32), mode="F").resize((boyut, boyut), Image.BILINEAR),
                 dtype=np.float64)
    gx, gy = gradyan(g)
    buyukluk = np.hypot(gx, gy)
    aci = np.degrees(np.arctan2(gy, gx)) % 180.0
    konum = aci / (180.0 / yon) - 0.5                  # kutu merkezleri 10°, 30°, ..., 170°
    k0 = np.floor(konum).astype(np.int64)
    w1 = konum - k0
    k0 %= yon
    k1 = (k0 + 1) % yon
    nh = boyut // hucre
    satir = (np.arange(boyut) // hucre)[:, None].repeat(boyut, 1)
    sutun = (np.arange(boyut) // hucre)[None, :].repeat(boyut, 0)
    hist = np.zeros((nh, nh, yon))
    np.add.at(hist, (satir, sutun, k0), buyukluk * (1 - w1))
    np.add.at(hist, (satir, sutun, k1), buyukluk * w1)
    eps = 1e-5
    bloklar = []
    for by in range(nh - blok + 1):
        for bx in range(nh - blok + 1):
            v = hist[by:by + blok, bx:bx + blok].ravel()
            v = v / np.sqrt(np.sum(v ** 2) + eps ** 2)
            v = np.minimum(v, 0.2)
            v = v / np.sqrt(np.sum(v ** 2) + eps ** 2)
            bloklar.append(v)
    return np.concatenate(bloklar), hist


def hog_resmi(hist, hucre_px=32):
    """Her hücrede, yön kutularını gradyana dik çizgilerle çizer (çizginin parlaklığı = oy)."""
    nh, nw, yon = hist.shape
    im = Image.new("L", (nw * hucre_px, nh * hucre_px), 0)
    d = ImageDraw.Draw(im)
    mx = hist.max() + 1e-12
    for i in range(nh):
        for j in range(nw):
            cx, cy = (j + 0.5) * hucre_px, (i + 0.5) * hucre_px
            for k in range(yon):
                aci = np.radians((k + 0.5) * 180.0 / yon + 90.0)     # kenar gradyana diktir
                dx, dy = np.cos(aci) * hucre_px * 0.45, np.sin(aci) * hucre_px * 0.45
                d.line([(cx - dx, cy - dy), (cx + dx, cy + dy)], fill=int(255 * np.sqrt(hist[i, j, k] / mx)), width=2)
    return im


vek_hog, hog_hucreleri = {}, {}
for ad, r in roi_sag.items():
    vek_hog[ad], hog_hucreleri[ad] = hog_vektoru(r)
print("HoG vektör boyutu:", vek_hog["lamba"].size)
for ad in ROILER:
    h = hog_hucreleri[ad].sum(axis=(0, 1))
    print(f"{ad:7s} HoG: baskın yön kutusu {np.argmax(h)} (~{(np.argmax(h) + 0.5) * 20:.0f}° gradyan), "
          f"baskın kutunun payı %{100 * h.max() / h.sum():.0f}")

satirlar = []
for ad in ["lamba", "heykel", "kutu"]:
    satirlar.append(yan_yana([basliklı(roi_sag[ad], ad, olcek=4),
                              basliklı(hog_resmi(hog_hucreleri[ad], 24), "HoG (8x8 hücre, 9 yön)"),
                              cubuk_grafik(vek_hog[ad], f"{ad}: 1764 boyutlu HoG vektörü", w=520, h=216)]))
sekil = alt_alta(satirlar)
sekil.save(os.path.join(SONUC, "gorev2b_hog.png"))
goster(os.path.join(SONUC, "gorev2b_hog.png"))

# %% [markdown]
# ### 2c. Diğer öznitelikler
#
# Histogram olmayan, ROI'yi birkaç sayıyla özetleyen üç öznitelik grubu ekledik (toplam **16 boyut**):
#
# | Grup | Elemanlar | Ne anlatır |
# | --- | --- | --- |
# | Renk momentleri (9) | Her RGB kanalı için ortalama, standart sapma, çarpıklık ($\sqrt[3]{E[(x-\mu)^3]}$) | Ortalama renk, renk dağılımının genişliği ve asimetrisi |
# | GLCM doku ölçüleri (5) | 16 gri seviyede, uzaklık 1, 0°/45°/90°/135° ortalaması: kontrast, homojenlik, enerji, korelasyon, entropi | Komşu piksellerin birlikte görülme istatistiği: doku kaba mı, düzgün mü, tekrarlı mı |
# | Kenar ölçüleri (2) | Ortalama gradyan büyüklüğü, kenar yoğunluğu (büyüklüğü 40'tan fazla olan piksellerin oranı) | ROI ne kadar "detaylı" |
#
# GLCM (gri seviye eş-oluşum matrisi) $P(i, j)$: $i$ seviyesindeki bir pikselin belirli yöndeki komşusunun $j$ seviyesinde olma olasılığı (simetrik). Kontrast $\sum (i-j)^2 P$, homojenlik $\sum P/(1+(i-j)^2)$, enerji $\sqrt{\sum P^2}$, korelasyon $\sum (i-\mu_i)(j-\mu_j)P / (\sigma_i \sigma_j)$, entropi $-\sum P \log_2 P$.

# %%
DIGER_ADLARI = ([f"{k}_ort" for k in "RGB"] + [f"{k}_std" for k in "RGB"] + [f"{k}_carp" for k in "RGB"]
                + ["glcm_kontrast", "glcm_homojen", "glcm_enerji", "glcm_korelasyon", "glcm_entropi"]
                + ["kenar_ort_gradyan", "kenar_yogunlugu"])


def renk_momentleri(roi):
    x = roi.reshape(-1, 3).astype(np.float64)
    ort = x.mean(0)
    std = x.std(0)
    carp = np.cbrt(((x - ort) ** 3).mean(0))
    return np.concatenate([ort, std, carp]) / 255.0


def glcm_olculeri(gri, seviye=16):
    q = np.minimum((gri.astype(np.float64) * seviye / 256.0).astype(np.int64), seviye - 1)
    i, j = np.meshgrid(np.arange(seviye), np.arange(seviye), indexing="ij")
    olculer = []
    for dy, dx in [(0, 1), (-1, 1), (-1, 0), (-1, -1)]:            # 0°, 45°, 90°, 135°
        h, w = q.shape
        a = q[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
        b = q[max(0, -dy) + dy:h - max(0, dy) + dy, max(0, -dx) + dx:w - max(0, dx) + dx]
        M = np.bincount((a * seviye + b).ravel(), minlength=seviye * seviye).reshape(seviye, seviye).astype(np.float64)
        M = M + M.T
        P = M / M.sum()
        mi, mj = (i * P).sum(), (j * P).sum()
        si, sj = np.sqrt((((i - mi) ** 2) * P).sum()), np.sqrt((((j - mj) ** 2) * P).sum())
        kontrast = ((i - j) ** 2 * P).sum()
        homojen = (P / (1.0 + (i - j) ** 2)).sum()
        enerji = np.sqrt((P ** 2).sum())
        korelasyon = ((i - mi) * (j - mj) * P).sum() / (si * sj) if si * sj > 0 else 1.0
        entropi = -(P[P > 0] * np.log2(P[P > 0])).sum()
        olculer.append([kontrast, homojen, enerji, korelasyon, entropi])
    return np.mean(olculer, axis=0)


def kenar_olculeri(gri, esik=40.0):
    gx, gy = gradyan(gri.astype(np.float64))
    m = np.hypot(gx, gy)
    return np.array([m.mean() / 255.0, (m > esik).mean()])


def diger_oznitelikler(roi):
    gri = gri_yap(roi)
    return np.concatenate([renk_momentleri(roi), glcm_olculeri(gri), kenar_olculeri(gri)])


vek_diger = {ad: diger_oznitelikler(r) for ad, r in roi_sag.items()}
print(f"{'':20s}" + "".join(f"{ad:>9s}" for ad in ROILER))
for k, ozad in enumerate(DIGER_ADLARI):
    print(f"{ozad:20s}" + "".join(f"{vek_diger[ad][k]:9.3f}" for ad in ROILER))

# %% [markdown]
# ### 2d. Birleşik öznitelik vektörü
#
# Bir ROI'nin bütün öznitelikleri tek bir vektörde art arda eklenir: HSV renk histogramı (72) + LBP (59) + HoG (1764) + diğer (16) = **1911 boyut**. Gruplar farklı ölçeklerde ve çok farklı uzunluklarda olduğu için bu vektörü doğrudan Öklid uzaklığıyla karşılaştırmak, uzun ve büyük değerli grubu (HoG) öne çıkarır. Aşağıda grupların vektöre katkısını gösteriyoruz; bu sorun 3. görevdeki ölçümüzün tasarımını belirliyor.

# %%
GRUPLAR = ["renk", "lbp", "hog", "diger"]


def oznitelikler(roi):
    """Bir ROI'nin bütün öznitelik vektörleri (gruplar ayrı)."""
    return {"renk": renk_histogrami(roi, "hsv", HSV_KUTU), "lbp": lbp_histogrami(roi),
            "hog": hog_vektoru(roi)[0], "diger": diger_oznitelikler(roi)}


def birlesik(oz):
    return np.concatenate([oz[g] for g in GRUPLAR])


oz_sag = {ad: oznitelikler(r) for ad, r in roi_sag.items()}
oz_sol = {ad: oznitelikler(r) for ad, r in roi_sol.items()}
v = birlesik(oz_sag["lamba"])
print("Birleşik vektör boyutu:", v.size, "=", " + ".join(f"{g} {oz_sag['lamba'][g].size}" for g in GRUPLAR))
print("Grupların vektörün karesel normuna katkısı (lamba ROI'si):")
for g in GRUPLAR:
    print(f"  {g:6s} %{100 * np.sum(oz_sag['lamba'][g] ** 2) / np.sum(v ** 2):5.1f}")

np.savez(os.path.join(SONUC, "roi_oznitelik_vektorleri.npz"),
         **{f"{ad}_{g}": oz_sag[ad][g] for ad in ROILER for g in GRUPLAR})
print("Vektörler kaydedildi:", os.path.join(SONUC, "roi_oznitelik_vektorleri.npz"))

# %% [markdown]
# ## Görev 3: İki öznitelik vektörü arasındaki yakınlık ölçüsü
#
# ### 3a. Bilinen uzaklık/benzerlik ölçüleri (kendi gerçeklememiz)
#
# $a, b \in \mathbb{R}^n$ iki öznitelik vektörü olsun. Histogram ölçülerinde $a$ ve $b$ L1 normalizedir ($\sum a_i = \sum b_i = 1$).
#
# | Ölçü | Tanım | Tür | Not |
# | --- | --- | --- | --- |
# | Öklid | $\lVert a-b \rVert_2 = \sqrt{\sum (a_i-b_i)^2}$ | uzaklık (küçük = yakın) | Ölçeğe ve vektör uzunluğuna duyarlı |
# | Kosinüs | $\dfrac{a \cdot b}{\lVert a \rVert \lVert b \rVert}$ | benzerlik (büyük = yakın) | Yalnızca yöne bakar, genliği yok sayar |
# | Histogram kesişimi | $\sum \min(a_i, b_i)$ | benzerlik, [0, 1] | Ortak kütle oranı |
# | Ki-kare ($\chi^2$) | $\tfrac12 \sum \dfrac{(a_i-b_i)^2}{a_i+b_i}$ | uzaklık, [0, 1] | Az dolu kutulardaki farklara daha çok ağırlık verir |
# | Bhattacharyya | $\sqrt{1 - \sum \sqrt{a_i b_i}}$ | uzaklık, [0, 1] | İki olasılık dağılımının örtüşmesi (OpenCV'deki HISTCMP_BHATTACHARYYA ile aynı biçim) |

# %%
def oklid(a, b):
    return float(np.sqrt(np.sum((a - b) ** 2)))


def kosinus(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def kesisim(a, b):
    return float(np.minimum(a, b).sum())


def ki_kare(a, b):
    s = a + b
    m = s > 0
    return float(0.5 * np.sum((a[m] - b[m]) ** 2 / s[m]))


def bhattacharyya(a, b):
    bc = np.sum(np.sqrt(a * b)) / np.sqrt(a.sum() * b.sum() + 1e-12)
    return float(np.sqrt(max(0.0, 1.0 - bc)))


# Basit sağlamalar: kendine uzaklık 0, simetri, ayrık histogramlarda en büyük değer
a, b = vek_rgb["lamba"], vek_rgb["heykel"]
print("Kendine:   Öklid", oklid(a, a), "| kosinüs", round(kosinus(a, a), 6), "| kesişim", round(kesisim(a, a), 6),
      "| χ²", ki_kare(a, a), "| Bhattacharyya", round(bhattacharyya(a, a), 6))
print("Simetri:   χ²(a,b) - χ²(b,a) =", ki_kare(a, b) - ki_kare(b, a), "| B(a,b) - B(b,a) =", bhattacharyya(a, b) - bhattacharyya(b, a))
e1, e2 = np.eye(4)[0], np.eye(4)[1]
print("Ayrık:     kesişim", kesisim(e1, e2), "| χ²", ki_kare(e1, e2), "| Bhattacharyya", bhattacharyya(e1, e2))

# %% [markdown]
# ### 3b. Bizim yakınlık ölçümüz: grup bazlı ağırlıklı benzerlik
#
# Birleşik vektörü tek bir ölçüyle karşılaştırmak iki sorun çıkarıyor: (1) gruplar farklı ölçekte ve uzunlukta (HoG 1764 eleman, diğer öznitelikler 16 eleman), (2) her grubun doğasına uygun ölçü farklı (histogramlar olasılık dağılımıdır, HoG bir yön vektörüdür, diğer öznitelikler birimleri farklı sayılardır). Bu yüzden ölçümüzü **her grup için uygun ölçünün [0, 1] aralığındaki benzerliğe çevrilip ağırlıklı ortalaması** olarak tanımladık:
#
# $$S(A, B) = \frac{\sum_{g} w_g\, s_g(A_g, B_g)}{\sum_g w_g}$$
#
# | Grup $g$ | $s_g$ | Neden |
# | --- | --- | --- |
# | Renk (HSV histogramı) | $1 - D_B(a, b)$ (Bhattacharyya) | Histogram bir olasılık dağılımıdır; Bhattacharyya örtüşmeyi ölçer ve [0, 1] aralığındadır |
# | LBP histogramı | $1 - D_B(a, b)$ | Aynı gerekçe |
# | HoG | $\cos(a, b)$ | HoG blokları zaten normalize; yön desenlerinin benzerliği önemli, genlik değil. Elemanlar ≥ 0 olduğu için sonuç [0, 1] |
# | Diğer (16 sayı) | $\exp\left(-\dfrac{1}{\sqrt{n}} \left\lVert \dfrac{a - b}{\sigma} \right\rVert_2\right)$ | Birimleri farklı olduğu için her eleman, referans görüntüdeki ROI'lerin standart sapması $\sigma$ ile ölçeklenir (z-ölçek); $\sqrt{n}$ ile bölmek eleman sayısından bağımsız yapar, üstel fonksiyon [0, 1]'e taşır |
#
# Özellikleri: $0 \le S \le 1$; $S(A, A) = 1$; simetrik ($S(A,B) = S(B,A)$); hiçbir grup yalnızca uzun ya da büyük değerli olduğu için baskın olamaz; ağırlıklar $w_g$ ile istenen öznitelik öne çıkarılabilir (varsayılan: hepsi eşit, $w_g = 1$). Uzaklık gerekirse $D = 1 - S$ kullanılır.
#
# $\sigma$ değerlerini, referans (3. görüntü) üzerinde ızgara biçiminde alınan bütün ROI'lerden hesaplıyoruz (aşağıda). Bu, eğitim kümesinden ölçek öğrenmeye karşılık gelir; test görüntüsünden (1. görüntü) bilgi kullanılmaz.

# %%
def yakinlik(A, B, sigma, agirlik=None):
    """Bizim ölçümüz: grup bazlı benzerliklerin ağırlıklı ortalaması, [0, 1]. Ayrıca grup benzerliklerini döndürür."""
    agirlik = agirlik or {g: 1.0 for g in GRUPLAR}
    s = {"renk": 1.0 - bhattacharyya(A["renk"], B["renk"]),
         "lbp": 1.0 - bhattacharyya(A["lbp"], B["lbp"]),
         "hog": max(0.0, kosinus(A["hog"], B["hog"])),
         "diger": float(np.exp(-np.linalg.norm((A["diger"] - B["diger"]) / sigma) / np.sqrt(sigma.size)))}
    toplam = sum(agirlik[g] * s[g] for g in GRUPLAR) / sum(agirlik[g] for g in GRUPLAR)
    return toplam, s


# Izgara ROI'leri: 3. görüntüde 40 piksel adımla, karşılığı 1. görüntünün içinde kalan ve gerçek farkı bilinen bütün ROI'ler
IZGARA_ADIM = 40
izgara = []
for y in range(0, sag.shape[0] - ROI_BOYUTU + 1, IZGARA_ADIM):
    for x in range(0, sag.shape[1] - ROI_BOYUTU + 1, IZGARA_ADIM):
        bolge = fark_px[y:y + ROI_BOYUTU, x:x + ROI_BOYUTU]
        if (bolge > 0).mean() < 0.9:
            continue
        d = karsilik_kaydirma(x, y)
        if x + d + ROI_BOYUTU <= sol.shape[1]:
            izgara.append((x, y, d))
print("Izgara ROI sayısı:", len(izgara))

t0 = time.perf_counter()
oz_izgara_sag = [oznitelikler(roi_kes(sag, x, y)) for x, y, d in izgara]
oz_izgara_sol = [oznitelikler(roi_kes(sol, x + d, y)) for x, y, d in izgara]
print(f"{2 * len(izgara)} ROI'nin bütün öznitelikleri {time.perf_counter() - t0:.2f} s'de çıkarıldı")

SIGMA = np.std(np.array([o["diger"] for o in oz_izgara_sag]), axis=0) + 1e-6
print("σ (diğer öznitelikler, referans ızgaradan):\n", SIGMA)

A, B = oz_sag["lamba"], oz_sol["lamba"]
print("\nSağlama: S(A, A) =", round(yakinlik(A, A, SIGMA)[0], 6),
      "| S(A, B) - S(B, A) =", yakinlik(A, B, SIGMA)[0] - yakinlik(B, A, SIGMA)[0])
toplam, gruplar = yakinlik(A, B, SIGMA)
print("Lamba (3. görüntü) ile lamba (1. görüntü):", round(toplam, 4), {g: round(v, 4) for g, v in gruplar.items()})
toplam, gruplar = yakinlik(A, oz_sol["heykel"], SIGMA)
print("Lamba (3. görüntü) ile heykel (1. görüntü):", round(toplam, 4), {g: round(v, 4) for g, v in gruplar.items()})

# %% [markdown]
# ### 3c. Ölçülerin sınanması: doğru eşi bulabiliyor mu?
#
# Her 3. görüntü ROI'si için, 1. görüntüdeki **bütün** aday ROI'lerle yakınlık hesaplanır ve en yakın aday seçilir. Seçilen aday gerçek karşılığıysa (fark haritasından biliyoruz) eşleşme doğrudur. Önce yedi adlandırılmış ROI'nin benzerlik matrisi, sonra ızgaradaki bütün ROI'ler için doğruluk.

# %%
ADLAR = list(ROILER)
M = np.array([[yakinlik(oz_sag[a], oz_sol[b], SIGMA)[0] for b in ADLAR] for a in ADLAR])
sekil = isi_tablosu(M, [f"{a} (3.)" for a in ADLAR], [f"{b} (1.)" for b in ADLAR],
                    "Bizim ölçüm S: 3. görüntü ROI'leri (satır) - 1. görüntü ROI'leri (sütun); kırmızı = satırın en yakını")
sekil.save(os.path.join(SONUC, "gorev3_benzerlik_matrisi.png"))
goster(os.path.join(SONUC, "gorev3_benzerlik_matrisi.png"))
print("Köşegende en yakını bulunan ROI sayısı:", int(np.sum(np.argmax(M, axis=1) == np.arange(len(ADLAR)))), "/", len(ADLAR))


# %%
def esles_dogrulugu(oz_a, oz_b, olcu):
    """olcu(A, B) -> (deger, buyuk_iyi). Her A için en iyi B gerçek karşılığı mı? Doğruluk ve ortalama sıra döndürür."""
    n = len(oz_a)
    D = np.zeros((n, n))
    buyuk_iyi = True
    for i in range(n):
        for j in range(n):
            D[i, j], buyuk_iyi = olcu(oz_a[i], oz_b[j])
    if not buyuk_iyi:
        D = -D
    dogru = np.argmax(D, axis=1) == np.arange(n)
    sira = np.array([(D[i] > D[i, i]).sum() for i in range(n)])   # gerçek eşten daha yakın bulunan aday sayısı
    return dogru.mean(), sira.mean()


OLCULER = {
    # ad: (fonksiyon, büyük değer yakın mı)
    "Öklid":         (oklid, False),
    "Kosinüs":       (kosinus, True),
    "Kesişim":       (kesisim, True),
    "Ki-kare":       (ki_kare, False),
    "Bhattacharyya": (bhattacharyya, False),
}
VEKTORLER = {
    "renk RGB": lambda o, r: o["renk_rgb"],
    "renk HSV": lambda o, r: o["renk"],
    "LBP":      lambda o, r: o["lbp"],
    "HoG":      lambda o, r: o["hog"],
    "diğer":    lambda o, r: o["diger"],
    "birleşik": lambda o, r: birlesik(o),
}
HISTOGRAM_OLANLAR = {"renk RGB", "renk HSV", "LBP"}

for o, (x, y, d) in zip(oz_izgara_sag, izgara):
    o["renk_rgb"] = renk_histogrami(roi_kes(sag, x, y), "rgb", (4, 4, 4))
for o, (x, y, d) in zip(oz_izgara_sol, izgara):
    o["renk_rgb"] = renk_histogrami(roi_kes(sol, x + d, y), "rgb", (4, 4, 4))

sonuclar = {}
print(f"Doğru eşleşme oranı, {len(izgara)} ROI (her biri {len(izgara)} aday arasından); parantezde gerçek eşten daha yakın bulunan ortalama aday sayısı")
print(f"{'vektör':10s}" + "".join(f"{o:>17s}" for o in OLCULER))
for vad, al in VEKTORLER.items():
    satir = f"{vad:10s}"
    for oad, (f, buyuk) in OLCULER.items():
        if oad in ("Kesişim", "Ki-kare", "Bhattacharyya") and vad not in HISTOGRAM_OLANLAR:
            satir += f"{'-':>17s}"
            continue
        va = [al(o, None) for o in oz_izgara_sag]
        vb = [al(o, None) for o in oz_izgara_sol]
        dog, sira = esles_dogrulugu(va, vb, lambda p, q, f=f, buyuk=buyuk: (f(p, q), buyuk))
        sonuclar[f"{vad} / {oad}"] = {"dogruluk": round(float(dog), 4), "ort_sira": round(float(sira), 3)}
        satir += f"{100 * dog:10.1f}% ({sira:4.2f})"
    print(satir)
dog, sira = esles_dogrulugu(oz_izgara_sag, oz_izgara_sol, lambda p, q: (yakinlik(p, q, SIGMA)[0], True))
sonuclar["bizim ölçü S"] = {"dogruluk": round(float(dog), 4), "ort_sira": round(float(sira), 3)}
print(f"\nBizim ölçümüz S (4 grup, eşit ağırlık): {100 * dog:.1f}% ({sira:.2f})")

# %% [markdown]
# ### 3d. Dayanıklılık: 1. görüntü bozulduğunda
#
# Aynı eşleştirmeyi, 1. görüntüye bozulmalar uygulayarak tekrarlıyoruz: parlaklık artışı (× 1,3), parlaklık azalması (× 0,7), Gauss gürültüsü (σ = 15), ikisi birlikte ve ROI'nin 90° döndürülmesi. Her grubun kendi ölçüsüyle (bizim ölçümüzdeki $s_g$), eşit ağırlıklı $S$ ile ve ağırlıkların etkisini göstermek için HoG ağırlığı 3 olan $S$ ile doğruluk:

# %%
rng = np.random.default_rng(13)
gurultu = rng.normal(0, 15, sol.shape)
BOZULMALAR = {
    "yok":                     lambda im: im,
    "parlaklık × 1,3":         lambda im: np.clip(im.astype(np.float64) * 1.3, 0, 255).astype(np.uint8),
    "parlaklık × 0,7":         lambda im: np.clip(im.astype(np.float64) * 0.7, 0, 255).astype(np.uint8),
    "gürültü σ = 15":          lambda im: np.clip(im + gurultu, 0, 255).astype(np.uint8),
    "× 0,7 + gürültü":         lambda im: np.clip(im.astype(np.float64) * 0.7 + gurultu, 0, 255).astype(np.uint8),
}


def grup_olcusu(g):
    return lambda p, q: (yakinlik(p, q, SIGMA)[1][g], True)


dayaniklilik = {}
basliklar = ["renk", "lbp", "hog", "diger", "S", "S_hog3"]
AGIRLIK_HOG3 = {"renk": 1.0, "lbp": 1.0, "hog": 3.0, "diger": 1.0}
print(f"{'bozulma':22s}" + "".join(f"{b:>9s}" for b in basliklar))
for bad, bozan in list(BOZULMALAR.items()) + [("ROI 90° döndürülmüş", None)]:
    if bozan is None:
        oz_boz = [oznitelikler(np.rot90(roi_kes(sol, x + d, y))) for x, y, d in izgara]
    else:
        sol_b = bozan(sol)
        oz_boz = [oznitelikler(roi_kes(sol_b, x + d, y)) for x, y, d in izgara]
    satir, kayit = f"{bad:22s}", {}
    for g in GRUPLAR:
        dog, _ = esles_dogrulugu(oz_izgara_sag, oz_boz, grup_olcusu(g))
        kayit[g] = round(float(dog), 4)
        satir += f"{100 * dog:8.1f}%"
    dog, _ = esles_dogrulugu(oz_izgara_sag, oz_boz, lambda p, q: (yakinlik(p, q, SIGMA)[0], True))
    kayit["S"] = round(float(dog), 4)
    satir += f"{100 * dog:8.1f}%"
    dog, _ = esles_dogrulugu(oz_izgara_sag, oz_boz, lambda p, q: (yakinlik(p, q, SIGMA, AGIRLIK_HOG3)[0], True))
    kayit["S_hog3"] = round(float(dog), 4)
    satir += f"{100 * dog:8.1f}%"
    dayaniklilik[bad] = kayit
    print(satir)

with open(os.path.join(SONUC, "eslesme_sonuclari.json"), "w", encoding="utf-8") as f:
    json.dump({"izgara_roi_sayisi": len(izgara), "olculer": sonuclar, "dayaniklilik": dayaniklilik},
              f, ensure_ascii=False, indent=2)
print("\nSonuçlar kaydedildi:", os.path.join(SONUC, "eslesme_sonuclari.json"))

# %%
# Dayanıklılık tablosunu şekil olarak da kaydet
D = np.array([[dayaniklilik[b][g] for g in basliklar] for b in dayaniklilik])
sekil = isi_tablosu(D, list(dayaniklilik), ["renk", "LBP", "HoG", "diğer", "S eşit", "S HoG×3"],
                    "Doğru eşleşme oranı: bozulma (satır) - öznitelik grubu (sütun)", hucre=(84, 26))
sekil.save(os.path.join(SONUC, "gorev3_dayaniklilik.png"))
goster(os.path.join(SONUC, "gorev3_dayaniklilik.png"))

# %% [markdown]
# ## Sonuç ve yorum
#
# **Öznitelik vektörleri (Görev 1–2).** Bir ROI'den dört grup vektör çıkardık: renk histogramı (RGB 64 / HSV 72 boyut), uniform LBP histogramı (59), HoG (1764) ve renk momentleri + GLCM + kenar ölçülerinden oluşan 16 boyutlu "diğer" vektör. Hepsi kendi NumPy kodumuzla hesaplandı.
#
# **Hangi öznitelik ne yakalıyor (Görev 3 sonuçları).**
# - Bozulma yokken yedi adlandırılmış ROI'nin yedisi de, 40 ızgara ROI'sinde ise bütün öznitelik–ölçü çiftleri %75–100 doğrulukla doğru eşini buldu. HSV renk histogramı RGB'den iyi çıktı (%95–100'e karşı %87,5–95), çünkü iki kamera arasındaki küçük parlaklık farkı HSV'de yalnızca V kanalını etkiliyor.
# - Parlaklık değişimi en çok renk histogramını (%70–80) ve doğrudan ortalama parlaklığı içeren "diğer" vektörü (%27,5–35) bozdu. LBP parlaklığın 0,7 ile çarpılmasından hiç etkilenmedi (%97,5), çünkü yalnızca komşu–merkez sırasına bakıyor; 1,3 ile çarpmada ise doymuş (255'e kırpılan) pikseller deseni değiştirdi (%85).
# - Gürültü LBP'yi en çok bozdu (%25): kod tek tek piksellerin karşılaştırmasından oluşuyor. HoG en dayanıklı öznitelik oldu (%90–100), çünkü gradyanları 8 × 8 hücrelerde toplayıp bloklarda normalize ediyor.
# - 90° döndürmede tablo tersine döndü: HoG (%2,5) ve LBP (%0) yön bilgisi taşıdığı için çöktü, renk histogramı (%95) ve "diğer" vektör (%82,5) döndürmeden etkilenmedi.
#
# **Yakınlık ölçümüz.** Hiçbir öznitelik grubu her koşulda en iyi değil; bu yüzden grupları kendi uygun ölçüleriyle karşılaştırıp ağırlıklı ortalama alan $S$ ölçüsünü tanımladık. Birleşik vektörü tek bir Öklid uzaklığıyla karşılaştırmak ise HoG'u otomatik olarak baskın yapıyor (lamba ROI'sinde karesel normun %79'u HoG'dan geliyor) ve ağırlığı seçme imkânını ortadan kaldırıyor. Eşit ağırlıklı $S$ her koşulda dengeli sonuç verdi (döndürmede %85, tek başına HoG'un %2,5'ine karşı). HoG'a 3 kat ağırlık verildiğinde parlaklık ve gürültüde tek başına HoG'dan da iyi oldu (gürültüde %100'e karşı %95, parlaklık azalması + gürültüde %95'e karşı %90), döndürmede ise %75'e düştü. Yani ağırlıklar uygulamaya göre seçilmeli: döndürme beklenen bir uygulamada renk ve "diğer" grubunun, ışığın değiştiği bir uygulamada HoG'un ağırlığı artırılmalı.
#
# **Sınırlar.** Sonuçlar tek bir stereo çiftinden ve 48 × 48 piksellik ROI'lerden geliyor; "diğer" vektörün ölçekleri ($\sigma$) aynı sahneden hesaplandı. LBP'yi döndürmeye dayanıklı yapmak için dönmeden bağımsız uniform (riu2, 10 kutu) biçimi kullanılabilir.

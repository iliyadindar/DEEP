# %% [markdown]
# # Hafta 5 · Görev 4 (Renk Uzayları) — Madde 1: OpenCV ile renk kanalı histogramları
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# | Değerlendirme maddesi | Bu dosyadaki bölüm |
# | --- | --- |
# | Madde 1 — renkli görüntüyü okuma (BGR), doğru gösterme (RGB) | §1 |
# | Madde 1 — `cv2.calcHist` ile 256 kutulu B, G, R histogramları | §2 |
# | Madde 1 — her kanalı kendi renginde, eksen etiketli, ayrı ayrı ve üst üste çizme | §3 |
# | Madde 1 — kanal dağılımlarının sayısal yorumu (ortalama, medyan, std, tepe, baskın kanal) | §4, §5 (Yorum) |
#
# Aynı kod, notebook okunamazsa diye, **`01_histogram_opencv.py`** dosyasında da birebir bulunur (`python 01_histogram_opencv.py` ile çalışır).
#
# **Ne isteniyor?** Renkli bir görüntü okunacak ve gösterilecek; görüntü griye çevrilmeden mavi (B), yeşil (G) ve kırmızı (R) kanallarının 0–255 değer histogramları `cv2.calcHist` ile ayrı ayrı hesaplanacak, ayrı ayrı ve aynı eksende üst üste çizilecek ve dağılımlar yorumlanacak.

# %%
# Ortak kurulum: Jupyter dışında (python ile çalıştırınca) pencere açılmaması için Agg arka ucu kullanılır.
import sys
import time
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


# Hafta klasörü: .py olarak çalışırken dosyanın klasörü, notebook'ta çalışma klasörü.
try:
    HAFTA = Path(__file__).resolve().parent
except NameError:
    HAFTA = Path.cwd()
SONUC = HAFTA / "results"
SONUC.mkdir(exist_ok=True)

# Girdi: Hafta 4 klasöründeki rocket.jpg (repo kökünden de week5/ içinden de aynı dosyayı bulur).
YEDEK_URL = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/rocket.jpg"


def goruntu_yolu():
    adaylar = [HAFTA.parent / "week4" / "assets" / "rocket.jpg",
               Path("../week4/assets/rocket.jpg"), Path("week4/assets/rocket.jpg")]
    for p in adaylar:
        if p.exists():
            return p
    # Repo dışında (ör. Colab) açıldıysa aynı kamu malı görüntü indirilir.
    import urllib.request
    hedef = Path("/tmp/rocket.jpg")
    urllib.request.urlretrieve(YEDEK_URL, hedef)
    return hedef


print("OpenCV", cv2.__version__, "| NumPy", np.__version__)

# %% [markdown]
# ## §1 Görüntüyü okuma ve doğru renklerle gösterme
#
# `cv2.imread` renkli görüntüyü **BGR** sırasıyla döndürür: `img[..., 0]` mavi, `img[..., 1]` yeşil, `img[..., 2]` kırmızı kanaldır. Matplotlib ise diziyi **RGB** kabul eder. Bu yüzden göstermeden önce `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` uygulanır. Aşağıda farkı görmek için BGR dizisi bilerek bir kez de dönüştürülmeden çizilmiştir (mavi gökyüzü turuncu-kahverengi görünür).

# %%
yol = goruntu_yolu()
img = cv2.imread(str(yol), cv2.IMREAD_COLOR)          # BGR, uint8
assert img is not None, f"Görüntü okunamadı: {yol}"
H, W, C = img.shape
print(f"Dosya: {yol.name} | boyut: {W}x{H} | kanal: {C} | tip: {img.dtype} | piksel sayısı: {H*W:,}")
print("Sol üst pikselin BGR değeri:", img[0, 0].tolist(), "-> RGB:", img[0, 0, ::-1].tolist())

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].imshow(img)              # yanlış: BGR dizisi RGB sanılıyor
ax[0].set_title("Yanlış: BGR dizisi doğrudan matplotlib'e verildi")
ax[1].imshow(img_rgb)          # doğru
ax[1].set_title("Doğru: cv2.COLOR_BGR2RGB sonrası")
for a in ax:
    a.set_xlabel("x (sütun)")
    a.set_ylabel("y (satır)")
fig.suptitle("Madde 1 — Girdi görüntüsü (rocket.jpg)")
fig.tight_layout()
fig.savefig(SONUC / "m1_girdi_bgr_rgb.png", dpi=110)
goster()

# %% [markdown]
# ## §2 `cv2.calcHist` ile kanal histogramları
#
# `cv2.calcHist([img], [i], None, [256], [0, 256])` çağrısında `[i]` kanal indeksidir (0 = B, 1 = G, 2 = R). 256 kutu ve `[0, 256)` aralığı her kutunun tam bir piksel değerine karşılık gelmesini sağlar. Sonuç `(256, 1)` boyutlu `float32` dizidir; her kanalın toplamı piksel sayısına eşit olmalıdır.

# %%
KANALLAR = ["B", "G", "R"]
RENKLER = ["tab:blue", "tab:green", "tab:red"]
ADLAR = ["Mavi (B)", "Yeşil (G)", "Kırmızı (R)"]

hist = {}
for i, k in enumerate(KANALLAR):
    h = cv2.calcHist([img], [i], None, [256], [0, 256])   # (256,1) float32
    hist[k] = h.ravel()
    print(f"{k}: şekil={h.shape}, tip={h.dtype}, toplam={int(h.sum()):,} (beklenen {H*W:,})")
    assert int(h.sum()) == H * W

# Sağlama: histogram, kanalın np.bincount ile sayımına birebir eşit mi?
for i, k in enumerate(KANALLAR):
    fark = np.abs(hist[k] - np.bincount(img[..., i].ravel(), minlength=256)).max()
    print(f"{k}: cv2.calcHist ile np.bincount arasındaki en büyük kutu farkı = {fark:.0f}")
np.save(SONUC / "m1_histogramlar_opencv.npy", np.stack([hist[k] for k in KANALLAR]))

# %% [markdown]
# ## §3 Histogramları çizme: ayrı ayrı ve üst üste
#
# Her kanal kendi renginde çizilir. Yatay eksen piksel değeri (0–255), dikey eksen o değere sahip piksel sayısıdır. Doğrusal ölçekte büyük tepeler küçük ayrıntıları bastırdığı için üst üste çizimin bir de logaritmik eksenli hali verilmiştir.

# %%
x = np.arange(256)
fig, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for i, k in enumerate(KANALLAR):
    ax[i].bar(x, hist[k], width=1.0, color=RENKLER[i])
    ax[i].set_title(f"{ADLAR[i]} kanalı histogramı")
    ax[i].set_xlabel("Piksel değeri (0–255)")
    ax[i].set_xlim(0, 255)
    ax[i].grid(alpha=0.3)
ax[0].set_ylabel("Piksel sayısı")
fig.suptitle("Madde 1 — cv2.calcHist, 256 kutu, kanallar ayrı ayrı")
fig.tight_layout()
fig.savefig(SONUC / "m1_histogram_ayri.png", dpi=110)
goster()

fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
for i, k in enumerate(KANALLAR):
    for a in ax:
        a.plot(x, hist[k], color=RENKLER[i], label=ADLAR[i], lw=1.5)
        a.fill_between(x, hist[k], color=RENKLER[i], alpha=0.15)
ax[1].set_yscale("log")
ax[0].set_title("Üst üste (doğrusal eksen)")
ax[1].set_title("Üst üste (logaritmik eksen)")
for a in ax:
    a.set_xlabel("Piksel değeri (0–255)")
    a.set_ylabel("Piksel sayısı")
    a.set_xlim(0, 255)
    a.grid(alpha=0.3)
    a.legend()
fig.suptitle("Madde 1 — B, G, R histogramları aynı eksende")
fig.tight_layout()
fig.savefig(SONUC / "m1_histogram_ust_uste.png", dpi=110)
goster()

# %% [markdown]
# ## §4 Dağılımların sayısal analizi
#
# Yorumu sayılara dayandırmak için her kanal için ortalama, medyan, standart sapma, en sık değer (tepe), yumuşatılmış histogramdaki belirgin tepeler, karanlık/orta/parlak piksel oranları ve 255'te doymuş piksel oranı hesaplanır. Ayrıca her pikselde **hangi kanalın en büyük olduğu** (baskın kanal) sayılır ve görüntünün üst (gökyüzü), orta ve alt (ufuk, ışıklar) şeritlerinde kanal ortalamaları karşılaştırılır.

# %%
def tepeler(h, pencere=7, en_az_oran=0.002, n=3):
    """Hareketli ortalamayla yumuşatılmış histogramın yerel maksimumlarını büyükten küçüğe döndürür."""
    hs = np.convolve(h, np.ones(pencere) / pencere, mode="same")
    aday = [v for v in range(1, 255) if hs[v] >= hs[v - 1] and hs[v] > hs[v + 1]
            and hs[v] >= en_az_oran * h.sum()]
    aday.sort(key=lambda v: -hs[v])
    secilen = []
    for v in aday:                       # birbirine çok yakın tepeleri tek say
        if all(abs(v - s) > 15 for s in secilen):
            secilen.append(v)
    return secilen[:n]


N = H * W
satirlar = []
print(f"{'Kanal':<6}{'ort.':>8}{'medyan':>8}{'std':>8}{'min':>5}{'max':>5}{'tepe':>6}"
      f"{'<64 %':>8}{'64-191 %':>10}{'>=192 %':>9}{'=255 %':>8}  belirgin tepeler")
for i, k in enumerate(KANALLAR):
    ch = img[..., i]
    h = hist[k]
    ist = dict(kanal=k, ort=ch.mean(), medyan=float(np.median(ch)), std=ch.std(), mn=int(ch.min()),
               mx=int(ch.max()), tepe=int(h.argmax()), karanlik=100 * h[:64].sum() / N,
               orta=100 * h[64:192].sum() / N, parlak=100 * h[192:].sum() / N,
               doymus=100 * h[255] / N, tepeler=tepeler(h))
    satirlar.append(ist)
    print(f"{k:<6}{ist['ort']:8.2f}{ist['medyan']:8.0f}{ist['std']:8.2f}{ist['mn']:5d}{ist['mx']:5d}"
          f"{ist['tepe']:6d}{ist['karanlik']:8.2f}{ist['orta']:10.2f}{ist['parlak']:9.2f}"
          f"{ist['doymus']:8.3f}  {ist['tepeler']}")

# Baskın kanal: her pikselde en büyük değer hangi kanalda?
b, g, r = [img[..., i].astype(np.int16) for i in range(3)]
baskin = np.argmax(img, axis=2)
esit = (b == g) & (g == r)
print("\nPiksel başına baskın kanal (eşitlikte ilk indeks sayılır):")
for i, k in enumerate(KANALLAR):
    print(f"  {k} en büyük: %{100 * np.mean(baskin == i):.2f}")
print(f"  Üç kanal eşit (gri piksel): %{100 * esit.mean():.2f}")
print(f"  B > R olan piksel oranı: %{100 * np.mean(b > r):.2f} | R > B olan: %{100 * np.mean(r > b):.2f}")
print(f"  Ortalama B − R farkı: {np.mean(b - r):.2f}")

# Şeritlere göre kanal ortalamaları
print("\nYatay şeritlerde kanal ortalamaları (B, G, R):")
seritler = {"üst 1/3 (gökyüzü)": img[: H // 3], "orta 1/3": img[H // 3: 2 * H // 3],
            "alt 1/3 (ufuk + ışıklar)": img[2 * H // 3:]}
for ad, s in seritler.items():
    m = s.reshape(-1, 3).mean(0)
    print(f"  {ad:<26} B={m[0]:6.1f}  G={m[1]:6.1f}  R={m[2]:6.1f}")

# Kırmızının baskın olduğu pikseller nerede?
rb = r > b
print(f"\nR > B olan piksellerin %{100 * rb[2 * H // 3:].sum() / rb.sum():.1f}'i alt 1/3 şeritte")
satir_b, satir_r = img[..., 0].mean(axis=1), img[..., 2].mean(axis=1)
kesisim = int(np.argmax(satir_r > satir_b))
print(f"Satır ortalamasında R'nin B'yi ilk geçtiği satır: y = {kesisim} (görüntü yüksekliği {H})")
print(f"Satır ortalaması B: en üst satır {satir_b[0]:.1f}, en yüksek {satir_b.max():.1f} (y = {int(satir_b.argmax())})")

# Parlak (doymuş) pikseller: ışıklar ve roket gövdesi
parlak = (img.max(axis=2) >= 250)
print(f"\nEn az bir kanalı >= 250 olan piksel: %{100 * parlak.mean():.2f}; "
      f"bu piksellerde ortalama (B, G, R) = {np.round(img[parlak].mean(0), 1).tolist()}")

# Baskın kanal haritası
renk_harita = np.array([[255, 80, 40], [40, 170, 40], [40, 40, 230]], np.uint8)  # BGR renkler
harita = renk_harita[baskin]
harita[esit] = (128, 128, 128)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
ax[0].imshow(img_rgb)
ax[0].set_title("Orijinal (RGB)")
ax[1].imshow(cv2.cvtColor(harita, cv2.COLOR_BGR2RGB))
ax[1].set_title("Baskın kanal haritası (mavi=B, yeşil=G, kırmızı=R, gri=eşit)")
for a in ax:
    a.set_xlabel("x (sütun)")
    a.set_ylabel("y (satır)")
fig.tight_layout()
fig.savefig(SONUC / "m1_baskin_kanal.png", dpi=110)
goster()

# Satır bazında kanal ortalaması: gökyüzündeki dikey renk geçişini gösterir
fig, ax = plt.subplots(figsize=(10, 3.8))
for i, k in enumerate(KANALLAR):
    ax.plot(img[..., i].mean(axis=1), color=RENKLER[i], label=ADLAR[i])
ax.set_xlabel("Satır (y): 0 = görüntünün üstü")
ax.set_ylabel("Satırın ortalama değeri")
ax.set_title("Satır bazında kanal ortalamaları")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(SONUC / "m1_satir_ortalamalari.png", dpi=110)
goster()

# %% [markdown]
# ## §5 Yorum
#
# **Görüntü:** alacakaranlıkta fırlatma rampasındaki bir roket — koyu mavi gökyüzü, beyaz roket gövdesi, çelik kuleler ve ufukta turuncu-sarı projektörler. Sayılar bu sahneyi açıkça anlatıyor (tüm değerler yukarıdaki çıktıdan):
#
# 1. **Mavi kanal baskın.** Ortalamalar B = 82,27 > G = 61,29 > R = 52,27; medyanlar 80 > 55 > 43. Piksellerin **%85,82'sinde en büyük değer B kanalında**, ortalama B − R farkı +30,0. Bunun nedeni görüntünün büyük kısmını kaplayan alacakaranlık gökyüzüdür (baskın kanal haritasında düz mavi alan).
# 2. **Kanallar karanlık bölgede toplanmış.** R değerlerinin %75,71'i, G'nin %63,06'sı 64'ün altında; B'nin ise yalnızca %25,38'i. Histogram tepeleri buna uygun sırada: R'nin en sık değeri 31, G'ninki 52, B'ninki 77. Yani gökyüzü pikselleri "koyu ama mavimsi"dir; üç kanal aynı yerde değil, B sağa kaymıştır.
# 3. **B histogramının geniş ve çok tepeli olması gökyüzündeki dikey geçişten gelir.** Satır ortalaması grafiğinde B en üst satırda 50,9'dan y = 292 civarında 102,8'e yükselir; üst 1/3 şeritte B = 69,6, orta 1/3'te 93,0. Gökyüzü tek bir renk değil, yukarıdan aşağı aydınlanan bir degrade olduğu için B dağılımı 40–135 arasına yayılır (belirgin tepeler 77, 120 ve 49) ve yaklaşık 135'te keskin biçimde biter: gökyüzünün en parlak mavisi budur, 135'in üstündeki B değerleri yalnızca roket, kuleler ve ışıklara aittir.
# 4. **Kırmızı kanal ufukta ve metal yapılarda öne çıkar.** R > B olan piksellerin %67,9'u alt 1/3 şerittedir; satır ortalamasında R, B'yi ilk kez y = 371'de geçer. Alt şeritte üç kanal birbirine yaklaşır (B = 84,2, G = 76,7, R = 77,2). Kuleler ve roket gövdesi sodyum/halojen projektörlerin sıcak ışığıyla aydınlandığından bu yapılarda R baskındır (haritada kırmızı).
# 5. **Uzun parlak kuyruk ve doyma ışıklardan gelir.** 192 ve üzeri değerler R'de %1,81, G'de %0,89, B'de yalnızca %0,24; 255'te doymuş piksel oranı R'de %0,101, B'de %0,039. Logaritmik grafikte R eğrisinin 180–200 arasında küçük bir tepe yapması projektörlerin turuncu halesidir. En az bir kanalı ≥ 250 olan piksellerin (%0,31) ortalama rengi (B, G, R) = (172,8; 234,5; 252,4), yani sarı-turuncu: lambaların kendisi.
# 6. **Yeşil kanal arada kalır.** G hiçbir bölgede belirgin baskın değildir (%1,04); dağılımı R'ninkine benzer ama sağa kaymıştır (en sık değer 52'ye karşı 31, medyan 55'e karşı 43). Bu, gökyüzünün saf mavi değil camgöbeğine (B + G) hafif yaklaşan bir mavi olduğunu gösterir.
#
# **Sonuç:** Üç histogram birlikte okunduğunda sahne "düşük pozlanmış, mavi tonlu, küçük ama çok parlak sıcak ışık kaynakları olan" bir gece/alacakaranlık fotoğrafı olarak tanınır. Standart sapmaların (B 30,07, G 30,31, R 36,44) birbirine yakın olması kontrastın kanallarda benzer olduğunu, R'nin biraz daha geniş olması ise karanlık gökyüzü (R ≈ 20–40) ile parlak ışıklar (R ≈ 255) arasındaki daha büyük farkı yansıtır. `cv2.calcHist` sonuçları `np.bincount` sayımıyla kutu kutu aynıdır (en büyük fark 0) ve her kanalın toplamı 273.280 piksele eşittir.

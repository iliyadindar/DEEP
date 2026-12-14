# %% [markdown]
# # Hafta 5 · Görev 4 (Renk Uzayları) — Madde 5: X-ray görüntülerini gri → operatör paleti ile yeniden renklendirme
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# | Değerlendirme maddesi | Bu dosyadaki bölüm |
# | --- | --- |
# | Madde 5 — HUMS X-ray veri seti (`ThreatsRGB`), 5 görüntü (Colab'da `kagglehub` ile; burada etiketli sentetik yedek) | §1 |
# | Madde 5 — griye çevirme (Madde 3'teki BT.601 sabit noktalı fonksiyon, OpenCV ile fark 0) | §2 |
# | Madde 5 — operatör odaklı palet (çift enerji tarzı: opak / metal / karışık / organik / boş), LUT ve gerekçesi | §3, §4 |
# | Madde 5 — renklendirme, orijinalle görsel ve sayısal karşılaştırma (sınıf uyumu, ΔE) | §5, §6 |
# | Madde 5 — yorum | §7 |
#
# Aynı kod **`05_xray_pseudocolor.py`** dosyasında da birebir bulunur.
#
# **Ne isteniyor?** HUMS X-ray veri setinin `ThreatsRGB` klasöründen 5 görüntü seçilecek, griye çevrilecek, güvenlik operatörlerinin işine yarayacak bir palet ile yeniden renklendirilecek; palet seçimi gerekçelendirilecek, sonuç orijinallerle karşılaştırılıp yorumlanacak.
#
# > **Önemli — veri kaynağı:** Bu notebook'un kaydedilmiş çıktıları, kaggle.com'a erişimi olmayan bir ortamda üretildi. Bu yüzden aşağıdaki çıktılar **SENTETİK YEDEK** görüntülerden gelmektedir (çift enerjili tarayıcı benzeri, programla üretilmiş bavul görüntüleri; her şekil başlığında açıkça yazılır). Gerçek veri setiyle sonuç almak için notebook **Google Colab'da** çalıştırılmalıdır: ilk hücre `kagglehub` ile `orvile/hums-x-ray-dataset` veri setini indirir ve `ThreatsRGB` klasörünü kullanır; kodun geri kalanı değişmeden gerçek görüntülerle çalışır.

# %%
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

# %% [markdown]
# ## §1 Veri: HUMS X-ray (`ThreatsRGB`) veya etiketli sentetik yedek
#
# 1. Önce `kagglehub.dataset_download("orvile/hums-x-ray-dataset")` denenir (Colab'da `pip install kagglehub` gerekirse ilk satırdaki yorum kaldırılır). Veri seti klasörü içinde adı `ThreatsRGB` olan klasör aranır (görev metninde "ThreadsRGB" diye geçebilir; gerçek ad `ThreatsRGB`). Ayrıca `HUMS_DIR` ortam değişkeni veya yerel bir `ThreatsRGB` klasörü de kabul edilir.
# 2. Dosyalar adlarına göre sıralanır ve listeden **eşit aralıklı 5 görüntü** seçilir (tekrarlanabilir seçim). Kalan görüntülerin bir kısmı (en fazla 60) yalnızca paletin eşiklerini **kalibre etmek** için kullanılır; gösterilen 5 görüntü kalibrasyonda kullanılmaz.
# 3. İndirme mümkün değilse (bu çalıştırmada olduğu gibi), notebook durmaz: **sentetik yedek** üretilir. Yedek görüntüler gerçek çift enerjili tarayıcıların renk kuralını taklit eder: her malzemenin yüksek ve düşük enerjideki zayıflatma oranı (organik ≈ 1,15, karışık/inorganik ≈ 1,6, metal ≈ 2,6) tonu, toplam geçirgenlik parlaklığı belirler; organik → turuncu, karışık → yeşil, metal → mavi, geçilemeyen → siyah, boş → beyaz. Bavulun içinde giysiler, şişe, elektronik cihaz, bozuk para ve bir **bıçak** (metal bıçak ağzı + organik sap) bulunur.

# %%
# Colab'da gerekirse:  !pip install -q kagglehub
import os


def threats_klasoru_bul():
    """ThreatsRGB klasörünün yolunu döndürür; bulunamazsa None. Kaynak açıklamasını da döndürür."""
    adaylar = []
    if os.environ.get("HUMS_DIR"):
        adaylar.append(Path(os.environ["HUMS_DIR"]))
    adaylar += [HAFTA / "data" / "hums", Path("/content/hums"), Path("ThreatsRGB")]
    try:
        import kagglehub                                      # Colab / internet erişimi olan ortam
        adaylar.insert(0, Path(kagglehub.dataset_download("orvile/hums-x-ray-dataset")))
    except Exception as e:                                    # modül yok, ağ yok, kaggle engelli...
        print(f"kagglehub ile indirme yapılamadı: {type(e).__name__}: {str(e)[:120]}")
    for kok in adaylar:
        if not kok.exists():
            continue
        if kok.name.lower() in ("threatsrgb", "threadsrgb"):
            return kok
        for p in sorted(kok.rglob("*")):
            if p.is_dir() and p.name.lower() in ("threatsrgb", "threadsrgb"):
                return p
    return None


def sentetik_xray(tohum, H=480, W=640):
    """Çift enerjili tarayıcı benzeri sentetik bavul görüntüsü (BGR, uint8). YALNIZCA yedek amaçlıdır."""
    rng = np.random.default_rng(tohum)
    org = np.zeros((H, W), np.float32)    # organik kalınlık
    mix = np.zeros_like(org)              # karışık / hafif inorganik
    met = np.zeros_like(org)              # metal
    x0, y0 = int(rng.integers(30, 70)), int(rng.integers(30, 60))
    x1, y1 = W - int(rng.integers(30, 70)), H - int(rng.integers(30, 60))
    cv2.rectangle(org, (x0, y0), (x1, y1), 0.25, -1)                 # bavul kumaşı
    cv2.rectangle(org, (x0, y0), (x1, y1), 0.9, 6)                   # bavul kenarı
    cv2.line(met, ((x0 + x1) // 2 - 60, y0 + 8), ((x0 + x1) // 2 + 60, y0 + 8), 0.9, 4)   # kulp teli
    cv2.line(met, (x0 + 15, y0 + 15), (x0 + 15, y1 - 15), 1.2, 3)    # teleskopik kol borusu
    cv2.line(met, (x1 - 15, y0 + 15), (x1 - 15, y1 - 15), 1.2, 3)
    doku = cv2.GaussianBlur(rng.random((H, W)).astype(np.float32), (0, 0), 6)
    doku = (doku - doku.min()) / (doku.max() - doku.min())
    for _ in range(int(rng.integers(3, 6))):                          # giysiler
        c = (int(rng.integers(x0 + 100, x1 - 100)), int(rng.integers(y0 + 70, y1 - 70)))
        eksen = (int(rng.integers(40, 110)), int(rng.integers(25, 70)))
        m = np.zeros_like(org)
        cv2.ellipse(m, c, eksen, float(rng.uniform(0, 180)), 0, 360, 1, -1)
        org += m * (0.3 + 0.8 * doku)
    c = (int(rng.integers(x0 + 60, x1 - 60)), int(rng.integers(y0 + 60, y1 - 60)))   # sıvı şişesi
    m = np.zeros_like(org)
    cv2.ellipse(m, c, (int(rng.integers(25, 40)), int(rng.integers(70, 100))), float(rng.uniform(0, 180)), 0, 360, 1, -1)
    org += 1.6 * cv2.GaussianBlur(m, (0, 0), 4)
    px, py = int(rng.integers(x0 + 30, x1 - 200)), int(rng.integers(y0 + 30, y1 - 140))   # elektronik cihaz
    cv2.rectangle(mix, (px, py), (px + 170, py + 110), 0.7, -1)
    for _ in range(4):
        qx, qy = px + int(rng.integers(10, 150)), py + int(rng.integers(10, 90))
        cv2.rectangle(met, (qx, qy), (qx + int(rng.integers(8, 25)), qy + int(rng.integers(5, 20))), 0.8, -1)
    cv2.rectangle(mix, (px + 120, py + 70), (px + 160, py + 100), 1.6, -1)              # pil
    for _ in range(int(rng.integers(2, 5))):                                             # bozuk paralar
        cv2.circle(met, (int(rng.integers(x0 + 30, x1 - 30)), int(rng.integers(y0 + 30, y1 - 30))),
                   int(rng.integers(7, 13)), 2.2, -1)
    cx, cy = int(rng.integers(x0 + 120, x1 - 120)), int(rng.integers(y0 + 80, y1 - 80))  # bıçak
    a = rng.uniform(0, np.pi)
    d = np.array([np.cos(a), np.sin(a)])
    n = np.array([-d[1], d[0]])
    L = rng.uniform(120, 170)
    uc, kok = np.array([cx, cy]) + d * L / 2, np.array([cx, cy]) - d * L / 2
    m = np.zeros_like(org)
    cv2.fillPoly(m, [np.array([uc, kok + n * 14, kok - n * 3]).astype(np.int32)], 1)
    met += 0.9 * m
    m = np.zeros_like(org)
    cv2.line(m, tuple(kok.astype(int)), tuple((kok - d * 75).astype(int)), 1, 18)        # organik sap
    org += 1.0 * m
    cv2.line(met, tuple((kok - d * 10).astype(int)), tuple((kok - d * 60).astype(int)), 0.6, 3)   # çelik dil
    org, mix, met = [cv2.GaussianBlur(t, (0, 0), 1.0) for t in (org, mix, met)]
    A_h = 0.55 * org + 0.9 * mix + 1.6 * met                          # yüksek enerji zayıflatması
    A_l = 0.55 * 1.15 * org + 0.9 * 1.6 * mix + 1.6 * 2.6 * met       # düşük enerji zayıflatması
    T = np.exp(-A_h)
    oran = np.where(A_h > 1e-3, A_l / np.maximum(A_h, 1e-3), 1.15)
    turuncu, yesil, mavi = np.array([70, 170, 255.]), np.array([90, 215, 110.]), np.array([255, 160, 60.])  # BGR
    w_y = np.clip((oran - 1.15) / 0.45, 0, 1)[..., None]
    w_m = np.clip((oran - 1.6) / 1.0, 0, 1)[..., None]
    renk = (turuncu * (1 - w_y) + yesil * w_y) * (1 - w_m) + mavi * w_m
    s = np.clip(A_h / 0.25, 0, 1)[..., None]
    k = np.clip(T ** 0.55, 0, 1)[..., None]
    out = 250.0 * (1 - s) + s * renk * k + rng.normal(0, 3, (H, W, 3))
    return np.clip(out, 0, 255).astype(np.uint8)


def kucult(im, en_buyuk=900):
    h, w = im.shape[:2]
    f = en_buyuk / max(h, w)
    return cv2.resize(im, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA) if f < 1 else im


klasor = threats_klasoru_bul()
if klasor is not None:
    dosyalar = sorted([p for p in klasor.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")])
    secim = np.linspace(0, len(dosyalar) - 1, 5).round().astype(int)
    secilen = [dosyalar[i] for i in secim]
    kalan = [p for i, p in enumerate(dosyalar) if i not in set(secim.tolist())]
    kalib_dosya = [kalan[i] for i in np.linspace(0, len(kalan) - 1, min(60, len(kalan))).round().astype(int)] if kalan else []
    orijinaller = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in secilen]
    adlar = [p.name for p in secilen]
    kalib_goruntuler = [kucult(cv2.imread(str(p), cv2.IMREAD_COLOR), 512) for p in kalib_dosya]
    KAYNAK = f"HUMS ThreatsRGB ({len(dosyalar)} görüntü)"
    SENTETIK = False
else:
    print("\n*** UYARI: Gerçek veri seti bulunamadı — SENTETİK YEDEK görüntüler kullanılıyor. "
          "Gerçek sonuçlar için bu notebook'u Colab'da çalıştırın. ***\n")
    orijinaller = [sentetik_xray(t) for t in range(5)]
    adlar = [f"sentetik_{t}" for t in range(5)]
    kalib_goruntuler = [sentetik_xray(t) for t in range(100, 140)]   # gösterilenlerden ayrı tohumlar
    KAYNAK = "SENTETİK YEDEK (gerçek HUMS verisi değil)"
    SENTETIK = True

print("Kaynak:", KAYNAK)
for ad, im in zip(adlar, orijinaller):
    print(f"  {ad}: {im.shape[1]}x{im.shape[0]}")
print("Kalibrasyon görüntüsü sayısı:", len(kalib_goruntuler))

# %% [markdown]
# ## §2 Griye çevirme
#
# Madde 3'teki fonksiyonun aynısı kullanılır: BGR sırası, BT.601, OpenCV'nin 15 bitlik sabit noktalı katsayıları. Her görüntüde OpenCV ile fark (SAD) yazdırılır.

# %%
def bgr_to_gray(im):
    b, g, r = [im[..., i].astype(np.int32) for i in range(3)]
    return ((b * 3735 + g * 19235 + r * 9798 + (1 << 14)) >> 15).astype(np.uint8)


griler = []
for ad, im in zip(adlar, orijinaller):
    g = bgr_to_gray(im)
    griler.append(g)
    print(f"{ad}: gri SAD (kendi − cv2) = {int(np.abs(g.astype(int) - cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)).sum())}, "
          f"gri ortalama = {g.mean():.1f}")

# %% [markdown]
# ## §3 Paletin tasarımı ve gerekçesi
#
# **Operatörün ihtiyacı.** Havalimanı/kargo X-ray operatörleri saniyeler içinde karar verir ve çift enerjili tarayıcıların standart renk diline alışkındır: **turuncu = organik** (giysi, gıda, patlayıcıların çoğu, sıvı), **yeşil = karışık/hafif inorganik** (plastik + metal karışımı, cam, alüminyum), **mavi = metal / yüksek yoğunluk** (çelik bıçak, silah parçası), **siyah = içinden geçilemeyen bölge** (elle arama gerekir), **beyaz = boş**. Yeni bir renk dili öğretmek yerine aynı dili kullanmak hata riskini azaltır. Bu yüzden genel amaçlı `jet`/`rainbow` haritaları seçilmedi: bunlarda parlaklık griyle monoton değildir (sarı-camgöbeği bölgesi parlak, iki ucu koyu), sahte kenarlar oluşturur ve renk sırası operatörün bildiği anlama karşılık gelmez.
#
# **Gri görüntünün sınırı.** Gri görüntüde yalnızca **toplam zayıflatma** (ne kadar ışın geçti) kalır; malzeme türünü (etkin atom numarası) taşıyan iki enerji oranı kaybolur. Bu nedenle palet bir **yoğunluk sınıflandırması** yapar: çok koyu → opak, koyu → metal/yoğun, orta → karışık, açık → organik/ince, çok açık → boş. Bu, gerçek tarayıcının malzeme renklendirmesine yalnızca yaklaşabilir (bkz. §6).
#
# **Paletin yapısı (CIELAB ile).**
# 1. **Parlaklık (L\*) gri seviyeyle doğrusal artar:** `L* = 6 + 92·g/255`. Böylece gri görüntüdeki bütün ayrıntı (giysi dokusu, ince teller) korunur ve daha koyu her zaman daha yoğun demektir.
# 2. **Ton (renk), banda göre seçilir:** opak bant koyu kırmızımsı (dikkat çeksin diye; gerçek tarayıcıdaki siyahtan ayırt edilebilir ama hâlâ çok koyu), metal bandı mavi, karışık bandı yeşil, organik bandı turuncu, boş bant gittikçe doygunluğu azalan beyaz.
# 3. **Bant sınırları veriden kalibre edilir:** kalibrasyon görüntülerinde orijinal renklerden (HSV tonu) her pikselin sınıfı çıkarılır; gri seviye ekseninde sıralı 5 bandın 4 sınırı, **sınıf dengeli doğruluğu** en büyük yapacak şekilde dinamik programlamayla seçilir. Sınıf dengesi önemlidir: metal pikselleri azdır ama en kritik sınıftır; ağırlıksız seçim, çok sayıdaki organik piksel lehine metal bandını daraltırdı. Kalibrasyon başarısız olursa varsayılan sınırlar (40, 110, 170, 238) kullanılır.

# %%
SINIF_ADLARI = ["opak (geçilemez)", "metal / yoğun", "karışık / inorganik", "organik", "boş / arka plan"]
SINIF_RGB = np.array([[110, 0, 30], [40, 90, 230], [40, 170, 60], [245, 140, 30], [255, 255, 255]], np.uint8)


def orijinal_siniflari(bgr):
    """Orijinal (tarayıcı renkli) görüntüde her pikselin sınıfı: HSV tonu + doygunluk + parlaklık ile.
    0 opak, 1 mavi(metal), 2 yeşil(karışık), 3 turuncu(organik), 4 boş; -1 = belirsiz (ör. mor, kırmızı)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = [hsv[..., i].astype(np.int32) for i in range(3)]
    c = np.full(h.shape, -1, np.int8)
    renkli = (s >= 40) & (v >= 45)
    c[renkli & (h >= 5) & (h < 30)] = 3          # turuncu ~10°–60°
    c[renkli & (h >= 35) & (h < 90)] = 2         # yeşil ~70°–180°
    c[renkli & (h >= 90) & (h < 135)] = 1        # mavi ~180°–270°
    c[(s < 40) & (v > 200)] = 4                  # beyaz
    c[v < 45] = 0                                # çok koyu
    return c


def esikleri_kalibre_et(goruntuler, varsayilan=(40, 110, 170, 238)):
    """Gri eksende sıralı 5 bandın sınırlarını sınıf dengeli doğruluğu en büyük yapacak biçimde seçer (DP)."""
    K = 5
    sayim = np.zeros((K, 256))
    for im in goruntuler:
        g = bgr_to_gray(im).ravel()
        c = orijinal_siniflari(im).ravel()
        for k in range(K):
            sayim[k] += np.bincount(g[c == k], minlength=256)
    toplam = sayim.sum(1)
    if (toplam < 500).any():
        print("Kalibrasyon için bazı sınıflarda yeterli piksel yok -> varsayılan eşikler.", toplam)
        return list(varsayilan), None, sayim
    agirlik = sayim / toplam[:, None]                 # her sınıf toplamı 1 -> sınıf dengeli
    en_iyi = np.full((256, K), -np.inf)
    geri = np.zeros((256, K), int)
    en_iyi[0, 0] = agirlik[0, 0]
    for g in range(1, 256):
        for k in range(K):
            j = int(np.argmax(en_iyi[g - 1, :k + 1]))  # bir önceki gri seviyenin bandı <= k (sıralı bantlar)
            en_iyi[g, k] = en_iyi[g - 1, j] + agirlik[k, g]
            geri[g, k] = j
    etiket = np.zeros(256, int)
    k = K - 1
    for g in range(255, -1, -1):
        etiket[g] = k
        k = geri[g, k]
    esik = [int(np.argmax(etiket >= k)) for k in range(1, K)]
    return esik, en_iyi[255, K - 1] / K, sayim


ESIK, dengeli_dogruluk, kalib_sayim = esikleri_kalibre_et(kalib_goruntuler)
print("Kalibre edilen bant sınırları (gri seviye):", ESIK)
if dengeli_dogruluk is not None:
    print(f"Kalibrasyon setinde sınıf dengeli doğruluk: %{100*dengeli_dogruluk:.1f}")
print("Bantlar:", " | ".join(f"{SINIF_ADLARI[k]}: {([0]+ESIK)[k]}–{([*ESIK, 256])[k]-1}" for k in range(5)))

# %%
TON = {0: 25.0, 1: 285.0, 2: 140.0, 3: 65.0}      # CIELAB ton açısı (derece): kırmızımsı, mavi, yeşil, turuncu
KROMA = {0: 45.0, 1: 60.0, 2: 55.0, 3: 60.0}


def palet_olustur(esik):
    """256x3 BGR LUT: L* gri seviyeyle doğrusal, ton banda göre."""
    lab = np.zeros((256, 1, 3), np.float32)
    bant = np.searchsorted(np.array(esik), np.arange(256), side="right")      # 0..4
    for g in range(256):
        L = 6.0 + 92.0 * g / 255.0
        k = int(bant[g])
        if k == 4:                                       # boş bant: turuncudan beyaza yumuşak geçiş
            u = (g - esik[3]) / max(255 - esik[3], 1)
            C, h = KROMA[3] * (1 - u) * 0.5, TON[3]
        else:
            C, h = KROMA[k], TON[k]
        lab[g, 0] = (L, C * np.cos(np.radians(h)), C * np.sin(np.radians(h)))
    bgr = cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)          # float32 Lab -> BGR [0,1]
    return np.clip(np.rint(bgr[:, 0, :] * 255), 0, 255).astype(np.uint8), bant


LUT, BANT = palet_olustur(ESIK)


def l_yildiz(bgr_lut):
    return cv2.cvtColor(bgr_lut.reshape(-1, 1, 3).astype(np.float32) / 255, cv2.COLOR_BGR2Lab)[:, 0, 0]


L_pal = l_yildiz(LUT)
jet = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_JET)[:, 0, :]
L_jet = l_yildiz(jet)
print(f"Kendi palet: L* {L_pal.min():.1f} → {L_pal.max():.1f}, ardışık L* azalan adım sayısı = {int((np.diff(L_pal) < -0.5).sum())}")
print(f"JET        : L* aralığı {L_jet.min():.1f}–{L_jet.max():.1f}, en parlak gri seviye = {int(L_jet.argmax())}, "
      f"azalan adım sayısı = {int((np.diff(L_jet) < -0.5).sum())} (parlaklık griyle monoton değil)")
np.save(SONUC / "m5_palet_lut_bgr.npy", LUT)

fig, ax = plt.subplots(2, 1, figsize=(11, 5.5), gridspec_kw={"height_ratios": [1, 2]})
ax[0].imshow(np.repeat(cv2.cvtColor(LUT[None], cv2.COLOR_BGR2RGB), 30, axis=0), aspect="auto", extent=[0, 255, 0, 1])
for e in ESIK:
    ax[0].axvline(e, color="k", lw=0.8)
ax[0].set_yticks([])
ax[0].set_title("Operatör paleti (gri seviye → renk); dikey çizgiler bant sınırları")
ax[1].plot(L_pal, color="k", lw=2, label="kendi palet L*")
ax[1].plot(L_jet, color="tab:purple", lw=1.5, ls="--", label="JET L*")
ax[1].plot(l_yildiz(np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, 1)), color="gray", lw=1, label="gri L*")
for k in range(5):
    lo, hi = ([0] + ESIK)[k], ([*ESIK, 256])[k] - 1
    ax[1].axvspan(lo, hi, color=SINIF_RGB[k] / 255, alpha=0.25)
    ax[1].text((lo + hi) / 2, 3, SINIF_ADLARI[k].split(" ")[0], ha="center", fontsize=8)
ax[1].set_xlabel("Gri seviye (0 = en yoğun, 255 = boş)")
ax[1].set_ylabel("Algısal parlaklık L*")
ax[1].set_xlim(0, 255)
ax[1].grid(alpha=0.3)
ax[1].legend(loc="upper left")
fig.suptitle(f"Madde 5 — Palet ve parlaklık eğrisi (eşikler: {KAYNAK})")
fig.tight_layout()
fig.savefig(SONUC / "m5_palet.png", dpi=110)
goster()

# %% [markdown]
# ## §4 Renklendirme (LUT uygulama)
#
# Renklendirme bir arama tablosudur: her pikselin gri değeri `g` için `LUT[g]` rengi yazılır. Kendi uygulamamız NumPy indekslemesiyle yapılır ve `cv2.LUT` ile karşılaştırılır (fark 0 olmalı). Ayrıca karşılaştırma için genel amaçlı `JET` haritası da uygulanır.

# %%
def renklendir(gri, lut):
    """Gri (HxW uint8) -> BGR (HxWx3) : her piksel için lut[g]."""
    return lut[gri]


renkliler, jetler = [], []
for ad, g in zip(adlar, griler):
    p = renklendir(g, LUT)
    ref = cv2.LUT(cv2.merge([g, g, g]), LUT.reshape(256, 1, 3))
    print(f"{ad}: kendi LUT − cv2.LUT SAD = {int(np.abs(p.astype(int) - ref).sum())}")
    renkliler.append(p)
    jetler.append(cv2.applyColorMap(g, cv2.COLORMAP_JET))
    cv2.imwrite(str(SONUC / f"m5_{ad}_palet.png"), p)
    cv2.imwrite(str(SONUC / f"m5_{ad}_gri.png"), g)          # Madde 6'daki CUDA LUT kernel'ı bunları kullanır

etiket = " [SENTETİK YEDEK]" if SENTETIK else ""
fig, ax = plt.subplots(5, 4, figsize=(18, 19))
for i in range(5):
    for j, (im, baslik) in enumerate([(orijinaller[i], "Orijinal (tarayıcı rengi)"),
                                      (cv2.merge([griler[i]] * 3), "Gri (BT.601)"),
                                      (renkliler[i], "Kendi operatör paleti"),
                                      (jetler[i], "JET (karşılaştırma)")]):
        ax[i, j].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax[i, j].set_title(f"{adlar[i]} — {baslik}", fontsize=10)
        ax[i, j].set_xticks([])
        ax[i, j].set_yticks([])
fig.suptitle(f"Madde 5 — 5 X-ray görüntüsü: orijinal / gri / palet / JET{etiket}", y=0.995, fontsize=14)
fig.tight_layout()
fig.savefig(SONUC / "m5_xray_karsilastirma.png", dpi=80)
goster()

# %% [markdown]
# ## §5 Yakın plan: tehdit nesnesi
#
# Operatör için önemli olan, tehdit nesnesinin (bıçak) çevresinden ayrılmasıdır. Her görüntünün en koyu (en yoğun) bölgesi etrafında bir pencere alınır ve orijinal, gri ve paletli halleri büyütülerek yan yana gösterilir.

# %%
fig, ax = plt.subplots(3, 5, figsize=(18, 10))
for i in range(5):
    g = cv2.GaussianBlur(griler[i], (0, 0), 6)
    y, x = np.unravel_index(np.argmin(g), g.shape)
    h, w = griler[i].shape
    y0, x0 = int(np.clip(y - 90, 0, max(h - 180, 0))), int(np.clip(x - 120, 0, max(w - 240, 0)))
    for r_, im in enumerate([orijinaller[i], cv2.merge([griler[i]] * 3), renkliler[i]]):
        ax[r_, i].imshow(cv2.cvtColor(im[y0:y0 + 180, x0:x0 + 240], cv2.COLOR_BGR2RGB), interpolation="nearest")
        ax[r_, i].set_xticks([])
        ax[r_, i].set_yticks([])
    ax[0, i].set_title(adlar[i])
for r_, t in enumerate(["orijinal", "gri", "kendi palet"]):
    ax[r_, 0].set_ylabel(t)
fig.suptitle(f"Madde 5 — En yoğun bölgenin yakın planı{etiket}")
fig.tight_layout()
fig.savefig(SONUC / "m5_yakin_plan.png", dpi=90)
goster()

# %% [markdown]
# ## §6 Orijinalle sayısal karşılaştırma
#
# İki ölçüt kullanılır:
#
# 1. **Sınıf uyumu:** orijinal görüntüdeki her pikselin tarayıcı sınıfı (HSV tonundan) ile paletimizin o piksele verdiği bant karşılaştırılır. Karışıklık matrisinin satırları orijinal sınıf, sütunları paletin bandıdır; her satır yüzde olarak verilir. Köşegen ne kadar büyükse palet orijinal renk anlamını o kadar korur.
# 2. **Renk farkı ΔE (CIE76):** orijinal ve paletli görüntü CIELAB'a çevrilip piksel başına Öklid uzaklığı alınır (ΔE ≈ 2,3 fark edilebilirlik eşiği, ΔE > 10 belirgin farklı renk).

# %%
toplam_kar = np.zeros((5, 5), np.int64)
print(f"{'görüntü':<16}{'sınıf uyumu %':>14}{'ort. ΔE':>9}{'medyan ΔE':>11}{'JET ort. ΔE':>12}")
satir_sonuc = []
for i in range(5):
    c_or = orijinal_siniflari(orijinaller[i]).ravel()
    c_pal = BANT[griler[i]].ravel()
    gecerli = c_or >= 0
    kar = np.zeros((5, 5), np.int64)
    np.add.at(kar, (c_or[gecerli], c_pal[gecerli]), 1)
    toplam_kar += kar
    lab_or = cv2.cvtColor(orijinaller[i].astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    de = np.linalg.norm(lab_or - cv2.cvtColor(renkliler[i].astype(np.float32) / 255, cv2.COLOR_BGR2Lab), axis=2)
    de_jet = np.linalg.norm(lab_or - cv2.cvtColor(jetler[i].astype(np.float32) / 255, cv2.COLOR_BGR2Lab), axis=2)
    uyum = 100 * np.trace(kar) / kar.sum()
    satir_sonuc.append((adlar[i], uyum, de.mean(), np.median(de), de_jet.mean()))
    print(f"{adlar[i]:<16}{uyum:>14.1f}{de.mean():>9.1f}{np.median(de):>11.1f}{de_jet.mean():>12.1f}")

yuzde = 100 * toplam_kar / np.maximum(toplam_kar.sum(1, keepdims=True), 1)
print("\nKarışıklık matrisi (5 görüntü toplamı, satır = orijinal sınıf, sütun = palet bandı, satır yüzdesi):")
print(f"{'':<22}" + "".join(f"{a.split(' ')[0]:>10}" for a in SINIF_ADLARI) + f"{'piksel':>12}")
for k in range(5):
    print(f"{SINIF_ADLARI[k]:<22}" + "".join(f"{v:>10.1f}" for v in yuzde[k]) + f"{int(toplam_kar[k].sum()):>12,}")
geri_cagirma = np.diag(yuzde)
print("\nSınıf başına geri çağırma (%):", {SINIF_ADLARI[k]: round(float(geri_cagirma[k]), 1) for k in range(5)})
print(f"Sınıf dengeli doğruluk (5 gösterilen görüntü): %{geri_cagirma.mean():.1f}")

fig, ax = plt.subplots(1, 2, figsize=(15, 5))
im_ = ax[0].imshow(yuzde, cmap="Blues", vmin=0, vmax=100)
for a_ in range(5):
    for b_ in range(5):
        ax[0].text(b_, a_, f"{yuzde[a_, b_]:.1f}", ha="center", va="center",
                   color="white" if yuzde[a_, b_] > 60 else "black", fontsize=9)
ax[0].set_xticks(range(5))
ax[0].set_xticklabels([a.split(" ")[0] for a in SINIF_ADLARI], rotation=20)
ax[0].set_yticks(range(5))
ax[0].set_yticklabels([a.split(" ")[0] for a in SINIF_ADLARI])
ax[0].set_xlabel("Palet bandı (yalnızca griden)")
ax[0].set_ylabel("Orijinal tarayıcı sınıfı")
ax[0].set_title("Karışıklık matrisi (satır %)")
fig.colorbar(im_, ax=ax[0], fraction=0.04)
# Her sınıfın gri seviye dağılımı: bantların neden örtüştüğünü gösterir
for k in range(5):
    gk = np.concatenate([griler[i].ravel()[orijinal_siniflari(orijinaller[i]).ravel() == k] for i in range(5)])
    if len(gk):
        h_ = np.bincount(gk, minlength=256) / len(gk)
        renk = SINIF_RGB[k] / 255 if k != 4 else (0.6, 0.6, 0.6)
        ax[1].plot(h_, color=renk, lw=2, label=SINIF_ADLARI[k])
for e in ESIK:
    ax[1].axvline(e, color="k", ls=":", lw=1)
ax[1].set_xlabel("Gri seviye")
ax[1].set_ylabel("Sınıf içi oran")
ax[1].set_title("Orijinal sınıfların gri seviye dağılımı (noktalı: palet sınırları)")
ax[1].set_xlim(0, 255)
ax[1].grid(alpha=0.3)
ax[1].legend()
fig.suptitle(f"Madde 5 — Orijinal renk ile palet karşılaştırması{etiket}")
fig.tight_layout()
fig.savefig(SONUC / "m5_sinif_uyumu.png", dpi=100)
goster()

# Otomatik sayısal yorum (gerçek veriyle çalıştırıldığında da kendi sayılarını yazar)
print(f"\nOTOMATİK YORUM ({KAYNAK}):")
print(f"- Ortalama sınıf uyumu %{np.mean([s[1] for s in satir_sonuc]):.1f}; ortalama ΔE kendi palet "
      f"{np.mean([s[2] for s in satir_sonuc]):.1f}, JET {np.mean([s[4] for s in satir_sonuc]):.1f}.")
k_max = int(np.argmax(geri_cagirma))
k_min = int(np.argmin(geri_cagirma))
print(f"- En iyi korunan sınıf: {SINIF_ADLARI[k_max]} (%{geri_cagirma[k_max]:.1f}); en zayıf: {SINIF_ADLARI[k_min]} "
      f"(%{geri_cagirma[k_min]:.1f}).")
yanlis = [(yuzde[a, b], a, b) for a in range(5) for b in range(5) if a != b]
yanlis.sort(reverse=True)
for v, a, b in yanlis[:3]:
    print(f"- Orijinalde '{SINIF_ADLARI[a]}' olan piksellerin %{v:.1f}'i palette '{SINIF_ADLARI[b]}' bandına düştü.")

# %% [markdown]
# ## §7 Yorum
#
# *Aşağıdaki sayılar bu kayıttaki **sentetik yedek** çalıştırmasındandır; Colab'da gerçek HUMS görüntüleriyle çalıştırıldığında §6'daki "OTOMATİK YORUM" satırları gerçek verinin sayılarını yazar.*
#
# * **Palet neden böyle?** Operatörün zaten bildiği çift enerji renk dili (turuncu organik, yeşil karışık, mavi metal, koyu opak, beyaz boş) korundu; parlaklık griyle doğrusal arttığı için gri görüntüdeki doku ve ince ayrıntı kaybolmadı (L* 10,2 → 97,8, 255 adımın hiçbirinde azalma yok; en koyu uçta sRGB gamutu L*'ı 6 yerine 10,2'de başlatır). JET haritasında ise L* gri seviyeyle monoton değildir: en parlak nokta gri seviye 159'dadır ve 78 adımda parlaklık azalır, iki uç koyudur: yoğun bir metal parçası ile boş alan benzer koyulukta görünebilir ve renk sırası malzeme anlamı taşımaz. Orijinale göre ortalama ΔE kendi paletimizde 22,3, JET'te 81,6'dır; yani JET orijinal renk dilinden çok uzaktır.
# * **Eşikler veriden seçildi.** Sınırlar (opak < 39 ≤ metal < 105 ≤ karışık < 129 ≤ organik < 233 ≤ boş), gösterilen 5 görüntüden ayrı kalibrasyon görüntülerinde sınıf dengeli doğruluğu en büyük yapacak biçimde seçildi; böylece az sayıdaki ama kritik metal pikselleri, sayıca baskın organik piksellere feda edilmedi. Kalibrasyon setinde sınıf dengeli doğruluk %89,2, gösterilen 5 görüntüde %86,8 oldu (genelleme kaybı küçük).
# * **Neler iyi korunuyor?** Piksellerin ortalama %92,3'ü orijinaldeki sınıf rengini korur. Boş alan (%100), opak bölgeler (%99,9; bozuk paralar), metal (%93,7; bıçak ağzı, kol boruları) ve organik (%92,6) neredeyse tamamen doğru banda düşer; yakın planda bıçak ağzı mavi olarak giysilerden açıkça ayrılır.
# * **Neler kayboluyor ve neden?** Gri görüntü yalnızca toplam zayıflatmayı taşır. Kalın organik malzeme (dolu şişe, üst üste binmiş giysiler) ince bir metal kadar ışın tutabilir ve palette metal/karışık bandına düşer; tersine, ince bir alüminyum veya karışık malzeme organik gibi görünebilir. En zayıf sınıf karışık/inorganiktir (%47,8): orijinalde yeşil olan elektronik cihaz piksellerinin %37,8'i metal, %14,0'ı organik bandına düşer, çünkü cihazın üstüne giysi binince toplam zayıflatma metalinkine yaklaşır. Karışıklık matrisindeki köşegen dışı değerler tam olarak bu örtüşmedir: sınıfların gri seviye dağılımları (sağdaki grafik) birbirinin üstüne biner ve hiçbir eşik onları tamamen ayıramaz. Bu, paletin değil griye çevirmenin sınırıdır: orijinal görüntüdeki malzeme bilgisi iki enerjinin **oranından** gelir ve tek kanala indirgendiğinde geri getirilemez.
# * **Operatör için sonuç.** Bu palet, yalnızca tek enerjili (gri) görüntü üreten bir cihazda operatöre tanıdık bir renk dili ve yoğunluk sınıflaması sağlar; opak bölgeleri ayrı bir renkle işaretleyerek elle arama gerektiren yerleri hemen gösterir. Ancak malzeme ayrımı için gerçek çift enerji verisinin yerini tutmaz; kesin karar orijinal (çift enerjili) görüntüyle verilmelidir.

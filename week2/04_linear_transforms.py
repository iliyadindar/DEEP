# %% [markdown]
# # Görev 1 — Madde 6: Doğrusal Gri Seviye Dönüşümleri `s = 0,75·p` ve `s = 0,75·p + 20`
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# **Ders:** EBLG351 Görüntü İşleme — Görev 1: Quantizasyon ve Histogram
#
# | Madde | Puan | Bu dosyada karşılayan bölüm |
# |---|---|---|
# | Madde 6 — **iki dönüşüm birden**: `s = 0,75·p` ve `s = 0,75·p + 20` (`float32`, yuvarlama, 0–255 kırpma); iki çıktının birbiriyle ve orijinalle karşılaştırılması: görüntüler, histogramlar, transfer eğrileri, ortalama/min/maks/std, fark görüntüsü (kırpılan yerler dışında 20), yorum | 15 | Bölüm 2 – Bölüm 8 |
# | Madde 1 | 15 | `01_quantization_6bit.ipynb` |
# | Madde 2–3 | 35 | `02_quadrant_threads.ipynb` |
# | Madde 4–5 | 35 | `03_parallel_histogram.ipynb` |
#
# > Bu not defterindeki kodun aynısı düz Python dosyası olarak **`04_linear_transforms.py`** içinde de vardır
# > (`python 04_linear_transforms.py` ile baştan sona çalışır, şekilleri `results/` klasörüne kaydeder).

# %% [markdown]
# ## Bölüm 1 — Kurulum ve görüntülerin gri seviye okunması

# %%
import sys, json, hashlib, platform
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

print("Python", platform.python_version(), "| NumPy", np.__version__, "| OpenCV", cv2.__version__)
kaynaklar = {k["name"]: k for k in json.loads((ASSETS / "sources.json").read_text(encoding="utf-8"))}
gri = {}
for ad in ["astronaut", "coffee"]:
    yol = ASSETS / f"{ad}.png"
    assert hashlib.sha256(yol.read_bytes()).hexdigest() == kaynaklar[ad]["sha256"], f"{ad}: SHA-256 uyuşmuyor"
    gri[ad] = cv2.imread(str(yol), cv2.IMREAD_GRAYSCALE)
    assert gri[ad] is not None and gri[ad].dtype == np.uint8 and gri[ad].ndim == 2
    print(f"{ad:10s} boyut={gri[ad].shape} dtype={gri[ad].dtype} min={gri[ad].min()} max={gri[ad].max()}")

# %% [markdown]
# ## Bölüm 2 — Dönüşüm fonksiyonu
#
# Genel doğrusal (afin) dönüşüm: `s = a·p + b`. Bu maddede iki dönüşüm uygulanır:
#
# | Dönüşüm | `a` | `b` | Teorik çıkış aralığı (`p ∈ [0, 255]`) |
# |---|---|---|---|
# | **T1:** `s = 0,75·p` | 0,75 | 0 | `[0, 191,25]` → yuvarlanınca `[0, 191]` |
# | **T2:** `s = 0,75·p + 20` | 0,75 | 20 | `[20, 211,25]` → yuvarlanınca `[20, 211]` |
#
# Hesap adımları:
# 1. `uint8` görüntü **`float32`**'ye çevrilir (aksi hâlde `0,75·p` kesirli kısmı kaybolur, `+20` taşabilir),
# 2. `a·p + b` hesaplanır,
# 3. **yuvarlanır** (`np.rint`: en yakın tamsayı; tam ,5 durumunda çift sayıya — "banker's rounding", OpenCV'nin
#    `saturate_cast` davranışıyla aynı),
# 4. **0–255 aralığına kırpılır** (`np.clip`) ve `uint8`'e çevrilir.
#
# `0,75·p` ancak `p` 2'ye bölünüp 4'e bölünmediğinde tam ,5 olur (ör. `p = 2 → 1,5`), bu yüzden yuvarlama kuralı
# bu piksellerde fark eder. Sonuç bağımsız olarak OpenCV `cv2.convertScaleAbs(p, alpha=a, beta=b)` ile karşılaştırılır.

# %%
def dogrusal_donusum(p: np.ndarray, a: float, b: float) -> np.ndarray:
    """s = clip(round(a·p + b), 0, 255) ; ara hesap float32."""
    s = np.float32(a) * p.astype(np.float32) + np.float32(b)
    return np.clip(np.rint(s), 0, 255).astype(np.uint8)

DONUSUMLER = {"T1: s = 0.75·p": (0.75, 0.0), "T2: s = 0.75·p + 20": (0.75, 20.0)}

# Tüm olası giriş değerleri (0…255) için transfer tabloları
p_tum = np.arange(256, dtype=np.uint8)
tablo = {ad: dogrusal_donusum(p_tum, a, b) for ad, (a, b) in DONUSUMLER.items()}
for ad, (a, b) in DONUSUMLER.items():
    ham = a * p_tum.astype(np.float32) + b
    kirpilan = int(np.count_nonzero((ham < 0) | (ham > 255)))
    print(f"{ad:22s} p=0→{tablo[ad][0]:3d}, p=2→{tablo[ad][2]:3d}, p=6→{tablo[ad][6]:3d}, p=80→{tablo[ad][80]:3d}, "
          f"p=255→{tablo[ad][255]:3d} | çıkış aralığı [{tablo[ad].min()}, {tablo[ad].max()}] | "
          f"farklı çıkış değeri {np.unique(tablo[ad]).size} | kırpılan giriş sayısı {kirpilan}")
print("Tam ,5 kesirli giriş sayısı (p ≡ 2 mod 4):", int(np.count_nonzero((0.75 * np.arange(256)) % 1 == 0.5)))
print("T2'de değişmeyen giriş değerleri (s = p):", p_tum[tablo["T2: s = 0.75·p + 20"] == p_tum].tolist(),
      "— teorik sabit nokta 80, yuvarlama nedeniyle komşuları da değişmez")
kat = np.bincount(tablo["T1: s = 0.75·p"], minlength=192)
print("T1'de her çıkış değerine düşen giriş sayısı (ilk 12):", kat[:12].tolist(),
      f"→ {int(np.sum(kat == 2))} çıkış değerine 2 giriş, {int(np.sum(kat == 1))} çıkış değerine 1 giriş düşer")

# %% [markdown]
# ## Bölüm 3 — Uygulama ve OpenCV ile doğrulama
#
# Her görüntüye iki dönüşüm uygulanır ve `cv2.convertScaleAbs` sonucu ile **maksimum / ortalama mutlak fark**
# yazdırılır. Ek olarak "yarımı yukarı yuvarla" (`floor(x + 0,5)`) kullanılsaydı kaç pikselin değişeceği de gösterilir.

# %%
cikti = {}
print(f"{'görüntü':10s} {'dönüşüm':22s} {'|Δ OpenCV| maks':>15s} {'ort':>6s} {'yarım-yukarı ile farklı piksel':>31s}")
for ad_img, p in gri.items():
    for ad_t, (a, b) in DONUSUMLER.items():
        s = dogrusal_donusum(p, a, b)
        s_cv = cv2.convertScaleAbs(p, alpha=a, beta=b)
        d = np.abs(s.astype(np.int16) - s_cv.astype(np.int16))
        assert d.max() == 0
        s_yukari = np.clip(np.floor(np.float32(a) * p.astype(np.float32) + np.float32(b) + 0.5), 0, 255).astype(np.uint8)
        cikti[(ad_img, ad_t)] = s
        print(f"{ad_img:10s} {ad_t:22s} {int(d.max()):15d} {d.mean():6.2f} "
              f"{int(np.count_nonzero(s != s_yukari)):>31,d}")
        cv2.imwrite(str(SONUC / f"m6_{ad_img}_{'T1' if b == 0 else 'T2'}.png"), s)
print("Doğrulama geçti: iki dönüşüm de OpenCV convertScaleAbs ile piksel piksel aynı (maks. fark 0).")

# %% [markdown]
# ## Bölüm 4 — İstatistikler: ortalama, min, maks, standart sapma
#
# Doğrusal dönüşümün beklenen etkisi (yuvarlama ihmal edilirse):
# * `ortalama(s) = a·ortalama(p) + b`, `std(s) = |a|·std(p)` (sabit `b` standart sapmayı değiştirmez),
# * `min/maks(s) = a·min/maks(p) + b`.
#
# Tablo ölçülen değerleri ve bu formülle **beklenen** değerleri birlikte gösterir.

# %%
istat = {}
print(f"{'görüntü':10s} {'görüntü türü':22s} {'ort.':>8s} {'beklenen':>9s} {'min':>4s} {'maks':>5s} {'std':>7s} "
      f"{'beklenen':>9s} {'aralık':>7s} {'farklı değer':>13s}")
for ad_img, p in gri.items():
    pm, ps = float(p.mean()), float(p.std())
    for ad_t, (a, b) in [("orijinal p", (1.0, 0.0))] + list(DONUSUMLER.items()):
        s = p if ad_t == "orijinal p" else cikti[(ad_img, ad_t)]
        r = {"ort": float(s.mean()), "min": int(s.min()), "maks": int(s.max()), "std": float(s.std()),
             "farkli": int(np.unique(s).size), "bek_ort": a * pm + b, "bek_std": a * ps}
        istat[(ad_img, ad_t)] = r
        print(f"{ad_img:10s} {ad_t:22s} {r['ort']:8.2f} {r['bek_ort']:9.2f} {r['min']:4d} {r['maks']:5d} "
              f"{r['std']:7.2f} {r['bek_std']:9.2f} {r['maks'] - r['min']:7d} {r['farkli']:13d}")
(SONUC / "m6_istatistikler.json").write_text(json.dumps({f"{k[0]} | {k[1]}": v for k, v in istat.items()},
                                                        ensure_ascii=False, indent=1), encoding="utf-8")
print("[kaydedildi] results/m6_istatistikler.json")

# %% [markdown]
# ## Bölüm 5 — İki çıktının birbiriyle ve orijinalle karşılaştırılması: fark görüntüleri
#
# * **`T2 − T1`**: teoride her pikselde tam **20**; yalnızca kırpma olan piksellerde farklı olabilir. Bu parametrelerde
#   T2'nin en büyük değeri `0,75·255 + 20 = 211,25 < 255` ve en küçüğü `20 > 0` olduğu için **hiç kırpma oluşmaz**;
#   ayrıca 20 bir tamsayı olduğundan `rint(x + 20) = rint(x) + 20`'dir. Dolayısıyla fark her pikselde 20 olmalıdır.
#   Kırpmanın oluşması için `0,75·p + 20 > 255`, yani `p > 313,3` gerekirdi — 8 bitte imkânsız.
# * **`T1 − p`** `≈ −0,25·p`: her piksel koyulaşır (0 hariç), parlak pikseller daha çok.
# * **`T2 − p`** `≈ 20 − 0,25·p`: `p < 80` olan koyu pikseller **aydınlanır**, `p > 80` olan parlak pikseller
#   **koyulaşır**; `p = 80` sabit noktadır (`0,75·80 + 20 = 80`).

# %%
print(f"{'görüntü':10s} {'T2−T1 değerleri':18s} {'kırpılan(T2)':>12s} {'T1: koyulaşan':>14s} {'T2: aydınlanan':>15s} "
      f"{'T2: aynı':>9s} {'T2: koyulaşan':>14s} {'p<80 oranı':>11s}")
farklar = {}
for ad_img, p in gri.items():
    s1, s2 = cikti[(ad_img, "T1: s = 0.75·p")], cikti[(ad_img, "T2: s = 0.75·p + 20")]
    pi, s1i, s2i = p.astype(np.int16), s1.astype(np.int16), s2.astype(np.int16)
    d21, d1p, d2p = s2i - s1i, s1i - pi, s2i - pi
    ham2 = 0.75 * p.astype(np.float32) + 20
    kirpilan = int(np.count_nonzero((ham2 < 0) | (ham2 > 255)))
    assert np.all(d21[(ham2 >= 0) & (ham2 <= 255)] == 20)           # kırpılmayan her yerde fark 20
    farklar[ad_img] = (d21, d1p, d2p)
    print(f"{ad_img:10s} {str(np.unique(d21).tolist()):18s} {kirpilan:12d} {int(np.count_nonzero(d1p < 0)):14,d} "
          f"{int(np.count_nonzero(d2p > 0)):15,d} {int(np.count_nonzero(d2p == 0)):9,d} "
          f"{int(np.count_nonzero(d2p < 0)):14,d} {np.mean(p < 80):11.3f}")

fig, eksen = plt.subplots(2, 3, figsize=(17, 10))
for i, ad_img in enumerate(gri):
    d21, d1p, d2p = farklar[ad_img]
    for j, (d, baslik) in enumerate([(d21, "T2 − T1 (her yerde 20 beklenir)"), (d1p, "T1 − orijinal ≈ −0,25·p"),
                                     (d2p, "T2 − orijinal ≈ 20 − 0,25·p")]):
        im = eksen[i, j].imshow(d, cmap="coolwarm", vmin=-64, vmax=64)
        eksen[i, j].set_title(f"{ad_img}: {baslik}\nmin={d.min()}, maks={d.max()}, ort={d.mean():.2f}")
        eksen[i, j].set_xlabel("sütun (x)")
        eksen[i, j].set_ylabel("satır (y)")
        fig.colorbar(im, ax=eksen[i, j], fraction=0.046, pad=0.04, label="gri seviye farkı")
fig.suptitle("Madde 6 — Fark görüntüleri (kırmızı: aydınlanma, mavi: koyulaşma)", fontsize=14)
fig.tight_layout()
goster(fig, "m6_fark_goruntuleri.png")

# %% [markdown]
# ## Bölüm 6 — Görüntülerin yan yana gösterimi

# %%
fig, eksen = plt.subplots(2, 3, figsize=(17, 10))
for i, (ad_img, p) in enumerate(gri.items()):
    for j, ad_t in enumerate(["orijinal p"] + list(DONUSUMLER)):
        s = p if ad_t == "orijinal p" else cikti[(ad_img, ad_t)]
        r = istat[(ad_img, ad_t)]
        eksen[i, j].imshow(s, cmap="gray", vmin=0, vmax=255)       # aynı 0–255 ölçeği: parlaklık farkı görünür
        eksen[i, j].set_title(f"{ad_img}: {ad_t}\nort={r['ort']:.1f}  std={r['std']:.1f}  "
                              f"[{r['min']}, {r['maks']}]")
        eksen[i, j].axis("off")
fig.suptitle("Madde 6 — Orijinal, T1: 0,75·p ve T2: 0,75·p + 20 (hepsi aynı 0–255 gri ölçeğinde)", fontsize=14)
fig.tight_layout()
goster(fig, "m6_goruntuler.png")

# %% [markdown]
# ## Bölüm 7 — Histogramlar ve transfer eğrileri
#
# * Transfer eğrisi: giriş `p` → çıkış `s`. Köşegen (`s = p`) dönüşümsüz durumu gösterir. T1 ve T2 eğimi 0,75 olan
#   paralel doğrulardır; T2, T1'in 20 birim yukarı kaydırılmışıdır ve köşegeni `p = 80`'de keser.
# * Histogramlar: T1 histogramı orijinali 0,75 oranında **sıkıştırır** (0–191 aralığı), T2 aynı sıkıştırılmış şekli
#   20 birim **sağa kaydırır** (20–211). 256 giriş değeri 192 çıkış değerine düştüğü için bazı çıkış kutularına iki
#   giriş kutusu birden düşer: histogramda düzenli "tarak" (dişli) görünümü oluşur.

# %%
fig = plt.figure(figsize=(18, 10))
gs = fig.add_gridspec(2, 3)
e = fig.add_subplot(gs[:, 0])
e.plot(p_tum, p_tum, "--", color="gray", label="s = p (dönüşümsüz)")
renk_t = {"T1: s = 0.75·p": "tab:blue", "T2: s = 0.75·p + 20": "tab:red"}
for ad_t in DONUSUMLER:
    e.plot(p_tum, tablo[ad_t], color=renk_t[ad_t], lw=2, label=ad_t)
e.plot([80], [80], "ko")
e.annotate("sabit nokta p = 80\n(T2 için s = p)", (80, 80), (100, 40), arrowprops=dict(arrowstyle="->"))
e.axhline(255, color="k", lw=0.5)
e.set_xlim(0, 255); e.set_ylim(0, 260)
e.set_xlabel("giriş gri değeri p")
e.set_ylabel("çıkış gri değeri s")
e.set_title("Transfer eğrileri")
e.legend(loc="upper left")
e.grid(alpha=0.3)
x = np.arange(256)
for i, (ad_img, p) in enumerate(gri.items()):
    ax = fig.add_subplot(gs[i, 1])
    ax2 = fig.add_subplot(gs[i, 2])
    tum_h = []
    for ad_t, renk in [("orijinal p", "tab:gray")] + list(renk_t.items()):
        s = p if ad_t == "orijinal p" else cikti[(ad_img, ad_t)]
        h = cv2.calcHist([s], [0], None, [256], [0, 256]).ravel()
        assert np.array_equal(h.astype(np.int64), np.bincount(s.ravel(), minlength=256))
        tum_h.append(h)
        ax.plot(x, h, color=renk, lw=1.0, label=f"{ad_t} (ort {s.mean():.1f}, std {s.std():.1f})")
        ax2.step(x, h, where="mid", color=renk, lw=1.4, label=ad_t)
    ust = 1.25 * np.percentile(np.concatenate(tum_h), 99.5)    # tek tük çok yüksek tepeler ölçeği bozmasın
    ax.set_ylim(0, ust)
    ax.set_title(f"{ad_img}: histogramlar (üst üste; y ekseni {ust:,.0f}'de kesildi)")
    ax.set_xlabel("gri değer"); ax.set_ylabel("piksel sayısı"); ax.set_xlim(0, 255); ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    # Yakın plan: tarak etkisi ve 20'lik kayma
    ax2.set_xlim(60, 140)
    ax2.set_ylim(0, ust)
    ax2.set_title(f"{ad_img}: yakın plan 60–140 (tarak etkisi, 20'lik kayma)")
    ax2.set_xlabel("gri değer"); ax2.set_ylabel("piksel sayısı"); ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
fig.suptitle("Madde 6 — Transfer eğrileri ve histogramlar", fontsize=14)
fig.tight_layout()
goster(fig, "m6_transfer_ve_histogram.png")

# %% [markdown]
# ## Bölüm 8 — Yorum (Madde 6)
#
# Aşağıdaki hücre yorumda kullanılan sayıları bu çalıştırmadan yazdırır.

# %%
for ad_img in gri:
    o, t1, t2 = (istat[(ad_img, k)] for k in ["orijinal p", "T1: s = 0.75·p", "T2: s = 0.75·p + 20"])
    print(f"{ad_img}: ortalama {o['ort']:.2f} → T1 {t1['ort']:.2f} → T2 {t2['ort']:.2f} | "
          f"std {o['std']:.2f} → {t1['std']:.2f} → {t2['std']:.2f} | aralık [{o['min']},{o['maks']}] → "
          f"[{t1['min']},{t1['maks']}] → [{t2['min']},{t2['maks']}] | farklı değer {o['farkli']} → {t1['farkli']} → "
          f"{t2['farkli']}")

# %% [markdown]
# **Yorum (Madde 6):**
#
# * **T1: `s = 0,75·p`** tüm pikselleri (0 hariç) koyulaştırır ve **kontrastı %25 azaltır**. Ortalama astronaut'ta
#   114,97 → **86,23**, coffee'de 103,13 → **77,35** oldu (formülle beklenen 86,22 ve 77,35); standart sapma 75,04 → **56,27** ve
#   58,13 → **43,59** (tam olarak 0,75 katı). Gri aralık [0, 255] → **[0, 191]**'e daralır. 256 farklı giriş değeri yalnızca
#   **192** çıkış değerine eşlenir (64 çıkış değerine iki farklı giriş düşer) — bu birleşen değerler geri ayrılamaz, yani
#   dönüşüm **bilgi kaybettirir**.
# * **T2: `s = 0,75·p + 20`**, T1'in her pikselde **tam 20 birim** yukarı kaydırılmış hâlidir. Ortalama tam 20 artar
#   (astronaut **106,23**, coffee **97,35**), standart sapma T1 ile **aynıdır** (56,27 / 43,59): sabit eklemek parlaklığı değiştirir
#   ama kontrastı değiştirmez. Aralık **[20, 211]** olur: en koyu ton artık siyah değil koyu gridir (gölgeler açılır,
#   görüntü "puslu/soluk" görünür), en parlak ton 211'dir.
# * **İki çıktı birbirine göre:** fark görüntüsü `T2 − T1` her pikselde **yalnızca 20** değerini alır (benzersiz değerler: [20]).
#   Kırpılan piksel sayısı **0**'dır, çünkü T2'nin en büyük değeri 0,75·255 + 20 = 211,25 < 255 ve en küçüğü 20 > 0'dır;
#   kırpma için p > 313,3 gerekirdi. Ayrıca 20 tamsayı olduğundan yuvarlama da farkı bozmaz (`rint(x + 20) = rint(x) + 20`).
# * **T2 orijinale göre:** `20 − 0,25·p` farkı nedeniyle `p < 80` olan koyu pikseller aydınlanır, `p > 80` olanlar koyulaşır;
#   `p = 80` sabit noktadır (yuvarlama nedeniyle 78–82 arası değerler değişmez). Astronaut'ta **88 362** piksel aydınlandı,
#   **170 551** piksel koyulaştı, **3 231** piksel aynı kaldı; coffee'de sırasıyla 77 291 / 151 824 / 10 885. Piksellerin
#   yaklaşık üçte ikisi 80'den parlak olduğu için (p < 80 oranı 0,342 ve 0,340) +20'ye rağmen T2'nin ortalaması orijinalden
#   **düşüktür** (106,23 < 114,97; 97,35 < 103,13).
# * **Histogramlar:** T1 histogramı orijinali yatayda 0,75 oranında sıkıştırır; 256 → 192 eşlemesi nedeniyle her birkaç
#   kutuda bir iki giriş kutusu üst üste biner ve düzenli **tarak (dişli) deseni** oluşur. T2 histogramı aynı şeklin 20 sağa
#   kaymış hâlidir; astronaut'taki 0'daki büyük siyah tepe T2'de 20'ye taşınır ve 0–19 arası tamamen boş kalır.
# * **Transfer eğrileri:** iki dönüşüm de eğimi 0,75 olan paralel doğrulardır; eğimin 1'den küçük olması kontrast azalması,
#   y-ekseni kesişiminin 0 veya 20 olması parlaklık kaydırması demektir. T2 köşegeni (`s = p`) p = 80'de keser.
# * **Doğrulama ve yuvarlama:** iki dönüşüm de OpenCV `cv2.convertScaleAbs` ile **piksel piksel aynıdır** (maks. fark 0).
#   Yuvarlama kuralı önemlidir: "yarımı yukarı" (`floor(x + 0,5)`) kullanılsaydı ,5'te biten değerler nedeniyle astronaut'ta
#   29 556, coffee'de 29 133 piksel 1 gri seviye farklı çıkardı.
# * **Pratik anlam:** T1 aşırı parlak/kontrastlı bir görüntüyü genel olarak kısmak için, T2 ise kontrastı azaltırken gölgeleri
#   açmak (dinamik aralığı sıkıştırmak) için kullanılabilir; ikisi de 8 bitlik aralığın yalnızca %75'ini kullandığından
#   ayrıntı (ton sayısı) kaybı yaşanır.

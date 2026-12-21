# %% [markdown]
# # Hafta 7 — Fourier Dönüşümü (DFT / FFT) ve frekans uzayında filtreleme
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da, Dr. Ulaş Vural'ın
# isteği üzerine yapay zekâ (Claude) desteğiyle baştan yeniden yazılmıştır. Önceki grup sürümü git geçmişinde duruyor.
#
# | Madde | Konu |
# | --- | --- |
# | 1 | Verilen vektörü genlik, faz ve frekans/periyot ile dolduran sinüs fonksiyonu (uzunluk 2'nin kuvveti) |
# | 2 | Vektörün genliğine ve [0, 1] gürültü oranına göre gürültü ekleyen fonksiyon |
# | 3 | Gauss ve medyan filtreleri (kendi yazdığım), sonuçların yorumu |
# | 4 | Kendi DFT'im ve kendi radix-2 FFT'im; harmonik vektörü; gürültüsüz/gürültülü karşılaştırma |
# | 5 | 50 Hz / genlik 12 ve 30 Hz / genlik 5 gürültülü sinyaller, ayrı ayrı ve toplam DFT analizi |
# | 6 | Eşik altındaki harmonikleri silip ters dönüşümle sinyali yeniden üreten frekans filtresi |
# | 7 | 2 boyutlu DFT: resim alır, harmonik matrisi döndürür |
# | 8 | Gauss ve tuz-biber gürültüsü fonksiyonları; harmonik matrislerin orijinalle kıyası |
# | 9 | Ters 2D DFT, ZMNCC ve diğer piksel yakınlık ölçütleri (rapor) |
# | 10 | Low-pass, high-pass, band-pass, band-reject filtreleri; gürültüye, kenarlara ve parlaklığa etkisi |
#
# Kütüphane FFT'si (`np.fft`) yalnızca **doğrulama** için kullanılır; bütün dönüşümler kendi fonksiyonlarımla yapılır.

# %%
from pathlib import Path
import json
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np

KLASOR = Path('.') if Path.cwd().name == 'week7' else Path('week7')
if not KLASOR.is_dir():
    KLASOR = Path('.')
VARLIK = KLASOR / 'assets'
CIKTI = KLASOR / 'results'
CIKTI.mkdir(exist_ok=True)
rng = np.random.default_rng(2026)      # bütün gürültüler bu üreteçten: sonuçlar her çalıştırmada aynı
plt.rcParams.update({'figure.dpi': 80, 'axes.titlesize': 10, 'axes.grid': True, 'grid.alpha': 0.3})
olcumler = {}


def kaydet(ad):
    plt.savefig(CIKTI / ad, dpi=80, bbox_inches='tight')


def ikinin_kuvveti_mi(n):
    return n > 0 and (n & (n - 1)) == 0

# %% [markdown]
# ## Madde 1 — Verilen vektörü sinüs değerleriyle dolduran fonksiyon
#
# Fonksiyon **dışarıdan verilen** bir vektörü yerinde (in-place) doldurur; vektörün uzunluğu 2'nin kuvveti değilse hata
# verir. Frekans ya da periyot (ikisinden biri) verilebilir. Vektörün elemanları `fs` örnekleme frekansıyla alınmış
# örneklerdir: `x[n] = A · sin(2π f n / fs + φ)`.

# %%
def sinus_doldur(vektor, genlik, faz, frekans=None, periyot=None, fs=512.0):
    """`vektor`ü A·sin(2π f t + φ) değerleriyle yerinde doldurur ve aynı vektörü döndürür.

    frekans (Hz) ya da periyot (s) verilmelidir; t = n / fs.
    """
    if not ikinin_kuvveti_mi(len(vektor)):
        raise ValueError(f'vektör uzunluğu 2\'nin kuvveti olmalı, {len(vektor)} verildi')
    if (frekans is None) == (periyot is None):
        raise ValueError('frekans ya da periyottan yalnızca biri verilmeli')
    f = frekans if frekans is not None else 1.0 / periyot
    n = np.arange(len(vektor))
    vektor[:] = genlik * np.sin(2 * np.pi * f * n / fs + faz)
    return vektor


N, FS = 512, 512.0                     # 1 saniyelik sinyal, 1 Hz frekans çözünürlüğü
zaman = np.arange(N) / FS
temiz = sinus_doldur(np.empty(N), genlik=4.0, faz=np.pi / 3, frekans=6.0, fs=FS)
ayni_periyotla = sinus_doldur(np.empty(N), genlik=4.0, faz=np.pi / 3, periyot=1 / 6.0, fs=FS)
print('periyotla doldurulan vektör frekansla doldurulanla aynı mı:', np.allclose(temiz, ayni_periyotla))
try:
    sinus_doldur(np.empty(500), 1, 0, frekans=1)
except ValueError as hata:
    print('500 elemanlı vektör reddedildi:', hata)

ince_zaman = np.linspace(0, 1, 4000, endpoint=False)
fig, eksen = plt.subplots(2, 1, figsize=(13, 6.5))
eksen[0].stem(np.arange(64), temiz[:64], basefmt=' ')
eksen[0].set_title('Doldurulan vektörün ilk 64 elemanı (n = 0 … 63)')
eksen[0].set_xlabel('indis n')
eksen[1].plot(ince_zaman, 4 * np.sin(2 * np.pi * 6 * ince_zaman + np.pi / 3), color='0.6', lw=3, label='sürekli sinüs')
eksen[1].plot(zaman, temiz, '.', ms=3, color='C3', label='vektör örnekleri (512)')
eksen[1].set_title('A = 4, f = 6 Hz (T = 0,167 s), φ = π/3, fs = 512 Hz')
eksen[1].set_xlabel('zaman (s)')
eksen[1].legend(loc='upper right')
plt.tight_layout()
kaydet('m1_sinus.png')
plt.show()

# %% [markdown]
# ## Madde 2 — Genliğe ve gürültü oranına göre gürültü ekleme
#
# Vektörün genliği `A = max|x|` olarak ölçülür. Her elemana `N(0, (oran · A)²)` dağılımından bağımsız bir değer eklenir:
# oran 0 ise vektör değişmez, oran 1 ise gürültünün standart sapması sinyalin tepe değerine eşittir.
# Fonksiyon girdiyi değiştirmez, yeni bir vektör döndürür.

# %%
def gurultu_ekle(vektor, oran, uretec=rng):
    if not 0.0 <= oran <= 1.0:
        raise ValueError('gürültü oranı [0, 1] aralığında olmalı')
    genlik = np.max(np.abs(vektor))
    return vektor + uretec.normal(0.0, oran * genlik, size=len(vektor))


ORAN = 0.3
gurultulu = gurultu_ekle(temiz, ORAN)
fig, eksen = plt.subplots(1, 1, figsize=(13, 4))
eksen.plot(zaman, gurultulu, color='C1', lw=0.8, label=f'gürültülü (oran {ORAN}, σ = {ORAN * 4:.1f})')
eksen.plot(zaman, temiz, color='k', lw=1.5, label='temiz')
eksen.set_xlabel('zaman (s)')
eksen.legend(loc='upper right')
eksen.set_title('Madde 2: gürültü eklenmiş vektör')
kaydet('m2_gurultu.png')
plt.show()

fig, eksen = plt.subplots(1, 4, figsize=(15, 2.8), sharey=True)
for e, oran in zip(eksen, (0.0, 0.1, 0.5, 1.0)):
    e.plot(zaman[:128], gurultu_ekle(temiz, oran)[:128], lw=0.8)
    e.set_title(f'oran = {oran}')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Madde 3 — Gauss ve medyan filtreleriyle temizleme
#
# İki filtreyi de kendim yazdım (kenarlar yansıtılarak dolduruldu) ve SciPy sonuçlarıyla karşılaştırarak doğruladım.
# * **Gauss filtresi:** `g[k] ∝ exp(−k² / 2σ²)`, `|k| ≤ 3σ`, toplamı 1'e normalize edilmiş çekirdekle konvolüsyon.
# * **Medyan filtresi:** `w` genişliğinde kayan pencerenin ortanca değeri.
#
# Başarıyı temiz sinyale göre **RMSE** ile ölçüyorum ve birkaç parametreyi tarıyorum.

# %%
from scipy.ndimage import gaussian_filter1d, median_filter


def gauss_filtre(x, sigma):
    yaricap = int(np.ceil(3 * sigma))
    k = np.arange(-yaricap, yaricap + 1)
    cekirdek = np.exp(-k ** 2 / (2 * sigma ** 2))
    cekirdek /= cekirdek.sum()
    dolu = np.pad(x, yaricap, mode='symmetric')
    return np.convolve(dolu, cekirdek, mode='valid')


def medyan_filtre(x, genislik):
    yarim = genislik // 2
    dolu = np.pad(x, yarim, mode='symmetric')
    pencereler = np.lib.stride_tricks.sliding_window_view(dolu, genislik)
    return np.median(pencereler, axis=1)


print('Gauss filtresi, SciPy ile en büyük fark:',
      np.abs(gauss_filtre(gurultulu, 4) - gaussian_filter1d(gurultulu, 4, mode='reflect', truncate=3)).max())
print('Medyan filtresi, SciPy ile en büyük fark:',
      np.abs(medyan_filtre(gurultulu, 15) - median_filter(gurultulu, 15, mode='reflect')).max())


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


print(f'\nGürültülü sinyalin RMSE\'si: {rmse(gurultulu, temiz):.3f}')
for s in (1, 2, 4, 8, 16):
    print(f'  Gauss σ = {s:2d}: RMSE {rmse(gauss_filtre(gurultulu, s), temiz):.3f}')
for w in (3, 7, 15, 31, 61):
    print(f'  Medyan w = {w:2d}: RMSE {rmse(medyan_filtre(gurultulu, w), temiz):.3f}')

SIGMA, PENCERE = 4, 15
gauss_temiz = gauss_filtre(gurultulu, SIGMA)
medyan_temiz = medyan_filtre(gurultulu, PENCERE)
olcumler['m3'] = {'gurultulu_rmse': rmse(gurultulu, temiz), 'gauss_rmse': rmse(gauss_temiz, temiz),
                  'medyan_rmse': rmse(medyan_temiz, temiz)}

fig, eksen = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
for e, (cikti, ad) in zip(eksen, [(gauss_temiz, f'Gauss σ = {SIGMA}'), (medyan_temiz, f'Medyan w = {PENCERE}')]):
    e.plot(zaman, gurultulu, color='C1', lw=0.6, alpha=0.5, label='gürültülü')
    e.plot(zaman, temiz, 'k--', lw=1.2, label='temiz')
    e.plot(zaman, cikti, color='C0', lw=1.8, label=f'{ad}: RMSE {rmse(cikti, temiz):.3f}')
    e.legend(loc='upper right')
eksen[1].set_xlabel('zaman (s)')
plt.tight_layout()
kaydet('m3_gauss_medyan.png')
plt.show()

# %% [markdown]
# ### Madde 3 — Yorum
#
# * Eklenen gürültü Gauss dağılımlı ve her örnekte bağımsız (beyaz) olduğu için **Gauss filtresi** bu duruma uygun:
#   komşu örneklerin ağırlıklı ortalaması gürültünün varyansını düşürür, sinüs ise yavaş değiştiği için az bozulur.
#   σ büyüdükçe gürültü azalır ama sinüsün tepeleri de basıklaşır (genlik kaybı); tarama bu yüzden ortada bir minimum verir.
# * **Medyan filtresi** de gürültüyü azaltıyor ama aynı RMSE'ye ulaşmak için daha geniş pencere istiyor ve çıktıda
#   basamaklı, düz parçalar bırakıyor; tepe ve çukurlarda sinüsü kırpıyor. Medyan, tek tük büyük sıçramalara (darbe /
#   tuz-biber gürültüsü) karşı güçlüdür, çünkü bu değerleri ortalamaya katmadan atar; her örneği biraz bozan Gauss
#   gürültüsünde ise ortalama alan filtre daha verimlidir.

# %% [markdown]
# ## Madde 4 — DFT ile frekans uzayı ve harmonik vektörü
#
# İki fonksiyon yazdım:
# * `dft(x)`: tanımdan, `X[k] = Σ x[n] · e^{−j2πkn/N}`; her `k` için bir döngü adımı (O(N²)).
# * `fft(x)`: aynı sonucu veren **radix-2 Cooley–Tukey** algoritması; uzunluğun 2'nin kuvveti olması zaten bunun için
#   gerekir. Bit-ters sıralama + `log₂N` kelebek (butterfly) aşaması, O(N log N).
#
# **Harmonik vektörü:** `k = 0 … N/2` için her frekanstaki sinüs bileşeninin genliği:
# `H[0] = |X[0]| / N` (ortalama), `H[k] = 2|X[k]| / N` (`0 < k < N/2`). Bu ölçekte bir sinüsün pikinin yüksekliği
# doğrudan kendi genliğidir.

# %%
def dft(x):
    x = np.asarray(x, dtype=complex)
    n_sayisi = len(x)
    if not ikinin_kuvveti_mi(n_sayisi):
        raise ValueError('uzunluk 2\'nin kuvveti olmalı')
    n = np.arange(n_sayisi)
    X = np.empty(n_sayisi, complex)
    for k in range(n_sayisi):
        X[k] = np.sum(x * np.exp(-2j * np.pi * k * n / n_sayisi))
    return X


def fft(x):
    """İteratif radix-2 FFT. Son eksen boyunca çalışır (2B dizilerde her satıra ayrı ayrı)."""
    x = np.asarray(x, dtype=complex)
    n_sayisi = x.shape[-1]
    if not ikinin_kuvveti_mi(n_sayisi):
        raise ValueError('uzunluk 2\'nin kuvveti olmalı')
    bit = int(np.log2(n_sayisi))
    ters = np.zeros(n_sayisi, dtype=int)
    for i in range(bit):                                   # bit-ters sıralama indeksleri
        ters |= ((np.arange(n_sayisi) >> i) & 1) << (bit - 1 - i)
    X = x[..., ters].copy()
    boy = 2
    while boy <= n_sayisi:
        w = np.exp(-2j * np.pi * np.arange(boy // 2) / boy)
        X = X.reshape(*X.shape[:-1], n_sayisi // boy, boy)
        ust, alt = X[..., :boy // 2], X[..., boy // 2:] * w
        X = np.concatenate([ust + alt, ust - alt], axis=-1).reshape(*x.shape[:-1], n_sayisi)
        boy *= 2
    return X


def ifft(X):
    """Ters dönüşüm: x = conj(FFT(conj(X))) / N."""
    X = np.asarray(X, dtype=complex)
    return np.conj(fft(np.conj(X))) / X.shape[-1]


def harmonik_vektor(x, donusum=fft):
    X = donusum(x)
    n_sayisi = len(x)
    H = 2 * np.abs(X[:n_sayisi // 2 + 1]) / n_sayisi
    H[0] /= 2
    H[-1] /= 2
    return H


x_deneme = rng.normal(size=N)
print('dft  ile np.fft.fft farkı :', np.abs(dft(x_deneme) - np.fft.fft(x_deneme)).max())
print('fft  ile np.fft.fft farkı :', np.abs(fft(x_deneme) - np.fft.fft(x_deneme)).max())
print('ifft(fft(x)) − x          :', np.abs(ifft(fft(x_deneme)) - x_deneme).max())
for n_dene in (512, 2048):
    v = rng.normal(size=n_dene)
    t0 = time.perf_counter(); dft(v); t_dft = time.perf_counter() - t0
    t0 = time.perf_counter(); fft(v); t_fft = time.perf_counter() - t0
    print(f'N = {n_dene}: kendi DFT {1000 * t_dft:7.1f} ms, kendi FFT {1000 * t_fft:5.2f} ms')

H_temiz = harmonik_vektor(temiz, dft)
H_gurultulu = harmonik_vektor(gurultulu, dft)
frekanslar = np.arange(N // 2 + 1) * FS / N
taban = np.median(H_gurultulu[frekanslar > 20])
print(f'\nTemiz sinyal: tepe {frekanslar[np.argmax(H_temiz)]:.0f} Hz, genlik {H_temiz.max():.3f}; '
      f'diğer harmoniklerin en büyüğü {np.sort(H_temiz)[-2]:.1e}')
print(f'Gürültülü sinyal: tepe {frekanslar[np.argmax(H_gurultulu)]:.0f} Hz, genlik {H_gurultulu.max():.3f}; '
      f'gürültü tabanı (medyan) {taban:.3f}')
olcumler['m4'] = {'temiz_tepe': float(H_temiz.max()), 'gurultulu_tepe': float(H_gurultulu.max()),
                  'gurultu_tabani': float(taban)}

fig, eksen = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
for e, H, ad in [(eksen[0], H_temiz, 'gürültüsüz'), (eksen[1], H_gurultulu, f'gürültülü (oran {ORAN})')]:
    e.vlines(frekanslar, 0, H, color='C0', lw=1)
    e.set_title(f'Harmonik vektörü, {ad}')
    e.set_xlabel('frekans (Hz)')
    e.set_xlim(0, 60)
eksen[0].set_ylabel('genlik')
plt.tight_layout()
kaydet('m4_harmonik.png')
plt.show()

# %% [markdown]
# ### Madde 4 — Yorum
#
# * Gürültüsüz sinyalde harmonik vektöründe yalnızca **6 Hz**'de bir çizgi var ve yüksekliği sinüsün genliği olan **4**.
#   Sinyal tam 6 periyot içerdiği için enerji başka hiçbir frekansa sızmıyor (diğer değerler sayısal hata düzeyinde).
# * Gürültülü sinyalde 6 Hz pikinin yüksekliği yaklaşık aynı kalıyor, ama bütün frekanslarda gürültü tabanı oluşuyor.
#   Beyaz gürültünün gücü bütün frekanslara eşit dağıldığı için taban düz; sinyal ise tek bir frekansta toplandığı için
#   tabanın çok üstünde kalıyor. Zaman uzayında sinüsü güçlükle seçebiliyorken frekans uzayında ayırmak kolay; bu,
#   Madde 6'daki eşik filtresinin dayandığı fikir.
# * Kendi DFT'im ve kendi FFT'im `np.fft.fft` ile 1e-10 düzeyinde aynı; FFT, N büyüdükçe DFT'den yüzlerce kat hızlı.

# %% [markdown]
# ## Madde 5 — 50 Hz / genlik 12 ve 30 Hz / genlik 5 sinyaller
#
# Nyquist kuralına göre 50 Hz'i örneklemek için `fs > 100 Hz` gerekir; `fs = 512 Hz` ve `N = 512` ile çözünürlük 1 Hz.
# İki sinyale de Madde 2'deki fonksiyonla **0,2** oranında gürültü ekliyorum (her biri kendi genliğine göre).

# %%
s50 = gurultu_ekle(sinus_doldur(np.empty(N), 12, 0.0, frekans=50, fs=FS), 0.2)
s30 = gurultu_ekle(sinus_doldur(np.empty(N), 5, np.pi / 6, frekans=30, fs=FS), 0.2)
s50_temiz = sinus_doldur(np.empty(N), 12, 0.0, frekans=50, fs=FS)
s30_temiz = sinus_doldur(np.empty(N), 5, np.pi / 6, frekans=30, fs=FS)
toplam = s50 + s30
toplam_temiz = s50_temiz + s30_temiz

H50, H30, Htop = harmonik_vektor(s50), harmonik_vektor(s30), harmonik_vektor(toplam)
for ad, H in [('50 Hz sinyali', H50), ('30 Hz sinyali', H30), ('toplam', Htop)]:
    en_buyuk_iki = np.argsort(H)[-2:][::-1]
    print(f'{ad:14s}: en büyük harmonikler ' +
          ', '.join(f'{frekanslar[i]:.0f} Hz → {H[i]:.2f}' for i in en_buyuk_iki))

fig, eksen = plt.subplots(3, 2, figsize=(15, 9), gridspec_kw={'width_ratios': [1.4, 1]})
for satir_no, (sinyal, H, ad) in enumerate([(s50, H50, '50 Hz, A = 12'), (s30, H30, '30 Hz, A = 5'),
                                             (toplam, Htop, 'toplam sinyal')]):
    eksen[satir_no, 0].plot(zaman[:128], sinyal[:128], lw=1)
    eksen[satir_no, 0].set_title(f'{ad} (ilk 0,25 s)')
    eksen[satir_no, 1].vlines(frekanslar, 0, H, lw=1.2, color='C3' if satir_no == 2 else 'C0')
    eksen[satir_no, 1].set_xlim(0, 100)
    eksen[satir_no, 1].set_title(f'{ad}: harmonik vektörü')
eksen[2, 0].set_xlabel('zaman (s)')
eksen[2, 1].set_xlabel('frekans (Hz)')
plt.tight_layout()
kaydet('m5_iki_sinyal.png')
plt.show()

# %% [markdown]
# ### Madde 5 — Yorum
#
# * Her sinyalin harmonik vektöründe kendi frekansında, kendi genliğine yakın tek bir pik var (≈ 12 ve ≈ 5).
# * DFT doğrusaldır: toplam sinyalin harmonik vektörü iki pikin ikisini birden, yerlerini ve yüksekliklerini koruyarak
#   gösterir. Zaman uzayında iki sinüsün toplamı karmaşık bir dalga gibi görünürken frekans uzayında iki bileşen
#   birbirinden açıkça ayrılır. İki gürültü de toplanır; tabanın yüksekliği iki gürültünün güçlerinin toplamına göre artar.

# %% [markdown]
# ## Madde 6 — Eşik tabanlı frekans filtresi ve sinyalin yeniden üretilmesi
#
# Filtre: FFT → harmonik genliği `eşik`in altında kalan bütün katsayıları (ve simetrik eşlerini) sıfırla → ters FFT.
# Kompleks katsayının kendisi korunduğu için kalan bileşenlerin fazı da korunur. Eşiği otomatik seçmek için gürültü
# tabanının (harmonik vektörünün medyanı) 4 katını kullanıyorum; sabit eşikleri de deniyorum.

# %%
def frekans_filtresi(x, esik=None):
    """Harmonik genliği eşiğin altındaki bileşenleri siler; (yeniden üretilen sinyal, kullanılan eşik) döndürür."""
    n_sayisi = len(x)
    X = fft(x)
    genlik = 2 * np.abs(X) / n_sayisi
    genlik[0] /= 2
    if esik is None:
        esik = 4 * np.median(genlik[:n_sayisi // 2])
    X_filtreli = np.where(genlik >= esik, X, 0)
    return ifft(X_filtreli).real, esik


print(f'{"sinyal":12s} {"eşik":>6s} {"kalan bileşen":>14s} {"RMSE önce":>10s} {"RMSE sonra":>11s}')
sonuclar6 = {}
for ad, sinyal, dogru in [('50 Hz', s50, s50_temiz), ('30 Hz', s30, s30_temiz), ('toplam', toplam, toplam_temiz)]:
    geri, esik = frekans_filtresi(sinyal)
    kalan = int(np.sum(harmonik_vektor(sinyal) >= esik))
    sonuclar6[ad] = (geri, esik)
    print(f'{ad:12s} {esik:6.2f} {kalan:14d} {rmse(sinyal, dogru):10.3f} {rmse(geri, dogru):11.3f}')
    olcumler.setdefault('m6', {})[ad] = {'esik': float(esik), 'rmse_once': rmse(sinyal, dogru),
                                         'rmse_sonra': rmse(geri, dogru)}

esikler = np.linspace(0, 8, 81)
hatalar = [rmse(frekans_filtresi(toplam, e)[0], toplam_temiz) for e in esikler]

fig = plt.figure(figsize=(15, 8))
duzen = fig.add_gridspec(2, 2, width_ratios=[1.6, 1])
e = fig.add_subplot(duzen[0, 0])
geri, esik = sonuclar6['toplam']
e.plot(zaman[:128], toplam[:128], color='C1', lw=0.7, alpha=0.6, label='gürültülü toplam')
e.plot(zaman[:128], toplam_temiz[:128], 'k--', lw=1.2, label='gürültüsüz toplam')
e.plot(zaman[:128], geri[:128], color='C2', lw=1.6, label=f'filtrelenmiş (eşik {esik:.2f})')
e.legend(loc='upper right', fontsize=8)
e.set_title('Toplam sinyal: zaman uzayı (ilk 0,25 s)')
e = fig.add_subplot(duzen[1, 0])
e.vlines(frekanslar, 0, harmonik_vektor(toplam), color='0.6', lw=1, label='önce')
e.vlines(frekanslar, 0, harmonik_vektor(geri), color='C2', lw=2, label='sonra')
e.axhline(esik, color='C3', ls='--', label='eşik')
e.set_xlim(0, 120)
e.set_xlabel('frekans (Hz)')
e.legend()
e = fig.add_subplot(duzen[:, 1])
e.plot(esikler, hatalar)
e.axhline(rmse(toplam, toplam_temiz), color='C1', ls=':', label='filtresiz')
e.axvline(esik, color='C3', ls='--', label='otomatik eşik')
e.set_xlabel('eşik (genlik)')
e.set_ylabel('RMSE (gürültüsüz toplama göre)')
e.set_title('Eşik taraması')
e.legend()
plt.tight_layout()
kaydet('m6_frekans_filtresi.png')
plt.show()

# %% [markdown]
# ### Madde 6 — Yorum
#
# * Otomatik eşik, toplam sinyalde yalnızca 30 Hz ve 50 Hz bileşenlerini bırakıyor; yeniden üretilen sinyal gürültüsüz
#   toplamın neredeyse üstüne oturuyor ve RMSE birkaç kat düşüyor. Kalan küçük hata, 30 ve 50 Hz frekanslarına düşen
#   gürültü payıdır; bu kısım sinyalden ayırt edilemez.
# * Eşik taraması iki uç durumu gösteriyor: eşik 0 iken hiçbir şey silinmez (hata = filtresiz hata); eşik gürültü
#   tabanının biraz üstüne çıkınca hata hızla düşer; eşik 30 Hz bileşeninin genliğini (≈ 5,2) aşınca o bileşen de silinir ve hata yeniden büyür.
#   Yani eşik, gürültü tabanı ile en zayıf gerçek bileşen arasında seçilmelidir.

# %% [markdown]
# ## Madde 7 — 2 boyutlu DFT
#
# 2B DFT ayrılabilir: önce her satıra, sonra her sütuna 1B dönüşüm uygulanır. Fonksiyonum Madde 4'teki `fft`'yi
# satırlara uygular, matrisi çevirip aynı işi sütunlara yapar. **Harmonik matrisi** `|F(u, v)|`'dir; gösterim için
# merkeze kaydırıp (`kaydir`, kendi yazdığım fftshift) `log(1 + |F|)` olarak çiziyorum.
#
# Test resmi: astronot fotoğrafı (256 × 256, gri; kaynak `assets/README.md`).

# %%
def dft2(resim):
    """Kendi 2B DFT'im: kompleks katsayı matrisi."""
    F = fft(np.asarray(resim, dtype=float))         # satırlar
    return fft(F.T).T                                # sütunlar


def idft2(F):
    return ifft(ifft(F).T).T


def kaydir(F):
    """Sıfır frekansı matrisin ortasına taşır."""
    m, n = F.shape
    return np.roll(np.roll(F, m // 2, axis=0), n // 2, axis=1)


def harmonik_matris(resim):
    """Resmi alır, kaydırılmış genlik (harmonik) matrisini döndürür."""
    return np.abs(kaydir(dft2(resim)))


resim = cv2.imread(str(VARLIK / 'astronaut_gri_256.png'), cv2.IMREAD_GRAYSCALE).astype(float) / 255.0
F_resim = dft2(resim)
print('2B DFT, np.fft.fft2 ile en büyük fark:', np.abs(F_resim - np.fft.fft2(resim)).max())
print('ters 2B DFT ile geri dönüş hatası   :', np.abs(idft2(F_resim).real - resim).max())

H_resim = harmonik_matris(resim)
fig, eksen = plt.subplots(1, 3, figsize=(15, 4.6))
eksen[0].imshow(resim, cmap='gray')
eksen[0].set_title('Resim (256 × 256)')
g = eksen[1].imshow(np.log1p(H_resim), cmap='inferno')
eksen[1].set_title('Harmonik matrisi, log(1 + |F|), merkez = DC')
fig.colorbar(g, ax=eksen[1], fraction=0.046)
eksen[2].imshow(np.angle(kaydir(F_resim)), cmap='twilight')
eksen[2].set_title('Faz matrisi')
for e in eksen:
    e.axis('off')
    e.grid(False)
plt.tight_layout()
kaydet('m7_dft2.png')
plt.show()

# %% [markdown]
# Merkezdeki parlak nokta DC bileşeni (ortalama parlaklık); enerjinin çoğu düşük frekanslarda, merkez çevresinde.
# Merkezden geçen yatay ve dikey parlak çizgiler resmin kenarlarındaki süreksizlikten (DFT resmi periyodik kabul eder) ve
# resimdeki dikey/yatay kenarlardan gelir; çapraz uzanan izler fotoğraftaki eğik kenarlara diktir.

# %% [markdown]
# ## Madde 8 — Gauss ve tuz-biber gürültüsü; harmonik matrislerin karşılaştırılması
#
# * `gauss_gurultusu(resim, sigma)`: her piksele `N(0, σ²)` ekler, [0, 1]'e kırpar.
# * `tuz_biber(resim, oran, tuz_payi=0.5)`: piksellerin `oran` kadarını rastgele seçer; bunların `tuz_payi` kadarı 1
#   (beyaz), kalanı 0 (siyah) olur. Aynı piksel iki kez seçilmez.
#
# Karşılaştırmayı hem görsel (log genlik ve log oran haritası) hem sayısal yapıyorum: **radyal ortalama genlik**, yani
# merkezden aynı uzaklıktaki frekansların ortalama genliği.

# %%
def gauss_gurultusu(resim, sigma, uretec=rng):
    return np.clip(resim + uretec.normal(0.0, sigma, resim.shape), 0.0, 1.0)


def tuz_biber(resim, oran, tuz_payi=0.5, uretec=rng):
    cikti = resim.copy()
    adet = int(round(oran * resim.size))
    secilen = uretec.choice(resim.size, size=adet, replace=False)
    tuz_adet = int(round(tuz_payi * adet))
    cikti.flat[secilen[:tuz_adet]] = 1.0
    cikti.flat[secilen[tuz_adet:]] = 0.0
    return cikti


def radyal_ortalama(H):
    m, n = H.shape
    y, x = np.indices(H.shape)
    r = np.hypot(y - m // 2, x - n // 2).astype(int)
    return np.bincount(r.ravel(), H.ravel()) / np.bincount(r.ravel())


GAUSS_SIGMA, SP_ORAN = 0.08, 0.04
resim_gauss = gauss_gurultusu(resim, GAUSS_SIGMA)
resim_sp = tuz_biber(resim, SP_ORAN)
H_gauss, H_sp = harmonik_matris(resim_gauss), harmonik_matris(resim_sp)

fig, eksen = plt.subplots(3, 3, figsize=(15, 14))
for i, (r, H, ad) in enumerate([(resim, H_resim, 'orijinal'), (resim_gauss, H_gauss, f'Gauss σ = {GAUSS_SIGMA}'),
                                (resim_sp, H_sp, f'tuz-biber %{100 * SP_ORAN:.0f}')]):
    eksen[i, 0].imshow(r, cmap='gray', vmin=0, vmax=1)
    eksen[i, 0].set_title(ad)
    eksen[i, 1].imshow(np.log1p(H), cmap='inferno', vmin=0, vmax=np.log1p(H_resim).max())
    eksen[i, 1].set_title(f'{ad}: harmonik matrisi (log)')
    if i == 0:
        eksen[i, 2].imshow(np.log1p(H_resim), cmap='inferno')
        eksen[i, 2].set_title('karşılaştırma için orijinal')
    else:
        g = eksen[i, 2].imshow(np.log10((H + 1e-9) / (H_resim + 1e-9)), cmap='coolwarm', vmin=-2, vmax=2)
        eksen[i, 2].set_title(f'log10(|F_gürültülü| / |F_orijinal|)')
        fig.colorbar(g, ax=eksen[i, 2], fraction=0.046)
for e in eksen.flat:
    e.axis('off')
    e.grid(False)
plt.tight_layout()
kaydet('m8_gurultu_spektrum.png')
plt.show()

fig, e = plt.subplots(figsize=(10, 4.5))
for H, ad in [(H_resim, 'orijinal'), (H_gauss, f'Gauss σ = {GAUSS_SIGMA}'), (H_sp, f'tuz-biber %{100 * SP_ORAN:.0f}')]:
    e.semilogy(radyal_ortalama(H)[:128], label=ad)
e.set_xlabel('merkeze uzaklık (frekans indisi)')
e.set_ylabel('ortalama genlik')
e.set_title('Radyal ortalama genlik')
e.legend()
kaydet('m8_radyal_genlik.png')
plt.show()

oran_dc = (H_gauss[128, 128] / H_resim[128, 128], H_sp[128, 128] / H_resim[128, 128])
yuksek = radyal_ortalama(H_resim)[100:128].mean()
print(f'DC (ortalama parlaklık) oranı: Gauss {oran_dc[0]:.4f}, tuz-biber {oran_dc[1]:.4f}')
print(f'Yüksek frekans (r = 100–127) ortalama genlik: orijinal {yuksek:.2f}, '
      f'Gauss {radyal_ortalama(H_gauss)[100:128].mean():.2f}, tuz-biber {radyal_ortalama(H_sp)[100:128].mean():.2f}')
olcumler['m8'] = {'dc_orani_gauss': float(oran_dc[0]), 'dc_orani_sp': float(oran_dc[1])}

# %% [markdown]
# ### Madde 8 — Yorum
#
# * İki gürültü de resmin **düşük frekanslı** yapısını (merkez) neredeyse hiç değiştirmiyor: DC oranı ~1, oran haritası
#   merkezde beyaz.
# * **Yüksek frekanslarda** ise fark büyük: doğal bir fotoğrafın genliği frekansla hızla azalırken bağımsız piksel
#   gürültüsü bütün frekanslara eşit dağılır. Bu yüzden radyal eğride gürültülü resimlerin eğrisi belirli bir frekanstan
#   sonra düzleşip bir "taban" oluşturuyor; oran haritası kenarlara doğru kırmızılaşıyor.
# * Tuz-biber gürültüsünün tabanı, bu ayarlarda Gauss'unkinden yüksek: değişen piksel az ama her biri 0 ya da 1'e
#   sıçradığı için enerjisi büyük. Tuz ve biber eşit olduğundan ortalama parlaklık neredeyse aynı kalıyor.

# %% [markdown]
# ## Madde 9 — Ters 2B DFT, ZMNCC ve piksel yakınlık ölçütleri
#
# Gürültülü resimlerin DFT katsayılarına ters 2B DFT uygulayarak resme dönüyorum: (a) katsayılara hiç dokunmadan,
# (b) Gauss gürültüsü için yumuşak bir alçak geçiren maske (Gauss, `D0 = 40`) uygulayarak, (c) tuz-biber için aynı
# maskeyle. Sonuçları orijinal resimle **ZMNCC** (sıfır ortalamalı normalize çapraz korelasyon) ile ölçüyorum:
#
# $$\mathrm{ZMNCC}(I, J) = \frac{\sum (I - \bar I)(J - \bar J)}{\sqrt{\sum (I - \bar I)^2 \sum (J - \bar J)^2}} \in [-1, 1]$$
#
# Karşılaştırma için MSE, PSNR, MAE ve SSIM'i de (kendi yazdığım, 7 × 7 Gauss pencereli) hesaplıyorum.

# %%
def zmncc(a, b):
    a0, b0 = a - a.mean(), b - b.mean()
    return float(np.sum(a0 * b0) / np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0)))


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def psnr(a, b, tepe=1.0):
    return float(10 * np.log10(tepe ** 2 / mse(a, b)))


def ssim(a, b, tepe=1.0):
    c1, c2 = (0.01 * tepe) ** 2, (0.03 * tepe) ** 2
    bulanik = lambda z: cv2.GaussianBlur(z, (7, 7), 1.5)
    ma, mb = bulanik(a), bulanik(b)
    va, vb = bulanik(a * a) - ma ** 2, bulanik(b * b) - mb ** 2
    kov = bulanik(a * b) - ma * mb
    harita = ((2 * ma * mb + c1) * (2 * kov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))
    return float(harita.mean())


def gauss_alcak_maske(boyut, d0):
    m, n = boyut
    y, x = np.indices(boyut)
    D2 = (y - m // 2) ** 2 + (x - n // 2) ** 2
    return np.exp(-D2 / (2 * d0 ** 2))


maske40 = kaydir(gauss_alcak_maske(resim.shape, 40))   # kaydırılmamış (DC köşede) DFT ile çarpmak için
# (kaydir iki kez uygulanınca 256 gibi çift boyutta kendi tersidir)
uretilen = {
    'Gauss, doğrudan ters DFT': idft2(dft2(resim_gauss)).real,
    'Gauss, alçak geçiren + ters DFT': idft2(dft2(resim_gauss) * maske40).real,
    'Tuz-biber, doğrudan ters DFT': idft2(dft2(resim_sp)).real,
    'Tuz-biber, alçak geçiren + ters DFT': idft2(dft2(resim_sp) * maske40).real,
    'Tuz-biber, medyan 3×3 (karşılaştırma)': cv2.medianBlur((resim_sp * 255).astype(np.uint8), 3) / 255.0,
}
print(f'{"yöntem":40s} {"ZMNCC":>7s} {"MSE":>8s} {"PSNR dB":>8s} {"MAE":>7s} {"SSIM":>6s}')
tablo9 = {}
for ad, r in uretilen.items():
    tablo9[ad] = {'zmncc': zmncc(resim, r), 'mse': mse(resim, r), 'psnr': psnr(resim, r),
                  'mae': float(np.mean(np.abs(resim - r))), 'ssim': ssim(resim, np.clip(r, 0, 1))}
    t = tablo9[ad]
    print(f'{ad:40s} {t["zmncc"]:7.4f} {t["mse"]:8.5f} {t["psnr"]:8.2f} {t["mae"]:7.4f} {t["ssim"]:6.3f}')
olcumler['m9'] = tablo9

# Parlaklık/kontrast değişiminde ölçütlerin davranışı
parlak = np.clip(0.7 * resim + 0.25, 0, 1)
print(f'\nAynı resim, 0,7·I + 0,25 yapılınca: ZMNCC {zmncc(resim, parlak):.4f}, PSNR {psnr(resim, parlak):.2f} dB, '
      f'SSIM {ssim(resim, parlak):.3f}')

fig, eksen = plt.subplots(1, 5, figsize=(20, 4.4))
for e, (ad, r) in zip(eksen, [('orijinal', resim), *list(uretilen.items())[:4]]):
    e.imshow(np.clip(r, 0, 1), cmap='gray', vmin=0, vmax=1)
    baslik = ad if ad == 'orijinal' else f'{ad}\nZMNCC {zmncc(resim, r):.4f}'
    e.set_title(baslik, fontsize=9)
    e.axis('off')
    e.grid(False)
plt.tight_layout()
kaydet('m9_ters_dft_zmncc.png')
plt.show()

# %% [markdown]
# ### Madde 9 — Gözlem
#
# * Katsayılara dokunmadan ters DFT almak gürültüyü **geri getirir**: DFT kayıpsız ve tersinir bir dönüşümdür, gürültü
#   de katsayıların içindedir. Ters dönüşüm hatası ~1e-15 olduğundan, ZMNCC tam olarak gürültülü resmin ZMNCC'sidir.
#   Orijinale yaklaşmak için katsayılarda gürültüyü azaltan bir işlem (maske) gerekir.
# * Alçak geçiren maske yüksek frekanslardaki gürültü tabanını keserek ZMNCC'yi yükseltir; bedeli ince ayrıntılarda
#   hafif bulanıklıktır. Tuz-biber gürültüsü için frekans uzayındaki maske, medyan filtre kadar başarılı değildir;
#   doğrusal filtre darbeyi silmez, komşulara yayar.
#
# ### İki görüntünün piksel yakınlığını ölçen başlıca ölçütler
#
# | Ölçüt | Ne ölçer | Avantaj | Dezavantaj |
# | --- | --- | --- | --- |
# | **MAE** (L1) | `mean\|I − J\|` | Basit, birimi piksel değeriyle aynı; aykırı piksellere MSE'den az duyarlı | Algıyla zayıf ilişkili; parlaklık kaymasını hata sayar |
# | **MSE** (L2) | `mean (I − J)²` | Türevlenebilir, optimizasyonda standart, hesabı ucuz | Büyük hataları aşırı cezalandırır; yapısal bozulmayı ayırt etmez (aynı MSE'li bulanık ve gürültülü resim çok farklı görünür) |
# | **PSNR** | `10 log₁₀(tepe² / MSE)` dB | Sıkıştırma ve gürültü giderme literatüründe standart, dB ölçeğinde kıyaslaması kolay | MSE'nin bütün zayıflıklarını taşır; tepe değere (8 bit / [0,1]) bağlı |
# | **NCC** | `Σ IJ / √(Σ I² Σ J²)` | Kontrast (ölçek) değişimine dayanıklı | Parlaklık kaymasına (ofset) duyarlı |
# | **ZMNCC** | Ortalaması çıkarılmış NCC | Doğrusal parlaklık **ve** kontrast değişimine tamamen dayanıklı (`J = αI + β` → 1); [−1, 1] aralığında | Mutlak parlaklık farkını hiç görmez; düz (varyansı ~0) bölgelerde tanımsız; daha pahalı |
# | **SSIM** | Yerel parlaklık, kontrast ve yapı benzerliği | İnsan algısıyla MSE/PSNR'den çok daha uyumlu; yerel harita da verir | Pencere ve sabitlere bağlı; hesabı pahalı; tam bir metrik değil (üçgen eşitsizliği yok) |
# | **Histogram ölçütleri** (Bhattacharyya, χ²) | Gri seviye dağılımlarının benzerliği | Konuma, dönmeye dayanıklı | Konumsal bilgiyi tamamen kaybeder; farklı resimler aynı histograma sahip olabilir |
#
# Son satırdaki deney farkı gösteriyor: resmi `0,7·I + 0,25` yapınca ZMNCC 1'de kalırken PSNR ve SSIM belirgin düşüyor.
# Bu yüzden ZMNCC şablon eşleştirme ve stereo gibi aydınlatmanın değiştiği işlerde, PSNR/SSIM ise görüntü kalitesinin
# (parlaklık dahil) korunması gereken işlerde tercih edilir.

# %% [markdown]
# ## Madde 10 — Low-pass, high-pass, band-pass ve band-reject filtreleri
#
# Girdi: derste verilen **zone plate** (merkezden dışa doğru halkalar sıklaşır; spektrumdaki her yarıçap görüntüde bir
# halka bölgesine karşılık gelir, bu yüzden bir filtrenin hangi frekansları geçirdiği hangi halkaların kaldığından
# doğrudan görülür). DFT'im 2'nin kuvveti istediği için resim `INTER_AREA` ile 256 × 256'ya küçültüldü.
#
# Filtreleri **Butterworth (n = 2)** olarak yazdım; ideal (keskin) maskeyle karşılaştırma ayrıca var. `D(u, v)` merkeze
# uzaklık olmak üzere:
#
# | Filtre | Maske |
# | --- | --- |
# | LPF | `1 / (1 + (D / D0)^{2n})` |
# | HPF | `1 − LPF` |
# | BRF | `1 / (1 + (D·W / (D² − Dc²))^{2n})`, bant merkezi `Dc`, genişlik `W` |
# | BPF | `1 − BRF` |
#
# Gürültülü girdiler: Gauss (σ = 0,15) ve tuz-biber (%5). Etkiyi üç sayıyla ölçüyorum:
# * **gürültü RMS:** `filtre(gürültülü) − filtre(temiz)`; doğrusal filtre olduğundan bu, filtreden geçen gürültünün kendisi.
# * **kenar oranı:** çıktının ortalama gradyan büyüklüğü / temiz girdininki (kenar geçişlerinin ne kadar korunduğu).
# * **ortalama parlaklık.**

# %%
zone = cv2.imread(str(VARLIK / 'zone_plate.png'), cv2.IMREAD_GRAYSCALE)
zone = cv2.resize(zone, (256, 256), interpolation=cv2.INTER_AREA).astype(float) / 255.0
BOY = zone.shape


def uzaklik(boyut):
    m, n = boyut
    y, x = np.indices(boyut)
    return np.hypot(y - m // 2, x - n // 2)


def butterworth(tur, boyut, d0=None, dc=None, w=None, n=2, ideal=False):
    D = uzaklik(boyut)
    if tur in ('LPF', 'HPF'):
        alcak = (D <= d0).astype(float) if ideal else 1.0 / (1.0 + (D / d0) ** (2 * n))
        return alcak if tur == 'LPF' else 1.0 - alcak
    if ideal:
        red = ((D < dc - w / 2) | (D > dc + w / 2)).astype(float)
    else:
        with np.errstate(divide='ignore', invalid='ignore'):
            red = 1.0 / (1.0 + (D * w / (D ** 2 - dc ** 2)) ** (2 * n))
        red[np.isnan(red)] = 0.0
    return red if tur == 'BRF' else 1.0 - red


def frekans_uygula(r, maske_merkezli):
    return idft2(dft2(r) * kaydir(maske_merkezli)).real


def kenar_gucu(r):
    gy, gx = np.gradient(r)
    return float(np.mean(np.hypot(gx, gy)))


D0, DC, W = 24, 36, 16
maskeler = {
    'LPF': butterworth('LPF', BOY, d0=D0),
    'HPF': butterworth('HPF', BOY, d0=D0),
    'BPF': butterworth('BPF', BOY, dc=DC, w=W),
    'BRF': butterworth('BRF', BOY, dc=DC, w=W),
}
girdiler = {'temiz': zone, 'Gauss σ=0,15': gauss_gurultusu(zone, 0.15), 'tuz-biber %5': tuz_biber(zone, 0.05)}
ciktilar = {(g, f): frekans_uygula(r, m) for g, r in girdiler.items() for f, m in maskeler.items()}
print('Tümleyen kontrol: max|LPF + HPF − girdi| =',
      f'{np.abs(ciktilar[("temiz", "LPF")] + ciktilar[("temiz", "HPF")] - zone).max():.1e}')

KENAR0 = kenar_gucu(zone)
tablo10 = {}
print(f'\n{"girdi":14s} {"filtre":6s} {"ortalama":>8s} {"ZMNCC":>7s} {"gürültü RMS":>12s} {"kenar oranı":>12s}')
for g, r in girdiler.items():
    for f in ['—', *maskeler]:
        cikti = r if f == '—' else ciktilar[(g, f)]
        temiz_cikti = zone if f == '—' else ciktilar[('temiz', f)]
        satir10 = {'ortalama': float(cikti.mean()), 'zmncc': zmncc(zone, cikti),
                   'gurultu_rms': float(np.sqrt(np.mean((cikti - temiz_cikti) ** 2))),
                   'kenar_orani': kenar_gucu(cikti) / KENAR0}
        tablo10[f'{g} / {f}'] = satir10
        print(f'{g:14s} {f:6s} {satir10["ortalama"]:8.3f} {satir10["zmncc"]:7.3f} {satir10["gurultu_rms"]:12.3f} '
              f'{satir10["kenar_orani"]:12.2f}')
olcumler['m10'] = tablo10

spektrum = np.log1p(harmonik_matris(zone))
fig, eksen = plt.subplots(4, 5, figsize=(20, 16.5))
eksen[0, 0].imshow(spektrum, cmap='inferno')
eksen[0, 0].set_title('zone plate spektrumu (log)')
for j, (f, m) in enumerate(maskeler.items(), start=1):
    eksen[0, j].imshow(m, cmap='gray', vmin=0, vmax=1)
    eksen[0, j].set_title(f'{f} maskesi (Butterworth n=2)')
for i, (g, r) in enumerate(girdiler.items(), start=1):
    eksen[i, 0].imshow(r, cmap='gray', vmin=0, vmax=1)
    eksen[i, 0].set_title(f'{g}\nortalama {r.mean():.3f}')
    for j, f in enumerate(maskeler, start=1):
        c = ciktilar[(g, f)]
        goster = c + 0.5 if f in ('HPF', 'BPF') else c       # DC'si silinen çıktılar gri seviye 0,5 etrafında
        eksen[i, j].imshow(goster, cmap='gray', vmin=0, vmax=1)
        eksen[i, j].set_title(f'{g} → {f}\nortalama {c.mean():.3f}, ZMNCC {zmncc(zone, c):.3f}')
for e in eksen.flat:
    e.axis('off')
    e.grid(False)
plt.tight_layout()
kaydet('m10_filtreler.png')
plt.show()

# %% [markdown]
# HPF ve BPF çıktıları gösterilirken 0,5 eklendi: bu iki filtre DC bileşenini sildiği için çıktının ortalaması 0'dır ve
# değerlerin yarısı negatiftir; olduğu gibi çizilseler resim neredeyse tamamen siyah görünürdü.

# %%
ideal = {f: butterworth(f, BOY, d0=D0, dc=DC, w=W, ideal=True) for f in maskeler}
orta = BOY[0] // 2
fig, eksen = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
eksen[0].plot(zone[orta], 'k', lw=2, label='girdi')
eksen[0].plot(ciktilar[('temiz', 'LPF')][orta], label=f'LPF Butterworth D0={D0}')
eksen[0].plot(frekans_uygula(zone, ideal['LPF'])[orta], '--', label=f'LPF ideal D0={D0}')
eksen[0].plot(ciktilar[('temiz', 'HPF')][orta], label='HPF Butterworth')
eksen[0].set_title('Orta satır profili: LPF ve HPF (ideal maskenin çınlamasına dikkat)')
eksen[0].legend(fontsize=8, loc='upper right')
eksen[1].plot(girdiler['Gauss σ=0,15'][orta], color='0.7', label='Gauss gürültülü girdi')
eksen[1].plot(ciktilar[('Gauss σ=0,15', 'LPF')][orta], label='→ LPF')
eksen[1].plot(ciktilar[('Gauss σ=0,15', 'BRF')][orta], label='→ BRF')
eksen[1].plot(zone[orta], 'k', lw=1.5, label='temiz girdi')
eksen[1].set_title('Orta satır profili: gürültülü girdide LPF ve BRF')
eksen[1].legend(fontsize=8, loc='upper right')
eksen[1].set_xlabel('x (piksel)')
plt.tight_layout()
kaydet('m10_profiller.png')
plt.show()

cinlama = frekans_uygula(zone, ideal['LPF']).max(), ciktilar[('temiz', 'LPF')].max()
print(f'LPF çıktısının en büyük değeri: ideal {cinlama[0]:.3f}, Butterworth {cinlama[1]:.3f} (girdide {zone.max():.3f})')
olcumler['m10_cinlama'] = {'ideal_max': float(cinlama[0]), 'butterworth_max': float(cinlama[1])}

with open(CIKTI / 'olcumler.json', 'w', encoding='utf-8') as dosya:
    json.dump(olcumler, dosya, ensure_ascii=False, indent=1)

# %% [markdown]
# ### Madde 10 — Yorum
#
# **Gürültüye etkisi.** Gauss ve tuz-biber gürültüsü bütün frekanslara yayılır. Bir filtre gürültünün yalnızca kendi
# geçirdiği frekanslardaki payını bırakır: **LPF** spektrumun küçük bir merkez bölgesini geçirdiği için gürültüyü en çok
# azaltan filtredir; **HPF** ve **BRF** spektrumun büyük kısmını geçirdiği için gürültüyü neredeyse olduğu gibi bırakır;
# **BPF** yalnızca dar bir halka bandını geçirdiği için gürültüden az etkilenir. Tuz-biber darbeleri LPF ile silinmez,
# komşu piksellere yayılarak bulanık lekelere dönüşür; bu gürültü türü için medyan filtre daha uygundur (Madde 9).
#
# **Kenar geçişlerine etkisi.** Zone plate'te frekans yarıçapla arttığı için etkiler doğrudan halkalarda görülür.
# LPF dış (yüksek frekanslı) halkaları zayıflatır, en dıştakileri neredeyse siler ve geçişleri yumuşatır (kenar oranı
# 0,36'ya düşer). HPF merkezdeki düz diski ve iç
# halkaları siler, keskin geçişleri ve dış halkaları korur — ama gürültüyü de kenar gibi geçirir, çünkü ikisi de yüksek
# frekanslıdır. BPF yalnızca seçilen halka bandını bırakır; BRF tam o bandı gri bir şeride çevirir, iç ve dış
# halkalar kalır. İdeal (keskin) maske, profillerde görüldüğü gibi çınlama (Gibbs) üretir: LPF çıktısı girdinin en
# büyük değerini aşar. Butterworth'ün yumuşak geçişi bu taşmayı belirgin biçimde azaltır.
#
# **Genel parlaklığa etkisi.** Ortalama parlaklık DC katsayısıdır (`F(0, 0) / piksel sayısı`). LPF ve BRF DC'yi geçirir
# (maske merkezde 1), çıktının ortalaması girdininkiyle aynıdır. HPF ve BPF DC'yi siler: ortalama 0 olur, çıktı
# gösterim için kaydırılmadan çizilirse karanlık görünür. Sıfır ortalamalı Gauss gürültüsü kendi başına parlaklığı
# değiştirmez; buradaki küçük artış (0,395 → 0,407) [0, 1]'e kırpmadan gelir, çünkü zone plate'in geniş siyah
# bölgelerinde negatif gürültü kırpılıp pozitif gürültü kalır. Tuz-biberde tuz ve biber eşit olduğu için ortalama
# yalnızca 0,400'e kayar (girdi ortalaması 0,5'in altında olduğundan beyaz pikseller ortalamayı biraz yükseltir).

# %% [markdown]
# # Hafta 3 · Ek ödev (b) — Beş görevin CUDA sürümleri (Madde 6b)
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# **Ders:** EBLG351 Görüntü İşleme · **Görev 2:** Uzamsal Filtreler (teslim: 12.10.2026)
#
# > *Ek ödev: Beş görevi CUDA ile GPU'da gerçekleyiniz ve sonuçları CPU / OpenCV sonuçlarıyla karşılaştırınız.*
#
# | Değerlendirme maddesi | İstenen | Bu notebook'taki bölüm |
# | --- | --- | --- |
# | Madde 6b | CUDA C++ çekirdekleri, CuPy `RawModule` ile yükleme | §1 Çekirdek kaynağı, §6 GPU'da çalıştırma |
# | Madde 6b | Görev 1: min/max indirgeme (paylaşımlı bellek + `atomicMin/Max`) + ölçekleme | §1 (`minmax_azalt`, `dogrusal_olcekle`) |
# | Madde 6b | Görev 2: paylaşımlı bellekte histogram + `atomicAdd`, CDF/LUT (paralel tarama), LUT uygulama | §1 (`histogram_paylasimli`, `cdf_lut`, `lut_uygula`) |
# | Madde 6b | Görev 3: CLAHE — karo histogramı, kırpma/dağıtma + LUT, ara değerleme çekirdekleri | §1 (`clahe_*`) |
# | Madde 6b | Görev 4: 3×3 ortalama konvolüsyon (paylaşımlı bellek karosu) | §1 (`konvolusyon_3x3`) |
# | Madde 6b | Görev 5: 5×5 medyan, thread başına eklemeli sıralama | §1 (`medyan_5x5`) |
# | Madde 6b | Bütün çekirdeklerin NVRTC ile derleme denetimi | §2 |
# | Madde 6b | Çekirdek mantığının CPU emülasyonu ile doğrulanması (OpenCV'ye fark = 0) | §3, §4, §5 |
# | Madde 6b | GPU'da doğrulama ve CPU ↔ GPU süre ölçümü (kopyalamalı / kopyalamasız) | §6, §7 |
#
# **Önemli:** Bu notebook'un kaydedildiği makinede GPU yoktur. §1–§5 (kaynak, NVRTC derlemesi, CPU emülasyonu ile doğrulama) burada çalıştırılmış ve çıktıları kaydedilmiştir. §6–§7 yalnızca `cupy` yüklü ve GPU'lu bir ortamda (ör. **Google Colab, T4 GPU**) çalışır; GPU yoksa hata vermeden atlanır. GPU çıktıları için notebook Colab'da çalıştırılmalıdır.
#
# Aynı kod `07_cuda.py` dosyasında da vardır (`python 07_cuda.py` ile baştan sona çalışır). Notebook'taki kod ile .py dosyasındaki kod birebir aynıdır.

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


try:                                   # GPU bölümü yalnızca CuPy + GPU varsa çalışır
    import cupy as cp
    GPU_VAR = cp.cuda.runtime.getDeviceCount() > 0
except Exception as hata:              # ImportError, CUDA sürücüsü yok vb.
    cp, GPU_VAR = None, False
    print("CuPy / GPU kullanılamıyor:", type(hata).__name__)
print("GPU var mı:", GPU_VAR)

# %% [markdown]
# ## 1. CUDA C++ çekirdek kaynağı
#
# Bütün çekirdekler tek bir kaynak dizgisindedir; GPU'da `cp.RawModule(code=CUDA_KAYNAK)` ile derlenip yüklenir. `extern "C"` adların C++ ad süslemesi (name mangling) olmadan bulunmasını sağlar.
#
# | Görev | Çekirdek | Thread düzeni | Yöntem |
# | --- | --- | --- | --- |
# | 1 | `minmax_azalt` | 1B ızgara, 256 thread/blok, ızgara adımlı döngü | Her thread yerel min/max; blok içinde paylaşımlı bellekte ağaç indirgeme (128, 64, …, 1); blok sonucu `atomicMin` / `atomicMax` ile global değere |
# | 1 | `dogrusal_olcekle` | 1 thread = 1 piksel | `float64` formül, `rint` (eşitlikte çifte yuvarlama), `max == min` koruması |
# | 2 | `histogram_paylasimli` | 1B ızgara, 256 thread/blok | Blok başına **paylaşımlı bellekte** 256 kutu, `atomicAdd` ile sayım; sonra blok histogramı global histograma `atomicAdd` ile eklenir |
# | 2 | `cdf_lut` | 1 blok × 256 thread | Hillis–Steele kapsayıcı tarama (prefix sum) ile CDF; `cdf_min` = sıfır olmayan ilk değer; Görev 2 formülüyle LUT, sabit görüntü koruması |
# | 2 | `lut_uygula` | 1 thread = 1 piksel | LUT önce paylaşımlı belleğe alınır |
# | 3 | `clahe_karo_histogram` | 1 blok = 1 karo (gx × gy ızgara), 256 thread | Karo pikselleri (`REFLECT_101` genişletmeli) paylaşımlı histograma `atomicAdd` |
# | 3 | `clahe_kirp_lut` | 1 blok = 1 karo, 256 thread = 256 kutu | Kırpma (`atomicAdd` ile toplam kesilen), eşit dağıtma + artık dağıtma, tarama ile CDF, `float32` LUT |
# | 3 | `clahe_ara_degerle` | 16×16 thread/blok, 1 thread = 1 piksel | Dört karo merkezinden çift doğrusal ara değerleme, OpenCV ile aynı `float32` işlem sırası |
# | 4 | `konvolusyon_3x3` | 16×16 thread/blok | 18×18 pikselli **paylaşımlı bellek karosu** (1 piksel `REFLECT_101` kenar), 180° çevrilmiş çekirdekle gerçek konvolüsyon |
# | 5 | `medyan_5x5` | 16×16 thread/blok, 1 thread = 1 piksel | 25 komşu thread'in **yerel dizisine** (`replicate` kenar), thread başına eklemeli sıralama, ortanca = 13. eleman |
#
# **Kayan nokta notu:** CUDA derleyicisi `a·b + c` ifadelerini varsayılan olarak tek adımlı FMA komutuna çevirebilir; FMA ara sonucu yuvarlamadığı için CPU'dan (ve OpenCV'den) çok küçük farklar doğabilir. Bu yüzden ara değerleme ve konvolüsyonda `__fmul_rn`, `__fadd_rn`, `__dmul_rn`, `__dadd_rn` gibi **her adımı ayrı yuvarlayan** içsel fonksiyonlar kullanıldı.

# %%
CUDA_KAYNAK = r'''
#define BLOK 256      // 1B çekirdeklerde blok başına thread
#define KARO 16       // 2B çekirdeklerde blok kenarı (16x16 thread)

typedef unsigned char u8;

__device__ __forceinline__ int yansit101(int i, int n) {      // BORDER_REFLECT_101
    if (n == 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * (n - 1) - i;
    }
    return i;
}

__device__ __forceinline__ u8 doyur(int v) {                   // [0, 255] kırpma
    return (u8)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

// Hillis-Steele kapsayıcı tarama: 256 thread, a ve b paylaşımlı dizileri.
// Sonucun bulunduğu diziyi döndürür (blok içindeki her thread aynı göstericiyi alır).
__device__ unsigned int* tara256(unsigned int* a, unsigned int* b) {
    int k = threadIdx.x;
    unsigned int *giris = a, *cikis = b;
    for (int ofs = 1; ofs < 256; ofs <<= 1) {
        cikis[k] = giris[k] + (k >= ofs ? giris[k - ofs] : 0u);
        __syncthreads();
        unsigned int* t = giris; giris = cikis; cikis = t;
    }
    return giris;
}

// ---------------------------------------------------------------- Görev 1
extern "C" __global__ void minmax_azalt(const u8* img, int n, int* gmin, int* gmax) {
    __shared__ int smin[BLOK];
    __shared__ int smax[BLOK];
    int tid = threadIdx.x;
    int mn = 255, mx = 0;
    for (int i = blockIdx.x * BLOK + tid; i < n; i += gridDim.x * BLOK) {   // ızgara adımlı döngü
        int v = img[i];
        mn = min(mn, v);
        mx = max(mx, v);
    }
    smin[tid] = mn;
    smax[tid] = mx;
    __syncthreads();
    for (int s = BLOK / 2; s > 0; s >>= 1) {                                // ağaç indirgeme
        if (tid < s) {
            smin[tid] = min(smin[tid], smin[tid + s]);
            smax[tid] = max(smax[tid], smax[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicMin(gmin, smin[0]);
        atomicMax(gmax, smax[0]);
    }
}

extern "C" __global__ void dogrusal_olcekle(const u8* img, u8* out, int n, const int* gmin, const int* gmax) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int mn = *gmin, mx = *gmax;
    if (mx == mn) { out[i] = img[i]; return; }                              // koruma
    double olcek = 255.0 / (double)(mx - mn);
    double v = __dmul_rn((double)img[i] - (double)mn, olcek);
    out[i] = doyur((int)rint(v));
}

// ---------------------------------------------------------------- Görev 2
extern "C" __global__ void histogram_paylasimli(const u8* img, int n, unsigned int* hist) {
    __shared__ unsigned int sh[256];
    for (int k = threadIdx.x; k < 256; k += blockDim.x) sh[k] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        atomicAdd(&sh[img[i]], 1u);                                         // paylaşımlı bellekte sayım
    __syncthreads();
    for (int k = threadIdx.x; k < 256; k += blockDim.x)
        if (sh[k]) atomicAdd(&hist[k], sh[k]);                              // global histograma ekle
}

extern "C" __global__ void cdf_lut(const unsigned int* hist, int n, u8* lut) {   // 1 blok x 256 thread
    __shared__ unsigned int a[256], b[256];
    __shared__ unsigned int cdf_min;
    int k = threadIdx.x;
    a[k] = hist[k];
    __syncthreads();
    unsigned int* cdf = tara256(a, b);
    if (cdf[k] > 0 && (k == 0 || cdf[k - 1] == 0)) cdf_min = cdf[k];        // tam bir thread yazar
    __syncthreads();
    if ((unsigned int)n == cdf_min) { lut[k] = (u8)k; return; }             // koruma: sabit görüntü
    double v = __dmul_rn(__ddiv_rn((double)((long long)cdf[k] - (long long)cdf_min),
                                   (double)((long long)n - (long long)cdf_min)), 255.0);
    lut[k] = doyur((int)rint(v));
}

extern "C" __global__ void lut_uygula(const u8* img, u8* out, int n, const u8* lut) {
    __shared__ u8 sl[256];
    for (int k = threadIdx.x; k < 256; k += blockDim.x) sl[k] = lut[k];
    __syncthreads();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = sl[img[i]];
}

// ---------------------------------------------------------------- Görev 3 (CLAHE)
extern "C" __global__ void clahe_karo_histogram(const u8* img, int H, int W, int th, int tw,
                                                unsigned int* hists) {      // blok = karo (tx, ty)
    __shared__ unsigned int sh[256];
    int tx = blockIdx.x, ty = blockIdx.y;
    for (int k = threadIdx.x; k < 256; k += blockDim.x) sh[k] = 0;
    __syncthreads();
    int alan = th * tw;
    for (int i = threadIdx.x; i < alan; i += blockDim.x) {
        int y = yansit101(ty * th + i / tw, H);                              // genişletilmiş bölge
        int x = yansit101(tx * tw + i % tw, W);
        atomicAdd(&sh[img[y * W + x]], 1u);
    }
    __syncthreads();
    unsigned int* h = hists + (size_t)(ty * gridDim.x + tx) * 256;
    for (int k = threadIdx.x; k < 256; k += blockDim.x) h[k] = sh[k];
}

extern "C" __global__ void clahe_kirp_lut(const unsigned int* hists, int alan, int sinir, u8* luts) {
    __shared__ unsigned int a[256], b[256];                                 // blok = karo, thread = kutu
    __shared__ unsigned int kesilen;
    int k = threadIdx.x;
    unsigned int v = hists[(size_t)blockIdx.x * 256 + k];
    if (k == 0) kesilen = 0;
    __syncthreads();
    if (sinir > 0) {                                                        // blok içinde tekdüze koşul
        if (v > (unsigned int)sinir) {
            atomicAdd(&kesilen, v - (unsigned int)sinir);
            v = (unsigned int)sinir;
        }
        __syncthreads();
        unsigned int toplu = kesilen / 256u, artik = kesilen % 256u;
        v += toplu;                                                         // eşit dağıtma
        if (artik != 0u) {                                                  // artık: 0, adim, 2*adim, ...
            unsigned int adim = max(256u / artik, 1u);
            if ((unsigned int)k % adim == 0u && (unsigned int)k / adim < artik) v += 1u;
        }
    }
    a[k] = v;
    __syncthreads();
    unsigned int* cdf = tara256(a, b);
    float olcek = __fdiv_rn(255.0f, (float)alan);
    luts[(size_t)blockIdx.x * 256 + k] = doyur((int)rintf(__fmul_rn((float)cdf[k], olcek)));
}

extern "C" __global__ void clahe_ara_degerle(const u8* img, u8* out, int H, int W, int th, int tw,
                                             int gx, int gy, const u8* luts) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float ters_w = __fdiv_rn(1.0f, (float)tw), ters_h = __fdiv_rn(1.0f, (float)th);
    float tyf = __fsub_rn(__fmul_rn((float)y, ters_h), 0.5f);
    int ty1 = (int)floorf(tyf);
    float b = __fsub_rn(tyf, (float)ty1), b1 = __fsub_rn(1.0f, b);
    int ty2 = min(ty1 + 1, gy - 1);
    ty1 = max(ty1, 0);
    float txf = __fsub_rn(__fmul_rn((float)x, ters_w), 0.5f);
    int tx1 = (int)floorf(txf);
    float a = __fsub_rn(txf, (float)tx1), a1 = __fsub_rn(1.0f, a);
    int tx2 = min(tx1 + 1, gx - 1);
    tx1 = max(tx1, 0);
    int v = img[y * W + x];
    float l11 = luts[(ty1 * gx + tx1) * 256 + v], l12 = luts[(ty1 * gx + tx2) * 256 + v];
    float l21 = luts[(ty2 * gx + tx1) * 256 + v], l22 = luts[(ty2 * gx + tx2) * 256 + v];
    float ust = __fadd_rn(__fmul_rn(l11, a1), __fmul_rn(l12, a));
    float alt = __fadd_rn(__fmul_rn(l21, a1), __fmul_rn(l22, a));
    float r = __fadd_rn(__fmul_rn(ust, b1), __fmul_rn(alt, b));
    out[y * W + x] = doyur((int)rintf(r));
}

// ---------------------------------------------------------------- Görev 4
extern "C" __global__ void konvolusyon_3x3(const u8* img, u8* out, int H, int W, const double* k) {
    __shared__ u8 karo[KARO + 2][KARO + 2];                                 // 16x16 + 1 piksel kenar
    int x0 = blockIdx.x * KARO - 1, y0 = blockIdx.y * KARO - 1;
    int tid = threadIdx.y * KARO + threadIdx.x;
    for (int i = tid; i < (KARO + 2) * (KARO + 2); i += KARO * KARO) {      // 324 pikseli 256 thread yükler
        int ky = i / (KARO + 2), kx = i % (KARO + 2);
        karo[ky][kx] = img[yansit101(y0 + ky, H) * W + yansit101(x0 + kx, W)];
    }
    __syncthreads();
    int x = blockIdx.x * KARO + threadIdx.x, y = blockIdx.y * KARO + threadIdx.y;
    if (x >= W || y >= H) return;
    double s = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)                                         // çekirdek 180° çevrilmiş
            s = __dadd_rn(s, __dmul_rn(k[(2 - i) * 3 + (2 - j)], (double)karo[threadIdx.y + i][threadIdx.x + j]));
    out[y * W + x] = doyur((int)rint(s));
}

// ---------------------------------------------------------------- Görev 5
extern "C" __global__ void medyan_5x5(const u8* img, u8* out, int H, int W) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    u8 p[25];                                                               // thread'e özel pencere
    int n = 0;
    for (int i = -2; i <= 2; ++i) {
        int yy = min(max(y + i, 0), H - 1);                                 // replicate
        for (int j = -2; j <= 2; ++j)
            p[n++] = img[yy * W + min(max(x + j, 0), W - 1)];
    }
    for (int i = 1; i < 25; ++i) {                                          // eklemeli sıralama
        u8 anahtar = p[i];
        int j = i - 1;
        while (j >= 0 && p[j] > anahtar) { p[j + 1] = p[j]; --j; }
        p[j + 1] = anahtar;
    }
    out[y * W + x] = p[12];
}
'''
CEKIRDEKLER = ["minmax_azalt", "dogrusal_olcekle", "histogram_paylasimli", "cdf_lut", "lut_uygula",
               "clahe_karo_histogram", "clahe_kirp_lut", "clahe_ara_degerle", "konvolusyon_3x3", "medyan_5x5"]
print(f"CUDA kaynağı: {len(CUDA_KAYNAK.splitlines())} satır, {len(CEKIRDEKLER)} çekirdek")

# %% [markdown]
# ## 2. NVRTC ile derleme denetimi
#
# GPU olmasa da CUDA C++ kaynağı NVIDIA'nın çalışma zamanı derleyicisi **NVRTC** ile PTX'e derlenebilir. Seçenekler: `--gpu-architecture=compute_75` (Turing, Colab T4'ün mimarisi) ve `-std=c++17`. Derleme günlüğü ve PTX'teki çekirdek girişleri (`.entry`) yazdırılır; her çekirdeğin PTX'te bulunduğu denetlenir.

# %%
def nvrtc_derle(kaynak, secenekler=(b"--gpu-architecture=compute_75", b"-std=c++17")):
    from cuda.bindings import nvrtc
    hata, prog = nvrtc.nvrtcCreateProgram(kaynak.encode(), b"hafta3_cekirdekler.cu", 0, [], [])
    assert hata == nvrtc.nvrtcResult.NVRTC_SUCCESS, hata
    sonuc = nvrtc.nvrtcCompileProgram(prog, len(secenekler), list(secenekler))[0]
    _, n = nvrtc.nvrtcGetProgramLogSize(prog)
    gunluk = b" " * n
    nvrtc.nvrtcGetProgramLog(prog, gunluk)
    ptx = b""
    if sonuc == nvrtc.nvrtcResult.NVRTC_SUCCESS:
        _, n = nvrtc.nvrtcGetPTXSize(prog)
        ptx = b" " * n
        nvrtc.nvrtcGetPTX(prog, ptx)
    nvrtc.nvrtcDestroyProgram(prog)
    return sonuc, gunluk.decode(errors="replace").strip("\x00 \n"), ptx.decode(errors="replace")


try:
    from cuda.bindings import nvrtc as _nvrtc
    print("NVRTC sürümü:", _nvrtc.nvrtcVersion()[1:])
    sonuc, gunluk, ptx = nvrtc_derle(CUDA_KAYNAK)
    print("Derleme sonucu:", sonuc.name)
    print("Derleme günlüğü:", gunluk if gunluk else "(boş — uyarı yok)")
    girisler = [s.split()[-1].rstrip("(") for s in ptx.splitlines() if ".entry" in s]
    print(f"PTX boyutu: {len(ptx)} bayt, çekirdek girişleri ({len(girisler)}): {girisler}")
    eksik = [c for c in CEKIRDEKLER if c not in girisler]
    print("Eksik çekirdek:", eksik if eksik else "yok — bütün çekirdekler derlendi")
    paylasimli = [s.strip() for s in ptx.splitlines() if ".shared" in s]
    print(f"PTX'teki paylaşımlı bellek bildirimleri: {len(paylasimli)}")
except ImportError:
    print("cuda-python (NVRTC) yüklü değil; derleme denetimi atlandı.")

# %% [markdown]
# ## 3. Çekirdek mantığının CPU emülasyonu
#
# GPU olmayan ortamda çekirdeklerin **mantığını** doğrulamak için her çekirdeğin birebir CPU karşılığı Numba ile yazıldı:
#
# * Izgara ve blok döngüleri açıkça gezilir (`blockIdx`, `threadIdx` aynı formüllerle hesaplanır).
# * `__syncthreads()` ile ayrılan her aşama, bloktaki **bütün thread'ler için** sırayla çalıştırılır; böylece bir aşamanın yazdıkları sonraki aşamada okunur (bariyer anlamı korunur).
# * `atomicAdd`, `atomicMin`, `atomicMax`: toplama ve min/max değişmeli ve birleşmeli işlemler olduğundan sonuç thread sırasından bağımsızdır; emülasyonda sıralı güncelleme olarak yazılır.
# * Kayan nokta işlemleri aynı türde (`float32` / `float64`) ve aynı sırayla, FMA olmadan yapılır; `rint`/`rintf` gibi en yakın çifte yuvarlama Python'un `round`'u ile aynıdır.
#
# Emülasyonlar, gerçek CuPy çağrısıyla **aynı** `(ızgara, blok, argümanlar)` biçiminde çağrılır (§4). Böylece ana makinedeki çağrı kodu (ızgara boyutları, argüman sırası, ara diziler) da burada sınanmış olur; GPU'da yalnızca arka uç değişir.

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
def doyur(v):
    return 0 if v < 0 else (255 if v > 255 else v)


@njit(cache=True)
def tara256_emu(a):
    """Hillis-Steele taraması: her adımda 256 thread eski diziden okuyup yeni diziye yazar."""
    giris = a.copy()
    ofs = 1
    while ofs < 256:
        cikis = np.empty_like(giris)
        for k in range(256):                     # bütün thread'ler (bariyerden önce)
            cikis[k] = giris[k] + (giris[k - ofs] if k >= ofs else 0)
        giris = cikis                            # __syncthreads + gösterici değişimi
        ofs <<= 1
    return giris


# ---------------------------------------------------------------- Görev 1
@njit(cache=True)
def emu_minmax_azalt(grid_x, blok, img, n, gmin, gmax):
    for bx in range(grid_x):
        smin = np.empty(blok, np.int64)
        smax = np.empty(blok, np.int64)
        for tid in range(blok):                  # aşama 1: ızgara adımlı yerel min/max
            mn, mx = 255, 0
            i = bx * blok + tid
            while i < n:
                v = img[i]
                mn = min(mn, v)
                mx = max(mx, v)
                i += grid_x * blok
            smin[tid] = mn
            smax[tid] = mx
        s = blok // 2
        while s > 0:                             # aşama 2..: ağaç indirgeme
            for tid in range(s):
                smin[tid] = min(smin[tid], smin[tid + s])
                smax[tid] = max(smax[tid], smax[tid + s])
            s >>= 1
        gmin[0] = min(gmin[0], smin[0])          # atomicMin
        gmax[0] = max(gmax[0], smax[0])          # atomicMax


@njit(cache=True)
def emu_dogrusal_olcekle(grid_x, blok, img, out, n, gmin, gmax):
    for bx in range(grid_x):
        for tid in range(blok):
            i = bx * blok + tid
            if i >= n:
                continue
            mn, mx = gmin[0], gmax[0]
            if mx == mn:
                out[i] = img[i]
                continue
            olcek = 255.0 / float(mx - mn)
            out[i] = doyur(round((float(img[i]) - float(mn)) * olcek))


# ---------------------------------------------------------------- Görev 2
@njit(cache=True)
def emu_histogram_paylasimli(grid_x, blok, img, n, hist):
    for bx in range(grid_x):
        sh = np.zeros(256, np.int64)             # paylaşımlı bellek
        for tid in range(blok):
            i = bx * blok + tid
            while i < n:
                sh[img[i]] += 1                  # atomicAdd (paylaşımlı)
                i += grid_x * blok
        for tid in range(blok):
            k = tid
            while k < 256:
                if sh[k]:
                    hist[k] += sh[k]             # atomicAdd (global)
                k += blok


@njit(cache=True)
def emu_cdf_lut(grid_x, blok, hist, n, lut):
    a = np.empty(256, np.int64)
    for k in range(256):
        a[k] = hist[k]
    cdf = tara256_emu(a)
    cdf_min = 0
    for k in range(256):
        if cdf[k] > 0 and (k == 0 or cdf[k - 1] == 0):
            cdf_min = cdf[k]
    for k in range(256):
        if n == cdf_min:
            lut[k] = k
        else:
            lut[k] = doyur(round(float(cdf[k] - cdf_min) / float(n - cdf_min) * 255.0))


@njit(cache=True)
def emu_lut_uygula(grid_x, blok, img, out, n, lut):
    for bx in range(grid_x):
        sl = lut.copy()                          # paylaşımlı belleğe kopya
        for tid in range(blok):
            i = bx * blok + tid
            if i < n:
                out[i] = sl[img[i]]


# ---------------------------------------------------------------- Görev 3
@njit(cache=True)
def emu_clahe_karo_histogram(grid_x, grid_y, blok, img, H, W, th, tw, hists):
    for ty in range(grid_y):
        for tx in range(grid_x):
            sh = np.zeros(256, np.int64)
            alan = th * tw
            for tid in range(blok):
                i = tid
                while i < alan:
                    y = yansit101(ty * th + i // tw, H)
                    x = yansit101(tx * tw + i % tw, W)
                    sh[img[y * W + x]] += 1
                    i += blok
            taban = (ty * grid_x + tx) * 256
            for k in range(256):
                hists[taban + k] = sh[k]


@njit(cache=True)
def emu_clahe_kirp_lut(grid_x, blok, hists, alan, sinir, luts):
    olcek = np.float32(255.0) / np.float32(alan)
    for bx in range(grid_x):
        v = np.empty(256, np.int64)
        for k in range(256):
            v[k] = hists[bx * 256 + k]
        if sinir > 0:
            kesilen = 0
            for k in range(256):                 # aşama 1: kırpma, atomicAdd(&kesilen)
                if v[k] > sinir:
                    kesilen += v[k] - sinir
                    v[k] = sinir
            toplu = kesilen // 256               # aşama 2 (bariyerden sonra)
            artik = kesilen % 256
            for k in range(256):
                v[k] += toplu
                if artik != 0:
                    adim = max(256 // artik, 1)
                    if k % adim == 0 and k // adim < artik:
                        v[k] += 1
        cdf = tara256_emu(v)
        for k in range(256):
            luts[bx * 256 + k] = doyur(round(np.float32(cdf[k]) * olcek))


@njit(cache=True)
def emu_clahe_ara_degerle(grid_x, grid_y, bx_, by_, img, out, H, W, th, tw, gx, gy, luts):
    ters_w = np.float32(1.0) / np.float32(tw)
    ters_h = np.float32(1.0) / np.float32(th)
    for byi in range(grid_y):
        for bxi in range(grid_x):
            for tyi in range(by_):
                for txi in range(bx_):
                    x = bxi * bx_ + txi
                    y = byi * by_ + tyi
                    if x >= W or y >= H:
                        continue
                    tyf = np.float32(y) * ters_h - np.float32(0.5)
                    ty1 = int(np.floor(tyf))
                    b = tyf - np.float32(ty1)
                    b1 = np.float32(1.0) - b
                    ty2 = min(ty1 + 1, gy - 1)
                    ty1 = max(ty1, 0)
                    txf = np.float32(x) * ters_w - np.float32(0.5)
                    tx1 = int(np.floor(txf))
                    a = txf - np.float32(tx1)
                    a1 = np.float32(1.0) - a
                    tx2 = min(tx1 + 1, gx - 1)
                    tx1 = max(tx1, 0)
                    v = img[y * W + x]
                    l11 = np.float32(luts[(ty1 * gx + tx1) * 256 + v])
                    l12 = np.float32(luts[(ty1 * gx + tx2) * 256 + v])
                    l21 = np.float32(luts[(ty2 * gx + tx1) * 256 + v])
                    l22 = np.float32(luts[(ty2 * gx + tx2) * 256 + v])
                    ust = l11 * a1 + l12 * a
                    alt = l21 * a1 + l22 * a
                    out[y * W + x] = doyur(round(ust * b1 + alt * b))


# ---------------------------------------------------------------- Görev 4
@njit(cache=True)
def emu_konvolusyon_3x3(grid_x, grid_y, img, out, H, W, k):
    KARO = 16
    for byi in range(grid_y):
        for bxi in range(grid_x):
            karo = np.empty((KARO + 2, KARO + 2), np.uint8)   # paylaşımlı bellek
            x0, y0 = bxi * KARO - 1, byi * KARO - 1
            for tid in range(KARO * KARO):                     # aşama 1: karo yükleme
                i = tid
                while i < (KARO + 2) * (KARO + 2):
                    ky, kx = i // (KARO + 2), i % (KARO + 2)
                    karo[ky, kx] = img[yansit101(y0 + ky, H) * W + yansit101(x0 + kx, W)]
                    i += KARO * KARO
            for tyi in range(KARO):                            # aşama 2 (bariyerden sonra)
                for txi in range(KARO):
                    x, y = bxi * KARO + txi, byi * KARO + tyi
                    if x >= W or y >= H:
                        continue
                    s = 0.0
                    for i in range(3):
                        for j in range(3):
                            s += k[(2 - i) * 3 + (2 - j)] * float(karo[tyi + i, txi + j])
                    out[y * W + x] = doyur(round(s))


# ---------------------------------------------------------------- Görev 5
@njit(cache=True)
def emu_medyan_5x5(grid_x, grid_y, bx_, by_, img, out, H, W):
    for byi in range(grid_y):
        for bxi in range(grid_x):
            for tyi in range(by_):
                for txi in range(bx_):
                    x, y = bxi * bx_ + txi, byi * by_ + tyi
                    if x >= W or y >= H:
                        continue
                    p = np.empty(25, np.uint8)                 # thread'e özel dizi
                    n = 0
                    for i in range(-2, 3):
                        yy = min(max(y + i, 0), H - 1)
                        for j in range(-2, 3):
                            p[n] = img[yy * W + min(max(x + j, 0), W - 1)]
                            n += 1
                    for i in range(1, 25):
                        anahtar = p[i]
                        j = i - 1
                        while j >= 0 and p[j] > anahtar:
                            p[j + 1] = p[j]
                            j -= 1
                        p[j + 1] = anahtar
                    out[y * W + x] = p[12]


# %% [markdown]
# ## 4. Ortak çağrı kodu (CuPy ve emülasyon için aynı)
#
# `ArkaUc` iki biçimde kurulur: GPU'da `xp = cupy` ve çekirdekler `RawModule`'den alınır; emülasyonda `xp = numpy` ve aynı adlar §3'teki emülasyon fonksiyonlarına bağlanır. `gpu_gorev1 … gpu_gorev5` fonksiyonları her iki arka uçta **aynı satırlarla** çalışır: ara dizileri ayırır, ızgara/blok boyutlarını hesaplar ve çekirdekleri sırayla çağırır. Tamsayı argümanlar C'deki `int` ile eşleşsin diye `np.int32` olarak verilir.

# %%
def _duz(a):
    return a.reshape(-1)    # bitişik dizinin düz görünümü (yazılanlar özgün diziye gider)


EMULASYON = {
    "minmax_azalt": lambda g, b, a: emu_minmax_azalt(g[0], b[0], _duz(a[0]), a[1], a[2], a[3]),
    "dogrusal_olcekle": lambda g, b, a: emu_dogrusal_olcekle(g[0], b[0], _duz(a[0]), _duz(a[1]), a[2], a[3], a[4]),
    "histogram_paylasimli": lambda g, b, a: emu_histogram_paylasimli(g[0], b[0], _duz(a[0]), a[1], a[2]),
    "cdf_lut": lambda g, b, a: emu_cdf_lut(g[0], b[0], a[0], a[1], a[2]),
    "lut_uygula": lambda g, b, a: emu_lut_uygula(g[0], b[0], _duz(a[0]), _duz(a[1]), a[2], a[3]),
    "clahe_karo_histogram": lambda g, b, a: emu_clahe_karo_histogram(g[0], g[1], b[0], _duz(a[0]), *a[1:]),
    "clahe_kirp_lut": lambda g, b, a: emu_clahe_kirp_lut(g[0], b[0], *a),
    "clahe_ara_degerle": lambda g, b, a: emu_clahe_ara_degerle(g[0], g[1], b[0], b[1], _duz(a[0]), _duz(a[1]), *a[2:]),
    "konvolusyon_3x3": lambda g, b, a: emu_konvolusyon_3x3(g[0], g[1], _duz(a[0]), _duz(a[1]), a[2], a[3], a[4]),
    "medyan_5x5": lambda g, b, a: emu_medyan_5x5(g[0], g[1], b[0], b[1], _duz(a[0]), _duz(a[1]), a[2], a[3]),
}


class ArkaUc:
    """Çekirdek çağırıcı: 'cuda' (CuPy RawModule) ya da 'emulasyon' (Numba CPU)."""

    def __init__(self, tur):
        self.tur = tur
        if tur == "cuda":
            self.xp = cp
            self.modul = cp.RawModule(code=CUDA_KAYNAK, options=("-std=c++17",))
            self.fonk = {ad: self.modul.get_function(ad) for ad in CEKIRDEKLER}
        else:
            self.xp = np

    def calistir(self, ad, izgara, blok, argumanlar):
        if self.tur == "cuda":
            self.fonk[ad](izgara, blok, argumanlar)
        else:
            EMULASYON[ad](izgara, blok, argumanlar)


i32 = np.int32
BLOK1 = 256
KARO = 16


def bir_boyutlu_izgara(n, ust_sinir=None):
    g = (n + BLOK1 - 1) // BLOK1
    return (min(g, ust_sinir) if ust_sinir else g,)


def iki_boyutlu_izgara(H, W):
    return ((W + KARO - 1) // KARO, (H + KARO - 1) // KARO)


def gpu_gorev1(arka, img):
    xp, n = arka.xp, img.size
    gmin = xp.full(1, 255, xp.int32)
    gmax = xp.zeros(1, xp.int32)
    out = xp.empty_like(img)
    arka.calistir("minmax_azalt", bir_boyutlu_izgara(n, 1024), (BLOK1,), (img, i32(n), gmin, gmax))
    arka.calistir("dogrusal_olcekle", bir_boyutlu_izgara(n), (BLOK1,), (img, out, i32(n), gmin, gmax))
    return out


def gpu_gorev2(arka, img):
    xp, n = arka.xp, img.size
    hist = xp.zeros(256, xp.uint32)
    lut = xp.empty(256, xp.uint8)
    out = xp.empty_like(img)
    arka.calistir("histogram_paylasimli", bir_boyutlu_izgara(n, 1024), (BLOK1,), (img, i32(n), hist))
    arka.calistir("cdf_lut", (1,), (256,), (hist, i32(n), lut))
    arka.calistir("lut_uygula", bir_boyutlu_izgara(n), (BLOK1,), (img, out, i32(n), lut))
    return out


def karo_geometrisi(H, W, gx, gy):
    if H % gy == 0 and W % gx == 0:
        return H // gy, W // gx
    return (H + gy - H % gy) // gy, (W + gx - W % gx) // gx


def gpu_gorev3(arka, img, clip_limit=2.0, gx=8, gy=8):
    xp = arka.xp
    H, W = img.shape
    th, tw = karo_geometrisi(H, W, gx, gy)
    alan = th * tw
    sinir = max(int(clip_limit * alan / 256), 1) if clip_limit > 0 else 0
    hists = xp.zeros(gx * gy * 256, xp.uint32)
    luts = xp.empty(gx * gy * 256, xp.uint8)
    out = xp.empty_like(img)
    arka.calistir("clahe_karo_histogram", (gx, gy), (256,), (img, i32(H), i32(W), i32(th), i32(tw), hists))
    arka.calistir("clahe_kirp_lut", (gx * gy,), (256,), (hists, i32(alan), i32(sinir), luts))
    arka.calistir("clahe_ara_degerle", iki_boyutlu_izgara(H, W), (KARO, KARO),
                  (img, out, i32(H), i32(W), i32(th), i32(tw), i32(gx), i32(gy), luts))
    return out


def gpu_gorev4(arka, img, cekirdek_d):
    H, W = img.shape
    out = arka.xp.empty_like(img)
    arka.calistir("konvolusyon_3x3", iki_boyutlu_izgara(H, W), (KARO, KARO), (img, out, i32(H), i32(W), cekirdek_d))
    return out


def gpu_gorev5(arka, img):
    H, W = img.shape
    out = arka.xp.empty_like(img)
    arka.calistir("medyan_5x5", iki_boyutlu_izgara(H, W), (KARO, KARO), (img, out, i32(H), i32(W)))
    return out


ORTALAMA_3x3 = np.full(9, 1.0 / 9.0)        # 3×3 çekirdek, satır sıralı düz dizi (float64)

# %% [markdown]
# ## 5. Emülasyonla doğrulama (OpenCV'ye fark)
#
# Girdiler Görev 1–5 ve 06 notebook'undakilerle aynıdır (512×512). Ayrıca blok boyutunun (16 / 256) katı **olmayan** boyutlar, tek satır ve sabit görüntü denenir. Histogram eşitleme çekirdeği Görev 2'nin `float64` formülünü kullandığından, OpenCV'nin `float32` hesabıyla nadiren 1 gri seviye ayrışabilir (Görev 2 §7); bu yüzden Görev 2 satırlarında `float64` formülünün kendisine olan fark da verilir. Görev 1–5'teki elle yazılmış CPU sürümleri OpenCV ile birebir aynı olduğundan OpenCV ortak referanstır.

# %%
emu = ArkaUc("emulasyon")
astro = ortak.astronot_gri()
girdiler = {
    1: ortak.dusuk_kontrast(astro, alt=95, ust=172),
    2: ortak.dusuk_kontrast(astro, alt=95, ust=172),
    3: ortak.dusuk_kontrast(astro, alt=80, ust=150, aydinlatma=70),
    4: ortak.gauss_gurultu(astro, sigma=20.0),
    5: ortak.tuz_biber(astro, oran=0.10),
}
referans = {
    1: lambda im: cv2.normalize(im, None, 0, 255, cv2.NORM_MINMAX),
    2: cv2.equalizeHist,
    3: lambda im: cv2.createCLAHE(2.0, (8, 8)).apply(im),
    4: lambda im: cv2.blur(im, (3, 3)),
    5: lambda im: cv2.medianBlur(im, 5),
}
adlar = {1: "Görev 1 · min/max + ölçekleme", 2: "Görev 2 · histogram eşitleme", 3: "Görev 3 · CLAHE (2.0, 8×8)",
         4: "Görev 4 · 3×3 ortalama", 5: "Görev 5 · 5×5 medyan"}


def gpu_gorev(arka, no, img):
    if no == 4:
        return gpu_gorev4(arka, img, arka.xp.asarray(ORTALAMA_3x3))
    return {1: gpu_gorev1, 2: gpu_gorev2, 3: gpu_gorev3, 5: gpu_gorev5}[no](arka, img)


emu_sonuclari = {}
satirlar = []
for no, im in girdiler.items():
    emu_sonuclari[no] = gpu_gorev(emu, no, np.ascontiguousarray(im))
    mxd, ortd, n = fark(emu_sonuclari[no], referans[no](im))
    satirlar.append([adlar[no], f"{im.shape[0]}×{im.shape[1]}", mxd, f"{ortd:.6f}", n])
tablo_yaz(["görev (CUDA çekirdeği, CPU emülasyonu)", "boyut", "maks fark", "ort. fark", "farklı piksel"], satirlar)

def esitle_float64_kontrol(im):
    """Yalnız kontrol: Görev 2'nin float64 formülünün NumPy hâli (cdf_min, sabit görüntü koruması)."""
    cdf = np.cumsum(np.bincount(im.ravel(), minlength=256))
    cmin = cdf[cdf > 0][0]
    if cmin == im.size:
        return im.copy()
    lut = np.clip(np.rint((cdf - cmin) / (im.size - cmin) * 255.0), 0, 255).astype(np.uint8)
    return lut[im]


rng = np.random.default_rng(ortak.TOHUM)
satirlar = []
for boyut in [(257, 131), (37, 45), (1, 50), (300, 17)]:
    im = rng.integers(20, 230, boyut).astype(np.uint8)
    for no in range(1, 6):
        if no == 3 and min(boyut) < 16:
            continue
        sonuc = gpu_gorev(emu, no, im)
        ek = fark(sonuc, esitle_float64_kontrol(im))[0] if no == 2 else "—"
        satirlar.append([f"{boyut[0]}×{boyut[1]}", adlar[no], fark(sonuc, referans[no](im))[0], ek])
sabit = np.full((20, 33), 128, np.uint8)
for no in (1, 2):
    satirlar.append(["20×33 sabit=128", adlar[no], fark(gpu_gorev(emu, no, sabit), sabit)[0], "—"])
for c, g in [(4.0, (4, 4)), (0.0, (8, 8)), (40.0, (6, 5))]:
    im = np.ascontiguousarray(girdiler[3][:500, :377])
    satirlar.append([f"500×377, clip={c}, ızgara={g}", "Görev 3 · CLAHE",
                     fark(gpu_gorev3(emu, im, c, *g), cv2.createCLAHE(c, g).apply(im))[0], "—"])
tablo_yaz(["boyut / parametre", "görev", "OpenCV'ye maks fark", "Görev 2 float64 formülüne maks fark"], satirlar)

fig, eks = plt.subplots(2, 5, figsize=(20, 8.5))
for j, (no, im) in enumerate(girdiler.items()):
    eks[0, j].imshow(im, cmap="gray", vmin=0, vmax=255)
    eks[0, j].set_title(f"Görev {no} girdisi")
    eks[1, j].imshow(emu_sonuclari[no], cmap="gray", vmin=0, vmax=255)
    eks[1, j].set_title(f"CUDA çekirdeği (emülasyon)\nOpenCV'ye maks fark = {fark(emu_sonuclari[no], referans[no](im))[0]}")
    eks[0, j].axis("off")
    eks[1, j].axis("off")
fig.suptitle("Madde 6b — CUDA çekirdeklerinin CPU emülasyonuyla elde edilen çıktılar")
fig.tight_layout()
goster(fig, "07_emulasyon_ciktilari.png")

# %% [markdown]
# ## 6. GPU'da çalıştırma ve doğrulama (yalnızca GPU varsa)
#
# Aynı `gpu_gorev*` fonksiyonları bu kez `ArkaUc("cuda")` ile çağrılır: `cp.RawModule` kaynağı GPU'nun mimarisi için derler, girdiler `cp.asarray` ile cihaza kopyalanır, sonuç `.get()` ile geri alınır ve OpenCV ile karşılaştırılır.

# %%
GPU_SONUC = None
if not GPU_VAR:
    print("GPU bulunamadı — bu bölüm Colab T4 üzerinde çalıştırılmalı")
else:
    ozellik = cp.cuda.runtime.getDeviceProperties(0)
    print("GPU:", ozellik["name"].decode(), "| hesaplama yeteneği:", f"{ozellik['major']}.{ozellik['minor']}",
          "| CuPy", cp.__version__)
    gpu = ArkaUc("cuda")
    GPU_SONUC = {}
    satirlar = []
    for no, im in girdiler.items():
        GPU_SONUC[no] = gpu_gorev(gpu, no, cp.asarray(np.ascontiguousarray(im))).get()
        mxd, ortd, n = fark(GPU_SONUC[no], referans[no](im))
        satirlar.append([adlar[no], mxd, f"{ortd:.6f}", n, fark(GPU_SONUC[no], emu_sonuclari[no])[0]])
    tablo_yaz(["görev (GPU)", "OpenCV'ye maks fark", "ort. fark", "farklı piksel", "emülasyona maks fark"], satirlar)
    for no, sonuc in GPU_SONUC.items():
        kaydet(f"07_gpu_cikti_gorev{no}.png", sonuc)

# %% [markdown]
# ## 7. CPU ↔ GPU süre ölçümü (yalnızca GPU varsa)
#
# * **GPU (yalnız çekirdek):** girdi ve çıktı cihazdadır; süre `cp.cuda.Event` ile ölçülür (ara dizi ayırma ve bütün çekirdek çağrıları dahil).
# * **GPU (kopyalama dahil):** `cp.asarray` (ana bellek → GPU) + çekirdekler + `.get()` (GPU → ana bellek), `time.perf_counter` ile.
# * **CPU:** aynı işin OpenCV sürümü (Görev 1–5'teki elle sürümlerin süreleri o notebook'larda ve 06'da).
#
# Her ölçüm 3 ısınma + 20 tekrarın ortancasıdır. 512×512 ve 2048×2048 boyutları ölçülür.

# %%
def gpu_sure_cekirdek(f, *argumanlar, tekrar=20, isinma=3):
    for _ in range(isinma):
        f(*argumanlar)
    cp.cuda.Device().synchronize()
    sureler = []
    for _ in range(tekrar):
        bas, son = cp.cuda.Event(), cp.cuda.Event()
        bas.record()
        f(*argumanlar)
        son.record()
        son.synchronize()
        sureler.append(cp.cuda.get_elapsed_time(bas, son))
    return float(np.median(sureler))


def gpu_sure_kopyali(f, img, tekrar=20, isinma=3):
    def tam():
        sonuc = f(cp.asarray(img)).get()      # .get() senkronize eder
        return sonuc
    for _ in range(isinma):
        tam()
    sureler = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        tam()
        sureler.append(time.perf_counter() - t0)
    return 1000.0 * float(np.median(sureler))


if not GPU_VAR:
    print("GPU bulunamadı — bu bölüm Colab T4 üzerinde çalıştırılmalı")
else:
    for olcek in (1, 4):
        print(f"\n{512 * olcek}×{512 * olcek}:")
        satirlar = []
        for no, im in girdiler.items():
            im = np.ascontiguousarray(cv2.resize(im, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_NEAREST))
            f = lambda d, no=no: gpu_gorev(gpu, no, d)
            t_cpu = sure_olc(referans[no], im)
            d = cp.asarray(im)
            t_cek = gpu_sure_cekirdek(f, d)
            t_kop = gpu_sure_kopyali(f, im)
            dogru = fark(f(d).get(), referans[no](im))[0]
            satirlar.append([adlar[no], f"{t_cpu:.3f}", f"{t_cek:.3f}", f"{t_kop:.3f}",
                             f"{t_cpu / t_cek:.2f}×", f"{t_cpu / t_kop:.2f}×", dogru])
        tablo_yaz(["görev", "CPU OpenCV (ms)", "GPU çekirdek (ms)", "GPU + kopya (ms)",
                   "hızlanma (çekirdek)", "hızlanma (kopyalı)", "OpenCV'ye maks fark"], satirlar)

# %% [markdown]
# ## 8. Yorum
#
# * **Derleme:** CUDA C++ kaynağındaki 10 çekirdeğin tamamı NVRTC 12.9 ile `compute_75` (T4) için uyarısız derlendi; PTX'te 10 `.entry` var (§2).
# * **Mantık doğrulaması:** Çekirdeklerin ızgara/blok indekslemesini, `__syncthreads` aşamalarını ve atomik birikimlerini birebir izleyen CPU emülasyonu, beş görevin 512×512 girdilerinde OpenCV ile **piksel piksel aynı** sonucu verdi (maks fark 0). Blok boyutunun katı olmayan boyutlarda (257×131, 37×45, 300×17, 1×50), sabit görüntüde ve 500×377 CLAHE testlerinde de fark 0; tek istisna 37×45'te histogram eşitlemedeki 1 gri seviyelik farktır. Bu fark Görev 2 §7'de açıklanan `float64`/`float32` yuvarlama farkıdır: çekirdeğin sonucu Görev 2'nin `float64` formülüyle birebir aynıdır (son sütunda 0).
# * **Kayan nokta:** Ara değerleme ve konvolüsyonda FMA birleştirmesi `__fmul_rn`/`__fadd_rn` gibi içsel fonksiyonlarla engellendi; böylece GPU'da da CPU ve OpenCV ile aynı yuvarlama beklenir. `atomicAdd` ile yapılan tamsayı sayımlar sıradan bağımsızdır; GPU sonucu deterministiktir.
# * **Paralellik tasarımı:** Histogramda her blok önce paylaşımlı bellekteki 256 kutuya sayar, global belleğe blok başına en fazla 256 atomik ekleme yapar; bu, her piksel için global `atomicAdd` yapmaya göre çakışmayı çok azaltır. 3×3 konvolüsyonda 16×16 thread 18×18'lik karoyu bir kez yükleyip her pikseli 9 kez paylaşımlı bellekten okur. Medyanda her thread 25 elemanlık dizisini kendi yazmaçlarında/yerel belleğinde sıralar.
# * **Bu makinede yapılamayan:** Burada GPU olmadığı için §6 (GPU'da doğrulama) ve §7 (CPU ↔ GPU süreleri) atlandı; bu bölümlerin çıktıları için notebook Colab T4'te çalıştırılmalıdır. GPU süre sayısı burada verilmedi.

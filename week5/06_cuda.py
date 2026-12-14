# %% [markdown]
# # Hafta 5 · Görev 4 (Renk Uzayları) — Madde 6: Beş görevin CUDA sürümü
#
# **Hazırlayan:** Iliya Dindar (20242013101) — bireysel çalışma. Bu görev Aralık 2026'da yapay zekâ (Claude) desteğiyle yeniden yazılmıştır.
#
# | Değerlendirme maddesi | Bu dosyadaki bölüm |
# | --- | --- |
# | Madde 6 — CUDA C++ kaynağı (CuPy `RawModule` ile yüklenir) ve NVRTC derleme kontrolü | §1, §2 |
# | Madde 6 — Görev 1–2: histogram kernel'ı, **shared memory + `atomicAdd`**, kutu/aralık/maske destekli | §1 (`hist_kernel`), §3, §6 |
# | Madde 6 — Görev 3: gri kernel'ı + **SAD indirgeme kernel'ı** (blok içi paylaşımlı bellek ağacı + `atomicAdd`) | §1 (`gray_kernel`, `sad_kernel`), §3, §6 |
# | Madde 6 — Görev 4: renk dönüşümleri `__device__` fonksiyonlar, **`__device__` fonksiyon pointer tablosu** (`d_table`) ile seçim | §1 (`convert_kernel`), §4, §6 |
# | Madde 6 — Görev 5: LUT ile renklendirme kernel'ı (palet paylaşımlı bellekte) | §1 (`lut_kernel`), §3, §6 |
# | Madde 6 — CPU/OpenCV ile GPU arasında hata 0 ve 4096×4096 görüntüde CPU–GPU süreleri (kopyalı/kopyasız) | §6, §7 |
# | Yorum | §8 |
#
# Aynı kod **`06_cuda.py`** dosyasında da birebir bulunur.
#
# > **GPU notu:** Bu notebook'un kaydedilmiş çıktıları GPU'suz bir ortamda üretildi. Bu ortamda yapılanlar: (1) bütün kernel'ların **NVRTC ile derlenmesi** (`compute_75`, T4 mimarisi), (2) `__device__` piksel fonksiyonlarının ve fonksiyon pointer tablosunun **aynı C++ metninin** `g++` ile CPU'da derlenip 16.777.216 rengin tamamında OpenCV ile karşılaştırılması, (3) histogram, SAD indirgeme ve LUT kernel'larının thread/blok algoritmasının **Numba ile birebir öykünmesi** (aynı indeksleme, aynı paylaşımlı bellek ve atomik toplama mantığı). GPU'da çalıştırma ve süre ölçümü hücreleri burada `GPU bulunamadı — bu bölüm Colab T4 üzerinde çalıştırılmalı` yazıp atlanır; **GPU çıktıları için notebook Colab'da T4 GPU ile çalıştırılmalıdır** (*Runtime → Change runtime type → T4 GPU*; CuPy Colab'da kuruludur).

# %%
import sys
import os
import time
import ctypes
import tempfile
import subprocess
from pathlib import Path

import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["figure.dpi"] = 80          # notebook içi gösterim çözünürlüğü (kaydedilen dosyalar savefig dpi ile)
import numpy as np
import cv2
import math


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
YEDEK_URL = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/rocket.jpg"


def goruntu_yolu():
    for p in [HAFTA.parent / "week4" / "assets" / "rocket.jpg",
              Path("../week4/assets/rocket.jpg"), Path("week4/assets/rocket.jpg")]:
        if p.exists():
            return p
    import urllib.request
    hedef = Path("/tmp/rocket.jpg")
    urllib.request.urlretrieve(YEDEK_URL, hedef)
    return hedef


def tum_renkler():
    v = np.arange(1 << 24, dtype=np.uint32)
    return np.stack([(v >> 16) & 255, (v >> 8) & 255, v & 255], axis=-1).astype(np.uint8).reshape(4096, 4096, 3)


def sad(a, b):
    return int(np.abs(a.astype(np.int64) - b.astype(np.int64)).sum())


# GPU var mı?
GPU_MESAJ = "GPU bulunamadı — bu bölüm Colab T4 üzerinde çalıştırılmalı"
try:
    import cupy as cp
    GPU_VAR = cp.cuda.runtime.getDeviceCount() > 0
    if GPU_VAR:
        ozl = cp.cuda.runtime.getDeviceProperties(0)
        print("GPU:", ozl["name"].decode(), "| compute capability", f"{ozl['major']}.{ozl['minor']}",
              "| SM sayısı", ozl["multiProcessorCount"], "| CuPy", cp.__version__)
except Exception as e:
    GPU_VAR = False
    print(f"CuPy/GPU yok ({type(e).__name__}).", GPU_MESAJ)

img = cv2.imread(str(goruntu_yolu()), cv2.IMREAD_COLOR)
TUM = tum_renkler()
print(f"Fotoğraf {img.shape[1]}x{img.shape[0]} | test görüntüsü {TUM.shape[1]}x{TUM.shape[0]} (16.777.216 rengin hepsi)")

# %% [markdown]
# ## §1 CUDA C++ kaynağı
#
# Kaynak iki parçadır: **(a) piksel fonksiyonları** (`__device__`, tek pikselde çalışır; gri dönüşüm ve altı renk dönüşümü, OpenCV'nin 8 bit sabit noktalı formülleriyle — Madde 3–4'teki formüllerin C++ hali) ve **(b) kernel'lar**. Bütün kernel'lar *grid-stride* döngüsü kullanır: thread `p = blockIdx.x·blockDim.x + threadIdx.x` pikselinden başlar ve toplam thread sayısı kadar ilerler; böylece her boyuttaki görüntü sabit bir grid ile işlenir.
#
# * **`hist_kernel`** — her blok kendi 256'ya kadar kutuluk histogramını **paylaşımlı bellekte** (`extern __shared__`) tutar; pikseller blok içi `atomicAdd` ile sayılır (paylaşımlı bellek atomikleri global belleğe göre çok ucuzdur), blok bitince sıfır olmayan kutular global histograma tek `atomicAdd` ile eklenir. Kutu indeksi, Madde 2'deki OpenCV uyumlu formülle CPU'da hazırlanan 256 elemanlı tablodan (`bin_lut`, aralık dışı = −1) okunur; isteğe bağlı maske desteklenir.
# * **`gray_kernel`** — BT.601, `(3735·B + 19235·G + 9798·R + 2¹⁴) ≫ 15`.
# * **`sad_kernel`** — her thread kendi payına düşen `|a−b|` toplamını ve en büyüğünü biriktirir; blok içinde paylaşımlı bellekte ikili ağaç indirgemesi yapılır, blok sonucu global `atomicAdd` (64 bit toplam) ve `atomicMax` ile birleştirilir.
# * **`convert_kernel`** — hangi dönüşümü yaptığını bilmez: `PixelFn f = d_table[which];` ile **`__device__` fonksiyon pointer tablosundan** aldığı fonksiyonu çağırır. HSV'nin bölme tabloları `__constant__` bellekte tutulur.
# * **`lut_kernel`** — 256×3 bayt paleti önce bloğun paylaşımlı belleğine yükler, sonra her piksel için `out = lut[gri]` yazar.

# %%
ORTAK_BASLIK = r"""
typedef unsigned char uchar;
"""

PIKSEL_FONKSIYONLARI = r"""
extern "C" {
// ----- yardımcılar: OpenCV'deki CV_DESCALE ve saturate_cast<uchar> karşılıkları -----
__device__ __forceinline__ int descale(int x, int n) { return (x + (1 << (n - 1))) >> n; }
__device__ __forceinline__ uchar sat_u8(int v) { return (uchar)(v < 0 ? 0 : (v > 255 ? 255 : v)); }
__device__ __forceinline__ int imax(int a, int b) { return a > b ? a : b; }
__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }

// HSV bölme tabloları: sdiv[i] = round(255*2^12/i), hdiv[i] = round(180*2^12/(6i)); CPU'dan doldurulur
__constant__ int c_sdiv[256];
__constant__ int c_hdiv[256];

// Tek piksel fonksiyonu tipi: girdi 3 bayt, çıktı en fazla 3 bayt
typedef void (*PixelFn)(const uchar* in, uchar* out);

__device__ void bgr2gray_fn(const uchar* in, uchar* out) {
    out[0] = (uchar)descale(in[0] * 3735 + in[1] * 19235 + in[2] * 9798, 15);
}

__device__ __forceinline__ int y14(int b, int g, int r) { return descale(b * 1868 + g * 9617 + r * 4899, 14); }

__device__ void bgr2ycrcb_fn(const uchar* in, uchar* out) {
    int b = in[0], g = in[1], r = in[2];
    int y = y14(b, g, r);
    out[0] = sat_u8(y);
    out[1] = sat_u8(descale((r - y) * 11682 + (128 << 14), 14));   // Cr
    out[2] = sat_u8(descale((b - y) * 9241 + (128 << 14), 14));    // Cb
}

__device__ void bgr2yuv_fn(const uchar* in, uchar* out) {
    int b = in[0], g = in[1], r = in[2];
    int y = y14(b, g, r);
    out[0] = sat_u8(y);
    out[1] = sat_u8(descale((b - y) * 8061 + (128 << 14), 14));    // U
    out[2] = sat_u8(descale((r - y) * 14369 + (128 << 14), 14));   // V
}

__device__ void bgr2xyz_fn(const uchar* in, uchar* out) {
    int b = in[0], g = in[1], r = in[2];
    out[0] = sat_u8(descale(r * 1689 + g * 1465 + b * 739, 12));   // X
    out[1] = sat_u8(descale(r * 871 + g * 2929 + b * 296, 12));    // Y
    out[2] = sat_u8(descale(r * 79 + g * 488 + b * 3892, 12));     // Z
}

__device__ void bgr2hsv_fn(const uchar* in, uchar* out) {
    int b = in[0], g = in[1], r = in[2];
    int v = imax(imax(b, g), r);
    int diff = v - imin(imin(b, g), r);
    int s = descale(diff * c_sdiv[v], 12);
    int ton = (v == r) ? (g - b) : ((v == g) ? (b - r + 2 * diff) : (r - g + 4 * diff));
    int h = descale(ton * c_hdiv[diff], 12);
    if (h < 0) h += 180;
    out[0] = sat_u8(h);
    out[1] = sat_u8(s);
    out[2] = (uchar)v;
}

__device__ void ycrcb2bgr_fn(const uchar* in, uchar* out) {
    int y = in[0], cr = in[1] - 128, cb = in[2] - 128;
    out[0] = sat_u8(y + descale(cb * 29049, 14));                  // B
    out[1] = sat_u8(y + descale(cb * -5636 + cr * -11698, 14));    // G
    out[2] = sat_u8(y + descale(cr * 22987, 14));                  // R
}

// __device__ fonksiyon pointer tablosu (C'deki fonksiyon pointer dizisinin GPU karşılığı)
// indeks: 0 GRAY, 1 YCrCb, 2 YUV, 3 XYZ, 4 HSV, 5 YCrCb->BGR
__device__ PixelFn d_table[6] = { bgr2gray_fn, bgr2ycrcb_fn, bgr2yuv_fn, bgr2xyz_fn, bgr2hsv_fn, ycrcb2bgr_fn };
}
"""

KERNELLER = r"""
extern "C" {
// ---------- Görev 1-2: histogram (shared memory + atomicAdd) ----------
__global__ void hist_kernel(const uchar* img, int n_pixels, int n_channels, int channel,
                            const int* bin_lut, const uchar* mask, int use_mask,
                            int bins, unsigned int* hist) {
    extern __shared__ unsigned int s_hist[];
    for (int i = threadIdx.x; i < bins; i += blockDim.x) s_hist[i] = 0u;
    __syncthreads();
    int stride = blockDim.x * gridDim.x;
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < n_pixels; p += stride) {
        if (use_mask && mask[p] == 0) continue;
        int k = bin_lut[img[(size_t)p * n_channels + channel]];
        if (k >= 0) atomicAdd(&s_hist[k], 1u);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < bins; i += blockDim.x)
        if (s_hist[i] != 0u) atomicAdd(&hist[i], s_hist[i]);
}

// ---------- Görev 3: gri dönüşüm ----------
__global__ void gray_kernel(const uchar* bgr, uchar* gray, int n_pixels) {
    int stride = blockDim.x * gridDim.x;
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < n_pixels; p += stride)
        bgr2gray_fn(bgr + (size_t)p * 3, gray + p);
}

// ---------- Görev 3: hata değeri, SAD + en büyük fark (blok içi ağaç indirgeme, blockDim = 256) ----------
__global__ void sad_kernel(const uchar* a, const uchar* b, int n, unsigned long long* out_sum, unsigned int* out_max) {
    __shared__ unsigned long long s_sum[256];
    __shared__ unsigned int s_max[256];
    unsigned long long acc = 0ull;
    unsigned int mx = 0u;
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        int d = (int)a[i] - (int)b[i];
        unsigned int ad = (unsigned int)(d < 0 ? -d : d);
        acc += ad;
        mx = ad > mx ? ad : mx;
    }
    s_sum[threadIdx.x] = acc;
    s_max[threadIdx.x] = mx;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + off];
            s_max[threadIdx.x] = s_max[threadIdx.x] > s_max[threadIdx.x + off] ? s_max[threadIdx.x] : s_max[threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(out_sum, s_sum[0]);
        atomicMax(out_max, s_max[0]);
    }
}

// ---------- Görev 4: renk dönüşümü, fonksiyon pointer tablosundan seçim ----------
__global__ void convert_kernel(const uchar* src, uchar* dst, int n_pixels, int which, int out_ch) {
    PixelFn f = d_table[which];                 // hangi dönüşüm? -> tablodan pointer
    int stride = blockDim.x * gridDim.x;
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < n_pixels; p += stride) {
        uchar o[3];
        f(src + (size_t)p * 3, o);              // dolaylı (indirect) çağrı
        for (int c = 0; c < out_ch; ++c) dst[(size_t)p * out_ch + c] = o[c];
    }
}

// ---------- Görev 5: LUT ile renklendirme (palet paylaşımlı bellekte) ----------
__global__ void lut_kernel(const uchar* gray, const uchar* lut, uchar* out, int n_pixels) {
    __shared__ uchar s_lut[256 * 3];
    for (int i = threadIdx.x; i < 256 * 3; i += blockDim.x) s_lut[i] = lut[i];
    __syncthreads();
    int stride = blockDim.x * gridDim.x;
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < n_pixels; p += stride) {
        int g = gray[p];
        out[(size_t)p * 3 + 0] = s_lut[g * 3 + 0];
        out[(size_t)p * 3 + 1] = s_lut[g * 3 + 1];
        out[(size_t)p * 3 + 2] = s_lut[g * 3 + 2];
    }
}
}
"""

KAYNAK = ORTAK_BASLIK + PIKSEL_FONKSIYONLARI + KERNELLER
KERNEL_ADLARI = ["hist_kernel", "gray_kernel", "sad_kernel", "convert_kernel", "lut_kernel"]
print(f"CUDA kaynağı: {len(KAYNAK.splitlines())} satır, kernel'lar: {', '.join(KERNEL_ADLARI)}")
(SONUC / "m6_kernels.cu").write_text(KAYNAK, encoding="utf-8")

# %% [markdown]
# ## §2 NVRTC ile derleme kontrolü
#
# Kaynak, CuPy'nin de kullandığı NVRTC derleyicisiyle Turing (T4, `compute_75`) için PTX'e derlenir; derleme günlüğü ve PTX içinde her kernel'ın giriş noktası (`.entry`) kontrol edilir. Bu adım GPU gerektirmez.

# %%
def nvrtc_derle(kaynak, mimari="compute_75"):
    from cuda.bindings import nvrtc
    err, prog = nvrtc.nvrtcCreateProgram(kaynak.encode(), b"hafta5_kernels.cu", 0, [], [])
    assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS
    secenek = [f"--gpu-architecture={mimari}".encode(), b"-std=c++17"]
    sonuc, = nvrtc.nvrtcCompileProgram(prog, len(secenek), secenek)
    _, n = nvrtc.nvrtcGetProgramLogSize(prog)
    log = b" " * n
    nvrtc.nvrtcGetProgramLog(prog, log)
    ptx = b""
    if sonuc == nvrtc.nvrtcResult.NVRTC_SUCCESS:
        _, n = nvrtc.nvrtcGetPTXSize(prog)
        ptx = b" " * n
        nvrtc.nvrtcGetPTX(prog, ptx)
    return sonuc, log.decode(errors="replace").strip("\x00 \n"), ptx.decode(errors="replace")


try:
    from cuda.bindings import nvrtc as _nv
    _, ana, alt = _nv.nvrtcVersion()
    sonuc, log, ptx = nvrtc_derle(KAYNAK)
    print(f"NVRTC {ana}.{alt}, hedef compute_75: {sonuc.name}")
    print("Derleme günlüğü:", log if log else "(boş — uyarı yok)")
    for k in KERNEL_ADLARI:
        print(f"  .entry {k:<15}: {'VAR' if f'.entry {k}' in ptx else 'YOK'}")
    print(f"  d_table (fonksiyon pointer tablosu) PTX'te global olarak tanımlı: {'d_table' in ptx}")
    print(f"  dolaylı (fonksiyon pointer'ı ile) çağrı prototipi PTX'te var mı: {'prototype' in ptx}")
    print(f"PTX boyutu: {len(ptx):,} karakter")
    assert sonuc == _nv.nvrtcResult.NVRTC_SUCCESS and all(f".entry {k}" in ptx for k in KERNEL_ADLARI)
except ImportError:
    print("cuda-python (NVRTC) kurulu değil; derleme kontrolü CuPy RawModule ile GPU bölümünde yapılır.")

# %% [markdown]
# ## §3 Kernel mantığının CPU'da doğrulanması (GPU'suz ortam için)
#
# GPU olmadan da kernel'ların doğru olduğunu göstermek için iki yol kullanıldı:
#
# 1. **Aynı C++ metni CPU'da derlenir** (§4): `__device__`, `__forceinline__`, `__constant__` anahtar kelimeleri boş makrolarla kaldırılıp `PIKSEL_FONKSIYONLARI` metni **hiç değiştirilmeden** `g++` ile derlenir. Küçük bir sürücü fonksiyonu, `convert_kernel`'ın döngüsünü taklit ederek dönüşümü `d_table[which]` fonksiyon pointer'ı üzerinden çağırır.
# 2. **Kernel'ların thread/blok algoritması Numba ile öykünülür** (bu bölüm): her blok için paylaşımlı bellek dizisi ayrı tutulur; `__syncthreads()` engelleri, blok içindeki bütün thread'lerin bir aşamayı bitirmeden sonrakine geçmemesi biçiminde (aşama aşama döngüler) modellenir; `atomicAdd` tam sayı toplaması olduğu için sırası sonucu değiştirmez ve sıralı toplama ile aynı sonucu verir. İndeksleme (`p = blockIdx·blockDim + threadIdx`, grid-stride adımı) kernel'dakiyle aynıdır.

# %%
import numba


@numba.njit(cache=False)
def emu_hist_kernel(img_flat, n_pixels, n_channels, channel, bin_lut, mask, use_mask, bins, grid, block):
    hist = np.zeros(bins, np.uint32)                       # global bellek
    stride = block * grid
    for bid in range(grid):                                # her blok
        s_hist = np.zeros(bins, np.uint32)                 # bloğun paylaşımlı belleği
        # aşama 1: sıfırlama (for i = threadIdx; i < bins; i += blockDim) -> __syncthreads
        for tid in range(block):
            i = tid
            while i < bins:
                s_hist[i] = 0
                i += block
        # aşama 2: grid-stride sayım, paylaşımlı bellek atomicAdd -> __syncthreads
        for tid in range(block):
            p = bid * block + tid
            while p < n_pixels:
                if not (use_mask != 0 and mask[p] == 0):
                    k = bin_lut[img_flat[p * n_channels + channel]]
                    if k >= 0:
                        s_hist[k] += 1                     # atomicAdd(&s_hist[k], 1)
                p += stride
        # aşama 3: global histograma birleştirme
        for tid in range(block):
            i = tid
            while i < bins:
                if s_hist[i] != 0:
                    hist[i] += s_hist[i]                   # atomicAdd(&hist[i], s_hist[i])
                i += block
    return hist


@numba.njit(cache=False)
def emu_gray_kernel(bgr_flat, n_pixels, grid, block):
    gray = np.zeros(n_pixels, np.uint8)
    stride = block * grid
    for bid in range(grid):
        for tid in range(block):
            p = bid * block + tid
            while p < n_pixels:
                b = np.int32(bgr_flat[3 * p])
                g = np.int32(bgr_flat[3 * p + 1])
                r = np.int32(bgr_flat[3 * p + 2])
                gray[p] = (b * 3735 + g * 19235 + r * 9798 + (1 << 14)) >> 15
                p += stride
    return gray


@numba.njit(cache=False)
def emu_sad_kernel(a, b, n, grid, block):
    out_sum = np.uint64(0)
    out_max = np.uint32(0)
    stride = block * grid
    for bid in range(grid):
        s_sum = np.zeros(block, np.uint64)
        s_max = np.zeros(block, np.uint32)
        for tid in range(block):                           # aşama 1: thread başına birikim
            acc = np.uint64(0)
            mx = np.uint32(0)
            i = bid * block + tid
            while i < n:
                d = np.int32(a[i]) - np.int32(b[i])
                ad = np.uint32(-d if d < 0 else d)
                acc += ad
                if ad > mx:
                    mx = ad
                i += stride
            s_sum[tid] = acc
            s_max[tid] = mx
        off = block // 2                                   # aşama 2: ağaç indirgeme (her adım sonrası __syncthreads)
        while off > 0:
            for tid in range(off):
                s_sum[tid] += s_sum[tid + off]
                if s_max[tid + off] > s_max[tid]:
                    s_max[tid] = s_max[tid + off]
            off >>= 1
        out_sum += s_sum[0]                                # atomicAdd
        if s_max[0] > out_max:                             # atomicMax
            out_max = s_max[0]
    return out_sum, out_max


@numba.njit(cache=False)
def emu_lut_kernel(gray, lut_flat, n_pixels, grid, block):
    out = np.zeros(n_pixels * 3, np.uint8)
    stride = block * grid
    for bid in range(grid):
        s_lut = np.zeros(768, np.uint8)
        for tid in range(block):                           # paylaşımlı belleğe palet yükleme
            i = tid
            while i < 768:
                s_lut[i] = lut_flat[i]
                i += block
        for tid in range(block):                           # __syncthreads sonrası piksel döngüsü
            p = bid * block + tid
            while p < n_pixels:
                g = gray[p]
                out[3 * p] = s_lut[3 * g]
                out[3 * p + 1] = s_lut[3 * g + 1]
                out[3 * p + 2] = s_lut[3 * g + 2]
                p += stride
    return out


def kutu_tablosu(bins, value_range):
    """Madde 2'deki OpenCV uyumlu kutu tablosu (aralık dışı = -1)."""
    alt, ust = float(np.float32(value_range[0])), float(np.float32(value_range[1]))
    t = bins / (ust - alt)
    tablo = np.full(256, -1, np.int32)
    for v in range(256):
        if alt <= v < ust:
            tablo[v] = min(max(math.floor(v * t - t * alt), 0), bins - 1)
    return tablo


GRID, BLOCK = 80, 256          # öykünmede kullanılan grid (T4'te 40 SM x 2 blok gibi)
H, W, _ = img.shape
daire = np.zeros((H, W), np.uint8)
cv2.circle(daire, (W // 2, H // 2), min(H, W) // 3, 255, -1)
bos_maske = np.zeros(1, np.uint8)

print("Histogram kernel öykünmesi vs cv2.calcHist:")
t0 = time.perf_counter()
hist_maks = 0
for girdi_ad, girdi in [("foto", img), ("tüm renkler", TUM)]:
    duz = np.ascontiguousarray(girdi).ravel()
    n = girdi.shape[0] * girdi.shape[1]
    senaryolar = [(256, (0, 256), None)] + ([(32, (0, 256), None), (100, (0, 255), None), (40, (20, 180), daire)]
                                            if girdi_ad == "foto" else [])
    for bins, rr, m in senaryolar:
        for ch in range(3):
            emu = emu_hist_kernel(duz, n, 3, ch, kutu_tablosu(bins, rr), m.ravel() if m is not None else bos_maske,
                                  1 if m is not None else 0, bins, GRID, BLOCK)
            ref = cv2.calcHist([girdi], [ch], m, [bins], list(rr)).ravel()
            fark = float(np.abs(emu.astype(np.float64) - ref).max())
            hist_maks = max(hist_maks, fark)
            print(f"  {girdi_ad:<12} kanal {'BGR'[ch]} bins={bins:<4} aralık={str(rr):<10} maske={'var' if m is not None else 'yok'}"
                  f" -> en büyük kutu farkı {fark:.0f}, toplam {int(emu.sum()):,}")
print(f"  (süre {time.perf_counter()-t0:.1f} s, en büyük fark {hist_maks:.0f})")
assert hist_maks == 0

gri_cv_foto, gri_cv_tum = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.cvtColor(TUM, cv2.COLOR_BGR2GRAY)
gri_emu_foto = emu_gray_kernel(img.ravel(), H * W, GRID, BLOCK)
gri_emu_tum = emu_gray_kernel(TUM.ravel(), TUM.shape[0] * TUM.shape[1], GRID, BLOCK)
print("\nGri kernel öykünmesi + SAD kernel öykünmesi:")
for ad_, emu, ref in [("foto", gri_emu_foto, gri_cv_foto), ("tüm renkler", gri_emu_tum, gri_cv_tum)]:
    s_emu, m_emu = emu_sad_kernel(emu, ref.ravel(), emu.size, GRID, BLOCK)
    print(f"  {ad_:<12}: SAD kernel -> {int(s_emu)} (maks {int(m_emu)}), NumPy SAD -> {sad(emu, ref.ravel())}")
    assert int(s_emu) == 0
# SAD kernel'ının sıfırdan farklı durumda da doğru topladığını göster: kayan noktalı gri vs OpenCV
gri_float = np.clip(np.rint(TUM[..., 0] * 0.114 + TUM[..., 1] * 0.587 + TUM[..., 2] * 0.299), 0, 255).astype(np.uint8).ravel()
s_emu, m_emu = emu_sad_kernel(gri_float, gri_cv_tum.ravel(), gri_float.size, GRID, BLOCK)
s_ters, _ = emu_sad_kernel(TUM[..., 2].ravel().copy(), TUM[..., 0].ravel().copy(), gri_float.size, GRID, BLOCK)
print(f"  SAD kernel sıfırdan farklı test (kayan nokta gri vs cv2): {int(s_emu):,} (maks {int(m_emu)}), "
      f"NumPy: {sad(gri_float, gri_cv_tum.ravel()):,}")
print(f"  SAD kernel büyük toplam testi (R kanalı vs B kanalı): {int(s_ters):,}, NumPy: {sad(TUM[..., 2], TUM[..., 0]):,}")
assert int(s_emu) == sad(gri_float, gri_cv_tum.ravel()) and int(s_ters) == sad(TUM[..., 2], TUM[..., 0])

lut_yolu = SONUC / "m5_palet_lut_bgr.npy"
if lut_yolu.exists():
    LUT = np.load(lut_yolu)
    print(f"\nLUT: Madde 5'in operatör paleti yüklendi ({lut_yolu.name})")
else:
    LUT = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)[:, 0, :]
    print("\nLUT: Madde 5 paleti bulunamadı, TURBO haritası kullanılıyor")
xray_griler = sorted(SONUC.glob("m5_*_gri.png"))
lut_girdiler = [("foto gri", gri_cv_foto), ("tüm renkler gri", gri_cv_tum)] + \
               [(p.stem, cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)) for p in xray_griler]
print("LUT kernel öykünmesi vs cv2.LUT:")
for ad_, g in lut_girdiler:
    emu = emu_lut_kernel(g.ravel(), LUT.ravel(), g.size, GRID, BLOCK).reshape(*g.shape, 3)
    ref = cv2.LUT(cv2.merge([g, g, g]), LUT.reshape(256, 1, 3))
    s_ = sad(emu, ref)
    print(f"  {ad_:<22}: SAD = {s_}")
    assert s_ == 0

# %% [markdown]
# ## §4 `__device__` piksel fonksiyonları ve fonksiyon pointer tablosu: aynı C++ metni CPU'da
#
# `PIKSEL_FONKSIYONLARI` metni, başına yalnızca `#define __device__`, `#define __forceinline__ inline`, `#define __constant__` satırları eklenerek `g++ -O2 -std=c++17` ile paylaşımlı kütüphaneye derlenir. Sürücü fonksiyonu `host_convert`, `convert_kernel` ile aynı biçimde `PixelFn f = d_table[which];` alır ve her piksel için `f(...)` çağırır. Böylece GPU'da çalışacak dönüşüm kodunun **kendisi** (kopyası değil) 16.777.216 rengin tamamında OpenCV ile karşılaştırılmış olur. (Negatif sayıların sağa kaydırılması C++20'den itibaren standartta aritmetik kaydırmadır; GCC ve NVCC/NVRTC eski standartlarda da aritmetik kaydırma yapar.)

# %%
HOST_SHIM = r"""
#define __device__
#define __forceinline__ inline
#define __constant__
"""
HOST_SURUCU = r"""
extern "C" void host_set_tables(const int* sdiv, const int* hdiv) {
    for (int i = 0; i < 256; ++i) { c_sdiv[i] = sdiv[i]; c_hdiv[i] = hdiv[i]; }
}
extern "C" void host_convert(const uchar* src, uchar* dst, long long n, int which, int out_ch) {
    PixelFn f = d_table[which];
    for (long long p = 0; p < n; ++p) {
        uchar o[3];
        f(src + p * 3, o);
        for (int c = 0; c < out_ch; ++c) dst[p * out_ch + c] = o[c];
    }
}
"""

SDIV = np.zeros(256, np.int32)
HDIV = np.zeros(256, np.int32)
for i in range(1, 256):
    SDIV[i] = int(np.rint((255 << 12) / i))
    HDIV[i] = int(np.rint((180 << 12) / (6.0 * i)))

DONUSUMLER = [  # (indeks, ad, OpenCV kodu, çıktı kanal sayısı) — d_table ile aynı sıra
    (0, "BGR2GRAY", cv2.COLOR_BGR2GRAY, 1), (1, "BGR2YCrCb", cv2.COLOR_BGR2YCrCb, 3),
    (2, "BGR2YUV", cv2.COLOR_BGR2YUV, 3), (3, "BGR2XYZ", cv2.COLOR_BGR2XYZ, 3),
    (4, "BGR2HSV", cv2.COLOR_BGR2HSV, 3), (5, "YCrCb2BGR", cv2.COLOR_YCrCb2BGR, 3),
]

kutuphane = None
derleyici = None
for aday in ("g++", "clang++"):
    if subprocess.run(["which", aday], capture_output=True).returncode == 0:
        derleyici = aday
        break
if derleyici is None:
    print("C++ derleyicisi yok; bu kontrol atlandı (GPU bölümü aynı karşılaştırmayı GPU'da yapar).")
else:
    klasor = Path(tempfile.mkdtemp())
    (klasor / "piksel.cpp").write_text(HOST_SHIM + ORTAK_BASLIK + PIKSEL_FONKSIYONLARI + HOST_SURUCU)
    cikti = subprocess.run([derleyici, "-O2", "-std=c++17", "-shared", "-fPIC", "-Wall",
                            str(klasor / "piksel.cpp"), "-o", str(klasor / "piksel.so")], capture_output=True, text=True)
    print(f"{derleyici} derleme: {'BAŞARILI' if cikti.returncode == 0 else 'HATA'}", cikti.stderr.strip()[:500])
    kutuphane = ctypes.CDLL(str(klasor / "piksel.so"))
    u8p = ctypes.POINTER(ctypes.c_ubyte)
    kutuphane.host_convert.argtypes = [u8p, u8p, ctypes.c_longlong, ctypes.c_int, ctypes.c_int]
    kutuphane.host_set_tables.argtypes = [ctypes.POINTER(ctypes.c_int)] * 2
    kutuphane.host_set_tables(SDIV.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), HDIV.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))

    def cpp_donustur(girdi, which, out_ch):
        girdi = np.ascontiguousarray(girdi)
        n = girdi.shape[0] * girdi.shape[1]
        cik = np.empty((girdi.shape[0], girdi.shape[1], out_ch), np.uint8)
        kutuphane.host_convert(girdi.ctypes.data_as(u8p), cik.ctypes.data_as(u8p), n, which, out_ch)
        return cik[..., 0] if out_ch == 1 else cik

    ycrcb_foto = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    print(f"\n{'d_table[i]':<11}{'dönüşüm':<11}{'SAD foto':>10}{'SAD tüm renk':>14}{'maks':>6}")
    toplam = 0
    for which, ad, kod, och in DONUSUMLER:
        g_foto = ycrcb_foto if ad == "YCrCb2BGR" else img
        s1 = sad(cpp_donustur(g_foto, which, och), cv2.cvtColor(g_foto, kod))
        cik = cpp_donustur(TUM, which, och)
        ref = cv2.cvtColor(TUM, kod)
        s2 = sad(cik, ref)
        toplam += s1 + s2
        print(f"{which:<11}{ad:<11}{s1:>10}{s2:>14}{int(np.abs(cik.astype(int) - ref).max()):>6}")
    print(f"Toplam SAD (6 dönüşüm × 2 girdi, aynı C++ kodu CPU'da): {toplam}")
    assert toplam == 0

# %% [markdown]
# ## §5 GPU: modülün yüklenmesi ve yardımcı fonksiyonlar
#
# Bu ve sonraki hücreler yalnızca CuPy ve bir NVIDIA GPU varsa çalışır. `cp.RawModule` kaynağı NVRTC ile derler; HSV tabloları `__constant__` belleğe `get_global` ile kopyalanır. Grid boyutu SM sayısının 8 katı blok (256 thread) olarak seçilir; grid-stride döngüsü sayesinde görüntü boyutundan bağımsızdır.

# %%
if not GPU_VAR:
    print(GPU_MESAJ)
else:
    mod = cp.RawModule(code=KAYNAK, options=("-std=c++17",))
    K = {ad: mod.get_function(ad) for ad in KERNEL_ADLARI}
    for ad, dizi in [("c_sdiv", SDIV), ("c_hdiv", HDIV)]:
        ptr = mod.get_global(ad)
        cp.ndarray((256,), cp.int32, ptr)[...] = cp.asarray(dizi)
    SM = cp.cuda.runtime.getDeviceProperties(0)["multiProcessorCount"]
    G_BLOK, G_GRID = 256, 8 * SM
    print(f"RawModule derlendi; kernel'lar: {list(K)} | grid = {G_GRID} blok × {G_BLOK} thread")

    def gpu_hist(d_img, n_ch, ch, bins=256, rr=(0, 256), d_mask=None):
        n = d_img.size // n_ch
        d_lut = cp.asarray(kutu_tablosu(bins, rr))
        d_hist = cp.zeros(bins, cp.uint32)
        mask_arg = d_mask if d_mask is not None else cp.zeros(1, cp.uint8)
        K["hist_kernel"]((G_GRID,), (G_BLOK,), (d_img, np.int32(n), np.int32(n_ch), np.int32(ch), d_lut, mask_arg,
                                              np.int32(d_mask is not None), np.int32(bins), d_hist),
                         shared_mem=bins * 4)
        return d_hist

    def gpu_gray(d_bgr):
        n = d_bgr.size // 3
        d_out = cp.empty(d_bgr.shape[:2], cp.uint8)
        K["gray_kernel"]((G_GRID,), (G_BLOK,), (d_bgr, d_out, np.int32(n)))
        return d_out

    def gpu_sad(d_a, d_b):
        d_sum = cp.zeros(1, cp.uint64)
        d_max = cp.zeros(1, cp.uint32)
        K["sad_kernel"]((G_GRID,), (256,), (d_a, d_b, np.int32(d_a.size), d_sum, d_max))
        return d_sum, d_max

    def gpu_convert(d_src, which, out_ch):
        n = d_src.size // 3
        shape = d_src.shape[:2] if out_ch == 1 else (*d_src.shape[:2], out_ch)
        d_out = cp.empty(shape, cp.uint8)
        K["convert_kernel"]((G_GRID,), (G_BLOK,), (d_src, d_out, np.int32(n), np.int32(which), np.int32(out_ch)))
        return d_out

    def gpu_lut(d_gray, d_lut):
        d_out = cp.empty((*d_gray.shape, 3), cp.uint8)
        K["lut_kernel"]((G_GRID,), (G_BLOK,), (d_gray, d_lut, d_out, np.int32(d_gray.size)))
        return d_out

# %% [markdown]
# ## §6 GPU: doğruluk — CPU/OpenCV ile GPU arasında hata
#
# Her görev için GPU sonucu OpenCV'nin CPU sonucuyla karşılaştırılır: histogramlarda en büyük kutu farkı, görüntülerde SAD (GPU'daki `sad_kernel` ile) ve en büyük fark. Beklenen değer her yerde **0**'dır.

# %%
if not GPU_VAR:
    print(GPU_MESAJ)
else:
    d_foto, d_tum = cp.asarray(img), cp.asarray(TUM)
    d_daire = cp.asarray(daire)
    print("Görev 1–2 · histogram:")
    for ad_, d_g, g in [("foto", d_foto, img), ("tüm renkler", d_tum, TUM)]:
        for bins, rr, m in [(256, (0, 256), None), (32, (0, 256), None), (100, (0, 255), None),
                            (40, (20, 180), daire if ad_ == "foto" else None)]:
            for ch in range(3):
                h_gpu = gpu_hist(d_g, 3, ch, bins, rr, d_daire if m is not None else None).get()
                ref = cv2.calcHist([g], [ch], m, [bins], list(rr)).ravel()
                print(f"  {ad_:<12} {'BGR'[ch]} bins={bins:<4} {str(rr):<10} maske={'var' if m is not None else 'yok'}: "
                      f"en büyük fark {np.abs(h_gpu.astype(np.float64) - ref).max():.0f}")

    print("\nGörev 3 · gri + SAD (GPU indirgeme):")
    for ad_, d_g, g in [("foto", d_foto, img), ("tüm renkler", d_tum, TUM)]:
        d_gri = gpu_gray(d_g)
        d_ref = cp.asarray(cv2.cvtColor(g, cv2.COLOR_BGR2GRAY))
        s_, m_ = gpu_sad(d_gri, d_ref)
        print(f"  {ad_:<12}: SAD = {int(s_.get()[0])}, en büyük fark = {int(m_.get()[0])}")

    print("\nGörev 4 · renk dönüşümleri (convert_kernel, d_table[which]):")
    ycrcb_foto = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    for which, ad, kod, och in DONUSUMLER:
        for g_ad, g in [("foto", ycrcb_foto if ad == "YCrCb2BGR" else img), ("tüm renkler", TUM)]:
            sonuc = gpu_convert(cp.asarray(g), which, och)
            ref = cp.asarray(cv2.cvtColor(g, kod))
            s_, m_ = gpu_sad(sonuc.ravel(), ref.ravel())
            print(f"  d_table[{which}] {ad:<10} {g_ad:<12}: SAD = {int(s_.get()[0])}, maks = {int(m_.get()[0])}")

    print("\nGörev 5 · gri → palet (gray_kernel + lut_kernel):")
    d_lut = cp.asarray(LUT.ravel())
    for p in xray_griler:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        sonuc = gpu_lut(cp.asarray(g), d_lut).get()
        ref = cv2.LUT(cv2.merge([g, g, g]), LUT.reshape(256, 1, 3))
        print(f"  {p.stem:<22}: SAD (GPU vs cv2.LUT) = {sad(sonuc, ref)}")
    sonuc = gpu_lut(gpu_gray(d_foto), d_lut).get()
    ref = cv2.LUT(cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR), LUT.reshape(256, 1, 3))
    print(f"  foto (gri+LUT zinciri)  : SAD = {sad(sonuc, ref)}")
    cv2.imwrite(str(SONUC / "m6_gpu_foto_palet.png"), sonuc)

# %% [markdown]
# ## §7 GPU: süre — 4096×4096 görüntü (16.777.216 piksel)
#
# * **CPU:** OpenCV (`cv2.calcHist` ×3, `cv2.cvtColor`, `cv2.LUT`), `time.perf_counter`, ısınma + 7 tekrar medyanı. CPU süreleri GPU olmasa da ölçülür.
# * **GPU, kopyasız:** yalnızca kernel süresi, `cp.cuda.Event` ile, ısınma + 20 tekrar medyanı.
# * **GPU, kopyalı:** girdinin CPU→GPU kopyası + kernel + sonucun GPU→CPU kopyası (`perf_counter`, senkronizasyonla).

# %%
def medyan_cpu(f, tekrar=7, isinma=2):
    for _ in range(isinma):
        f()
    s = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        f()
        s.append(time.perf_counter() - t0)
    return 1000 * float(np.median(s))


TUM_GRI = cv2.cvtColor(TUM, cv2.COLOR_BGR2GRAY)
TUM_YCC = cv2.cvtColor(TUM, cv2.COLOR_BGR2YCrCb)
cpu_sure = {
    "histogram (3 kanal)": medyan_cpu(lambda: [cv2.calcHist([TUM], [c], None, [256], [0, 256]) for c in range(3)]),
    "gri dönüşüm": medyan_cpu(lambda: cv2.cvtColor(TUM, cv2.COLOR_BGR2GRAY)),
}
for which, ad, kod, och in DONUSUMLER[1:]:
    g = TUM_YCC if ad == "YCrCb2BGR" else TUM
    cpu_sure[ad] = medyan_cpu(lambda: cv2.cvtColor(g, kod))
cpu_sure["LUT renklendirme"] = medyan_cpu(lambda: cv2.LUT(cv2.cvtColor(TUM_GRI, cv2.COLOR_GRAY2BGR), LUT.reshape(256, 1, 3)))
print(f"CPU (OpenCV {cv2.__version__}, {os.cpu_count()} çekirdek) medyan süreler, 4096x4096:")
for k, v in cpu_sure.items():
    print(f"  {k:<22}: {v:8.2f} ms")

if not GPU_VAR:
    print("\n" + GPU_MESAJ)
else:
    def medyan_gpu(f, tekrar=20, isinma=3):
        for _ in range(isinma):
            f()
        cp.cuda.Device().synchronize()
        bas, son = cp.cuda.Event(), cp.cuda.Event()
        s = []
        for _ in range(tekrar):
            bas.record()
            f()
            son.record()
            son.synchronize()
            s.append(cp.cuda.get_elapsed_time(bas, son))
        return float(np.median(s))

    def medyan_kopyali(f, tekrar=10, isinma=2):
        for _ in range(isinma):
            f()
        s = []
        for _ in range(tekrar):
            cp.cuda.Device().synchronize()
            t0 = time.perf_counter()
            f()
            cp.cuda.Device().synchronize()
            s.append(time.perf_counter() - t0)
        return 1000 * float(np.median(s))

    d_tum, d_gri, d_ycc = cp.asarray(TUM), cp.asarray(TUM_GRI), cp.asarray(TUM_YCC)
    d_lut = cp.asarray(LUT.ravel())
    gpu_kernel = {
        "histogram (3 kanal)": lambda: [gpu_hist(d_tum, 3, c) for c in range(3)],
        "gri dönüşüm": lambda: gpu_gray(d_tum),
    }
    gpu_kopya = {
        "histogram (3 kanal)": lambda: (lambda d: [gpu_hist(d, 3, c).get() for c in range(3)])(cp.asarray(TUM)),
        "gri dönüşüm": lambda: gpu_gray(cp.asarray(TUM)).get(),
    }
    for which, ad, kod, och in DONUSUMLER[1:]:
        kaynak_d = d_ycc if ad == "YCrCb2BGR" else d_tum
        kaynak_h = TUM_YCC if ad == "YCrCb2BGR" else TUM
        gpu_kernel[ad] = (lambda d=kaynak_d, w=which, o=och: gpu_convert(d, w, o))
        gpu_kopya[ad] = (lambda h=kaynak_h, w=which, o=och: gpu_convert(cp.asarray(h), w, o).get())
    gpu_kernel["LUT renklendirme"] = lambda: gpu_lut(d_gri, d_lut)
    gpu_kopya["LUT renklendirme"] = lambda: gpu_lut(cp.asarray(TUM_GRI), d_lut).get()

    print(f"\n{'işlem':<22}{'CPU ms':>10}{'GPU kernel ms':>15}{'GPU+kopya ms':>14}{'hızlanma (kernel)':>19}{'hızlanma (kopyalı)':>20}")
    tablo = []
    for k in cpu_sure:
        tk, tc = medyan_gpu(gpu_kernel[k]), medyan_kopyali(gpu_kopya[k])
        tablo.append((k, cpu_sure[k], tk, tc))
        print(f"{k:<22}{cpu_sure[k]:>10.2f}{tk:>15.3f}{tc:>14.2f}{cpu_sure[k]/tk:>18.1f}x{cpu_sure[k]/tc:>19.2f}x")

    fig, ax = plt.subplots(figsize=(12, 4.5))
    xx = np.arange(len(tablo))
    ax.bar(xx - 0.27, [t[1] for t in tablo], 0.27, label="CPU (OpenCV)")
    ax.bar(xx, [t[2] for t in tablo], 0.27, label="GPU kernel")
    ax.bar(xx + 0.27, [t[3] for t in tablo], 0.27, label="GPU + kopyalar")
    ax.set_xticks(xx)
    ax.set_xticklabels([t[0] for t in tablo], rotation=20)
    ax.set_yscale("log")
    ax.set_ylabel("Süre (ms, log)")
    ax.set_title("Madde 6 — 4096×4096 görüntüde CPU ve GPU süreleri (medyan)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(SONUC / "m6_sureler.png", dpi=110)
    goster()

# %% [markdown]
# ## §8 Yorum
#
# **Bu ortamda kanıtlananlar (gerçek çıktılar yukarıda):**
#
# * Kernel kaynağı NVRTC ile `compute_75` (T4) için **hatasız ve uyarısız** derlendi; beş kernel'ın giriş noktası ve `d_table` fonksiyon pointer tablosu PTX'te bulunuyor.
# * `__device__` piksel fonksiyonlarının **aynı C++ metni** CPU'da derlenip `d_table[which]` pointer'ı üzerinden çağrıldığında altı dönüşümün hepsi, fotoğrafta ve 16.777.216 rengin tamamında OpenCV ile **SAD = 0** verdi. Bu, GPU'daki dönüşüm aritmetiğinin (sabit noktalı katsayılar, `descale`, kırpma, HSV tabloları) OpenCV ile birebir aynı olduğunu gösterir.
# * Histogram kernel'ının thread/blok algoritmasının öykünmesi, 256/32/100/40 kutu, farklı aralıklar ve dairesel maske ile **cv2.calcHist ile kutu kutu aynı** sonucu verdi (en büyük fark 0). Paylaşımlı bellekte blok başına ayrı sayım ve sonunda global `atomicAdd` ile birleştirme, tam sayı toplamanın sıradan bağımsız olması sayesinde sonucu değiştirmez.
# * Gri + SAD kernel'larının öykünmesi fotoğrafta ve bütün renklerde SAD = 0 verdi; SAD indirgemesinin sıfırdan farklı durumda da doğru topladığı iki testle gösterildi (kayan noktalı gri ile 22.313; büyük toplam testinde NumPy ile aynı değer — 64 bitlik birikim taşmayı önler).
# * LUT kernel'ının öykünmesi (palet paylaşımlı bellekte) Madde 5'in X-ray gri görüntülerinde ve fotoğrafta `cv2.LUT` ile **SAD = 0** verdi.
#
# **GPU'da beklenenler (Colab T4'te çalıştırıldığında §6–§7 doldurur):** §6'daki bütün satırlarda hata 0 olmalıdır, çünkü GPU aynı tam sayı aritmetiğini yürütür (kayan nokta yok, sonuç thread sırasına bağlı değil). Sürelerde, kernel tek başına bellek bant genişliğiyle sınırlıdır: 4096×4096×3 = 50 MB okuma, T4'ün ~300 GB/s belleğinde onlarca mikrosaniye-birkaç milisaniye mertebesindedir ve OpenCV'nin çok çekirdekli CPU sürümünden hızlı olması beklenir. Kopyalar dahil edildiğinde ise PCIe aktarımı (50 MB girdi + çıktı, birkaç GB/s) süreyi belirler; bu kadar basit, piksel başına birkaç işlemlik dönüşümlerde kopyalı GPU süresi CPU'dan yavaş çıkabilir. Bu yüzden pratikte veri GPU'da tutulup işlemler zincirlenmelidir (ör. gri → LUT zinciri tek aktarımla). HSV ve fonksiyon pointer'lı dönüşümler dolaylı çağrı nedeniyle derleyicinin satır içi açmasını (inlining) engeller; bu, kernel süresinde küçük bir ek maliyet olarak görülebilir. Gerçek GPU sayıları için §7 tablosuna bakılmalıdır.

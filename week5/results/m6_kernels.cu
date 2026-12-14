
typedef unsigned char uchar;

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

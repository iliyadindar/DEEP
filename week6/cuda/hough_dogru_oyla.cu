#define N_TETA 180
extern "C" {

__constant__ double c_cos[N_TETA];   // cos θ tablosu (sabit bellek)
__constant__ double c_sin[N_TETA];   // sin θ tablosu (sabit bellek)

// Her thread bir kenar pikselinin 180 oyunu verir.
__global__ void hough_dogru_oyla(const int* __restrict__ xs, const int* __restrict__ ys,
                                 const int n_kenar, const int rho_ofset,
                                 unsigned int* __restrict__ akumulator)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // thread -> kenar pikseli
    if (i >= n_kenar) return;
    const double x = (double)xs[i];
    const double y = (double)ys[i];
    for (int t = 0; t < N_TETA; ++t) {
        // rho = x cos t + y sin t ; FMA kullanmadan, CPU (NumPy/Python) ile aynı yuvarlama
        const double v = __dadd_rn(__dmul_rn(x, c_cos[t]), __dmul_rn(y, c_sin[t]));
        const int r = (int)floor(v + 0.5) + rho_ofset;
        atomicAdd(&akumulator[r * N_TETA + t], 1u);       // yarış durumuna karşı atomik oy
    }
}

}  // extern "C"

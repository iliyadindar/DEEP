# İtiraz (2. tur) — Görev 3: Kenar Tespit Filtreleri (Hafta 4)

**Öğrenci:** Iliya Dindar (20242013101) — GitHub: iliyadindar

Bu dosya, Revizyon 1 değerlendirme raporuna (Aralık 2026) ikinci itirazımı ve kanıtlarını içerir. İtiraz yalnızca `main` dalındaki **ilk teslimin** kodu hakkındadır; aşağıdaki commit ve tarihler o geçmişe aittir ve `git log` / `git show <commit>:<dosya>` ile doğrulanabilir. Bu daldaki (PR #11) yeniden yazılmış kod puanlama için değil, yalnızca bilgi içindir.

## Revizyon 1 puanı
Ham 46 (Madde 1–4: 40, Madde 5: 6, Madde 6: 0, Madde 7: 0/40) → grup kesintisi sonrası **39,1**.

## İtiraz 1 — Madde 7'nin (sıfırdan Canny) 40 puan olması
Sanal Kampüs'teki ödev metninde (Kenar Tespit Filtreleri, 12.10.2026) maddelere puan verilmiyor. Metin, derste yapılan 7 madde ve ayrıca **"HAFTAYA KADAR ÖDEV"** başlığıyla sıfırdan Canny ve bir belgeden oluşuyor. Bu, G2'deki "Haftaya kadar görev: … mümkünse multi-threaded ve CUDA destekli" ve G4/G5'teki haftalık CUDA ödevleriyle aynı türden bir ek ödev.

G2, G4 ve G5'te ek ödev için şu kural uygulandı: "görev notu, Madde 6 dahil net toplam ile Madde 1–5 net toplamının 100 üzerinden ölçeklenmiş değerinden yüksek olanıdır". G3'te ise ek ödev tek başına puanın %40'ı sayıldı ve kural uygulanmadı.

**Rica:** Aynı kuralın G3'e de uygulanması: görev notu = max(Madde 1–7 toplamı, Madde 1–6 toplamı × 100/60). İtiraz 2 ile birlikte: 50 × 100/60 = **83,33**.

## İtiraz 2 — Madde 5 (7×7 LoG): 6/10 → **10/10**
Raporda "7×7 çekirdek formülden üretilmemiş, sıfır geçişi yok" yazıyor. İlk teslim (`week4/05_laplacian_gauss.ipynb`, `25122b7`, 12.10.2026 10:35):
- **7×7 LoG:** 5×5 Gauss (σ=1) ve 3×3 Laplacian art arda uygulanıyor. Konvolüsyon birleşmeli olduğu için Laplacian(Gauss(I)) = (Laplacian ∗ Gauss) ∗ I'dır; 5×5 ile 3×3 çekirdeğin konvolüsyonu tam olarak **7×7** bir LoG çekirdeğidir. Yani uygulanan işlem, Gauss'un formülünden (σ=1) üretilmiş katsayılarla 7×7 LoG'dir. Rapor da bu birleşimi LoG olarak kabul ediyor.
- **Sıfır geçişi var:** Hücre 0: "Pipeline: color → grayscale → Gaussian → Laplacian → zero crossings = edges". Hücre 9–10: `zero_crossings(L, T)` LoG yanıtında işaret değişimini ve eşiği arayıp 1 piksel kalınlığında kenar çıkarıyor (Marr–Hildreth). Çıktılar: `week4/results/task5_02_zero_crossings_L4.png`, `task5_02_zero_crossings_L8.png`.

**Rica:** Madde 5 için 10/10.

## Madde 6 ve 7
**Katılıyorum.** İlk teslimde OpenCV Canny kıyası ve sıfırdan Canny yoktu.

## %15 grup kesintisi
Bu görevde de grup kesintisi uygulandı. Grup çalışmamız baştan beri açıkça yazılıydı ve hocamız bunu biliyordu. Ayrıntılar ve kanıtlar: [`GRUP_CALISMASI.md`](../GRUP_CALISMASI.md). **Kesintinin kaldırılmasını rica ederim** (itirazlar da kabul edilirse net 83,33 olur).

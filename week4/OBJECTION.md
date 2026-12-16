# İtiraz (2. tur) — Görev 3: Kenar Tespit Filtreleri (Hafta 4)

**Öğrenci:** Iliya Dindar (20242013101) — GitHub: iliyadindar

Bu dosya, Revizyon 1 değerlendirme raporuna (Aralık 2026) ikinci itirazımı ve kanıtlarını içerir. İtiraz yalnızca `main` dalındaki **ilk teslimin** kodu hakkındadır; aşağıdaki commit ve tarihler o geçmişe aittir ve `git log` / `git show <commit>:<dosya>` ile doğrulanabilir. Bu daldaki (PR #11) yeniden yazılmış kod puanlama için değil, yalnızca bilgi içindir.

## Revizyon 1 puanı
Ham 46 (Madde 1–4: 40, Madde 5: 6, Madde 6: 0, Madde 7: 0/40) → grup kesintisi sonrası **39,1**.

## İtiraz 1 — Madde 7'nin (sıfırdan Canny) 40 puan olması
Sanal Kampüs'teki ödev metninde (Kenar Tespit Filtreleri, 12.10.2026) maddelere puan verilmiyor. Metin, derste yapılan 7 madde ve ayrıca **"HAFTAYA KADAR ÖDEV"** başlığıyla sıfırdan Canny ve bir belgeden oluşuyor. Bu, G2'deki "Haftaya kadar görev: … mümkünse multi-threaded ve CUDA destekli" ve G4/G5'teki haftalık CUDA ödevleriyle aynı türden bir ek ödev.

G2, G4 ve G5'te ek ödev için şu kural uygulandı: "görev notu, Madde 6 dahil net toplam ile Madde 1–5 net toplamının 100 üzerinden ölçeklenmiş değerinden yüksek olanıdır". G3'te ise ek ödev tek başına puanın %40'ı sayıldı ve kural uygulanmadı.

**Rica:** Aynı kuralın G3'e de uygulanması: görev notu = max(Madde 1–7 toplamı, Madde 1–6 toplamı × 100/60).
- Mevcut puanlarla: 46 × 100/60 = 76,67 → kesinti sonrası 65,17 (+26,07).
- İtiraz 2 de kabul edilirse: 48 × 100/60 = 80 → kesinti sonrası 68,0.
- Kural uygulanmazsa ek ödevin diğer maddeler gibi 10 puan sayılmasını rica ederim: 48/70 × 100 = 68,57 → kesinti sonrası 58,29.

## İtiraz 2 — Madde 5 (7×7 LoG): "sıfır geçişi yok"
Raporda "7×7 çekirdek formülden üretilmemiş, sıfır geçişi yok" yazıyor. İlk kısma **katılıyorum**. İkinci kısım ilk teslimle uyuşmuyor:

`week4/05_laplacian_gauss.ipynb` (`25122b7`, 12.10.2026 10:35, son teslimden önce):
- Hücre 0: "Pipeline: color → grayscale → Gaussian → Laplacian → zero crossings = edges".
- Gauss (5×5, σ=1) ile yumuşatılmış görüntüye Laplacian uygulanıyor, yani LoG yanıtı (rapor da bunu LoG olarak kabul ediyor).
- Hücre 9–10: `zero_crossings(L, T)` fonksiyonu LoG yanıtında işaret değişimini ve eşiği arayıp 1 piksel kalınlığında kenar çıkarıyor (Marr–Hildreth).
- Çıktılar: `week4/results/task5_02_zero_crossings_L4.png`, `task5_02_zero_crossings_L8.png`.

**Rica:** Madde 5 için 6 yerine **8/10** (yalnız çekirdeğin formülden üretilmemesi için −2).

## Madde 6 ve 7
**Katılıyorum.** İlk teslimde OpenCV Canny kıyası ve sıfırdan Canny yoktu.

## %15 grup kesintisi
Bu görevde de grup kesintisi uygulandı. Grup çalışmamız baştan beri açıkça yazılıydı ve hocamız bunu biliyordu. Ayrıntılar ve kanıtlar: [`GRUP_CALISMASI.md`](../GRUP_CALISMASI.md). **Kesintinin kaldırılmasını rica ederim** (bu görevde +6,9 puan; itirazlar kabul edilirse kesintisiz 80 olur).

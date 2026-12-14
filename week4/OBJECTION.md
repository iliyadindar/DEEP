# Değerlendirme İtirazı — Görev 3: Kenar Tespit Filtreleri (Hafta 4)

**Öğrenci:** Iliya Dindar (20242013101) — GitHub: iliyadindar

Bu dosya, 14.12.2026 tarihli değerlendirme raporuna ilişkin görüşlerimi ve kanıtlarını içerir. Bu klasördeki çözümler Aralık 2026'da, Dr. Ulaş Vural ile görüştükten sonra, yapay zekâ (Claude) desteğiyle bireysel olarak yeniden yazılmıştır. Aşağıdaki tarih ve commit bilgileri `main` dalındaki **ilk teslimin** geçmişine aittir; `git log` ve `git diff` ile doğrulanabilir.

## Rapordaki puan
Ham 40 → gecikme sonrası 31.6 → net 26.86. Madde 1–4 tam puan ama %79 ile (21 gün gecikme); Madde 5–7 sıfır.

## İtiraz 1 — Madde 1–4 gecikmesi
Gecikme 09.11.2026 tarihli `4742798` commit'ine göre hesaplanmış. Bu maddelerin çözümü son teslimden (19.10.2026) **önce** yüklendi:

| Commit | Tarih | İçerik |
|---|---|---|
| `8ed68ae` | 12.10.2026 10:27 | 01–04 notebook'ları, SOBEL_VS_PREWITT.md |
| `25122b7` | 12.10.2026 10:35 | 05_laplacian_gauss.ipynb, LAPLACIAN_VS_SOBEL_PREWITT.md |
| `4742798` | 09.11.2026 21:00 | Çözüm kodu değişmedi: yalnızca CUDA kurulum klasörünü arayan ayar satırı ve bir uyarı metni güncellendi, notebook'lar GPU ile yeniden çalıştırıldı |

CPU çıktıları 12.10 sürümünde de vardı. Kontrol: `git diff 8ed68ae 4742798 -- week4`. **Madde 1–4 için gecikmenin 0 gün sayılmasını rica ederim.**

## İtiraz 2 — Madde 5–7 (7×7 LoG, OpenCV Canny kıyası, sıfırdan Canny)
12.10.2026'da `week4/README.md` dosyasına yazdığım ödev metni 5 maddeden oluşuyor: Prewitt-x, Prewitt-y, Sobel, Sobel–Prewitt karşılaştırması, Laplacian ve karşılaştırma dokümanı. 7×7 LoG ve iki Canny maddesi bu metinde yok. Bu maddeleri içeren resmi ödev metnini paylaşabilir misiniz? Ödevde yer almıyorlarsa 60 puanın değerlendirmeden çıkarılmasını rica ederim.

## Bu dalda yapılanlar
Madde 5–7 bu dalda eklendi: `05_log_canny` (7×7 LoG, `cv2.Canny` ile süre/doğruluk kıyası, sıfırdan Canny — OpenCV ile 0 piksel fark), `CANNY_LOG.md`. Madde 1–4 de yeniden yazıldı (`01`–`04`, `SOBEL_VS_PREWITT.md`, `LAPLACIAN_VS_SOBEL_PREWITT.md`).

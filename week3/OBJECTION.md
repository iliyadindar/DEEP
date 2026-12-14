# Değerlendirme İtirazı — Görev 2: Uzamsal Filtreler (Hafta 3)

**Öğrenci:** Iliya Dindar (20242013101) — GitHub: iliyadindar

Bu dosya, 14.12.2026 tarihli değerlendirme raporuna ilişkin görüşlerimi ve kanıtlarını içerir. Bu klasördeki çözümler Aralık 2026'da, Dr. Ulaş Vural ile görüştükten sonra, yapay zekâ (Claude) desteğiyle bireysel olarak yeniden yazılmıştır. Aşağıdaki tarih ve commit bilgileri `main` dalındaki **ilk teslimin** geçmişine aittir; `git log` ve `git diff` ile doğrulanabilir.

## Rapordaki puan
Ham 90 → net 76.5. Madde 1–5 tam puan; Madde 6 (ek ödev) 25 üzerinden 15: CUDA sürümü yoktu.

## Görüşüm
**Katılıyorum.** İlk teslimde (7361fff, 693151d, 5aca83b — 05.10.2026) 4 thread sürümü vardı, CUDA sürümü yoktu.

## Bu dalda yapılanlar
- Madde 1–5 sıfırdan yeniden yazıldı (`01_dogrusal_olcekleme` … `05_medyan_filtre`), her biri OpenCV ile 0 fark gösteriyor.
- Madde 6a: beş görevin 4 thread sürümü ve 1/4 thread süre tablosu (`06_dort_thread`).
- Madde 6b: beş görevin **CUDA C++** sürümü (`07_cuda`, CuPy RawModule). Çekirdekler NVRTC ile derlendi; GPU hücreleri Colab T4 üzerinde çalıştırılmalıdır.

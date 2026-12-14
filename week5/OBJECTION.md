# Değerlendirme İtirazı — Görev 4: Renk Uzayları (Hafta 5)

**Öğrenci:** Iliya Dindar (20242013101) — GitHub: iliyadindar

Bu dosya, 14.12.2026 tarihli değerlendirme raporuna ilişkin görüşlerimi ve kanıtlarını içerir. Bu klasördeki çözümler Aralık 2026'da, Dr. Ulaş Vural ile görüştükten sonra, yapay zekâ (Claude) desteğiyle bireysel olarak yeniden yazılmıştır. Aşağıdaki tarih ve commit bilgileri `main` dalındaki **ilk teslimin** geçmişine aittir; `git log` ve `git diff` ile doğrulanabilir.

## Rapordaki puan
Ham 98 → gecikme sonrası 94.5 → net 80.33. Madde 1: 15 üzerinden 13 (kanal dağılımları yorumlanmamış). Madde 6 (CUDA): 25 puan, %86 ile (14 gün gecikme).

## İtiraz — Madde 6 gecikmesi
Teslim tarihi 09.11.2026 (`4742798`) alınmış. `week5/06_cuda.ipynb` son teslimden (26.10.2026) **önce**, 20.10.2026 13:47'de `b8e0c21` commit'iyle yüklendi. `4742798` commit'inde bu notebook'un 16 hücresinin kaynak kodu birebir aynı kaldı; yalnızca çalıştırma çıktıları eklendi. Değerlendirme kod çalıştırılmadan statik inceleme ile yapıldığı için puanlanan kod 20.10'da hazırdı. Kontrol: iki commit'teki notebook hücrelerinin `source` alanları karşılaştırılabilir. **Gecikmenin 0 gün sayılmasını rica ederim.**

## Madde 1
**Katılıyorum.** Bu dalda kanal dağılımları sayılarla yorumlandı (ortalama, medyan, std, tepe değerleri) — `01_histogram_opencv`.

## Bu dalda yapılanlar
Altı notebook yeniden yazıldı (`01`–`06`). Madde 5 Kaggle HUMS verisini Colab'da indirir; Madde 6 GPU hücreleri Colab T4 üzerinde çalıştırılmalıdır.

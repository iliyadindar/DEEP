# Değerlendirme İtirazı — Görev 1: Quantizasyon ve Histogram (Hafta 2)

**Öğrenci:** Iliya Dindar (20242013101) — GitHub: iliyadindar

Bu dosya, 14.12.2026 tarihli değerlendirme raporuna ilişkin görüşlerimi ve kanıtlarını içerir. Bu klasördeki çözümler Aralık 2026'da, Dr. Ulaş Vural ile görüştükten sonra, yapay zekâ (Claude) desteğiyle bireysel olarak yeniden yazılmıştır. Aşağıdaki tarih ve commit bilgileri `main` dalındaki **ilk teslimin** geçmişine aittir; `git log` ve `git diff` ile doğrulanabilir.

## Rapordaki puan
Ham 27 → net 22.95 (grup kesintisi %15 dahil).

## Görüşüm
**Katılıyorum.** İlk teslimde (18bc772, af01402, 709c90c — 28.09.2026) 6 bit / 64 seviye quantizasyon, dört çeyreğin ayrı thread'lerde işlenmesi, paralel histogram ve 0.75·p / 0.75·p+20 dönüşümlerinin karşılaştırması eksikti.

## Bu dalda yapılanlar
| Madde | Puan | Dosya |
|---|---|---|
| 1 — 6 bit (64 seviye) quantizasyon | 15 | `01_quantization_6bit` |
| 2 — 4 çeyrek, her biri ayrı thread, farklı parlaklık | 20 | `02_quadrant_threads` |
| 3 — 1 thread vs 4 thread süre | 15 | `02_quadrant_threads` |
| 4 — Thread'lerle paralel histogram | 20 | `03_parallel_histogram` |
| 5 — Histogram 1 vs 4 thread süre | 15 | `03_parallel_histogram` |
| 6 — 0.75·p ve 0.75·p+20 karşılaştırması | 15 | `04_linear_transforms` |

Her notebook'un aynı işi yapan bir `.py` karşılığı vardır.

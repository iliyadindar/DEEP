# İtiraz (2. tur) — Görev 1: Quantizasyon ve Histogram (Hafta 2)

**Öğrenci:** Iliya Dindar (20242013101) — GitHub: iliyadindar

Bu dosya, Revizyon 1 değerlendirme raporuna (Aralık 2026) ikinci itirazımı ve kanıtlarını içerir. İtiraz yalnızca `main` dalındaki **ilk teslimin** kodu hakkındadır; aşağıdaki commit ve tarihler o geçmişe aittir ve `git log` / `git show <commit>:<dosya>` ile doğrulanabilir. Bu daldaki (PR #11) yeniden yazılmış kod puanlama için değil, yalnızca bilgi içindir.

## Revizyon 1 puanı
Ham 56 → gecikme sonrası 55,42 → grup kesintisi sonrası **47,11**.

## Madde bazında görüşüm
| Madde | Puan | Görüşüm |
|---|---|---|
| 1 — 6 bit quantizasyon | 9/15 | **Katılıyorum.** İlk teslimde 64 yerine 2/4/8/16 seviye vardı. |
| 2 — 4 çeyrek, ayrı thread | 3/20 | **Katılıyorum.** İşlem sıralıydı. |
| 3 — 1/4 thread süre | 6/15 | **Katılıyorum.** `week3/4_thread` tablosundaki ölçüm parlaklık işlemi için değildi. |
| 4 — Paralel histogram | 17/20 | **Katılıyorum.** `week3/4_thread/test_cpu.py` histogramı doğrudan değil, OpenCV çıktısı üzerinden dolaylı doğruluyor. |
| 5 — Histogram süre | 12/15 | **Katılıyorum.** `cpu_parallel.py` görev 2, histogram ve eşitlemeyi birlikte ölçüyor. |
| 6 — 0.75·p ve 0.75·p+20 | 9/15 | **Katılıyorum.** Yalnız 0.75·p+20 vardı. |

## %15 grup kesintisi
Bu görevde de grup kesintisi uygulandı. Grup çalışmamız baştan beri açıkça yazılıydı ve hocamız bunu biliyordu. Ayrıntılar ve kanıtlar: [`GRUP_CALISMASI.md`](../GRUP_CALISMASI.md). **Kesintinin kaldırılmasını rica ederim** (bu görevde +8,31 puan; net 55,42 olur).

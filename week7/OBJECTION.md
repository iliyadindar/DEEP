# İtiraz — Görev 6: FFT (Hafta 7)

**Öğrenci:** Iliya Dindar (20242013101) — GitHub: iliyadindar

Bu dosya, Revizyon 1 değerlendirme raporuna (Aralık 2026) ikinci itirazımı ve kanıtlarını içerir. İtiraz yalnızca `main` dalındaki **ilk teslimin** kodu hakkındadır; aşağıdaki commit ve tarihler o geçmişe aittir ve `git log` / `git show <commit>:<dosya>` ile doğrulanabilir. Bu daldaki (PR #11) yeniden yazılmış kod puanlama için değil, yalnızca bilgi içindir.

## Değerlendirme puanı
Ham 88,5 → grup kesintisi sonrası **75,22**.

## Madde bazında görüşüm
`week7/fft_odev.ipynb` (`61fcd22`, 02.11.2026) yeniden incelendi:

| Madde | Puan | Görüşüm |
|---|---|---|
| 1 | 8/10 | **Katılıyorum.** Sinüs yalnız `plt.plot` ile sürekli çizgi olarak çizildi. |
| 3 | 16/20 | **Katılıyorum.** 1-B DFT `np.fft.fft` ile karşılaştırılmadı (yalnız 2-B DFT `np.fft.fft2` ile, hücre 30). |
| 4 | 8/10 | **Katılıyorum.** DFT doğrusallığı yorumlanmadı. |
| 5 | 19/20 | **Katılıyorum.** |
| 6 | 8/10 | **Katılıyorum.** `gauss_gurultusu_ekle` (hücre 24) kırpma yapmıyor. |
| 7 | 9,5/10 | **Katılıyorum.** |
| 2, 8 | tam | — |

## %15 grup kesintisi
Bu görevde de grup kesintisi uygulandı. Grup çalışmamız baştan beri açıkça yazılıydı ve hocamız bunu biliyordu. Ayrıntılar ve kanıtlar: [`GRUP_CALISMASI.md`](../GRUP_CALISMASI.md). **Kesintinin kaldırılmasını rica ederim** (bu görevde +13,28 puan; net 88,5 olur).

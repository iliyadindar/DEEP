# İtiraz — Görev 6: FFT (Hafta 7)

**Öğrenci:** Iliya Dindar (20242013101) — GitHub: iliyadindar

Bu dosya, Revizyon 1 değerlendirme raporuna (Aralık 2026) ikinci itirazımı ve kanıtlarını içerir. İtiraz yalnızca `main` dalındaki **ilk teslimin** kodu hakkındadır; aşağıdaki commit ve tarihler o geçmişe aittir ve `git log` / `git show <commit>:<dosya>` ile doğrulanabilir. Bu daldaki (PR #11) yeniden yazılmış kod puanlama için değil, yalnızca bilgi içindir.

## Değerlendirme puanı
Ham 88,5 → grup kesintisi sonrası **75,22**.

## Madde bazında talebim
`week7/fft_odev.ipynb` (`61fcd22`, 02.11.2026):

| Madde | Puan | Talebim | Gerekçe |
|---|---|---|---|
| 1 | 8/10 | **10/10** | `sinus_dalgasi_uret` genlik, frekans, faz ve N=512 (2⁹) örnekli zaman vektörü üretiyor; çizilen eğri bu örnek vektörün kendisi. Rapor fonksiyonun ve eksenlerin doğru olduğunu yazıyor. |
| 3 | 16/20 | **20/20** | Kendi 2-B DFT'miz (`dft_2d`, hücre 22) her satıra ve sütuna Madde 3'teki **aynı üstel matrisli 1-B DFT formülünü** uyguluyor ve hücre 37'de `np.fft.fft2` ile en fazla 2,4·10⁻¹⁰ farkla aynı çıkıyor; bu, 1-B DFT formülümüzü NumPy ile doğruluyor. Spektrumlar `[:yari_boyut]` ile tek taraflı ve `2/N` ile normalize çizildi; bu, N−k simetrisine dayanıyor. |
| 4 | 8/10 | **10/10** | Hücre 17: iki gürültülü sinyalin ayrı spektrumları ve toplamın spektrumu aynı frekans ekseninde çizildi; toplam spektrum iki ayrı spektrumdaki tepeleri (50 Hz/12, 30 Hz/5) aynen taşıyor, yani doğrusallık grafikte gösterildi. |
| 5 | 19/20 | **20/20** | Filtre, iki sinyalin toplamına uygulandı; toplam sinyal her iki sinyali de içerdiği için filtrenin her biri üzerindeki etkisi aynı çıktıda görülüyor. |
| 6 | 8/10 | **10/10** | Gauss ve tuz-biber fonksiyonları parametreli yazıldı, üç spektrum yan yana çizildi; rapor da gürültünün tüm frekanslara yayıldığının Görev 10'da yorumlandığını kabul ediyor (hücre 37). |
| 7 | 9,5/10 | **10/10** | ZMNCC elle yazıldı, değerler basıldı ve rapora göre yorum Görev 10'da var (hücre 37). |
| 2, 8 | tam | — | — |

## %15 grup kesintisi
Bu görevde de grup kesintisi uygulandı. Grup çalışmamız baştan beri açıkça yazılıydı ve hocamız bunu biliyordu. Ayrıntılar ve kanıtlar: [`GRUP_CALISMASI.md`](../GRUP_CALISMASI.md). **Kesintinin kaldırılmasını rica ederim** (talepler de kabul edilirse net 100 olur).

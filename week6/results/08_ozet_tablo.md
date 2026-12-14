| Tür | Yöntem | Bulunan / gerçek | Tekrar | Yanlış | Hata (açı / uzaklık veya merkez / yarıçap) | Süre (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| Doğru | cv2.HoughLines (eşik 60) | 9/9 | 8 | 2 | 0.24° / 0.37 px | 2.2 |
| Doğru | cv2.HoughLinesP | 9/9 | 14 parça | 0 | kapsama %96 | 4.0 |
| Doğru | Kendi (Python döngüsü + tepe bastırma) | 9/9 | 0 | 0 | 0.24° / 0.37 px | 133.1 |
| Doğru | Kendi, CUDA çekirdeği (emülasyon = aynı matris) | 9/9 | 0 | 0 | matris CPU ile 0 fark | GPU yok |
| Çember | cv2.HoughCircles (minDist=50, param2=20) | 4/9 | — | 0 | 0.71 px / 0.27 px | 3.5 |
| Çember | Kendi 3B [r,b,a] (Numba döngüsü) | 9/9 | — | 0 | 0.00 px / 0.00 px | 760.1 |
| Eş merkezli | Kendi (oylama içinde C haritası) | 7/7 halka, 2/2 küme | — | 0 | 0.00 px / 0.00 px | 167.3 |

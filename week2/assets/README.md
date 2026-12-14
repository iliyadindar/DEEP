# Görüntü kaynakları

Bu klasördeki iki fotoğraf, scikit-image projesinin örnek veri setinden (sürüm etiketi v0.25.2) değiştirilmeden alınmıştır.
Not defterleri dosyaları okurken SHA-256 özetlerini `sources.json` ile karşılaştırır; özet tutmazsa çalışma durur.

| Dosya | Boyut (renkli) | Kaynak / emeği geçen | Lisans | SHA-256 |
|---|---|---|---|---|
| `astronaut.png` | 512 × 512 | NASA (astronot Eileen Collins portresi) | Kamu malı (public domain) | `88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5` |
| `coffee.png` | 600 × 400 | Rachel Michetti; Pikolo Espresso Bar'ın izniyle | CC0 1.0 | `cc02f8ca188b167c775a7101b5d767d1e71792cf762c33d6fa15a4599b5a8de7` |

* İndirme adresleri ve lisans açıklamalarının bağlantıları makine tarafından okunabilir biçimde `sources.json` dosyasındadır.
* Lisans bilgisinin dayanağı scikit-image belgelerindeki `skimage.data` sayfasıdır (0.25.x sürümü).
* Görevlerde fotoğraflar `cv2.IMREAD_GRAYSCALE` ile tek kanallı 8 bit gri seviyeye çevrilerek kullanılır; orijinal dosyalar
  değiştirilmez.

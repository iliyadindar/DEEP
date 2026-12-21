"""Haftalık görev 1: web kamerasında hareketli bölge (ROI) ve yalnızca ROI içinde ten tespiti.

Kullanım:  python webcam_hareket_ten.py            -> web kamerası (çıkış: q)
           python webcam_hareket_ten.py video.mp4  -> video dosyası
"""
import sys
import time

import cv2
import numpy as np

FARK_ESIGI = 18             # gri seviye farkı bu değeri aşarsa piksel değişmiş sayılır
EN_AZ_HAREKET = 0.005       # hareketli piksel oranı bunun altındaysa kare tamamen arka plan
EN_AZ_ALAN = 400            # bundan küçük hareket bileşenleri gürültü sayılır
PAY = 12                    # ROI kutusuna her yönden eklenen pay (piksel)
CB_ARALIK, CR_ARALIK = (77, 127), (133, 173)


def on_isle(kare):
    return cv2.GaussianBlur(cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY), (5, 5), 0)


def hareket_maskesi(g2, g1, g0):
    """Çift fark: iki ardışık farkın kesişimi; g0 en yeni kare."""
    d1 = cv2.absdiff(g0, g1) > FARK_ESIGI
    d2 = cv2.absdiff(g1, g2) > FARK_ESIGI
    maske = (d1 & d2).astype(np.uint8) * 255
    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, cekirdek)
    return cv2.dilate(cv2.morphologyEx(maske, cv2.MORPH_CLOSE, cekirdek, iterations=2), cekirdek, iterations=3)


def roi_listesi(maske):
    yuk, gen = maske.shape
    if cv2.countNonZero(maske) < EN_AZ_HAREKET * yuk * gen:
        return []                                       # yeterince hareket yok: hepsi arka plan
    sayi, _, istatistik, _ = cv2.connectedComponentsWithStats(maske)
    kutular = []
    for i in range(1, sayi):
        x, y, w, h, alan = istatistik[i]
        if alan >= EN_AZ_ALAN:
            kutular.append((max(0, x - PAY), max(0, y - PAY), min(gen, x + w + PAY), min(yuk, y + h + PAY)))
    return kutular


def ten_maskesi(parca):
    ycrcb = cv2.cvtColor(parca, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    maske = ((cb >= CB_ARALIK[0]) & (cb <= CB_ARALIK[1]) & (cr >= CR_ARALIK[0]) & (cr <= CR_ARALIK[1]))
    maske = maske.astype(np.uint8) * 255
    return cv2.morphologyEx(maske, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0


def kare_isle(kare, gri_gecmis):
    """gri_gecmis: son iki karenin gri hâli (liste). Çıktı karesi, ROI kutuları ve bilgi döndürür."""
    g0 = on_isle(kare)
    kutular = []
    maske = np.zeros(g0.shape, np.uint8)
    if len(gri_gecmis) == 2:
        maske = hareket_maskesi(gri_gecmis[0], gri_gecmis[1], g0)
        kutular = roi_listesi(maske)
    gri_gecmis[:] = (gri_gecmis + [g0])[-2:]
    cikti = (cv2.cvtColor(cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) * 0.4).astype(np.uint8)
    ten_sayisi = 0
    for x0, y0, x1, y1 in kutular:
        parca = kare[y0:y1, x0:x1]
        ten = ten_maskesi(parca)                       # ten tespiti YALNIZCA ROI içinde
        boyali = parca.copy()
        boyali[ten] = (0.35 * parca[ten] + 0.65 * np.array([0, 255, 0])).astype(np.uint8)
        cikti[y0:y1, x0:x1] = boyali
        cv2.rectangle(cikti, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 255), 2)
        ten_sayisi += int(ten.sum())
    yazi = f'ROI: {len(kutular)}  ten pikseli: {ten_sayisi}' if kutular else 'hareket yok: tumu arka plan'
    cv2.putText(cikti, yazi, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return cikti, kutular, maske, ten_sayisi


def main(kaynak=0):
    kamera = cv2.VideoCapture(kaynak)
    if not kamera.isOpened():
        print('Kamera / video açılamadı')
        return
    gecmis, onceki = [], time.perf_counter()
    while True:
        tamam, kare = kamera.read()
        if not tamam:
            break
        cikti, _, maske, _ = kare_isle(kare, gecmis)
        simdi = time.perf_counter()
        cv2.putText(cikti, f'{1 / max(simdi - onceki, 1e-6):.0f} FPS', (10, cikti.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        onceki = simdi
        cv2.imshow('kamera', kare)
        cv2.imshow('hareket maskesi', maske)
        cv2.imshow('ROI ve ten', cikti)
        if cv2.waitKey(1 if kaynak == 0 else 60) & 0xFF == ord('q'):
            break
    kamera.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 0)

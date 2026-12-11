"""Göz bulunamadığında yeniden deneme (uygulama ve testler için ortak).

Sorun: MediaPipe bazı yüz fotoğraflarında gözü bulamıyor. Tipik sebepler:
  1) görüntü küçük (yüz birkaç yüz piksel),
  2) yüz kadrajı tamamen dolduruyor ya da kenara değiyor (yüz bulucu bunu sevmez),
  3) MediaPipe hiç yüz bulamıyor.

Bu modül sırayla dener ve ilk göz bulunan sonucu döndürür:
  1. Orijinal görüntü, seçilen dedektörle (uygulamadaki gibi)
  2. Görüntü küçükse büyütülmüş + etrafına boşluk eklenmiş hali, aynı dedektörle
  3. Aynı görüntü OpenCV yedeğiyle (Haar cascade + HoughCircles)

Dönüş: (sonuç, kullanılan_görüntü, hangi_deneme)
Göz koordinatları "kullanılan_görüntü"ye göredir; CNN kırpması için o görüntü kullanılmalı.
"""
import cv2

from pipeline import analyze_image

HEDEF_KENAR = 800     # kısa olan görüntüler en az bu kadar uzun kenara büyütülür
BOSLUK = 0.25         # her yana eklenen boşluk (görüntü boyutunun oranı)

_yedek = {}


def buyut_ve_bosluk(img):
    h, w = img.shape[:2]
    k = HEDEF_KENAR / max(h, w)
    if k > 1:
        img = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    py, px = int(h * BOSLUK), int(w * BOSLUK)
    ort = [int(v) for v in img.reshape(-1, 3).mean(0)]   # boşluk rengi = görüntünün ortalaması
    return cv2.copyMakeBorder(img, py, py, px, px, cv2.BORDER_CONSTANT, value=ort)


def yedek_dedektor():
    if "opencv" not in _yedek:
        from detector import EyeDetector
        _yedek["opencv"] = EyeDetector("opencv")
    return _yedek["opencv"]


def analiz_et(img, detector, white_balance="sklera", yedek=True, **kw):
    res = analyze_image(img, detector, white_balance=white_balance, **kw)
    if res["eyes"] or not yedek:
        return res, img, "orijinal"
    img2 = buyut_ve_bosluk(img)
    res2 = analyze_image(img2, detector, white_balance=white_balance, **kw)
    if res2["eyes"]:
        return res2, img2, "büyütme+boşluk"
    try:
        res3 = analyze_image(img2, yedek_dedektor(), white_balance=white_balance, **kw)
        if res3["eyes"]:
            return res3, img2, "opencv yedeği"
    except Exception:
        pass
    return res, img, "bulunamadı"
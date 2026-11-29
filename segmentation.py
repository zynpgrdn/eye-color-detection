"""İris segmentasyonu: iris çemberinden sadece 'renkli halka' piksellerini seçen maske."""
import cv2
import numpy as np

PUPIL_RATIO = 0.35   # iç %35 gözbebeği kabul edilir ve çıkarılır
OUTER_RATIO = 0.90   # en dış kenar (limbus) koyu halka + gölge içerir, biraz içeriden kes
EYELID_CUT = 0.55    # merkezin r*0.55 üstündeki kısım genelde üst göz kapağının altında kalır
LOWER_CUT = 0.75     # merkezin r*0.75 altı genelde alt göz kapağı / ten


def iris_mask(bgr: np.ndarray, center, radius: int, return_steps: bool = False):
    """Dönüş: maske (uint8, 0/255). return_steps=True ise ara maskeler de döner."""
    h, w = bgr.shape[:2]
    cx, cy = center
    r = max(int(radius), 2)

    # 1) Halka: dış çember - gözbebeği
    ring = np.zeros((h, w), np.uint8)
    cv2.circle(ring, (cx, cy), int(r * OUTER_RATIO), 255, -1)
    cv2.circle(ring, (cx, cy), int(r * PUPIL_RATIO), 0, -1)

    # 2) Üst ve alt göz kapağı bölgelerini çıkar
    lid_y = int(cy - r * EYELID_CUT)
    if lid_y > 0:
        ring[:lid_y, :] = 0
    low_y = int(cy + r * LOWER_CUT)
    if low_y < h:
        ring[max(low_y, 0):, :] = 0
    geom = ring.copy()

    # 3) Renk tabanlı temizlik (HSV)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1], hsv[..., 2]
    specular = (v > 220) & (s < 60)      # ışık yansımaları
    sclera = (v > 170) & (s < 30)        # göz akı
    lashes = v < 15                      # kirpik / çok koyu gölge
    bad = (specular | sclera | lashes).astype(np.uint8) * 255
    bad = cv2.dilate(bad, np.ones((3, 3), np.uint8))  # parlamanın kenar halesini de al

    mask = cv2.bitwise_and(ring, cv2.bitwise_not(bad))

    if return_steps:
        return mask, {"geometrik": geom, "elenen": cv2.bitwise_and(geom, bad)}
    return mask


def kept_ratio(mask: np.ndarray, radius: int) -> float:
    """Maskede kalan piksel / teorik halka alanı. Çok düşükse sonuç güvenilmez."""
    r = max(radius, 1)
    area = np.pi * ((r * OUTER_RATIO) ** 2 - (r * PUPIL_RATIO) ** 2)
    return float(np.count_nonzero(mask)) / max(area, 1.0)
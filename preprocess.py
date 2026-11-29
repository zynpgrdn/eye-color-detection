"""Ön işleme: boyutlandırma, beyaz dengesi ve kontrast iyileştirme."""
import cv2
import numpy as np


def resize_max(img: np.ndarray, max_side: int = 1000) -> np.ndarray:
    """En uzun kenarı max_side olacak şekilde küçültür (büyütmez)."""
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return img
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def gray_world(img: np.ndarray) -> np.ndarray:
    """Gray-world beyaz dengesi: her kanalın ortalamasını genel ortalamaya eşitler.
    Sarı / mavi ışık altında çekilmiş fotoğraflarda renk kaymasını azaltır."""
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    gain = means.mean() / np.maximum(means, 1e-6)
    return np.clip(f * gain, 0, 255).astype(np.uint8)


def sclera_white_balance(img: np.ndarray, eyes: list) -> tuple[np.ndarray, dict]:
    """Göz akı (sklera) referanslı beyaz dengesi.

    Göz akının gerçekte beyaz/griye yakın olduğu varsayılır. Her gözün kutusunda,
    iris çemberinin dışındaki parlak ve az doygun pikseller sklera adayıdır.
    Bu piksellerin ortalama rengi nötr griye çekilecek şekilde kanal kazançları hesaplanır.
    Yeterli sklera pikseli yoksa görüntü olduğu gibi döner.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, w = img.shape[:2]
    samples = []
    for e in eyes:
        cx, cy = e["center"]
        r = e["radius"]
        bx, by, bw, bh = e["box"]
        x0, x1 = max(bx, 0), min(bx + bw, w)
        y0, y1 = max(cy - r, 0), min(cy + r, h)  # iris yüksekliği bandı: kaş/yanak dışarıda
        if x1 <= x0 or y1 <= y0:
            continue
        region = np.zeros((h, w), bool)
        region[y0:y1, x0:x1] = True
        yy, xx = np.ogrid[:h, :w]
        region &= (xx - cx) ** 2 + (yy - cy) ** 2 > (1.15 * r) ** 2
        if region.sum() < 10:
            continue
        v = hsv[..., 2][region]
        s = hsv[..., 1][region]
        bright = (v >= np.percentile(v, 80)) & (s < 90)
        samples.append(img[region][bright])

    info = {"applied": False}
    if not samples:
        return img, info
    pix = np.concatenate(samples).astype(np.float32)
    if len(pix) < 15:
        return img, info
    mean = pix.mean(axis=0)
    gain = np.clip(mean.mean() / np.maximum(mean, 1e-6), 0.7, 1.4)
    out = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return out, {"applied": True, "gain_bgr": [round(float(g), 3) for g in gain], "n_pixels": int(len(pix))}


def clahe_gray(img: np.ndarray) -> np.ndarray:
    """Tespit için kontrastı artırılmış gri görüntü (renk analizinde kullanılmaz)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)
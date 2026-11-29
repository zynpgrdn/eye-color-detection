"""Renk analizi: maskelenmiş iris piksellerinden göz rengini sınıflandırır.

Yöntem:
  1. Her piksel HSV kurallarıyla bir renk sınıfına atanır.
  2. Sınıf oranlarından nihai etiket seçilir (ela için özel kural).
  3. k-means ile baskın renk bulunur (arayüzde renk örneği olarak gösterilir).

OpenCV HSV aralıkları: H 0-180, S 0-255, V 0-255.
EŞİKLER BAŞLANGIÇ DEĞERLERİDİR; kendi test fotoğraflarınızla ayarlayın.
"""
import cv2
import numpy as np

# --- Ayarlanabilir eşikler -------------------------------------------------
DARK_V = 55          # bunun altı: koyu kahve / siyaha yakın
GRAY_S = 35          # bunun altı: gri (renksiz)
BROWN_H = (0, 22)    # kırmızımsı-turuncu: kahverengi
AMBER_H = (22, 35)   # sarımsı / kehribar: ela geçiş tonu
GREEN_H = (35, 88)
BLUE_H = (88, 130)
MIN_PIXELS = 30

CLASS_NAMES = {
    "koyu": "Koyu kahverengi",
    "kahverengi": "Kahverengi",
    "ela": "Ela",
    "yesil": "Yeşil",
    "mavi": "Mavi",
    "gri": "Gri",
}


def classify_pixels(hsv_pixels: np.ndarray) -> dict:
    """hsv_pixels: (N,3). Dönüş: sınıf -> oran."""
    h = hsv_pixels[:, 0].astype(int)
    s = hsv_pixels[:, 1].astype(int)
    v = hsv_pixels[:, 2].astype(int)

    dark = v < DARK_V
    gray = ~dark & (s < GRAY_S)
    chroma = ~dark & ~gray
    labels = {
        "koyu": dark,
        "gri": gray,
        "kahverengi": chroma & ((h < BROWN_H[1]) | (h >= 160)),
        "ela": chroma & (h >= AMBER_H[0]) & (h < AMBER_H[1]),
        "yesil": chroma & (h >= GREEN_H[0]) & (h < GREEN_H[1]),
        "mavi": chroma & (h >= BLUE_H[0]) & (h < BLUE_H[1]),
    }
    n = max(len(h), 1)
    return {k: float(m.sum()) / n for k, m in labels.items()}


def decide(ratios: dict) -> tuple[str, float]:
    """Sınıf oranlarından (etiket, güven) döndürür."""
    brown = ratios["kahverengi"]
    greenish = ratios["yesil"] + ratios["ela"]

    # Ela: kahverengi ve yeşil/kehribar tonlar birlikte belirgin
    if brown >= 0.20 and greenish >= 0.25:
        return CLASS_NAMES["ela"], brown + greenish

    # Koyu pikseller koyu kahve gözlerin yanı sıra her gözde gözbebeği çevresinde de olur;
    # renkli bir sınıf yeterince güçlüyse onu tercih et
    colored = {k: v for k, v in ratios.items() if k != "koyu"}
    best = max(colored, key=colored.get)
    if ratios["koyu"] > 0.5 and colored[best] < 0.3:
        return CLASS_NAMES["koyu"], ratios["koyu"]
    if best == "gri" and ratios["mavi"] >= 0.2:
        return "Mavi-gri", ratios["gri"] + ratios["mavi"]
    if best == "kahverengi" and ratios["koyu"] > ratios["kahverengi"]:
        return CLASS_NAMES["koyu"], ratios["koyu"] + brown
    return CLASS_NAMES[best], colored[best]


def dominant_color(bgr_pixels: np.ndarray, k: int = 3) -> tuple[int, int, int]:
    """LAB uzayında k-means ile en büyük kümenin rengi (BGR)."""
    if len(bgr_pixels) < k:
        return tuple(int(c) for c in bgr_pixels.mean(axis=0)) if len(bgr_pixels) else (0, 0, 0)
    lab = cv2.cvtColor(bgr_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(lab, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten(), minlength=k)
    c = centers[np.argmax(counts)].astype(np.uint8).reshape(1, 1, 3)
    return tuple(int(v) for v in cv2.cvtColor(c, cv2.COLOR_LAB2BGR)[0, 0])


def analyze(bgr: np.ndarray, mask: np.ndarray) -> dict:
    pixels = bgr[mask > 0]
    if len(pixels) < MIN_PIXELS:
        return {"label": "Belirsiz", "confidence": 0.0, "ratios": {}, "dominant_bgr": (0, 0, 0),
                "n_pixels": int(len(pixels))}
    hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    ratios = classify_pixels(hsv)
    label, conf = decide(ratios)
    return {
        "label": label,
        "confidence": round(min(conf, 1.0), 3),
        "ratios": ratios,
        "dominant_bgr": dominant_color(pixels),
        "n_pixels": int(len(pixels)),
    }
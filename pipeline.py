"""Uçtan uca akış: görüntü -> yüz/göz/iris -> maske -> renk -> sonuç + işaretli görüntü."""
from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

import color
from preprocess import gray_world, resize_max, sclera_white_balance
from segmentation import PUPIL_RATIO, iris_mask, kept_ratio

_TR = str.maketrans("çÇğĞıİöÖşŞüÜ", "cCgGiIoOsSuU")


def _ascii(text: str) -> str:
    """cv2.putText Türkçe karakter çizemediği için."""
    return text.translate(_TR)


def combine_eyes(eyes: list) -> dict:
    valid = [e for e in eyes if e["color"]["label"] != "Belirsiz"]
    if not valid:
        return {"label": "Göz bulunamadı" if not eyes else "Belirsiz", "confidence": 0.0,
                "heterochromia": False}

    if len(valid) == 2:
        a, b = valid
        ca, cb = a["color"], b["color"]
        if ca["label"] != cb["label"] and ca["confidence"] > 0.6 and cb["confidence"] > 0.6:
            return {"label": f"{a['side'].capitalize()}: {ca['label']} / {b['side'].capitalize()}: {cb['label']}",
                    "confidence": round(min(ca["confidence"], cb["confidence"]), 3),
                    "heterochromia": True}

    # güvene göre ağırlıklı oylama
    score = Counter()
    for e in valid:
        score[e["color"]["label"]] += e["color"]["confidence"]
    label, s = score.most_common(1)[0]
    return {"label": label, "confidence": round(s / len(valid), 3), "heterochromia": False}


MIN_RELIABLE_RADIUS = 8  # piksel; bunun altında iris rengi güvenilir ölçülemez
WB_MODES = ("sklera", "gray-world", "yok")


def analyze_image(bgr: np.ndarray, detector, white_balance: str = "sklera", debug: bool = False) -> dict:
    img = resize_max(bgr)
    det = detector.detect(img)
    for e in det["eyes"]:  # numpy tiplerini sade int'e çevir
        e["center"] = (int(e["center"][0]), int(e["center"][1]))
        e["radius"] = int(e["radius"])
        e["box"] = tuple(int(v) for v in e["box"])

    wb_info = {"applied": False}
    if white_balance == "sklera":
        color_img, wb_info = sclera_white_balance(img, det["eyes"])
    elif white_balance == "gray-world":
        color_img, wb_info = gray_world(img), {"applied": True}
    else:
        color_img = img

    out = img.copy()
    if det["face"] is not None:
        x, y, w, h = det["face"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 200, 0), 2)

    eyes = []
    for e in det["eyes"]:
        if debug:
            mask, steps = iris_mask(color_img, e["center"], e["radius"], return_steps=True)
        else:
            mask, steps = iris_mask(color_img, e["center"], e["radius"]), None
        res = color.analyze(color_img, mask)
        res["kept_ratio"] = round(kept_ratio(mask, e["radius"]), 3)
        res["warnings"] = []
        if res["kept_ratio"] < 0.15 and res["label"] != "Belirsiz":
            res["confidence"] = round(res["confidence"] * 0.5, 3)  # iris çoğu kapalı: güveni düşür
            res["warnings"].append("İrisin çoğu görünmüyor (göz kapağı/parlama)")
        if e["radius"] < MIN_RELIABLE_RADIUS:
            res["confidence"] = round(res["confidence"] * 0.6, 3)
            res["warnings"].append(f"İris çok küçük ({e['radius']} px), daha yakın/yüksek çözünürlüklü görüntü kullanın")

        item = {**e, "color": res}
        if debug:
            item["debug"] = _debug_crops(color_img, mask, steps, e)
        eyes.append(item)

        cx, cy = e["center"]
        r = e["radius"]
        cv2.circle(out, (cx, cy), r, (0, 255, 0), 2)
        cv2.circle(out, (cx, cy), max(int(r * PUPIL_RATIO), 1), (0, 0, 255), 1)
        bx, by, bw, bh = e["box"]
        cv2.rectangle(out, (bx, by), (bx + bw, by + bh), (200, 200, 200), 1)
        cv2.putText(out, _ascii(res["label"]), (bx, max(by - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

    overall = combine_eyes(eyes)
    cv2.putText(out, _ascii(overall["label"]), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, _ascii(overall["label"]), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)

    return {"annotated": out, "face": det["face"], "eyes": eyes, "overall": overall,
            "backend": detector.backend, "white_balance": {"mode": white_balance, **wb_info}}


def _debug_crops(img, mask, steps, eye):
    """Ara adımları göstermek için göz bölgesi kırpıntıları (hepsi BGR)."""
    cx, cy = eye["center"]
    r = eye["radius"]
    pad = int(r * 1.8)
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(cx - pad, 0), max(cy - pad, 0), min(cx + pad, w), min(cy + pad, h)

    def crop(a):
        c = a[y0:y1, x0:x1]
        if c.ndim == 2:
            c = cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
        return cv2.resize(c, (160, int(160 * c.shape[0] / max(c.shape[1], 1))), interpolation=cv2.INTER_NEAREST)

    only_iris = cv2.bitwise_and(img, img, mask=mask)
    return {
        "göz": crop(img),
        "geometrik maske": crop(steps["geometrik"]),
        "elenen pikseller": crop(steps["elenen"]),
        "final iris": crop(only_iris),
    }


def analyze_video(path: str, detector, every_n: int = 5, max_frames: int = 120,
                  white_balance: str = "sklera", progress=None) -> dict:
    """Videoyu kare kare analiz eder, çoğunluk oylamasıyla sonuç verir."""
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    votes = Counter()
    best = None
    idx = analyzed = 0
    while analyzed < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % every_n == 0:
            res = analyze_image(frame, detector, white_balance=white_balance)
            analyzed += 1
            ov = res["overall"]
            if ov["confidence"] > 0:
                votes[ov["label"]] += 1
                if best is None or ov["confidence"] > best["overall"]["confidence"]:
                    best = res
            if progress and total:
                progress(min(idx / total, 1.0))
        idx += 1
    cap.release()

    if not votes:
        return {"label": "Göz bulunamadı", "agreement": 0.0, "votes": {}, "frames": analyzed, "best": best}
    label, n = votes.most_common(1)[0]
    return {"label": label, "agreement": round(n / sum(votes.values()), 3), "votes": dict(votes),
            "frames": analyzed, "best": best}
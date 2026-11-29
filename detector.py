"""Yüz, göz ve iris tespiti.

İki arka uç (backend) var:
  * "opencv"    : Haar Cascade (yüz + göz) + HoughCircles (iris). Ek dosya gerekmez.
  * "mediapipe" : MediaPipe Face Landmarker'ın iris landmark'ları (468-477).
                  models/face_landmarker.task dosyası gerekir (README'ye bakın).

Her göz şu sözlükle döner:
  {"center": (x, y), "radius": r, "box": (x, y, w, h), "side": "sol"/"sağ", "method": str}
"sol"/"sağ" görüntüdeki konuma göredir (kişinin kendi sol/sağı değil).
"""
from __future__ import annotations

import os
import threading

import cv2
import numpy as np

from preprocess import clahe_gray

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "face_landmarker.task")


def mediapipe_available() -> bool:
    if not os.path.exists(MODEL_PATH):
        return False
    try:
        from mediapipe.tasks.python import vision  # noqa: F401
        return True
    except Exception:
        return False


class EyeDetector:
    def __init__(self, backend: str = "auto"):
        if backend == "auto":
            backend = "mediapipe" if mediapipe_available() else "opencv"
        self.backend = backend
        self._lock = threading.Lock()  # canlı kamerada farklı thread'lerden çağrılabilir

        if backend == "mediapipe":
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            self._mp = mp
            opts = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(opts)
        else:
            base = cv2.data.haarcascades
            self._face = cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml")
            self._eye = cv2.CascadeClassifier(base + "haarcascade_eye_tree_eyeglasses.xml")
            self._eye_plain = cv2.CascadeClassifier(base + "haarcascade_eye.xml")

    # ------------------------------------------------------------------ genel
    def detect(self, bgr: np.ndarray) -> dict:
        """Dönüş: {"face": (x,y,w,h) | None, "eyes": [göz sözlükleri]}"""
        with self._lock:
            if self.backend == "mediapipe":
                return self._detect_mediapipe(bgr)
            return self._detect_opencv(bgr)

    # --------------------------------------------------------------- mediapipe
    def _detect_mediapipe(self, bgr: np.ndarray) -> dict:
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect(image)
        if not res.face_landmarks:
            return {"face": None, "eyes": []}

        lms = res.face_landmarks[0]
        pts = np.array([(p.x * w, p.y * h) for p in lms], dtype=np.float32)
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        face = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))

        eyes = []
        if len(pts) >= 478:
            for center_idx in (468, 473):  # her irisin merkezi + 4 kenar noktası
                c = pts[center_idx]
                ring = pts[center_idx + 1: center_idx + 5]
                r = float(np.linalg.norm(ring - c, axis=1).mean())
                bw = int(r * 5)
                eyes.append({
                    "center": (int(c[0]), int(c[1])),
                    "radius": max(int(round(r)), 2),
                    "box": (int(c[0] - bw / 2), int(c[1] - bw / 3), bw, int(bw * 2 / 3)),
                    "method": "mediapipe",
                })
        return {"face": face, "eyes": _label_sides(eyes)}

    # ------------------------------------------------------------------ opencv
    def _detect_opencv(self, bgr: np.ndarray) -> dict:
        gray = clahe_gray(bgr)
        faces = self._face.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

        if len(faces) == 0:
            # Yüz yoksa yakın çekim göz fotoğrafı olabilir: tüm görüntüde göz ara
            boxes = self._find_eyes(gray, (0, 0, gray.shape[1], gray.shape[0]), upper_only=False)
            eyes = [self._iris_in_box(gray, b) for b in boxes]
            return {"face": None, "eyes": _label_sides(eyes)}

        face = tuple(int(v) for v in max(faces, key=lambda f: f[2] * f[3]))  # en büyük yüz
        boxes = self._find_eyes(gray, face, upper_only=True)
        eyes = [self._iris_in_box(gray, b) for b in boxes]
        return {"face": face, "eyes": _label_sides(eyes)}

    def _find_eyes(self, gray, region, upper_only: bool):
        fx, fy, fw, fh = region
        rh = int(fh * 0.6) if upper_only else fh  # gözler yüzün üst %60'ında
        roi = gray[fy:fy + rh, fx:fx + fw]
        min_eye = max(int(fw * 0.12), 15)

        found = []
        for casc in (self._eye, self._eye_plain):
            found = casc.detectMultiScale(roi, scaleFactor=1.1, minNeighbors=6, minSize=(min_eye, min_eye))
            if len(found) > 0:
                break

        boxes = [(int(x + fx), int(y + fy), int(w), int(h)) for x, y, w, h in found]
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        kept = []
        for b in boxes:  # çakışanları ele, en fazla 2 göz
            if all(_iou(b, k) < 0.3 for k in kept):
                kept.append(b)
            if len(kept) == 2:
                break
        return kept

    def _iris_in_box(self, gray, box) -> dict:
        x, y, w, h = box
        top = int(h * 0.25)  # kaşı dışarıda bırak
        roi = gray[y + top:y + h, x:x + w]
        blur = cv2.medianBlur(roi, 5)
        rh = roi.shape[0]

        # İris yarıçapı göz kutusu genişliğinin yaklaşık %12-22'si kadardır
        r_min, r_max = max(int(w * 0.12), 3), max(int(w * 0.22), 5)
        circles = cv2.HoughCircles(
            blur, cv2.HOUGH_GRADIENT, dp=1, minDist=max(w // 8, 2),
            param1=60, param2=12, minRadius=r_min, maxRadius=r_max,
        )
        # Çapa: güçlü bulanıklaştırmada ince kirpikler kaybolur, iris+gözbebeği
        # büyük koyu bir leke olarak kalır. Bu lekenin merkezi irisin yaklaşık yeridir.
        anchor_blur = cv2.GaussianBlur(roi, (0, 0), sigmaX=max(w * 0.08, 1))
        y_lo, y_hi = int(0.15 * rh), max(int(0.80 * rh), int(0.15 * rh) + 1)
        x_lo, x_hi = int(0.15 * w), max(int(0.85 * w), int(0.15 * w) + 1)
        _, _, amin, _ = cv2.minMaxLoc(anchor_blur[y_lo:y_hi, x_lo:x_hi])
        ax, ay = amin[0] + x_lo, amin[1] + y_lo

        if circles is not None:
            # Aday çemberlerden en iyisini "kontrast skoru" ile seç:
            # iris içi, hemen dışındaki halkadan (göz akı) belirgin şekilde koyu olmalı.
            best, best_score = None, -1e9
            for cx, cy, r in np.round(circles[0]).astype(int):
                if not (0.15 * rh <= cy <= 0.80 * rh and 0.15 * w <= cx <= 0.85 * w):
                    continue  # merkez göz kutusunun ortasında olmalı (yanak/kaş değil)
                if np.hypot(cx - ax, cy - ay) > 0.7 * r:
                    continue  # koyu lekeden (çapa) uzak: muhtemelen kirpik/kapak kenarı
                inner = np.zeros_like(blur)
                cv2.circle(inner, (cx, cy), r, 255, -1)
                outer = np.zeros_like(blur)
                cv2.circle(outer, (cx, cy), int(r * 1.5), 255, -1)
                cv2.circle(outer, (cx, cy), r, 0, -1)
                if cv2.countNonZero(outer) < 10:
                    continue
                score = cv2.mean(blur, mask=outer)[0] - cv2.mean(blur, mask=inner)[0]
                if score > best_score:
                    best, best_score = (cx, cy, r), score
            if best is not None:
                cx, cy, r = best
                return {"center": (x + cx, y + top + cy), "radius": int(r), "box": box, "method": "hough"}

        # Yedek yöntem: uygun çember yoksa çapanın kendisini (koyu leke merkezi) kullan
        return {
            "center": (x + ax, y + top + ay),
            "radius": max(int(w * 0.17), 3),
            "box": box,
            "method": "tahmini",
        }


def _label_sides(eyes):
    eyes = sorted(eyes, key=lambda e: e["center"][0])
    for i, e in enumerate(eyes):
        e["side"] = "sol" if (i == 0 and len(eyes) == 2) else ("sağ" if len(eyes) == 2 else "göz")
    return eyes


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / float(aw * ah + bw * bh - inter + 1e-6)
"""Eğitilmiş CNN modelleriyle göz rengi tahmini (uygulama için).

pipeline.analyze_image'ın bulduğu her göz için, gözün etrafını eğitimdeki Roboflow
kırpıntılarına benzer şekilde kırpar ve iki modelin (MobileNetV2 224 px + sıfırdan CNN)
olasılıklarının ortalamasıyla renk tahmini yapar.

Modeller:
    models_224/goz_rengi_mobilenet.pt   (yoksa models/goz_rengi_mobilenet.pt)
    models/goz_rengi_sifirdan.pt
Bulunan hangisiyse o kullanılır; ikisi de varsa ortalaması alınır.
"""
from __future__ import annotations

import os
import threading

import cv2
import numpy as np

KOK = os.path.dirname(os.path.abspath(__file__))
ADAYLAR = [
    os.path.join(KOK, "models_224", "goz_rengi_mobilenet.pt"),
    os.path.join(KOK, "models", "goz_rengi_mobilenet.pt"),
]
SIFIRDAN = os.path.join(KOK, "models", "goz_rengi_sifirdan.pt")

# Uygulamada gösterilen adlar
GORUNEN = {"kahverengi": "Kahverengi", "ela": "Ela", "yesil": "Yeşil", "mavi": "Mavi", "gri": "Gri"}

_modeller = None
_kilit = threading.Lock()


def torch_var_mi() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def _yukle():
    """Modelleri bir kez yükler (sonraki çağrılarda hazır olanı döndürür)."""
    global _modeller
    with _kilit:
        if _modeller is not None:
            return _modeller
        import torch
        import torch.nn as nn
        from torchvision import models as tvm, transforms

        from egit import KucukCNN

        def yukle(yol):
            ck = torch.load(yol, map_location="cpu", weights_only=False)
            n = len(ck["siniflar"])
            if ck["model"] == "sifirdan":
                m = KucukCNN(n)
            else:
                m = tvm.mobilenet_v2(weights=None)
                m.classifier[1] = nn.Linear(m.last_channel, n)
            m.load_state_dict(ck["state_dict"])
            m.eval()
            t = transforms.Compose([transforms.Resize((ck["boyut"], ck["boyut"])), transforms.ToTensor(),
                                    transforms.Normalize(ck["ort"], ck["std"])])
            return {"ad": f"{ck['model']} {ck['boyut']} px", "model": m, "donusum": t, "siniflar": ck["siniflar"]}

        liste = []
        mob = next((y for y in ADAYLAR if os.path.exists(y)), None)
        if mob:
            liste.append(yukle(mob))
        if os.path.exists(SIFIRDAN):
            liste.append(yukle(SIFIRDAN))
        _modeller = liste
        return _modeller


def modeller_hazir() -> bool:
    return torch_var_mi() and (any(os.path.exists(y) for y in ADAYLAR) or os.path.exists(SIFIRDAN))


def model_adlari() -> list[str]:
    return [m["ad"] for m in _yukle()] if modeller_hazir() else []


def goz_kirp(img: np.ndarray, goz: dict, kat: float = 0.0) -> np.ndarray | None:
    """Gözü kırpar.
    kat = 0: göz kutusu + %10 pay (varsayılan, eğitimdeki kırpıntılara benzetmek için).
    kat > 0: iris merkezinde, kenarı kat × iris yarıçapı olan kare (irise daha yakın kırpma)."""
    H, W = img.shape[:2]
    if kat and goz.get("radius"):
        cx, cy = goz["center"]
        yarim = max(int(kat * goz["radius"] / 2), 4)
        x0, y0 = max(int(cx) - yarim, 0), max(int(cy) - yarim, 0)
        x1, y1 = min(int(cx) + yarim, W), min(int(cy) + yarim, H)
        return img[y0:y1, x0:x1] if x1 - x0 >= 8 and y1 - y0 >= 8 else None
    bx, by, bw, bh = goz["box"]
    if bw < 4 or bh < 4:
        cx, cy = goz["center"]
        r = goz["radius"]
        bw, bh = int(r * 5.5), int(r * 3.5)
        bx, by = cx - bw // 2, cy - bh // 2
    px, py = int(bw * 0.1), int(bh * 0.1)
    x0, y0 = max(bx - px, 0), max(by - py, 0)
    x1, y1 = min(bx + bw + px, W), min(by + bh + py, H)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return img[y0:y1, x0:x1]


def tahmin(img_bgr: np.ndarray, goz: dict, kat: float = 0.0) -> dict:
    """Bir göz için CNN tahmini. Dönüş: {label, confidence, probs, crop}"""
    kirp = goz_kirp(img_bgr, goz, kat)
    if kirp is None:
        return {"label": "Belirsiz", "confidence": 0.0, "probs": {}, "crop": None}
    import torch
    from PIL import Image

    rgb = Image.fromarray(cv2.cvtColor(kirp, cv2.COLOR_BGR2RGB))
    olas, siniflar = [], None
    with torch.no_grad():
        for m in _yukle():
            x = m["donusum"](rgb).unsqueeze(0)
            olas.append(torch.softmax(m["model"](x), 1)[0].numpy())
            siniflar = m["siniflar"]
    if not olas:
        return {"label": "Belirsiz", "confidence": 0.0, "probs": {}, "crop": kirp}
    p = np.mean(olas, axis=0)
    i = int(p.argmax())
    return {"label": GORUNEN.get(siniflar[i], siniflar[i]), "confidence": round(float(p[i]), 3),
            "probs": {GORUNEN.get(s, s): round(float(v), 3) for s, v in zip(siniflar, p)}, "crop": kirp}


def gozleri_birlestir(sonuclar: list[dict]) -> dict:
    """İki gözün olasılıklarının ortalaması."""
    gecerli = [s for s in sonuclar if s["probs"]]
    if not gecerli:
        return {"label": "Göz bulunamadı", "confidence": 0.0}
    anahtarlar = list(gecerli[0]["probs"])
    ort = {k: float(np.mean([s["probs"][k] for s in gecerli])) for k in anahtarlar}
    en = max(ort, key=ort.get)
    return {"label": en, "confidence": round(ort[en], 3)}
"""
Klasik (HSV kural tabanlı) yöntemin, CNN modelleriyle AYNI test fotoğraflarında ölçülmesi.

Test fotoğrafları yakın plan göz görüntüleri olduğu (yüz olmadığı) için yüz bulma adımı atlanır;
fotoğrafın tamamı tek bir göz kutusu kabul edilir. Sonraki adımlar projenin kendi koduyla
birebir aynıdır:
    detector._iris_in_box  ->  preprocess.sclera_white_balance  ->  segmentation.iris_mask  ->  color.analyze

İki test seti:
    roboflow : egit.py'nin ayırdığı 800 test fotoğrafı (models/bolunme.json)
    ubiris   : etiketle.py ile etiketlediğimiz UBIRIS fotoğrafları (ubiris_etiketli/)

Kullanım:
    python hsv_test.py                    # ikisi de, beyaz dengesi: sklera
    python hsv_test.py --set roboflow
    python hsv_test.py --wb yok           # beyaz dengesi olmadan
"""

import argparse
import json
import os
import unicodedata
from collections import Counter, defaultdict

import cv2
import numpy as np

import color
from detector import EyeDetector
from pipeline import WB_MODES
from preprocess import gray_world, resize_max, sclera_white_balance, clahe_gray
from segmentation import iris_mask

SINIFLAR = ["kahverengi", "ela", "yesil", "mavi", "gri"]
SUTUNLAR = SINIFLAR + ["belirsiz"]
UZANTILAR = (".jpg", ".jpeg", ".png", ".bmp")


def imread_unicode(yol):
    veri = np.fromfile(yol, dtype=np.uint8)
    return cv2.imdecode(veri, cv2.IMREAD_COLOR) if veri.size else None


def sade(metin):
    """'Yeşil' -> 'yesil', 'Koyu Kahverengi' -> 'koyu kahverengi'"""
    metin = metin.replace("ı", "i").replace("İ", "i")
    return "".join(c for c in unicodedata.normalize("NFKD", metin) if not unicodedata.combining(c)).lower()


def eslestir(etiket):
    """color.analyze'ın verdiği etiketi bizim 5 sınıfa çevir."""
    e = sade(etiket)
    if "kahve" in e or "amber" in e or "kehribar" in e or "siyah" in e:
        return "kahverengi"
    for s in ("ela", "yesil", "mavi", "gri"):
        if e.startswith(s) or f" {s}" in e:
            return s
    return "belirsiz"


def roboflow_test(klasor):
    yol = os.path.join(klasor, "bolunme.json")
    if not os.path.exists(yol):
        raise SystemExit(f"{yol} yok. Önce egit.py çalıştırılmış olmalı.")
    with open(yol, encoding="utf-8") as f:
        return [(p, s) for p, s in json.load(f)["test"] if os.path.exists(p)]


def ubiris_test(kok):
    out = []
    for bolum in (sorted(os.listdir(kok)) if os.path.isdir(kok) else []):
        for s in SINIFLAR:
            d = os.path.join(kok, bolum, s)
            if os.path.isdir(d):
                out += [(os.path.join(d, a), s) for a in sorted(os.listdir(d)) if a.lower().endswith(UZANTILAR)]
    return out


def hsv_tahmin(yol, dedektor, wb):
    img = imread_unicode(yol)
    if img is None:
        return "belirsiz", "okunamadı", 0.0
    img = resize_max(img)
    h, w = img.shape[:2]
    goz = dedektor._iris_in_box(clahe_gray(img), (0, 0, w, h))     # fotoğrafın tamamı = göz kutusu
    goz["center"] = (int(goz["center"][0]), int(goz["center"][1]))
    goz["radius"] = int(goz["radius"])
    goz["box"] = tuple(int(v) for v in goz["box"])
    if wb == "sklera":
        renkli, _ = sclera_white_balance(img, [goz])
    elif wb == "gray-world":
        renkli = gray_world(img)
    else:
        renkli = img
    sonuc = color.analyze(renkli, iris_mask(renkli, goz["center"], goz["radius"]))
    return eslestir(sonuc["label"]), sonuc["label"], float(sonuc.get("confidence", 0.0))


def matris(gercek, tahmin):
    m = np.zeros((len(SINIFLAR), len(SUTUNLAR)), int)
    for g, t in zip(gercek, tahmin):
        m[SINIFLAR.index(g), SUTUNLAR.index(t)] += 1
    return m


def ozet(ad, m):
    dog = np.trace(m[:, :5]) / max(m.sum(), 1)
    recall = [m[i, i] / m[i].sum() for i in range(5) if m[i].sum() > 0]
    print(f"  {ad:<22} doğruluk {dog:6.1%}   dengeli {np.mean(recall):6.1%}   "
          f"belirsiz {m[:, 5].sum()}/{m.sum()}")
    print("   " + "  ".join(f"{s[:5]} {m[i, i]}/{m[i].sum()}" for i, s in enumerate(SINIFLAR)))


def yazdir_matris(m):
    print(" " * 14 + "".join(s[:10].ljust(11) for s in SUTUNLAR))
    for i, s in enumerate(SINIFLAR):
        print("  " + s.ljust(12) + "".join(str(v).ljust(11) for v in m[i]))


def degerlendir(ad, ornekler, dedektor, wb):
    print(f"\n=== {ad}: {len(ornekler)} fotoğraf, beyaz dengesi: {wb} ===")
    gercek, tahmin, ham, guven = [], [], Counter(), []
    for i, (yol, s) in enumerate(ornekler, 1):
        t, h, g = hsv_tahmin(yol, dedektor, wb)
        gercek.append(s); tahmin.append(t); ham[h] += 1; guven.append(g)
        if i % 200 == 0:
            print(f"  {i}/{len(ornekler)}...")
    print("  color.analyze'ın verdiği etiketler: " + ", ".join(f"{k}: {v}" for k, v in ham.most_common()))
    m = matris(gercek, tahmin)
    ozet("Fotoğraf bazında", m)

    if ad == "UBIRIS":            # göz bazında: güvene göre ağırlıklı oy
        gozler = defaultdict(list)
        for (yol, s), t, g in zip(ornekler, tahmin, guven):
            parca = os.path.basename(yol).split("__")
            gozler[parca[1] if len(parca) >= 3 else yol].append((s, t, g))
        gg, gt = [], []
        for liste in gozler.values():
            oy = Counter()
            for _, t, g in liste:
                if t != "belirsiz":
                    oy[t] += max(g, 1e-3)
            gg.append(liste[0][0]); gt.append(oy.most_common(1)[0][0] if oy else "belirsiz")
        m = matris(gg, gt)
        ozet(f"Göz bazında ({len(gozler)} göz)", m)
    print("\n  Karışıklık matrisi (satır = gerçek, sütun = tahmin):")
    yazdir_matris(m)


def main():
    ap = argparse.ArgumentParser(description="HSV yöntemini test setlerinde ölç")
    ap.add_argument("--set", choices=["roboflow", "ubiris", "ikisi"], default="ikisi")
    ap.add_argument("--wb", choices=list(WB_MODES), default="sklera")
    ap.add_argument("--modeller", default="models", help="bolunme.json'un olduğu klasör")
    ap.add_argument("--ubiris", default="ubiris_etiketli")
    args = ap.parse_args()

    dedektor = EyeDetector("opencv")        # sadece _iris_in_box kullanılıyor
    if args.set in ("roboflow", "ikisi"):
        degerlendir("Roboflow test", roboflow_test(args.modeller), dedektor, args.wb)
    if args.set in ("ubiris", "ikisi"):
        orn = ubiris_test(args.ubiris)
        if orn:
            degerlendir("UBIRIS", orn, dedektor, args.wb)
        else:
            print(f"\n[uyarı] {args.ubiris} bulunamadı, UBIRIS atlandı.")


if __name__ == "__main__":
    main()

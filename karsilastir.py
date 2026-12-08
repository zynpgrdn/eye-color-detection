"""
Etiketleme farkı mı, kamera farkı mı? Yan yana karşılaştırma görseli.

Üç satırlık tek bir görsel üretir:
  1. satır: Roboflow'da "ela" etiketli gözler (rastgele)
  2. satır: Bizim UBIRIS'te "ela" dediğimiz ama modelin "kahverengi" dediği gözler
  3. satır: Roboflow'da "kahverengi" etiketli gözler (rastgele)

2. satır 1. satıra benziyorsa -> etiketimiz Roboflow'la uyumlu, sorun kamera/ışık farkı.
2. satır 3. satıra benziyorsa -> biz ela sınırını Roboflow'dan farklı çizmişiz (etiketleme farkı).

Kullanım:
    python karsilastir.py                     # ela vs kahverengi
    python karsilastir.py --sinif yesil --komsu ela

Önce dis_test.py çalıştırılmış olmalı (dis_test_tahminleri.csv).
"""

import argparse
import csv
import os
import random

import numpy as np
from PIL import Image, ImageDraw

UZANTILAR = (".jpg", ".jpeg", ".png", ".bmp")


def roboflow_ornekleri(veri, sinif, n, rng):
    yollar = []
    for bolum in sorted(os.listdir(veri)):
        d = os.path.join(veri, bolum, sinif)
        if os.path.isdir(d):
            yollar += [os.path.join(d, a) for a in sorted(os.listdir(d)) if a.lower().endswith(UZANTILAR)]
    rng.shuffle(yollar)
    return yollar[:n]


def ubiris_ornekleri(csv_yolu, sinif, komsu, n, rng):
    """Gerçeği <sinif> olup birleşim modelinin <komsu> dediği gözlerden birer fotoğraf."""
    if not os.path.exists(csv_yolu):
        raise SystemExit(f"{csv_yolu} yok. Önce: python dis_test.py")
    goz_foto = {}
    with open(csv_yolu, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            tahmin_sutunu = [k for k in r if k.startswith("tahmin_")][-1]   # son sütun = birleşim
            if r["gercek"] == sinif and r[tahmin_sutunu] == komsu and r["goz"] not in goz_foto:
                goz_foto[r["goz"]] = r["dosya"]
    yollar = list(goz_foto.values())
    rng.shuffle(yollar)
    return yollar[:n]


def satir(yollar, baslik, kare, n):
    tuval = Image.new("RGB", (n * kare, kare + 28), "white")
    ciz = ImageDraw.Draw(tuval)
    ciz.text((6, 6), baslik, fill="black")
    for i, yol in enumerate(yollar):
        with Image.open(yol) as im:
            im = im.convert("RGB")
            # merkeze yakın kare kırp, böylece iris büyük görünür
            w, h = im.size
            k = min(w, h)
            im = im.crop(((w - k) // 2, (h - k) // 2, (w + k) // 2, (h + k) // 2))
            tuval.paste(im.resize((kare - 4, kare - 4)), (i * kare + 2, 26))
    return tuval


def main():
    ap = argparse.ArgumentParser(description="Etiketleme farkı mı, kamera farkı mı?")
    ap.add_argument("--sinif", default="ela", help="incelenen renk")
    ap.add_argument("--komsu", default="kahverengi", help="modelin onun yerine dediği renk")
    ap.add_argument("--veri", default="veri_seti", help="Roboflow verisi")
    ap.add_argument("--n", type=int, default=10, help="satır başına göz sayısı")
    ap.add_argument("--tohum", type=int, default=1)
    args = ap.parse_args()

    rng = random.Random(args.tohum)
    kare = 140
    satirlar = [
        (roboflow_ornekleri(args.veri, args.sinif, args.n, rng),
         f"1) Roboflow: '{args.sinif}' etiketli"),
        (ubiris_ornekleri("dis_test_tahminleri.csv", args.sinif, args.komsu, args.n, rng),
         f"2) UBIRIS: bizim '{args.sinif}' dedigimiz, modelin '{args.komsu}' dedigi"),
        (roboflow_ornekleri(args.veri, args.komsu, args.n, rng),
         f"3) Roboflow: '{args.komsu}' etiketli"),
    ]
    for yollar, baslik in satirlar:
        if not yollar:
            print(f"[uyarı] Bu satır için görüntü bulunamadı: {baslik}")
    parcalar = [satir(y, b, kare, args.n) for y, b in satirlar]
    sonuc = Image.new("RGB", (args.n * kare, sum(p.height + 10 for p in parcalar)), "white")
    y = 0
    for p in parcalar:
        sonuc.paste(p, (0, y))
        y += p.height + 10
    cikti = f"karsilastirma_{args.sinif}_{args.komsu}.png"
    sonuc.save(cikti)
    print(f"Görsel kaydedildi: {os.path.abspath(cikti)}")
    print("2. satır 1. satıra mı benziyor, 3. satıra mı? Benzerlik 3. satıra ise etiketleme farkı.")


if __name__ == "__main__":
    main()

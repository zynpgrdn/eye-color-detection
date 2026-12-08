"""
İki modelin (MobileNet + sıfırdan CNN) test tahminlerini birleştirir (ensemble).
Her görüntü için iki modelin sınıf olasılıklarının ortalaması alınır, en yüksek olan tahmin olur.

Önce iki modelin test tahminlerini üretin:
    python hatalari_incele.py
    python hatalari_incele.py --model sifirdan
Sonra:
    python ensemble.py
    python ensemble.py --agirlik 0.7      # MobileNet'e %70, sıfırdan CNN'e %30 ağırlık
"""

import argparse
import csv
import os

import numpy as np

SINIFLAR = ["kahverengi", "ela", "yesil", "mavi", "gri"]


def oku(yol):
    if not os.path.exists(yol):
        raise SystemExit(f"Bulunamadı: {yol}\nÖnce hatalari_incele.py'yi iki model için de çalıştırın.")
    out = {}
    with open(yol, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            out[r["dosya"]] = (r["gercek"], np.array([float(r[f"p_{s}"]) for s in SINIFLAR]))
    return out


def degerlendir(ad, gercek, tahmin):
    k = len(SINIFLAR)
    mat = np.zeros((k, k), int)
    for g, t in zip(gercek, tahmin):
        mat[SINIFLAR.index(g), SINIFLAR.index(t)] += 1
    dog = np.trace(mat) / mat.sum()
    recall = "  ".join(f"{s[:5]} {mat[i, i] / max(mat[i].sum(), 1):5.1%}" for i, s in enumerate(SINIFLAR))
    print(f"{ad:<22} doğruluk {dog:6.1%}   |  {recall}")
    return mat, dog


def main():
    ap = argparse.ArgumentParser(description="İki modelin tahminlerini birleştir")
    ap.add_argument("--agirlik", type=float, default=0.5, help="MobileNet'in ağırlığı (0-1)")
    args = ap.parse_args()

    a = oku(os.path.join("hatalar_mobilenet", "test_tahminleri_mobilenet.csv"))
    b = oku(os.path.join("hatalar_sifirdan", "test_tahminleri_sifirdan.csv"))
    ortak = sorted(set(a) & set(b))
    if not ortak:
        raise SystemExit("İki CSV'de ortak görüntü yok. İki model aynı bolunme.json ile mi eğitildi?")

    gercek = [a[d][0] for d in ortak]
    pa = np.stack([a[d][1] for d in ortak])
    pb = np.stack([b[d][1] for d in ortak])

    print(f"{len(ortak)} test görüntüsü\n")
    degerlendir("MobileNet", gercek, [SINIFLAR[i] for i in pa.argmax(1)])
    degerlendir("Sıfırdan CNN", gercek, [SINIFLAR[i] for i in pb.argmax(1)])
    w = args.agirlik
    mat, _ = degerlendir(f"Ensemble ({w:.0%}/{1 - w:.0%})", gercek,
                         [SINIFLAR[i] for i in (w * pa + (1 - w) * pb).argmax(1)])

    print("\nFarklı ağırlıklar (sadece bilgi için; en iyisini test setine bakarak seçmek hile olur,")
    print("raporda 0.5 sonucunu kullanın ya da ağırlığı doğrulama setinde seçin):")
    for w2 in (0.3, 0.4, 0.5, 0.6, 0.7):
        t = (w2 * pa + (1 - w2) * pb).argmax(1)
        dog = np.mean([SINIFLAR[i] == g for i, g in zip(t, gercek)])
        print(f"  MobileNet ağırlığı {w2:.1f}: {dog:.1%}")

    print("\nEnsemble karışıklık matrisi (satır = gerçek, sütun = tahmin):")
    print(" " * 12 + "".join(s[:10].ljust(11) for s in SINIFLAR))
    for i, s in enumerate(SINIFLAR):
        print(s.ljust(12) + "".join(str(v).ljust(11) for v in mat[i]))


if __name__ == "__main__":
    main()

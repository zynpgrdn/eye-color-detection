"""
Farklı veri setinde test (cross-dataset evaluation).

Eğitilmiş modelleri hiç görmedikleri, kendi etiketlediğimiz UBIRIS fotoğraflarında dener.
Hem fotoğraf bazında hem de GÖZ bazında sonuç verir (bir gözün tüm fotoğraflarının
olasılıkları ortalanır, en yüksek renk o gözün tahmini olur).

Önce:  python etiketle.py --disa-aktar        (ubiris_etiketli/ klasörünü oluşturur)
Sonra: python dis_test.py

Varsayılan modeller:
    MobileNetV2 (224 piksel)  -> models_224/goz_rengi_mobilenet.pt
    Sıfırdan CNN               -> models/goz_rengi_sifirdan.pt
Farklı modeller için:  python dis_test.py --mobilenet models/goz_rengi_mobilenet.pt
"""

import argparse
import csv
import os
from collections import defaultdict

import numpy as np
import torch
from PIL import Image

from hatalari_incele import modeli_yukle

SINIFLAR = ["kahverengi", "ela", "yesil", "mavi", "gri"]
UZANTILAR = (".jpg", ".jpeg", ".png", ".bmp")


def goruntuleri_topla(kok):
    out = []
    for bolum in sorted(os.listdir(kok)):
        for s in SINIFLAR:
            d = os.path.join(kok, bolum, s)
            if os.path.isdir(d):
                out += [(os.path.join(d, a), s) for a in sorted(os.listdir(d)) if a.lower().endswith(UZANTILAR)]
    if not out:
        raise SystemExit(f"'{kok}' içinde görüntü yok. Önce: python etiketle.py --disa-aktar")
    return out


def goz_adi(yol):
    parca = os.path.basename(yol).split("__")
    return parca[1] if len(parca) >= 3 else os.path.basename(yol)


def tahmin_et(model_yolu, ornekler):
    model, donusum, siniflar = modeli_yukle(model_yolu)
    assert siniflar == SINIFLAR, f"Beklenmeyen sınıf sırası: {siniflar}"
    olas = []
    with torch.no_grad():
        for yol, _ in ornekler:
            with Image.open(yol) as im:
                x = donusum(im.convert("RGB")).unsqueeze(0)
            olas.append(torch.softmax(model(x), 1)[0].numpy())
    return np.stack(olas)


def matris(gercek, tahmin):
    m = np.zeros((5, 5), int)
    for g, t in zip(gercek, tahmin):
        m[SINIFLAR.index(g), t] += 1
    return m


def ozet(ad, m):
    toplam = m.sum()
    dog = np.trace(m) / max(toplam, 1)
    recall = [m[i, i] / m[i].sum() for i in range(5) if m[i].sum() > 0]
    dengeli = float(np.mean(recall)) if recall else 0.0
    sinif = "  ".join(f"{s[:5]} {m[i, i]}/{m[i].sum()}" for i, s in enumerate(SINIFLAR))
    print(f"  {ad:<14} doğruluk {dog:6.1%}  dengeli {dengeli:6.1%}  |  {sinif}")
    return dog, dengeli


def yazdir_matris(m):
    print(" " * 14 + "".join(s[:10].ljust(11) for s in SINIFLAR))
    for i, s in enumerate(SINIFLAR):
        print("  " + s.ljust(12) + "".join(str(v).ljust(11) for v in m[i]))


def main():
    ap = argparse.ArgumentParser(description="Modelleri UBIRIS'te test et")
    ap.add_argument("--veri", default="ubiris_etiketli")
    ap.add_argument("--mobilenet", default=os.path.join("models_224", "goz_rengi_mobilenet.pt"))
    ap.add_argument("--sifirdan", default=os.path.join("models", "goz_rengi_sifirdan.pt"))
    args = ap.parse_args()

    ornekler = goruntuleri_topla(args.veri)
    gercek = [s for _, s in ornekler]
    gozler = defaultdict(list)
    for i, (yol, s) in enumerate(ornekler):
        gozler[goz_adi(yol)].append(i)
    print(f"{len(ornekler)} fotoğraf, {len(gozler)} göz\n")

    modeller = {}
    for ad, yol in (("MobileNetV2", args.mobilenet), ("Sıfırdan CNN", args.sifirdan)):
        if os.path.exists(yol):
            print(f"{ad}: {yol} üzerinde tahmin yapılıyor...")
            modeller[ad] = tahmin_et(yol, ornekler)
        else:
            print(f"[uyarı] {yol} bulunamadı, {ad} atlanıyor.")
    if not modeller:
        raise SystemExit("Hiç model bulunamadı.")
    if len(modeller) == 2:
        modeller["Birleşim"] = (modeller["MobileNetV2"] + modeller["Sıfırdan CNN"]) / 2

    print("\n=== Fotoğraf bazında ===")
    print("(dengeli = her rengin doğruluğunun ortalaması; kahverengi çoğunlukta olduğu için daha adil)")
    for ad, p in modeller.items():
        ozet(ad, matris(gercek, p.argmax(1)))

    print("\n=== Göz bazında (bir gözün tüm fotoğraflarının ortalaması) ===")
    goz_gercek, goz_mat = [], {}
    for ad, p in modeller.items():
        t = []
        for goz, idx in gozler.items():
            t.append(int(p[idx].mean(0).argmax()))
        goz_gercek = [gercek[idx[0]] for idx in gozler.values()]
        goz_mat[ad] = matris(goz_gercek, t)
        ozet(ad, goz_mat[ad])

    son = "Birleşim" if "Birleşim" in goz_mat else next(iter(goz_mat))
    print(f"\n{son} - göz bazında karışıklık matrisi (satır = gerçek, sütun = tahmin):")
    yazdir_matris(goz_mat[son])

    with open("dis_test_tahminleri.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "goz", "gercek"] + [f"tahmin_{a}" for a in modeller])
        for i, (yol, s) in enumerate(ornekler):
            w.writerow([yol, goz_adi(yol), s] + [SINIFLAR[int(p[i].argmax())] for p in modeller.values()])
    print("\nFotoğraf bazında tüm tahminler: dis_test_tahminleri.csv")


if __name__ == "__main__":
    main()

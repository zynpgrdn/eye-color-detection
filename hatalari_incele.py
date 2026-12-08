"""
Yanlış tahmin edilen test görüntülerini incelemek için.

Eğitilmiş modeli (models/goz_rengi_<model>.pt) egit.py'nin ayırdığı TEST seti
(models/bolunme.json) üzerinde çalıştırır ve:
  1) yanlış bilinen her görüntüyü  hatalar_<model>/gercek_X__tahmin_Y/  klasörüne kopyalar
     (dosya adının başında modelin o tahmine ne kadar emin olduğu yazar, ör. 093_...jpg = %93)
  2) her karışıklık çifti için tek bir özet görsel (galeri) oluşturur -> rapora koymak için
  3) tüm test tahminlerini olasılıklarıyla CSV'ye yazar (ensemble ve analiz için)

Kullanım:
    python hatalari_incele.py                       # MobileNet modeli
    python hatalari_incele.py --model sifirdan      # sıfırdan CNN modeli

İpucu: Model bir hataya çok eminse (%90+), etiket yanlış olabilir. Galeride önce onlara bakın.
"""

import argparse
import csv
import json
import os
import shutil
from collections import defaultdict

import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torchvision import models, transforms

from egit import KucukCNN   # aynı mimariyi kullanmak için


def modeli_yukle(yol):
    ck = torch.load(yol, map_location="cpu", weights_only=False)
    n = len(ck["siniflar"])
    if ck["model"] == "sifirdan":
        m = KucukCNN(n)
    else:
        m = models.mobilenet_v2(weights=None)          # ağırlıklar dosyadan gelecek, indirme yok
        m.classifier[1] = nn.Linear(m.last_channel, n)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    t = transforms.Compose([transforms.Resize((ck["boyut"], ck["boyut"])), transforms.ToTensor(),
                            transforms.Normalize(ck["ort"], ck["std"])])
    return m, t, ck["siniflar"]


def galeri(dosyalar, baslik, cikti, kare=110, sutun=8, en_fazla=48):
    dosyalar = dosyalar[:en_fazla]
    satir = (len(dosyalar) + sutun - 1) // sutun
    ust = 30
    tuval = Image.new("RGB", (sutun * kare, ust + satir * (kare + 16)), "white")
    ciz = ImageDraw.Draw(tuval)
    ciz.text((6, 8), baslik, fill="black")
    for i, (yol, guven) in enumerate(dosyalar):
        x, y = (i % sutun) * kare, ust + (i // sutun) * (kare + 16)
        with Image.open(yol) as im:
            tuval.paste(im.convert("RGB").resize((kare - 4, kare - 4)), (x + 2, y))
        ciz.text((x + 4, y + kare - 3), f"%{guven * 100:.0f}", fill="black")
    tuval.save(cikti)


def main():
    ap = argparse.ArgumentParser(description="Yanlış tahminleri incele")
    ap.add_argument("--model", choices=["mobilenet", "sifirdan"], default="mobilenet")
    ap.add_argument("--klasor", default="models", help="egit.py çıktı klasörü")
    args = ap.parse_args()

    model_yolu = os.path.join(args.klasor, f"goz_rengi_{args.model}.pt")
    bolunme_yolu = os.path.join(args.klasor, "bolunme.json")
    for y in (model_yolu, bolunme_yolu):
        if not os.path.exists(y):
            raise SystemExit(f"Bulunamadı: {y}  (önce egit.py'yi çalıştırın)")

    model, donusum, siniflar = modeli_yukle(model_yolu)
    with open(bolunme_yolu, encoding="utf-8") as f:
        test = json.load(f)["test"]

    cikti = f"hatalar_{args.model}"
    if os.path.isdir(cikti):
        shutil.rmtree(cikti)
    os.makedirs(cikti)

    satirlar, ciftler = [], defaultdict(list)
    with torch.no_grad():
        for yol, gercek in test:
            if not os.path.exists(yol):
                continue
            with Image.open(yol) as im:
                x = donusum(im.convert("RGB")).unsqueeze(0)
            olas = torch.softmax(model(x), 1)[0]
            tahmin = siniflar[int(olas.argmax())]
            guven = float(olas.max())
            satirlar.append([yol, gercek, tahmin, f"{guven:.3f}"] + [f"{float(p):.3f}" for p in olas])
            if tahmin != gercek:
                ciftler[(gercek, tahmin)].append((yol, guven))

    # 1) yanlışları klasörlere kopyala
    for (g, t), liste in ciftler.items():
        d = os.path.join(cikti, f"gercek_{g}__tahmin_{t}")
        os.makedirs(d, exist_ok=True)
        for yol, guven in liste:
            shutil.copy(yol, os.path.join(d, f"{int(guven * 100):03d}_{os.path.basename(yol)}"))

    # 2) galeriler (en emin olunan hatalar önce)
    gal = os.path.join(cikti, "_galeriler")
    os.makedirs(gal)
    for (g, t), liste in ciftler.items():
        liste.sort(key=lambda z: -z[1])
        galeri(liste, f"Gercek: {g}  ->  Tahmin: {t}   ({len(liste)} hata, model: {args.model})",
               os.path.join(gal, f"{g}__{t}.png"))

    # 3) CSV
    csv_yolu = os.path.join(cikti, f"test_tahminleri_{args.model}.csv")
    with open(csv_yolu, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "gercek", "tahmin", "guven"] + [f"p_{s}" for s in siniflar])
        w.writerows(satirlar)

    dogru = sum(1 for r in satirlar if r[1] == r[2])
    print(f"Test: {dogru}/{len(satirlar)} doğru ({dogru / max(len(satirlar), 1):.1%})\n")
    print("En sık karışıklıklar:")
    for (g, t), liste in sorted(ciftler.items(), key=lambda z: -len(z[1]))[:8]:
        cok_emin = sum(1 for _, gv in liste if gv >= 0.9)
        print(f"  {g:>10} -> {t:<10} {len(liste):3d} hata   (%90+ emin olduğu: {cok_emin})")
    print(f"\nYanlış görüntüler: {os.path.abspath(cikti)}")
    print(f"Özet galeriler:    {os.path.abspath(gal)}")
    print(f"Tüm tahminler:     {os.path.abspath(csv_yolu)}")


if __name__ == "__main__":
    main()

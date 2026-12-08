"""
Modeli UBIRIS'e uyarlama: göze göre 5 katlı çapraz doğrulama (hilesiz).

Fikir: Model Roboflow'un etiketleme alışkanlığını öğrendi; UBIRIS'i biz etiketledik ve
renk sınırlarını farklı çizdik. Az sayıda UBIRIS gözüyle modelin SON KATMANINI yeniden
öğretirsek bizim etiketleme alışkanlığımıza uyum sağlar.

Hile olmaması için:
  - 229 göz 5 gruba ayrılır (her renk her gruba dengeli; bir gözün tüm fotoğrafları aynı grupta).
  - Her turda 4 grupla son katman öğrenilir, 5. grupta test edilir.
  - Her göz tam bir kez, uyarlamada HİÇ kullanılmamış bir modelle test edilir.
  - Hiçbir ayar test sonucuna bakılarak seçilmez (ayarlar sabittir).

Hızlı: MobileNetV2'nin gövdesi değişmez; her fotoğrafın 1280 boyutlu özelliği bir kez
çıkarılır, sadece son katman (lojistik regresyon) her turda yeniden öğrenilir.

Önce:  python etiketle.py --disa-aktar        (ubiris_etiketli/ klasörü)
Sonra: python ubiris_uyarlama.py
"""

import argparse
import os
import random
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models as tvm, transforms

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
    p = os.path.basename(yol).split("__")
    return p[1] if len(p) >= 3 else os.path.basename(yol)


def model_yukle(yol):
    ck = torch.load(yol, map_location="cpu", weights_only=False)
    if ck["model"] != "mobilenet":
        raise SystemExit("Bu script MobileNetV2 modeliyle çalışır.")
    m = tvm.mobilenet_v2(weights=None)
    m.classifier[1] = nn.Linear(m.last_channel, len(ck["siniflar"]))
    m.load_state_dict(ck["state_dict"])
    m.eval()
    t = transforms.Compose([transforms.Resize((ck["boyut"], ck["boyut"])), transforms.ToTensor(),
                            transforms.Normalize(ck["ort"], ck["std"])])
    return m, t, ck["siniflar"]


@torch.no_grad()
def ozellik_cikar(model, donusum, ornekler, paket=32):
    """Her fotoğraf için son katmandan önceki 1280 boyutlu özellik + orijinal modelin olasılıkları."""
    ozellikler, olasiliklar = [], []
    for i in range(0, len(ornekler), paket):
        x = torch.stack([donusum(Image.open(y).convert("RGB")) for y, _ in ornekler[i:i + paket]])
        f = model.features(x)
        f = nn.functional.adaptive_avg_pool2d(f, 1).flatten(1)
        ozellikler.append(f.numpy())
        olasiliklar.append(torch.softmax(model.classifier(f), 1).numpy())
        print(f"  özellik çıkarılıyor: {min(i + paket, len(ornekler))}/{len(ornekler)}", end="\r")
    print()
    return np.concatenate(ozellikler), np.concatenate(olasiliklar)


def katlara_bol(goz_sinif, k=5, tohum=42):
    """Her rengin gözlerini sırayla katlara dağıt (renk dengeli, göze göre gruplu)."""
    rng = random.Random(tohum)
    kat = {}
    sinifa_gore = defaultdict(list)
    for g, s in goz_sinif.items():
        sinifa_gore[s].append(g)
    sayac = 0
    for s in SINIFLAR:
        gozler = sorted(sinifa_gore[s])
        rng.shuffle(gozler)
        for g in gozler:
            kat[g] = sayac % k
            sayac += 1
    return kat


def son_katman_egit(X, y, adim=400, lr=0.01, l2=1e-3):
    """Sınıf ağırlıklı, L2 düzenlileştirmeli lojistik regresyon (softmax)."""
    ort, std = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - ort) / std, dtype=torch.float32)
    yt = torch.tensor(y)
    sayim = np.bincount(y, minlength=len(SINIFLAR)).astype(np.float32)
    agirlik = np.where(sayim > 0, len(y) / (len(SINIFLAR) * np.maximum(sayim, 1)), 0.0)
    katman = nn.Linear(X.shape[1], len(SINIFLAR))
    opt = torch.optim.Adam(katman.parameters(), lr=lr, weight_decay=l2)
    kayip_fn = nn.CrossEntropyLoss(weight=torch.tensor(agirlik, dtype=torch.float32))
    for _ in range(adim):
        opt.zero_grad()
        kayip_fn(katman(Xt), yt).backward()
        opt.step()

    def tahmin(Xyeni):
        with torch.no_grad():
            z = torch.tensor((Xyeni - ort) / std, dtype=torch.float32)
            return torch.softmax(katman(z), 1).numpy()
    return tahmin


def degerlendir(ad, gercek, tahmin):
    m = np.zeros((5, 5), int)
    for g, t in zip(gercek, tahmin):
        m[g, t] += 1
    dog = np.trace(m) / m.sum()
    rec = [m[i, i] / m[i].sum() for i in range(5) if m[i].sum() > 0]
    print(f"  {ad:<34} doğruluk {dog:6.1%}   dengeli {np.mean(rec):6.1%}")
    print("     " + "  ".join(f"{s[:5]} {m[i, i]}/{m[i].sum()}" for i, s in enumerate(SINIFLAR)))
    return m


def main():
    ap = argparse.ArgumentParser(description="MobileNetV2'yi UBIRIS'e göze göre çapraz doğrulamayla uyarla")
    ap.add_argument("--veri", default="ubiris_etiketli")
    ap.add_argument("--model", default=os.path.join("models_224", "goz_rengi_mobilenet.pt"))
    ap.add_argument("--kat", type=int, default=5)
    args = ap.parse_args()

    torch.manual_seed(42)
    ornekler = goruntuleri_topla(args.veri)
    gozler = [goz_adi(y) for y, _ in ornekler]
    etiket = np.array([SINIFLAR.index(s) for _, s in ornekler])
    goz_sinif = {g: s for g, (_, s) in zip(gozler, ornekler)}
    print(f"{len(ornekler)} fotoğraf, {len(goz_sinif)} göz: "
          + ", ".join(f"{s} {n}" for s, n in Counter(goz_sinif.values()).items()))

    model, donusum, siniflar = model_yukle(args.model)
    assert siniflar == SINIFLAR
    X, P_orijinal = ozellik_cikar(model, donusum, ornekler)

    kat = katlara_bol(goz_sinif, args.kat)
    foto_kat = np.array([kat[g] for g in gozler])
    P_uyarlanmis = np.zeros_like(P_orijinal)
    for k in range(args.kat):
        egitim, test = foto_kat != k, foto_kat == k
        tahmin = son_katman_egit(X[egitim], etiket[egitim])
        P_uyarlanmis[test] = tahmin(X[test])
        print(f"  kat {k + 1}/{args.kat}: {len({gozler[i] for i in np.where(egitim)[0]})} gözle öğrenildi, "
              f"{len({gozler[i] for i in np.where(test)[0]})} gözde test edildi")

    # göz bazında: bir gözün tüm fotoğraflarının olasılık ortalaması
    goz_idx = defaultdict(list)
    for i, g in enumerate(gozler):
        goz_idx[g].append(i)
    gg = [etiket[idx[0]] for idx in goz_idx.values()]
    sonuclar = {
        "Orijinal MobileNetV2 (uyarlamasız)": P_orijinal,
        "UBIRIS'e uyarlanmış son katman": P_uyarlanmis,
        "İkisinin ortalaması": (P_orijinal + P_uyarlanmis) / 2,
    }
    print("\n=== Göz bazında (her göz, uyarlamaya katılmamış bir modelle test edildi) ===")
    son = None
    for ad, P in sonuclar.items():
        gt = [int(P[idx].mean(0).argmax()) for idx in goz_idx.values()]
        son = degerlendir(ad, gg, gt)
    print("\nİkisinin ortalaması: karışıklık matrisi (satır = gerçek, sütun = tahmin)")
    print(" " * 14 + "".join(s[:10].ljust(11) for s in SINIFLAR))
    for i, s in enumerate(SINIFLAR):
        print("  " + s.ljust(12) + "".join(str(v).ljust(11) for v in son[i]))
    print("\nNot: gri 3, yeşil 10 göz; bu renklerde tek göz yüzdeyi çok değiştirir.")


if __name__ == "__main__":
    main()

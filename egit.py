"""
Göz rengi sınıflandırıcısı eğitimi (PyTorch)

İki model:
  mobilenet : Önceden ImageNet'te eğitilmiş MobileNetV2, bizim veriyle ince ayar (transfer learning)
  sifirdan  : Küçük, sıfırdan eğitilen CNN (karşılaştırma için)

Kullanım:
    python egit.py                         # MobileNetV2 eğit (varsayılan)
    python egit.py --model sifirdan        # sıfırdan küçük CNN eğit
    python egit.py --model ikisi           # ikisini sırayla eğit, sonuçları karşılaştır
    python egit.py --epoch 5               # hızlı deneme için az epoch

Girdi: dataset_hazirla.py'nin oluşturduğu veri_seti/ klasörü.
Roboflow'un train/valid/test bölünmesi kullanılmaz; veri, aynı orijinal fotoğraftan
gelen kopyalar aynı tarafta kalacak şekilde %70 / %15 / %15 olarak yeniden bölünür.

Çıktılar (models/ klasörü):
    goz_rengi_<model>.pt                 eğitilmiş model
    karisiklik_matrisi_<model>.png       test seti karışıklık matrisi
    sonuc_<model>.txt                    doğruluk ve sınıf bazında sonuçlar
    bolunme.json                         hangi görüntünün hangi sete düştüğü

Kurulum:
    python -m pip install torch torchvision matplotlib pillow
"""

import argparse
import json
import os
import random
import time
from collections import Counter, defaultdict

import numpy as np

try:
    import torch
    import torch.nn as nn
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models, transforms
except ImportError as e:
    raise SystemExit(f"Eksik kütüphane: {e.name}\n"
                     "Kurmak için: python -m pip install torch torchvision matplotlib pillow")

SINIFLAR = ["kahverengi", "ela", "yesil", "mavi", "gri"]
UZANTILAR = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
ORT, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]     # ImageNet normalizasyonu


# ============================================================== Veri
def grup_adi(dosya):
    """'set__orijinal__hash.jpg' -> 'orijinal'. Aynı fotoğrafın kopyaları aynı grubu paylaşır."""
    parca = os.path.basename(dosya).split("__")
    return parca[1] if len(parca) >= 3 else os.path.splitext(os.path.basename(dosya))[0]


def veriyi_topla(kok):
    ornekler = []
    for bolum in sorted(os.listdir(kok)):
        bolum_yolu = os.path.join(kok, bolum)
        if not os.path.isdir(bolum_yolu):
            continue
        for sinif in SINIFLAR:
            klasor = os.path.join(bolum_yolu, sinif)
            if not os.path.isdir(klasor):
                continue
            for ad in sorted(os.listdir(klasor)):
                if ad.lower().endswith(UZANTILAR):
                    ornekler.append((os.path.join(klasor, ad), SINIFLAR.index(sinif)))
    if not ornekler:
        raise SystemExit(f"'{kok}' içinde görüntü bulunamadı. Önce dataset_hazirla.py'yi çalıştırın.")
    return ornekler


def grupla_bol(ornekler, oranlar=(0.70, 0.15, 0.15), tohum=42):
    """Grupları (orijinal fotoğrafları) sınıf dengesini koruyarak train/val/test'e dağıt."""
    gruplar = defaultdict(list)
    for yol, etiket in ornekler:
        gruplar[grup_adi(yol)].append((yol, etiket))

    sinifa_gore = defaultdict(list)                    # grubun çoğunluk etiketine göre
    for ad, liste in gruplar.items():
        cogunluk = Counter(e for _, e in liste).most_common(1)[0][0]
        sinifa_gore[cogunluk].append(ad)

    rng = random.Random(tohum)
    bolunme = {"train": [], "val": [], "test": []}
    for etiket, adlar in sinifa_gore.items():
        adlar.sort()
        rng.shuffle(adlar)
        toplam = sum(len(gruplar[a]) for a in adlar)
        hedef_test, hedef_val = toplam * oranlar[2], toplam * oranlar[1]
        n_test = n_val = 0
        for a in adlar:
            if n_test < hedef_test:
                bolunme["test"] += gruplar[a]; n_test += len(gruplar[a])
            elif n_val < hedef_val:
                bolunme["val"] += gruplar[a]; n_val += len(gruplar[a])
            else:
                bolunme["train"] += gruplar[a]
    return bolunme


class GozVeriSeti(Dataset):
    def __init__(self, ornekler, donusum):
        self.ornekler, self.donusum = ornekler, donusum

    def __len__(self):
        return len(self.ornekler)

    def __getitem__(self, i):
        yol, etiket = self.ornekler[i]
        with Image.open(yol) as im:
            return self.donusum(im.convert("RGB")), etiket


def donusumler(boyut):
    # Dikkat: ton (hue) ve doygunluk değiştirilmez -> mavi göz yeşile dönerse etiket bozulur.
    egitim = transforms.Compose([
        transforms.Resize((boyut, boyut)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=12, translate=(0.06, 0.06), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.25, contrast=0.25),
        transforms.ToTensor(),
        transforms.Normalize(ORT, STD),
    ])
    deger = transforms.Compose([
        transforms.Resize((boyut, boyut)),
        transforms.ToTensor(),
        transforms.Normalize(ORT, STD),
    ])
    return egitim, deger


# ============================================================== Modeller
class KucukCNN(nn.Module):
    """Sıfırdan eğitilen küçük CNN: 4 blok (Conv-BN-ReLU-MaxPool) + Global Average Pooling."""

    def __init__(self, n_sinif):
        super().__init__()

        def blok(g, c):
            return nn.Sequential(nn.Conv2d(g, c, 3, padding=1, bias=False), nn.BatchNorm2d(c),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.ozellik = nn.Sequential(blok(3, 16), blok(16, 32), blok(32, 64), blok(64, 128))
        self.siniflandirici = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                            nn.Dropout(0.3), nn.Linear(128, n_sinif))

    def forward(self, x):
        return self.siniflandirici(self.ozellik(x))


def model_olustur(ad, n_sinif):
    if ad == "sifirdan":
        return KucukCNN(n_sinif), 0.0
    try:
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        print("ImageNet ağırlıkları yüklendi (ilk seferde ~14 MB indirilir).")
    except Exception as e:
        print(f"[uyarı] Önceden eğitilmiş ağırlıklar indirilemedi ({e}).\n"
              "        Model rastgele başlatılıyor; bu durumda transfer learning yapılmış olmaz.")
        m = models.mobilenet_v2(weights=None)
    m.classifier[1] = nn.Linear(m.last_channel, n_sinif)
    return m, 0.2


# ============================================================== Eğitim / değerlendirme
def calistir(model, yukleyici, cihaz, kayip_fn=None, optim=None):
    egitim = optim is not None
    model.train(egitim)
    toplam_kayip, dogru, n = 0.0, 0, 0
    tahminler, gercekler = [], []
    with torch.set_grad_enabled(egitim):
        for x, y in yukleyici:
            x, y = x.to(cihaz), y.to(cihaz)
            cikti = model(x)
            if kayip_fn is not None:
                kayip = kayip_fn(cikti, y)
                if egitim:
                    optim.zero_grad()
                    kayip.backward()
                    optim.step()
                toplam_kayip += kayip.item() * len(y)
            p = cikti.argmax(1)
            dogru += (p == y).sum().item()
            n += len(y)
            tahminler += p.cpu().tolist()
            gercekler += y.cpu().tolist()
    return toplam_kayip / max(n, 1), dogru / max(n, 1), tahminler, gercekler


def egit_ve_degerlendir(ad, bolunme, args, cihaz):
    print(f"\n{'=' * 60}\nModel: {ad}\n{'=' * 60}")
    boyut = args.boyut
    tr_t, ev_t = donusumler(boyut)
    yukle = lambda orn, t, kar: DataLoader(GozVeriSeti(orn, t), batch_size=args.batch, shuffle=kar,
                                           num_workers=0)   # Windows'ta 0 en sorunsuzu
    tr, va, te = yukle(bolunme["train"], tr_t, True), yukle(bolunme["val"], ev_t, False), \
        yukle(bolunme["test"], ev_t, False)

    model, _ = model_olustur(ad, len(SINIFLAR))
    model.to(cihaz)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"Parametre sayısı: {n_param:,}")

    # Sınıf dengesizliğine karşı ağırlıklı kayıp (az örnekli sınıf daha çok ceza alır)
    sayim = Counter(e for _, e in bolunme["train"])
    agirlik = torch.tensor([len(bolunme["train"]) / (len(SINIFLAR) * max(sayim[i], 1))
                            for i in range(len(SINIFLAR))], dtype=torch.float32, device=cihaz)
    kayip_fn = nn.CrossEntropyLoss(weight=agirlik)
    lr = 3e-4 if ad == "mobilenet" else 1e-3
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    zamanlayici = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode="max", factor=0.5, patience=2)

    en_iyi, en_iyi_durum, sabir = -1.0, None, 0
    for ep in range(1, args.epoch + 1):
        t0 = time.time()
        tr_kayip, tr_dog, _, _ = calistir(model, tr, cihaz, kayip_fn, optim)
        va_kayip, va_dog, _, _ = calistir(model, va, cihaz, kayip_fn)
        zamanlayici.step(va_dog)
        print(f"Epoch {ep:2d}/{args.epoch}  eğitim kayıp {tr_kayip:.3f} doğr. {tr_dog:.1%}  |  "
              f"doğrulama kayıp {va_kayip:.3f} doğr. {va_dog:.1%}  ({time.time() - t0:.0f} sn)")
        if va_dog > en_iyi:
            en_iyi, sabir = va_dog, 0
            en_iyi_durum = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            sabir += 1
            if sabir >= args.sabir:
                print(f"Doğrulama {args.sabir} epoch boyunca iyileşmedi, erken durduruluyor.")
                break

    model.load_state_dict(en_iyi_durum)
    _, te_dog, tahmin, gercek = calistir(model, te, cihaz)
    kaydet_sonuclar(ad, model, te_dog, tahmin, gercek, en_iyi, args)
    return te_dog


def kaydet_sonuclar(ad, model, dogruluk, tahmin, gercek, val_dog, args):
    os.makedirs(args.cikti, exist_ok=True)
    k = len(SINIFLAR)
    mat = np.zeros((k, k), int)
    for g, t in zip(gercek, tahmin):
        mat[g, t] += 1

    satirlar = [f"Model: {ad}",
                f"En iyi doğrulama doğruluğu: {val_dog:.1%}",
                f"Test doğruluğu: {dogruluk:.1%}  ({int(np.trace(mat))}/{mat.sum()})", "",
                "Sınıf bazında (recall = doğru bilinen / o sınıftaki toplam, precision = doğru / o sınıf dediği):"]
    for i, s in enumerate(SINIFLAR):
        rec = mat[i, i] / max(mat[i].sum(), 1)
        pre = mat[i, i] / max(mat[:, i].sum(), 1)
        satirlar.append(f"  {s:<11} recall {rec:6.1%}   precision {pre:6.1%}   (n={mat[i].sum()})")
    satirlar += ["", "Karışıklık matrisi (satır = gerçek, sütun = tahmin):",
                 " " * 12 + "".join(s[:10].ljust(11) for s in SINIFLAR)]
    for i, s in enumerate(SINIFLAR):
        satirlar.append(s.ljust(12) + "".join(str(v).ljust(11) for v in mat[i]))
    metin = "\n".join(satirlar)
    print("\n" + metin)
    with open(os.path.join(args.cikti, f"sonuc_{ad}.txt"), "w", encoding="utf-8") as f:
        f.write(metin + "\n")

    torch.save({"model": ad, "state_dict": model.state_dict(), "siniflar": SINIFLAR,
                "boyut": args.boyut, "ort": ORT, "std": STD},
               os.path.join(args.cikti, f"goz_rengi_{ad}.pt"))
    print(f"\nModel kaydedildi: {os.path.join(args.cikti, f'goz_rengi_{ad}.pt')}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(k), SINIFLAR, rotation=45, ha="right")
        ax.set_yticks(range(k), SINIFLAR)
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gerçek")
        ax.set_title(f"{ad} — test doğruluğu {dogruluk:.1%}")
        for i in range(k):
            for j in range(k):
                ax.text(j, i, mat[i, j], ha="center", va="center",
                        color="white" if mat[i, j] > mat.max() / 2 else "black")
        fig.tight_layout()
        yol = os.path.join(args.cikti, f"karisiklik_matrisi_{ad}.png")
        fig.savefig(yol, dpi=150)
        plt.close(fig)
        print(f"Karışıklık matrisi görseli: {yol}")
    except ImportError:
        print("(Görsel için: python -m pip install matplotlib)")


# ============================================================== Ana akış
def main():
    ap = argparse.ArgumentParser(description="Göz rengi sınıflandırıcısı eğit")
    ap.add_argument("--veri", default="veri_seti")
    ap.add_argument("--model", choices=["mobilenet", "sifirdan", "ikisi"], default="mobilenet")
    ap.add_argument("--epoch", type=int, default=15)
    ap.add_argument("--sabir", type=int, default=5, help="erken durdurma sabrı (epoch)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--boyut", type=int, default=128, help="girdi görüntü boyutu (piksel)")
    ap.add_argument("--cikti", default="models")
    ap.add_argument("--tohum", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.tohum); np.random.seed(args.tohum); torch.manual_seed(args.tohum)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Cihaz: {cihaz}" + ("" if cihaz == "cuda" else "  (ekran kartı yok, CPU'da eğitilecek)"))

    ornekler = veriyi_topla(args.veri)
    bolunme = grupla_bol(ornekler, tohum=args.tohum)
    print(f"\nToplam {len(ornekler)} görüntü, {len({grup_adi(y) for y, _ in ornekler})} orijinal fotoğraf.")
    print("bolum".ljust(8) + "".join(s.ljust(12) for s in SINIFLAR) + "toplam")
    for b in ("train", "val", "test"):
        c = Counter(e for _, e in bolunme[b])
        print(b.ljust(8) + "".join(str(c[i]).ljust(12) for i in range(len(SINIFLAR))) + str(len(bolunme[b])))

    os.makedirs(args.cikti, exist_ok=True)
    with open(os.path.join(args.cikti, "bolunme.json"), "w", encoding="utf-8") as f:
        json.dump({b: [[y, SINIFLAR[e]] for y, e in v] for b, v in bolunme.items()}, f, ensure_ascii=False)

    adlar = ["mobilenet", "sifirdan"] if args.model == "ikisi" else [args.model]
    sonuc = {ad: egit_ve_degerlendir(ad, bolunme, args, cihaz) for ad in adlar}
    if len(sonuc) > 1:
        print("\n=== Karşılaştırma (test doğruluğu) ===")
        for ad, d in sonuc.items():
            print(f"  {ad:<10} {d:.1%}")


if __name__ == "__main__":
    main()

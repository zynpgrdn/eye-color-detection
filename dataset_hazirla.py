"""
Roboflow göz rengi setlerini renk klasörlerine ayırır. İki format desteklenir:
  - Multi-Label / Multiclass Classification CSV  (görüntü olduğu gibi kopyalanır)
  - YOLOv8 nesne tespiti (her kutu kırpılıp ayrı bir göz görüntüsü olarak kaydedilir) Birden fazla seti tek veri setinde birleştirir ve aynı
görüntünün tekrarlarını atar.

Kullanım:
    python dataset_hazirla.py "Eye Color.v4i.multiclass.zip"
    python dataset_hazirla.py set1.zip set2.zip set3.zip          # birden fazla seti birleştir
    python dataset_hazirla.py set1.zip --cikti veri_seti           # çıktı klasörünü değiştir
    python dataset_hazirla.py (Get-ChildItem *.zip).Name           # PowerShell: klasördeki tüm zip'ler

Zip dosyasını açmanıza gerek yok, script kendisi okur. Açılmış bir klasör de verebilirsiniz.

Not: Çıktı klasörü her çalıştırmada silinip yeniden oluşturulur.
Dosya adları "<set>__<orijinal fotoğraf>__<hash>" biçimindedir; aynı orijinal fotoğraftan
üretilmiş kopyalar eğitim ve test setlerine ayrı ayrı düşmesin diye bu bilgi saklanır.

Çıktı:
    veri_seti/
        train/kahverengi/ ... train/mavi/ ...
        valid/...
        test/...
"""

import argparse
import csv
import hashlib
import io
import os
import zipfile
from collections import Counter, defaultdict

# Roboflow sınıf adı (küçük harf) -> bizim sınıfımız. None = kullanma.
SINIF_ESLEME = {
    "brown": "kahverengi",
    "amber": "kahverengi",      # amber çok az örnek içerir, kahverengiye katıyoruz
    "hazel": "ela",
    "green": "yesil",
    "blue": "mavi",
    "grey": "gri",
    "gray": "gri",
    "black": "kahverengi",      # "siyah" göz aslında çok koyu kahverengidir
}

GORUNTU_UZANTILARI = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class Kaynak:
    """Zip dosyasını ya da klasörü aynı şekilde okumak için küçük bir sarmalayıcı."""

    def __init__(self, yol):
        self.yol = yol
        self.zip = zipfile.ZipFile(yol) if zipfile.is_zipfile(yol) else None
        if self.zip is None and not os.path.isdir(yol):
            raise SystemExit(f"Bulunamadı ya da zip/klasör değil: {yol}")

    def dosyalar(self):
        if self.zip:
            return [n for n in self.zip.namelist() if not n.endswith("/")]
        out = []
        for kok, _, adlar in os.walk(self.yol):
            for a in adlar:
                out.append(os.path.relpath(os.path.join(kok, a), self.yol).replace("\\", "/"))
        return out

    def oku(self, ad):
        if self.zip:
            return self.zip.read(ad)
        with open(os.path.join(self.yol, ad), "rb") as f:
            return f.read()


def csv_satirlari(veri):
    metin = veri.decode("utf-8-sig")
    okuyucu = csv.reader(io.StringIO(metin))
    baslik = [h.strip() for h in next(okuyucu)]
    for satir in okuyucu:
        if satir:
            yield dict(zip(baslik, [h.strip() for h in satir]))


def kaynak_adi(dosya_yolu):
    """Roboflow dosya adından orijinal fotoğrafın adını çıkar.
    'kisi12_jpg.rf.a1b2c3.jpg' -> 'kisi12_jpg'. Aynı fotoğraftan üretilmiş artırılmış kopyalar
    aynı adı taşır; eğitim/test bölünmesinde birlikte tutulmaları için dosya adına ekliyoruz."""
    ad = os.path.basename(dosya_yolu)
    ad = ad.split(".rf.")[0] if ".rf." in ad else os.path.splitext(ad)[0]
    return "".join(c if c.isalnum() else "_" for c in ad)[:40]


def bolum_adi(yol):
    """'train/images/x.jpg' gibi bir yoldan bölüm adını (train/valid/test) bul."""
    for parca in yol.lower().split("/"):
        if parca in ("train", "valid", "test"):
            return parca
        if parca == "val":
            return "valid"
    return "train"


def yaml_siniflar(metin):
    """data.yaml içindeki 'names' listesini oku (PyYAML gerektirmez)."""
    try:
        import yaml
        names = yaml.safe_load(metin).get("names")
        if isinstance(names, dict):
            return [names[k] for k in sorted(names)]
        return list(names)
    except Exception:
        pass
    import ast, re
    m = re.search(r"^names:\s*(\[.*?\])", metin, re.M | re.S)
    if m:
        return [str(x) for x in ast.literal_eval(m.group(1))]
    m = re.search(r"^names:\s*\n((?:\s+\d+:.*\n?)+)", metin, re.M)
    if m:
        return [ln.split(":", 1)[1].strip().strip("'\"") for ln in m.group(1).splitlines() if ":" in ln]
    raise SystemExit("data.yaml içinde sınıf adları (names) okunamadı.")


def isle_yolo(k, tum, yaml_yolu, cikti, on_ek, gorulen_hashler, sayac, atlanan, tanimsiz):
    import cv2
    import numpy as np

    adlar = yaml_siniflar(k.oku(yaml_yolu).decode("utf-8-sig"))
    print(f"  YOLO formatı, sınıflar: {adlar}")
    tum_kume = set(tum)
    for etiket_yolu in [d for d in tum if d.lower().endswith(".txt") and "/labels/" in "/" + d.lower()]:
        kok = etiket_yolu.rsplit("/labels/", 1) if "/labels/" in etiket_yolu else ["", etiket_yolu[len("labels/"):]]
        govde = os.path.splitext(kok[1])[0]
        goruntu_yolu = None
        for uz in GORUNTU_UZANTILARI + tuple(u.upper() for u in GORUNTU_UZANTILARI):
            aday = (kok[0] + "/" if kok[0] else "") + "images/" + govde + uz
            if aday in tum_kume:
                goruntu_yolu = aday
                break
        if goruntu_yolu is None:
            atlanan["görüntü dosyası yok"] += 1
            continue

        veri = k.oku(goruntu_yolu)
        img = cv2.imdecode(np.frombuffer(veri, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            atlanan["görüntü okunamadı"] += 1
            continue
        H, W = img.shape[:2]
        h_goruntu = hashlib.md5(veri).hexdigest()
        bolum = bolum_adi(etiket_yolu)

        satirlar = [ln.split() for ln in k.oku(etiket_yolu).decode("utf-8", "ignore").splitlines() if ln.strip()]
        for i, parca in enumerate(satirlar):
            try:
                c = int(float(parca[0]))
                xs, ys = [float(v) for v in parca[1::2]], [float(v) for v in parca[2::2]]
            except (ValueError, IndexError):
                atlanan["bozuk etiket satırı"] += 1
                continue
            if len(parca) == 5:                                  # x_merkez y_merkez genişlik yükseklik
                cx, cy, bw, bh = xs[0], ys[0], xs[1], ys[1]
            else:                                                # poligon -> çevreleyen kutu
                cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                bw, bh = max(xs) - min(xs), max(ys) - min(ys)
            ad = adlar[c] if 0 <= c < len(adlar) else str(c)
            sinif = SINIF_ESLEME.get(ad.lower())
            if sinif is None:
                tanimsiz[ad] += 1
                continue
            pay = 0.1                                            # kutunun etrafında %10 pay bırak
            x0 = int(max((cx - bw / 2 * (1 + pay)) * W, 0)); x1 = int(min((cx + bw / 2 * (1 + pay)) * W, W))
            y0 = int(max((cy - bh / 2 * (1 + pay)) * H, 0)); y1 = int(min((cy + bh / 2 * (1 + pay)) * H, H))
            if x1 - x0 < 8 or y1 - y0 < 8:
                atlanan["çok küçük kutu"] += 1
                continue
            anahtar = f"{h_goruntu}_{i}"
            if anahtar in gorulen_hashler:
                atlanan["tekrar eden görüntü"] += 1
                continue
            gorulen_hashler.add(anahtar)
            ok, buf = cv2.imencode(".jpg", img[y0:y1, x0:x1])
            if not ok:
                continue
            hedef_klasor = os.path.join(cikti, bolum, sinif)
            os.makedirs(hedef_klasor, exist_ok=True)
            dosya = f"{on_ek}__{kaynak_adi(goruntu_yolu)}__{h_goruntu[:8]}_{i}.jpg"
            with open(os.path.join(hedef_klasor, dosya), "wb") as f:
                f.write(buf.tobytes())
            sayac[bolum][sinif] += 1


def isle(kaynak_yolu, cikti, gorulen_hashler, sayac, atlanan):
    k = Kaynak(kaynak_yolu)
    tum = k.dosyalar()
    on_ek = os.path.splitext(os.path.basename(kaynak_yolu.rstrip("/\\")))[0]
    on_ek = "".join(c if c.isalnum() else "_" for c in on_ek)[:30]
    tanimsiz = Counter()

    csvler = [d for d in tum if d.lower().endswith(".csv")]
    yamllar = [d for d in tum if os.path.basename(d).lower() in ("data.yaml", "data.yml")]
    if not csvler and yamllar:
        isle_yolo(k, tum, yamllar[0], cikti, on_ek, gorulen_hashler, sayac, atlanan, tanimsiz)
        if tanimsiz:
            print(f"[uyarı] {kaynak_yolu}: tanımadığım sınıflar atlandı: {dict(tanimsiz)}. "
                  "Kullanmak isterseniz SINIF_ESLEME'ye ekleyin.")
        return
    if not csvler:
        raise SystemExit(f"{kaynak_yolu} içinde ne CSV ne de data.yaml bulundu. Roboflow'dan "
                         "'Multi-Label Classification CSV' ya da 'YOLOv8' formatında indirin.")

    for csv_yolu in csvler:
        klasor = os.path.dirname(csv_yolu)                       # ör. "train"
        bolum = (klasor.split("/")[-1] or "train").lower()
        if bolum not in ("train", "valid", "test"):
            bolum = "train"

        for satir in csv_satirlari(k.oku(csv_yolu)):
            dosya_adi = satir.get("filename")
            if not dosya_adi:
                continue
            # one-hot sütunlardan 1 olanları bul
            etiketler = [s for s, v in satir.items() if s != "filename" and v in ("1", "1.0")]
            bizim = {SINIF_ESLEME.get(e.lower()) for e in etiketler}
            for e in etiketler:
                if e.lower() not in SINIF_ESLEME:
                    tanimsiz[e] += 1
            bizim.discard(None)
            if len(bizim) != 1:                                  # etiketsiz ya da çelişkili
                atlanan["etiket yok / birden fazla"] += 1
                continue
            sinif = bizim.pop()

            goruntu_yolu = f"{klasor}/{dosya_adi}" if klasor else dosya_adi
            if goruntu_yolu not in tum:
                atlanan["görüntü dosyası yok"] += 1
                continue
            veri = k.oku(goruntu_yolu)
            h = hashlib.md5(veri).hexdigest()
            if h in gorulen_hashler:                             # aynı görüntü başka sette de var
                atlanan["tekrar eden görüntü"] += 1
                continue
            gorulen_hashler.add(h)

            hedef_klasor = os.path.join(cikti, bolum, sinif)
            os.makedirs(hedef_klasor, exist_ok=True)
            uzanti = os.path.splitext(dosya_adi)[1].lower() or ".jpg"
            dosya = f"{on_ek}__{kaynak_adi(dosya_adi)}__{h[:8]}{uzanti}"
            with open(os.path.join(hedef_klasor, dosya), "wb") as f:
                f.write(veri)
            sayac[bolum][sinif] += 1

    if tanimsiz:
        print(f"[uyarı] {kaynak_yolu}: tanımadığım sınıflar atlandı: {dict(tanimsiz)}. "
              "Kullanmak isterseniz SINIF_ESLEME'ye ekleyin.")


def main():
    ap = argparse.ArgumentParser(description="Roboflow CSV göz rengi setlerini klasörlere ayır")
    ap.add_argument("kaynaklar", nargs="+", help="zip dosyaları ya da açılmış klasörler")
    ap.add_argument("--cikti", default="veri_seti", help="çıktı klasörü (varsayılan: veri_seti)")
    args = ap.parse_args()

    if os.path.isdir(args.cikti):                 # eski çıktı ile karışmasın diye baştan oluştur
        import shutil
        shutil.rmtree(args.cikti)
        print(f"Eski '{args.cikti}' klasörü silindi, yeniden oluşturuluyor.")
    gorulen, sayac, atlanan = set(), defaultdict(Counter), Counter()
    for k in args.kaynaklar:
        print(f"İşleniyor: {k}")
        isle(k, args.cikti, gorulen, sayac, atlanan)

    siniflar = ["kahverengi", "ela", "yesil", "mavi", "gri"]
    print(f"\nÇıktı klasörü: {os.path.abspath(args.cikti)}\n")
    print("bolum".ljust(8) + "".join(s.ljust(12) for s in siniflar) + "toplam")
    genel = Counter()
    for bolum in ("train", "valid", "test"):
        if bolum in sayac:
            c = sayac[bolum]
            genel.update(c)
            print(bolum.ljust(8) + "".join(str(c[s]).ljust(12) for s in siniflar) + str(sum(c.values())))
    print("TOPLAM".ljust(8) + "".join(str(genel[s]).ljust(12) for s in siniflar) + str(sum(genel.values())))
    if atlanan:
        print("\nAtlananlar: " + ", ".join(f"{k}: {v}" for k, v in atlanan.items()))


if __name__ == "__main__":
    main()

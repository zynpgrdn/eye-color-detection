"""
UBIRIS.v1 göz fotoğraflarını renklerine göre etiketleme aracı.

Her göz için ekrana o gözün birkaç fotoğrafı gelir, siz klavyeden rengi seçersiniz.
Seçtiğiniz etiket o gözün TÜM fotoğraflarına (iki oturum dahil) uygulanır.

Tuşlar:
    1 = kahverengi   2 = ela   3 = yeşil   4 = mavi   5 = gri
    0 = emin değilim (bu göz veri setine katılmaz)
    B = geri al (bir önceki göze dön)
    Q veya ESC = çık (etiketler kaydedilir, sonra kaldığınız yerden devam edersiniz)

Kullanım:
    python etiketle.py                                 # etiketlemeye başla / devam et
    python etiketle.py --disa-aktar                    # etiketli fotoğrafları klasörlere kopyala
    python etiketle.py --disa-aktar --cikti ubiris_test

Etiketler 'ubiris_etiketler.csv' dosyasına kaydedilir (her göz bir satır).
Dışa aktarılan dosya adları 'ubiris__goz<no>__...' biçimindedir; egit.py aynı gözün
fotoğraflarını hep aynı gruba (eğitim ya da test) koyar.
"""

import argparse
import csv
import os
import re
import shutil
from collections import Counter, defaultdict

import cv2
import numpy as np

KOK_VARSAYILAN = os.path.join("ubiris1", "UBIRIS_800_600")
ETIKET_DOSYASI = "ubiris_etiketler.csv"
TUSLAR = {ord("1"): "kahverengi", ord("2"): "ela", ord("3"): "yesil",
          ord("4"): "mavi", ord("5"): "gri", ord("0"): "emin_degil"}
SINIFLAR = ["kahverengi", "ela", "yesil", "mavi", "gri"]
DESEN = re.compile(r"^Img_(\d+)_(\d+)_(\d+)\.(jpe?g|png|bmp)$", re.I)


def imread_unicode(yol):
    veri = np.fromfile(yol, dtype=np.uint8)
    return cv2.imdecode(veri, cv2.IMREAD_COLOR) if veri.size else None


def gozleri_bul(kok):
    """{göz no: [(oturum, foto no, yol), ...]} döndürür."""
    gozler = defaultdict(list)
    for klasor, _, dosyalar in os.walk(kok):
        for ad in dosyalar:
            m = DESEN.match(ad)
            if m:
                gozler[int(m.group(1))].append((int(m.group(2)), int(m.group(3)), os.path.join(klasor, ad)))
    for liste in gozler.values():
        liste.sort()
    if not gozler:
        raise SystemExit(f"'{kok}' içinde Img_<göz>_<oturum>_<no>.jpg biçiminde fotoğraf bulunamadı.\n"
                         "Klasör yolunu --kok ile verin, ör: python etiketle.py --kok ubiris1\\UBIRIS_800_600")
    return dict(sorted(gozler.items()))


def etiketleri_oku():
    if not os.path.exists(ETIKET_DOSYASI):
        return {}
    with open(ETIKET_DOSYASI, encoding="utf-8") as f:
        return {int(r["goz"]): r["etiket"] for r in csv.DictReader(f)}


def etiketleri_yaz(etiketler):
    gecici = ETIKET_DOSYASI + ".tmp"
    with open(gecici, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["goz", "etiket"])
        for goz in sorted(etiketler):
            w.writerow([goz, etiketler[goz]])
    os.replace(gecici, ETIKET_DOSYASI)      # yarım kalmış dosya oluşmasın


def pano(fotolar, goz, sira, toplam, sayim, onceki):
    """Bir gözün en fazla 3 fotoğrafını yan yana, altında yardım yazısıyla gösterir."""
    # farklı oturumlardan seçmeye çalış: her oturumun ilk fotoğrafı, sonra diğerleri
    secilen, gorulen = [], set()
    for ot, no, yol in fotolar:
        if ot not in gorulen:
            secilen.append(yol); gorulen.add(ot)
    for _, _, yol in fotolar:
        if len(secilen) >= 3:
            break
        if yol not in secilen:
            secilen.append(yol)
    kareler = []
    for yol in secilen[:3]:
        im = imread_unicode(yol)
        if im is not None:
            kareler.append(cv2.resize(im, (480, 360)))
    if not kareler:
        kareler = [np.zeros((360, 480, 3), np.uint8)]
    ust = np.hstack(kareler)
    W = ust.shape[1]
    alt = np.full((110, W, 3), 30, np.uint8)
    yazi = [
        f"Goz {goz}   ({sira}/{toplam})   {len(fotolar)} fotograf",
        "1 kahverengi   2 ela   3 yesil   4 mavi   5 gri   0 emin degilim   B geri   Q cikis",
        "Simdiye kadar: " + "  ".join(f"{s}:{sayim.get(s, 0)}" for s in SINIFLAR + ["emin_degil"]),
    ]
    if onceki:
        yazi.append(f"Onceki goz: {onceki}")
    for i, t in enumerate(yazi):
        cv2.putText(alt, t, (10, 24 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    return np.vstack([ust, alt])


def etiketle(kok):
    gozler = gozleri_bul(kok)
    etiketler = etiketleri_oku()
    sira = [g for g in gozler if g not in etiketler]
    print(f"{len(gozler)} göz bulundu, {len(etiketler)} tanesi zaten etiketli, {len(sira)} kaldı.")
    if not sira:
        print("Hepsi etiketli. Dışa aktarmak için: python etiketle.py --disa-aktar")
        return

    pencere = "UBIRIS etiketleme"
    cv2.namedWindow(pencere, cv2.WINDOW_NORMAL)
    gecmis = []                             # geri almak için
    i = 0
    while i < len(sira):
        goz = sira[i]
        onceki = f"{gecmis[-1]} -> {etiketler.get(gecmis[-1], '-')}" if gecmis else ""
        cv2.imshow(pencere, pano(gozler[goz], goz, len(etiketler) + 1, len(gozler),
                                 Counter(etiketler.values()), onceki))
        tus = cv2.waitKey(0) & 0xFF
        if tus in (ord("q"), ord("Q"), 27):
            break
        if tus in (ord("b"), ord("B"), 8):
            if gecmis:
                son = gecmis.pop()
                etiketler.pop(son, None)
                etiketleri_yaz(etiketler)
                if son in sira[:i]:
                    i = sira.index(son)
                else:
                    sira.insert(i, son)
            continue
        if tus in TUSLAR:
            etiketler[goz] = TUSLAR[tus]
            etiketleri_yaz(etiketler)       # her seçimden sonra kaydet: elektrik gitse bile kaybolmaz
            gecmis.append(goz)
            i += 1
    cv2.destroyAllWindows()
    print(f"\nKaydedildi: {ETIKET_DOSYASI}  ({len(etiketler)}/{len(gozler)} göz etiketli)")
    print(dict(Counter(etiketler.values())))


def disa_aktar(kok, cikti):
    gozler = gozleri_bul(kok)
    etiketler = etiketleri_oku()
    if not etiketler:
        raise SystemExit("Henüz etiket yok. Önce: python etiketle.py")
    if os.path.isdir(cikti):
        shutil.rmtree(cikti)
    sayim_goz, sayim_foto = Counter(), Counter()
    for goz, etiket in etiketler.items():
        if etiket not in SINIFLAR or goz not in gozler:
            continue
        # egit.py veri_seti/<bölüm>/<sınıf>/ yapısını okur; bölüm adı olarak 'ubiris' kullanıyoruz
        hedef = os.path.join(cikti, "ubiris", etiket)
        os.makedirs(hedef, exist_ok=True)
        for ot, no, yol in gozler[goz]:
            shutil.copy(yol, os.path.join(hedef, f"ubiris__goz{goz}__o{ot}_{no}.jpg"))
            sayim_foto[etiket] += 1
        sayim_goz[etiket] += 1
    print(f"Çıktı: {os.path.abspath(cikti)}\n")
    print("renk".ljust(12) + "göz".ljust(8) + "fotoğraf")
    for s in SINIFLAR:
        print(s.ljust(12) + str(sayim_goz[s]).ljust(8) + str(sayim_foto[s]))
    atlanan = sum(1 for e in etiketler.values() if e == "emin_degil")
    print(f"\nEmin değilim denen {atlanan} göz dışarıda bırakıldı.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="UBIRIS.v1 göz rengi etiketleme")
    ap.add_argument("--kok", default=KOK_VARSAYILAN, help="UBIRIS fotoğraflarının olduğu klasör")
    ap.add_argument("--disa-aktar", action="store_true", help="etiketli fotoğrafları renk klasörlerine kopyala")
    ap.add_argument("--cikti", default="ubiris_etiketli", help="dışa aktarma klasörü")
    args = ap.parse_args()
    if args.disa_aktar:
        disa_aktar(args.kok, args.cikti)
    else:
        etiketle(args.kok)

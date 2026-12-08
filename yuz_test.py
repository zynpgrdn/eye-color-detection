"""Uygulamanın uçtan uca testi: yüz fotoğrafı -> MediaPipe -> HSV ve CNN rengi.

Klasör yapısı (göz rengini bildiğiniz kişilerin yüz fotoğrafları):
    yuz_test/
        kahverengi/  zeynep1.jpg  ...
        ela/
        yesil/
        mavi/
        gri/

Çalıştırma:
    python yuz_test.py
    python yuz_test.py --klasor yuz_test --backend auto

Çıktı:
    - ekrana: yüz bulunma oranı, HSV ve CNN doğruluğu, renk renk sonuç, karışıklık matrisi
    - yuz_test_sonuclari.csv  (her fotoğraf için satır)
    - yuz_test_cizimler/      (gözlerin ve kararların çizildiği görüntüler)
"""
import argparse
import csv
import os
import unicodedata

import cv2
import numpy as np

import cnn_renk
from detector import EyeDetector
from pipeline import analyze_image
from preprocess import resize_max

SINIFLAR = ["kahverengi", "ela", "yesil", "mavi", "gri"]
UZANTILAR = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def sade(t):
    t = str(t).lower().replace("ı", "i")
    return "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))


def eslestir(etiket):
    """Uygulamanın verdiği etiketi 5 sınıftan birine çevirir."""
    e = sade(etiket)
    if "kahve" in e or "amber" in e or "kehribar" in e or "siyah" in e:
        return "kahverengi"
    for s in SINIFLAR[1:]:
        if e.startswith(s) or f" {s}" in e:
            return s
    return "belirsiz"


def oku(yol):
    # Türkçe karakterli yollarda cv2.imread çalışmadığı için
    return cv2.imdecode(np.fromfile(yol, dtype=np.uint8), cv2.IMREAD_COLOR)


def fotograflar(kok):
    out = []
    for s in SINIFLAR:
        d = os.path.join(kok, s)
        if os.path.isdir(d):
            out += [(os.path.join(d, a), s) for a in sorted(os.listdir(d)) if a.lower().endswith(UZANTILAR)]
    return out


def matris_yaz(baslik, satirlar, sutun):
    print(f"\n{baslik}: karışıklık matrisi (satır = gerçek, sütun = tahmin)")
    kolonlar = SINIFLAR + ["belirsiz"]
    print(" " * 12 + "".join(f"{k[:9]:>10}" for k in kolonlar))
    for g in SINIFLAR:
        print(f"{g:<12}" + "".join(f"{sum(1 for r in satirlar if r['gercek'] == g and r[sutun] == k):>10}"
                                    for k in kolonlar))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--klasor", default="yuz_test")
    ap.add_argument("--backend", default="auto", help="auto | mediapipe | opencv")
    ap.add_argument("--wb", default="sklera", help="beyaz dengesi: sklera | gray-world | yok")
    a = ap.parse_args()

    liste = fotograflar(a.klasor)
    if not liste:
        raise SystemExit(f"'{a.klasor}' içinde fotoğraf yok. Yapı: {a.klasor}/<renk>/foto.jpg "
                         f"(renkler: {', '.join(SINIFLAR)})")
    cnn_var = cnn_renk.modeller_hazir()
    if not cnn_var:
        print("Uyarı: CNN modelleri bulunamadı, sadece HSV test edilecek.")

    detector = EyeDetector(a.backend)
    os.makedirs("yuz_test_cizimler", exist_ok=True)
    satirlar = []
    for i, (yol, gercek) in enumerate(liste, 1):
        img = oku(yol)
        if img is None:
            print(f"okunamadı: {yol}")
            continue
        res = analyze_image(img, detector, white_balance=a.wb)
        goz_sayisi = len(res["eyes"])
        hsv = eslestir(res["overall"]["label"]) if goz_sayisi else "belirsiz"
        cnn = "belirsiz"
        if cnn_var and goz_sayisi:
            kucuk = resize_max(img)  # analyze_image göz koordinatlarını küçültülmüş görüntüye göre verir
            co = cnn_renk.gozleri_birlestir([cnn_renk.tahmin(kucuk, e) for e in res["eyes"]])
            cnn = eslestir(co["label"])
        satirlar.append({"dosya": yol, "gercek": gercek, "goz_sayisi": goz_sayisi, "hsv": hsv, "cnn": cnn})
        ad = f"{gercek}__{os.path.splitext(os.path.basename(yol))[0]}.jpg"
        ciz = res["annotated"].copy()
        cv2.putText(ciz, f"gercek: {gercek}  HSV: {hsv}  CNN: {cnn}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imencode(".jpg", ciz)[1].tofile(os.path.join("yuz_test_cizimler", ad))
        print(f"[{i}/{len(liste)}] {os.path.basename(yol)}: gerçek {gercek} | göz {goz_sayisi} | "
              f"HSV {hsv} | CNN {cnn}")

    with open("yuz_test_sonuclari.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["dosya", "gercek", "goz_sayisi", "hsv", "cnn"])
        w.writeheader()
        w.writerows(satirlar)

    n = len(satirlar)
    yuz = sum(1 for r in satirlar if r["goz_sayisi"] > 0)
    print(f"\n{n} fotoğraf · göz bulunan: {yuz}/{n}")
    yontemler = ["hsv"] + (["cnn"] if cnn_var else [])
    for y in yontemler:
        dogru = sum(1 for r in satirlar if r[y] == r["gercek"])
        recall = []
        parca = []
        for s in SINIFLAR:
            ss = [r for r in satirlar if r["gercek"] == s]
            if ss:
                d = sum(1 for r in ss if r[y] == s)
                recall.append(d / len(ss))
                parca.append(f"{s} {d}/{len(ss)}")
        dengeli = 100 * sum(recall) / len(recall) if recall else 0
        print(f"{y.upper():<4} doğruluk {dogru}/{n} = %{100 * dogru / n:.1f} · dengeli %{dengeli:.1f}")
        print("     " + "  ".join(parca))
    for y in yontemler:
        matris_yaz(y.upper(), satirlar, y)
    print("\nAyrıntı: yuz_test_sonuclari.csv · çizimler: yuz_test_cizimler/")
    print("Not: az fotoğrafla yüzdeler çok oynaktır; sonucu 'küçük ölçekli deneme' diye sunun.")


if __name__ == "__main__":
    main()

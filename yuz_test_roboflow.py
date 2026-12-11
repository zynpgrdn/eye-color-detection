"""Uygulamayı (yüz -> MediaPipe -> HSV ve CNN) yeni fotoğraf çekmeden test eder.

Fikir: Roboflow'un YOLO setindeki görüntülerin bir kısmı yüz fotoğrafı; gözlerin etrafına renk
etiketli kutu çizilmiş. Eğitimde bu kutuları kırpıp kullandık. Test setine düşen orijinal
fotoğrafları modeller hiç görmedi (bölme orijinal fotoğrafa göre yapıldı). Bu script o test
fotoğraflarının KIRPILMAMIŞ hallerini uygulamanın akışına verir: gözü MediaPipe kendisi bulur.

Hilesizlik:
- Sadece bolunme.json'da test grubunda olan fotoğraflar kullanılır (eğitim ve doğrulamada hiçbiri yok).
- Her orijinal fotoğraftan tek görüntü alınır (Roboflow'un artırılmış kopyaları sayılmaz).
- "Yüz fotoğrafı" ölçütü sonuçlara bakmadan sabittir: en büyük göz kutusu görüntü genişliğinin
  %25'inden küçükse (göz yakın plan değil, yüz görünüyor). Sonuçlar hem tüm fotoğraflar hem bu
  alt küme için yazılır.
- Fotoğrafta farklı renkli göz kutuları varsa (etiket tutarsız) fotoğraf atlanır.

Çalıştırma (proje klasöründe):
    python yuz_test_roboflow.py eye_color.v1i.yolov8.zip
    python yuz_test_roboflow.py C:\\Users\\sudek\\Downloads\\eye_color.v1i.yolov8.zip
"""
import argparse
import csv
import json
import os
from collections import Counter

import cv2
import numpy as np

import cnn_renk
import goz_bul
from dataset_hazirla import GORUNTU_UZANTILARI, SINIF_ESLEME, Kaynak, kaynak_adi, yaml_siniflar
from detector import EyeDetector
from egit import grup_adi
from pipeline import analyze_image
from preprocess import resize_max
from yuz_test import SINIFLAR, eslestir, matris_yaz


def test_gruplari(bolum="test"):
    """Her iki modelin bölmesinde de istenen bölümde (test ya da val) olan, başka hiçbir bölümde
    olmayan gruplar. val: düzeltmeleri denemek için; test: en sonda bir kez ölçmek için."""
    yollar = [y for y in ("models_224/bolunme.json", "models/bolunme.json") if os.path.exists(y)]
    if not yollar:
        raise SystemExit("bolunme.json bulunamadı (models_224/ veya models/). Önce egit.py çalışmış olmalı.")
    test, egitim = None, set()
    for y in yollar:
        with open(y, encoding="utf-8") as f:
            b = json.load(f)
        t = {grup_adi(p) for p, _ in b[bolum]}
        test = t if test is None else test & t
        for diger in ("train", "val", "test"):
            if diger != bolum:
                egitim |= {grup_adi(p) for p, _ in b.get(diger, [])}
    print(f"Bölme dosyaları: {', '.join(yollar)}")
    return test - egitim


def yolo_ornekleri(kaynak_yolu, gruplar):
    k = Kaynak(kaynak_yolu)
    tum = k.dosyalar()
    yamllar = [d for d in tum if os.path.basename(d).lower() in ("data.yaml", "data.yml")]
    if not yamllar:
        raise SystemExit(f"{kaynak_yolu} içinde data.yaml yok; bu bir YOLO zip'i değil.")
    adlar = yaml_siniflar(k.oku(yamllar[0]).decode("utf-8-sig"))
    tum_kume = set(tum)
    secilen, atlanan = {}, Counter()
    for etiket_yolu in sorted(d for d in tum if d.lower().endswith(".txt") and "/labels/" in "/" + d.lower()):
        kok = etiket_yolu.rsplit("/labels/", 1) if "/labels/" in etiket_yolu else ["", etiket_yolu[len("labels/"):]]
        govde = os.path.splitext(kok[1])[0]
        goruntu = next(((kok[0] + "/" if kok[0] else "") + "images/" + govde + uz
                        for uz in GORUNTU_UZANTILARI + tuple(u.upper() for u in GORUNTU_UZANTILARI)
                        if (kok[0] + "/" if kok[0] else "") + "images/" + govde + uz in tum_kume), None)
        if goruntu is None:
            continue
        grup = kaynak_adi(goruntu)
        if grup not in gruplar:
            continue
        if grup in secilen:
            atlanan["aynı fotoğrafın kopyası"] += 1
            continue
        renkler, en_genis = set(), 0.0
        for ln in k.oku(etiket_yolu).decode("utf-8", "ignore").splitlines():
            p = ln.split()
            if len(p) < 5:
                continue
            ad = adlar[int(float(p[0]))] if 0 <= int(float(p[0])) < len(adlar) else p[0]
            s = SINIF_ESLEME.get(str(ad).lower())
            if s:
                renkler.add(s)
                xs = [float(v) for v in p[1::2]]
                en_genis = max(en_genis, xs[1] if len(p) == 5 else max(xs) - min(xs))
        if len(renkler) != 1:
            atlanan["etiketsiz ya da farklı renkli gözler"] += 1
            continue
        secilen[grup] = (k, goruntu, renkler.pop(), en_genis)
    return list(secilen.values()), atlanan


def ozet(baslik, satirlar, yontemler):
    n = len(satirlar)
    if not n:
        print(f"\n{baslik}: fotoğraf yok")
        return
    bulunan = sum(1 for r in satirlar if r["goz_sayisi"] > 0)
    print(f"\n=== {baslik}: {n} fotoğraf · göz bulunan {bulunan}/{n} ===")
    dagilim = Counter(r["gercek"] for r in satirlar)
    print("    " + ", ".join(f"{s} {dagilim[s]}" for s in SINIFLAR))
    for y in yontemler:
        dogru = sum(1 for r in satirlar if r[y] == r["gercek"])
        recall, parca = [], []
        for s in SINIFLAR:
            ss = [r for r in satirlar if r["gercek"] == s]
            if ss:
                d = sum(1 for r in ss if r[y] == s)
                recall.append(d / len(ss))
                parca.append(f"{s} {d}/{len(ss)}")
        print(f"{y.upper():<4} doğruluk {dogru}/{n} = %{100 * dogru / n:.1f} · dengeli %{100 * sum(recall) / len(recall):.1f}")
        print("     " + "  ".join(parca))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kaynaklar", nargs="+", help="Roboflow YOLOv8 zip'i (veya açılmış klasörü)")
    ap.add_argument("--backend", default="auto", help="auto | mediapipe | opencv")
    ap.add_argument("--wb", default="sklera")
    ap.add_argument("--max-goz-orani", type=float, default=0.25,
                    help="yüz fotoğrafı sayılması için en büyük göz kutusunun en fazla görüntü genişliğine oranı")
    ap.add_argument("--bolum", default="test", choices=["val", "test"],
                    help="val: düzeltmeyi denemek için doğrulama fotoğrafları; test: son ölçüm")
    ap.add_argument("--yedek", action="store_true",
                    help="göz bulunamazsa büyütme+boşluk ve OpenCV yedeğiyle yeniden dene (goz_bul.py)")
    ap.add_argument("--kirp", type=float, default=0.0,
                    help="CNN kırpması: 0 = göz kutusu (varsayılan), >0 = kenarı kirp × iris yarıçapı olan kare")
    a = ap.parse_args()

    gruplar = test_gruplari(a.bolum)
    ek = f"_{a.bolum}" + ("_yedekli" if a.yedek else "") + (f"_kirp{a.kirp:g}" if a.kirp else "")
    print(f"Bölüm: {a.bolum} · yeniden deneme: {'açık' if a.yedek else 'kapalı'}")
    ornekler, atlanan = [], Counter()
    for kaynak in a.kaynaklar:
        o, at = yolo_ornekleri(kaynak, gruplar)
        ornekler += o
        atlanan.update(at)
    print(f"{a.bolum} grubundan {len(ornekler)} orijinal fotoğraf bulundu."
          + (" Atlananlar: " + ", ".join(f"{k} {v}" for k, v in atlanan.items()) if atlanan else ""))
    if not ornekler:
        raise SystemExit("Hiç test fotoğrafı eşleşmedi. Zip, eğitimde kullandığınız YOLO zip'i mi?")

    cnn_var = cnn_renk.modeller_hazir()
    yontemler = ["hsv"] + (["cnn"] if cnn_var else [])
    detector = EyeDetector(a.backend)
    cizim_klasoru = f"yuz_test_roboflow_cizimler{ek}"
    os.makedirs(cizim_klasoru, exist_ok=True)
    denemeler = Counter()
    satirlar = []
    for i, (k, goruntu, gercek, oran) in enumerate(ornekler, 1):
        img = cv2.imdecode(np.frombuffer(k.oku(goruntu), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        if a.yedek:
            res, img, deneme = goz_bul.analiz_et(img, detector, white_balance=a.wb)
        else:
            res = analyze_image(img, detector, white_balance=a.wb)
            deneme = "orijinal" if res["eyes"] else "bulunamadı"
        goz = len(res["eyes"])
        hsv = eslestir(res["overall"]["label"]) if goz else "belirsiz"
        cnn = "belirsiz"
        if cnn_var and goz:
            kucuk = resize_max(img)
            cnn = eslestir(cnn_renk.gozleri_birlestir([cnn_renk.tahmin(kucuk, e, a.kirp) for e in res["eyes"]])["label"])
        yuz = oran <= a.max_goz_orani
        satirlar.append({"dosya": goruntu, "gercek": gercek, "goz_kutusu_orani": round(oran, 3),
                         "yuz_fotografi": yuz, "goz_sayisi": goz, "deneme": deneme, "hsv": hsv, "cnn": cnn})
        if yuz:
            denemeler[deneme] += 1
            ciz = res["annotated"].copy()
            cv2.putText(ciz, f"gercek: {gercek}  HSV: {hsv}  CNN: {cnn}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imencode(".jpg", ciz)[1].tofile(
                os.path.join(cizim_klasoru, f"{deneme.split()[0].replace('+', '_')}__{gercek}__{kaynak_adi(goruntu)}.jpg"))
        if i % 10 == 0 or i == len(ornekler):
            print(f"  işlendi {i}/{len(ornekler)}")

    with open(f"yuz_test_roboflow_sonuclari{ek}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)

    ozet("TÜM test fotoğrafları (yakın plan göz fotoğrafları dahil)", satirlar, yontemler)
    yuzler = [r for r in satirlar if r["yuz_fotografi"]]
    ozet(f"YÜZ fotoğrafları (göz kutusu ≤ görüntünün %{a.max_goz_orani * 100:.0f}'i)", yuzler, yontemler)
    print("    gözün bulunduğu deneme (yüz fotoğrafları): " + ", ".join(f"{k} {v}" for k, v in denemeler.items()))
    for y in yontemler:
        matris_yaz(f"YÜZ fotoğrafları · {y.upper()}", yuzler, y)
    print(f"\nAyrıntı: yuz_test_roboflow_sonuclari{ek}.csv · yüz fotoğraflarının çizimleri: {cizim_klasoru}/")


if __name__ == "__main__":
    main()
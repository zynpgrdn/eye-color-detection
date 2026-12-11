"""Yüzden Göz Rengi Tespiti — Streamlit arayüzü.

Çalıştırma:  streamlit run app.py
"""
import os

import cv2
import numpy as np
import streamlit as st

import cnn_renk
import goz_bul
from detector import EyeDetector, mediapipe_available
from pipeline import WB_MODES, analyze_image
from preprocess import resize_max

YONTEM_HSV, YONTEM_CNN, YONTEM_IKISI = "HSV kuralları", "CNN (eğitilmiş model)", "İkisi yan yana"

st.set_page_config(page_title="Göz Rengi Tespiti", page_icon="👁️", layout="wide")


@st.cache_resource
def get_detector(backend: str) -> EyeDetector:
    return EyeDetector(backend)


def to_rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def swatch(bgr, size=40):
    return np.full((size, size * 2, 3), bgr[::-1], np.uint8)  # BGR -> RGB


def cnn_ekle(img_bgr, res: dict, yontem: str) -> dict:
    """HSV sonucuna CNN tahminini ekler. analyze_image görüntüyü resize_max ile küçülttüğü için
    göz koordinatları küçültülmüş görüntüye göredir; aynı küçültmeyi burada da yapıyoruz."""
    if yontem == YONTEM_HSV or not cnn_renk.modeller_hazir():
        return res
    img = resize_max(img_bgr)
    sonuclar = []
    for e in res["eyes"]:
        e["cnn"] = cnn_renk.tahmin(img, e, CNN_KAT)
        sonuclar.append(e["cnn"])
        bx, by, bw, bh = e["box"]
        cv2.putText(res["annotated"], "CNN: " + _ascii(e["cnn"]["label"]), (bx, by + bh + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    res["cnn_overall"] = cnn_renk.gozleri_birlestir(sonuclar)
    return res


def _ascii(t: str) -> str:
    return t.translate(str.maketrans("çÇğĞıİöÖşŞüÜ", "cCgGiIoOsSuU"))


def show_result(res: dict, debug: bool, yontem: str = YONTEM_HSV):
    hsv_goster = yontem != YONTEM_CNN or "cnn_overall" not in res
    cnn_goster = "cnn_overall" in res
    left, right = st.columns([3, 2])
    with left:
        st.image(to_rgb(res["annotated"]), width="stretch")
        if cnn_goster:
            st.caption("Görüntüde yeşil yazılar HSV, açık mavi yazılar CNN sonucudur.")
    with right:
        ov = res["overall"]
        if hsv_goster and cnn_goster:
            m1, m2 = st.columns(2)
            m1.metric("HSV kuralları", ov["label"], f"güven %{ov['confidence'] * 100:.0f}", delta_color="off")
            co = res["cnn_overall"]
            m2.metric("CNN modeli", co["label"], f"güven %{co['confidence'] * 100:.0f}", delta_color="off")
        elif cnn_goster:
            co = res["cnn_overall"]
            st.metric("Göz rengi (CNN)", co["label"], f"güven %{co['confidence'] * 100:.0f}", delta_color="off")
        else:
            st.metric("Göz rengi", ov["label"], f"güven %{ov['confidence'] * 100:.0f}", delta_color="off")
        if ov["heterochromia"] and hsv_goster:
            st.info("İki göz farklı renkte görünüyor (heterokromi olabilir).")
        if not res["eyes"]:
            st.warning("Göz bulunamadı. Yüzün önden, aydınlık ve net olduğu bir görüntü deneyin.")

        for e in res["eyes"]:
            c = e["color"]
            if hsv_goster:
                st.markdown(f"**{e['side'].capitalize()} göz (HSV):** {c['label']}  "
                            f"(güven %{c['confidence'] * 100:.0f}, yöntem: `{e['method']}`)")
                st.image(swatch(c["dominant_bgr"]), caption="Baskın renk")
                for w in c.get("warnings", []):
                    st.caption(f"⚠️ {w}")
            if "cnn" in e:
                k = e["cnn"]
                st.markdown(f"**{e['side'].capitalize()} göz (CNN):** {k['label']}  "
                            f"(güven %{k['confidence'] * 100:.0f})")

        wb = res["white_balance"]
        st.caption(f"Arka uç: `{res['backend']}` · Beyaz dengesi: `{wb['mode']}`"
                   + (f" (kazanç BGR {wb['gain_bgr']})" if wb.get("gain_bgr") else "")
                   + ("" if wb.get("applied") or wb["mode"] == "yok" else " — uygulanamadı"))

    if debug and res["eyes"]:
        st.subheader("Ara adımlar")
        for e in res["eyes"]:
            st.markdown(f"**{e['side'].capitalize()} göz** — merkez {e['center']}, yarıçap {e['radius']} px, "
                        f"maskede kalan oran {e['color']['kept_ratio']:.2f}, piksel sayısı {e['color']['n_pixels']}")
            cols = st.columns(len(e["debug"]))
            for col, (name, im) in zip(cols, e["debug"].items()):
                col.image(to_rgb(im), caption=name)
            ratios = e["color"]["ratios"]
            if ratios:
                st.bar_chart({k: v for k, v in ratios.items()}, horizontal=True, height=200)
            if "cnn" in e and e["cnn"]["crop"] is not None:
                c1, c2 = st.columns([1, 2])
                c1.image(to_rgb(e["cnn"]["crop"]), caption="CNN'e verilen görüntü")
                c2.bar_chart(e["cnn"]["probs"], horizontal=True, height=200)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("⚙️ Ayarlar")
CNN_KAT = 0.0   # CNN kırpması: göz kutusu + %10 pay
backend = "auto"   # MediaPipe varsa onu, yoksa OpenCV (Haar + Hough) kullanır
wb_mode = "sklera"  # göz akını beyaz referans alan beyaz dengesi
if not mediapipe_available():
    st.sidebar.caption("MediaPipe için `models/face_landmarker.task` dosyasını indirin (README).")
if cnn_renk.modeller_hazir():
    yontem = st.sidebar.radio("Renk yöntemi", [YONTEM_HSV, YONTEM_CNN, YONTEM_IKISI], index=2,
                              help="CNN: models_224 ve models klasörlerindeki eğitilmiş modellerin ortalaması")
else:
    yontem = YONTEM_HSV
    st.sidebar.caption("CNN için PyTorch ve models/ klasöründeki .pt dosyaları gerekli (egit.py).")
debug = st.sidebar.checkbox("Ara adımları göster", value=True)

detector = get_detector(backend)

st.title("👁️ Yüzden Göz Rengi Tespiti")
st.caption("Yüz → göz → iris tespiti → renk kararı (HSV kuralları ve/veya eğitilmiş CNN modeli)")

tab_photo, tab_cam = st.tabs(["📷 Fotoğraf", "🤳 Kamera"])

# ------------------------------------------------------------------ fotoğraf
with tab_photo:
    up = st.file_uploader("Fotoğraf yükleyin", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if up:
        img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            st.error("Görüntü okunamadı.")
        else:
            res, img, _ = goz_bul.analiz_et(img, detector, wb_mode, debug=debug)
            show_result(cnn_ekle(img, res, yontem), debug, yontem)

# ------------------------------------------------------------------ kamera (tek kare)
with tab_cam:
    mirror = st.checkbox("Aynalı görüntü", value=True,
                         help="Kamera önizlemesini ve çekilen fotoğrafı ayna gibi gösterir. Renk sonucunu değiştirmez.")
    if mirror:
        # st.camera_input tarayıcının kendi <video> öğesini kullanır (iframe değil), bu yüzden CSS ile çevrilebilir
        st.markdown(
            "<style>video, [data-testid='stCameraInput'] video, [data-testid='stCameraInputWebcamComponent'] video "
            "{transform: scaleX(-1) !important; -webkit-transform: scaleX(-1) !important;}</style>",
            unsafe_allow_html=True,
        )
    shot = st.camera_input("Fotoğraf çekin (yüzünüzü kameraya yaklaştırın, iyi ışık alın)")
    if shot:
        img = cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if mirror:
            img = cv2.flip(img, 1)   # sonuç görüntüsü de önizlemeyle aynı yönde olsun
        res, img, _ = goz_bul.analiz_et(img, detector, wb_mode, debug=debug)
        show_result(cnn_ekle(img, res, yontem), debug, yontem)
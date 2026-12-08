"""Yüzden Göz Rengi Tespiti — Streamlit arayüzü.

Çalıştırma:  streamlit run app.py
"""
import os
import tempfile
import threading

import cv2
import numpy as np
import streamlit as st

import cnn_renk
from detector import EyeDetector, mediapipe_available
from pipeline import WB_MODES, analyze_image, analyze_video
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
        e["cnn"] = cnn_renk.tahmin(img, e)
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
backends = ["auto", "opencv"] + (["mediapipe"] if mediapipe_available() else [])
backend = st.sidebar.selectbox("Tespit yöntemi", backends,
                               help="auto: model dosyası varsa MediaPipe, yoksa OpenCV (Haar + Hough)")
if not mediapipe_available():
    st.sidebar.caption("MediaPipe için `models/face_landmarker.task` dosyasını indirin (README).")
wb_mode = st.sidebar.radio("Beyaz dengesi", WB_MODES,
                           help="sklera: göz akını beyaz referans alır (önerilen)")
if cnn_renk.modeller_hazir():
    yontem = st.sidebar.radio("Renk yöntemi", [YONTEM_HSV, YONTEM_CNN, YONTEM_IKISI], index=2,
                              help="CNN: models_224 ve models klasörlerindeki eğitilmiş modellerin ortalaması")
else:
    yontem = YONTEM_HSV
    st.sidebar.caption("CNN için PyTorch ve models/ klasöründeki .pt dosyaları gerekli (egit.py).")
debug = st.sidebar.checkbox("Ara adımları göster", value=True)
mirror = st.sidebar.checkbox("Kamerayı aynala (yatay çevir)", value=False,
                             help="Kamera görüntüsü ters görünüyorsa bu kutuyu işaretleyin ya da kaldırın")

detector = get_detector(backend)

st.title("👁️ Yüzden Göz Rengi Tespiti")
st.caption("Yüz → göz → iris tespiti → renk kararı (HSV kuralları ve/veya eğitilmiş CNN modeli)")

tab_photo, tab_video, tab_cam, tab_live = st.tabs(["📷 Fotoğraf", "🎞️ Video", "🤳 Kamera", "🔴 Canlı kamera"])

# ------------------------------------------------------------------ fotoğraf
with tab_photo:
    up = st.file_uploader("Fotoğraf yükleyin", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if up:
        img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            st.error("Görüntü okunamadı.")
        else:
            res = analyze_image(img, detector, white_balance=wb_mode, debug=debug)
            show_result(cnn_ekle(img, res, yontem), debug, yontem)

# ------------------------------------------------------------------ video
with tab_video:
    vid = st.file_uploader("Video yükleyin", type=["mp4", "avi", "mov", "mkv"])
    if yontem != YONTEM_HSV:
        st.caption("Video sekmesi sadece HSV kurallarını kullanır.")
    c1, c2 = st.columns(2)
    every_n = c1.slider("Her kaçıncı kare analiz edilsin", 1, 30, 5)
    max_frames = c2.slider("En fazla analiz edilecek kare", 10, 500, 120)
    if vid and st.button("Analiz et"):
        suffix = os.path.splitext(vid.name)[1] or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(vid.read())
            path = f.name
        bar = st.progress(0.0, text="Kareler analiz ediliyor...")
        try:
            vr = analyze_video(path, detector, every_n=every_n, max_frames=max_frames,
                               white_balance=wb_mode, progress=lambda p: bar.progress(p))
        finally:
            os.unlink(path)
        bar.empty()
        st.metric("Göz rengi (çoğunluk oyu)", vr["label"],
                  f"karelerin %{vr['agreement'] * 100:.0f}'i hemfikir", delta_color="off")
        st.caption(f"{vr['frames']} kare analiz edildi.")
        if vr["votes"]:
            st.bar_chart(vr["votes"], horizontal=True, height=200)
        if vr["best"]:
            st.subheader("En güvenilir kare")
            show_result(vr["best"], debug=False)

# ------------------------------------------------------------------ kamera (tek kare)
with tab_cam:
    shot = st.camera_input("Fotoğraf çekin (yüzünüzü kameraya yaklaştırın, iyi ışık alın)")
    if shot:
        img = cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if mirror:
            img = cv2.flip(img, 1)   # 1 = yatay çevir
        res = analyze_image(img, detector, white_balance=wb_mode, debug=debug)
        show_result(cnn_ekle(img, res, yontem), debug, yontem)

# ------------------------------------------------------------------ canlı kamera
with tab_live:
    try:
        import av
        from streamlit_webrtc import WebRtcMode, webrtc_streamer
    except ImportError:
        st.info("Canlı kamera için: `pip install streamlit-webrtc`")
    else:
        st.caption("Her 3 karede bir analiz yapılır, sonuç son 15 analizin çoğunluk oyudur.")
        state = {"i": 0, "last": None, "history": [], "cnn_history": []}
        lock = threading.Lock()
        live_wb = wb_mode  # callback başka thread'de çalışır, st.* çağırmamalı
        live_mirror = mirror
        live_yontem = yontem

        def callback(frame):
            img = frame.to_ndarray(format="bgr24")
            if live_mirror:
                img = cv2.flip(img, 1)   # analizden önce çevir, böylece yazılar ters çıkmaz
            with lock:
                state["i"] += 1
                run = state["i"] % 3 == 0
            if run:
                res = cnn_ekle(img, analyze_image(img, detector, white_balance=live_wb), live_yontem)
                with lock:
                    state["last"] = res["annotated"]
                    lbl = res["overall"]["label"]
                    if res["overall"]["confidence"] > 0:
                        state["history"] = (state["history"] + [lbl])[-15:]
                    co = res.get("cnn_overall")
                    if co and co["confidence"] > 0:
                        state["cnn_history"] = (state["cnn_history"] + [co["label"]])[-15:]
            with lock:
                out = state["last"] if state["last"] is not None else img
                hist = list(state["history"])
                cnn_hist = list(state["cnn_history"])
            satirlar = []
            if hist and live_yontem != YONTEM_CNN:
                satirlar.append(("HSV: " if cnn_hist else "Sonuc: ") + _ascii(max(set(hist), key=hist.count)))
            if cnn_hist:
                satirlar.append("CNN: " + _ascii(max(set(cnn_hist), key=cnn_hist.count)))
            if satirlar:
                out = out.copy()
                for j, txt in enumerate(reversed(satirlar)):
                    y = out.shape[0] - 15 - j * 30
                    cv2.putText(out, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
                    cv2.putText(out, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            return av.VideoFrame.from_ndarray(out, format="bgr24")

        webrtc_streamer(
            key="live",
            mode=WebRtcMode.SENDRECV,
            video_frame_callback=callback,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
"""Yüzden Göz Rengi Tespiti — Streamlit arayüzü.

Çalıştırma:  streamlit run app.py
"""
import os
import tempfile
import threading

import cv2
import numpy as np
import streamlit as st

from detector import EyeDetector, mediapipe_available
from pipeline import WB_MODES, analyze_image, analyze_video

st.set_page_config(page_title="Göz Rengi Tespiti", page_icon="👁️", layout="wide")


@st.cache_resource
def get_detector(backend: str) -> EyeDetector:
    return EyeDetector(backend)


def to_rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def swatch(bgr, size=40):
    return np.full((size, size * 2, 3), bgr[::-1], np.uint8)  # BGR -> RGB


def show_result(res: dict, debug: bool):
    left, right = st.columns([3, 2])
    with left:
        st.image(to_rgb(res["annotated"]), width="stretch")
    with right:
        ov = res["overall"]
        st.metric("Göz rengi", ov["label"], f"güven %{ov['confidence'] * 100:.0f}", delta_color="off")
        if ov["heterochromia"]:
            st.info("İki göz farklı renkte görünüyor (heterokromi olabilir).")
        if not res["eyes"]:
            st.warning("Göz bulunamadı. Yüzün önden, aydınlık ve net olduğu bir görüntü deneyin.")

        for e in res["eyes"]:
            c = e["color"]
            st.markdown(f"**{e['side'].capitalize()} göz:** {c['label']}  "
                        f"(güven %{c['confidence'] * 100:.0f}, yöntem: `{e['method']}`)")
            st.image(swatch(c["dominant_bgr"]), caption="Baskın renk")
            for w in c.get("warnings", []):
                st.caption(f"⚠️ {w}")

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


# ------------------------------------------------------------------ sidebar
st.sidebar.title("⚙️ Ayarlar")
backends = ["auto", "opencv"] + (["mediapipe"] if mediapipe_available() else [])
backend = st.sidebar.selectbox("Tespit yöntemi", backends,
                               help="auto: model dosyası varsa MediaPipe, yoksa OpenCV (Haar + Hough)")
if not mediapipe_available():
    st.sidebar.caption("MediaPipe için `models/face_landmarker.task` dosyasını indirin (README).")
wb_mode = st.sidebar.radio("Beyaz dengesi", WB_MODES,
                           help="sklera: göz akını beyaz referans alır (önerilen)")
debug = st.sidebar.checkbox("Ara adımları göster", value=True)
mirror = st.sidebar.checkbox("Kamerayı aynala (yatay çevir)", value=False,
                             help="Kamera görüntüsü ters görünüyorsa bu kutuyu işaretleyin ya da kaldırın")

detector = get_detector(backend)

st.title("👁️ Yüzden Göz Rengi Tespiti")
st.caption("Yüz → göz → iris tespiti → iris maskesi → HSV renk analizi")

tab_photo, tab_video, tab_cam, tab_live = st.tabs(["📷 Fotoğraf", "🎞️ Video", "🤳 Kamera", "🔴 Canlı kamera"])

# ------------------------------------------------------------------ fotoğraf
with tab_photo:
    up = st.file_uploader("Fotoğraf yükleyin", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if up:
        img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            st.error("Görüntü okunamadı.")
        else:
            show_result(analyze_image(img, detector, white_balance=wb_mode, debug=debug), debug)

# ------------------------------------------------------------------ video
with tab_video:
    vid = st.file_uploader("Video yükleyin", type=["mp4", "avi", "mov", "mkv"])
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
        show_result(analyze_image(img, detector, white_balance=wb_mode, debug=debug), debug)

# ------------------------------------------------------------------ canlı kamera
with tab_live:
    try:
        import av
        from streamlit_webrtc import WebRtcMode, webrtc_streamer
    except ImportError:
        st.info("Canlı kamera için: `pip install streamlit-webrtc`")
    else:
        st.caption("Her 3 karede bir analiz yapılır, sonuç son 15 analizin çoğunluk oyudur.")
        state = {"i": 0, "last": None, "history": []}
        lock = threading.Lock()
        live_wb = wb_mode  # callback başka thread'de çalışır, st.* çağırmamalı
        live_mirror = mirror

        def callback(frame):
            img = frame.to_ndarray(format="bgr24")
            if live_mirror:
                img = cv2.flip(img, 1)   # analizden önce çevir, böylece yazılar ters çıkmaz
            with lock:
                state["i"] += 1
                run = state["i"] % 3 == 0
            if run:
                res = analyze_image(img, detector, white_balance=live_wb)
                with lock:
                    state["last"] = res["annotated"]
                    lbl = res["overall"]["label"]
                    if res["overall"]["confidence"] > 0:
                        state["history"] = (state["history"] + [lbl])[-15:]
            with lock:
                out = state["last"] if state["last"] is not None else img
                hist = list(state["history"])
            if hist:
                vote = max(set(hist), key=hist.count)
                out = out.copy()
                txt = "Sonuc: " + vote.translate(str.maketrans("çÇğĞıİöÖşŞüÜ", "cCgGiIoOsSuU"))
                cv2.putText(out, txt, (10, out.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
                cv2.putText(out, txt, (10, out.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            return av.VideoFrame.from_ndarray(out, format="bgr24")

        webrtc_streamer(
            key="live",
            mode=WebRtcMode.SENDRECV,
            video_frame_callback=callback,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
"""Presentation layer: UI Streamlit. Jalankan:  streamlit run app.py"""
import json
import os
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from streamlit_webrtc import webrtc_streamer, WebRtcMode, VideoProcessorBase
import av

import config
from src.detection.face_detector import FaceDetector
from src.evaluation.evaluate import NAMES_ID
from src.inference.predictor import ExpressionPredictor

st.set_page_config(page_title="Klasifikasi Ekspresi Wajah", page_icon="😊", layout="wide",
                   initial_sidebar_state="expanded")


@st.cache_resource(show_spinner="Memuat model...")
def get_predictor() -> ExpressionPredictor:
    return ExpressionPredictor(config.MODEL_PATH, FaceDetector())


def read_image(file) -> np.ndarray:
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _hex(label: str) -> str:
    if label == "neutral":
        return "#8A90A0"  # abu-abu bawaan terlalu pucat di tema terang
    b, g, r = config.COLORS_BGR[label]
    return f"#{r:02x}{g:02x}{b:02x}"


PRESETS = {"Longgar": 3, "Seimbang": 5, "Ketat": 8}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Plus Jakarta Sans', system-ui, sans-serif; }
.stApp { background: #E9EAEE; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; padding-bottom: 4rem; max-width: 1100px; }

/* Sidebar */
[data-testid="stSidebar"] { background: #E9EAEE; border-right: none; }
[data-testid="stSidebar"] > div:first-child { padding: .6rem .4rem; }
.brand { display: flex; align-items: center; gap: .7rem; background: #F4F5F8; border-radius: 16px;
         padding: .8rem .9rem; box-shadow: 0 1px 2px rgba(20,24,40,.06); }
.brand .logo { width: 36px; height: 36px; border-radius: 10px; background: #5B5BF0;
               display: grid; place-items: center; font-size: 1.2rem; }
.brand b { display: block; font-size: .98rem; font-weight: 800; letter-spacing: -.01em; }
.brand span { font-size: .75rem; color: #6B7184; }
.side-label { font-size: .78rem; color: #7A8094; font-weight: 600; margin: 1.1rem .3rem .4rem; }

.st-key-nav [role="radiogroup"] { gap: .25rem; }
.st-key-nav label { width: 100%; padding: .6rem .8rem; border-radius: 12px; cursor: pointer;
                    transition: background .15s; }
.st-key-nav label > div:first-child { display: none; }
.st-key-nav label:hover { background: rgba(255,255,255,.6); }
.st-key-nav label:has(input:checked) { background: #fff; box-shadow: 0 1px 3px rgba(20,24,40,.10); }
.st-key-nav label p { font-weight: 600; color: #3A3F52; }
.st-key-nav label:has(input:checked) p { color: #5B5BF0; }

.side-card { background: #F4F5F8; border-radius: 16px; padding: .9rem 1rem;
             box-shadow: 0 1px 2px rgba(20,24,40,.06); font-size: .85rem; color: #4A5064; line-height: 1.6; }
.legend { display: flex; flex-wrap: wrap; gap: .4rem .5rem; }
.legend span { display: inline-flex; align-items: center; gap: .35rem; font-size: .8rem; color: #3A3F52; }
.dot { width: 9px; height: 9px; border-radius: 50%; }

/* Main */
.page-title { font-size: 1.7rem; font-weight: 800; letter-spacing: -.02em; margin: 0; color: #1B1D26; }
.page-sub { color: #6B7184; margin: .3rem 0 1.4rem; font-size: .98rem; }

[data-testid="stFileUploader"] section { border: 2px dashed #C3C7D3; border-radius: 20px; background: #F4F5F8;
    padding: 2.4rem 1.4rem; box-shadow: 0 6px 24px rgba(20,24,40,.06); transition: border-color .2s; }
[data-testid="stFileUploader"] section:hover { border-color: #5B5BF0; }
[data-testid="stFileUploader"] button { border-radius: 10px; font-weight: 600; }

.pill { display: inline-block; background: #fff; border-radius: 10px; padding: .3rem .8rem; font-size: .8rem;
        font-weight: 600; color: #3A3F52; box-shadow: 0 1px 3px rgba(20,24,40,.10); margin-bottom: .6rem; }
[data-testid="stImage"] img { border-radius: 16px; }
[data-testid="stCameraInput"] > div { border-radius: 20px; overflow: hidden; }
[data-testid="stCameraInput"] button { border-radius: 10px; font-weight: 600; }

[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 18px !important; border: none !important;
    background: #F4F5F8; box-shadow: 0 1px 3px rgba(20,24,40,.08); }
[data-testid="stMetric"] { background: #F4F5F8; border-radius: 16px; padding: 1rem 1.2rem;
    box-shadow: 0 1px 3px rgba(20,24,40,.08); }
[data-testid="stMetricLabel"] p { color: #6B7184; font-weight: 600; }
[data-testid="stMetricValue"] { font-weight: 800; letter-spacing: -.02em; }
h2, h3 { letter-spacing: -.02em; font-weight: 700; }

.verdict { display: flex; align-items: center; gap: .8rem; }
.emo { width: 52px; height: 52px; border-radius: 14px; display: grid; place-items: center; font-size: 1.9rem; }
.verdict .name { font-size: 1.35rem; font-weight: 800; letter-spacing: -.02em; line-height: 1.1; color: #1B1D26; }
.verdict .conf { color: #6B7184; font-size: .85rem; }
.bars { display: flex; flex-direction: column; gap: .45rem; margin-top: .9rem; }
.bar { display: grid; grid-template-columns: 4.6rem 1fr 2.8rem; align-items: center; gap: .6rem;
       font-size: .82rem; color: #7A8094; }
.bar.top { color: #1B1D26; font-weight: 700; }
.track { height: 7px; background: #DDE0E8; border-radius: 99px; overflow: hidden; }
.fill { height: 100%; border-radius: 99px; }
.bar .pct { text-align: right; font-variant-numeric: tabular-nums; }
.count { color: #6B7184; font-weight: 600; margin: 1.4rem 0 .6rem; }
.count b { color: #1B1D26; font-size: 1.1rem; }

/* Interactive emotion emoji */
.emoji-stage { display:flex; flex-direction:column; align-items:center; justify-content:center;
  padding:1rem .7rem .8rem; border-radius:18px; background:linear-gradient(135deg,#fff,#F0F1FF);
  border:1px solid rgba(91,91,240,.10); margin:.8rem 0; }
.big-emoji { font-size:4.3rem; line-height:1.2; display:inline-block; transform-origin:center;
  filter:drop-shadow(0 7px 8px rgba(35,40,70,.12)); }
.big-emoji.happy { animation:emoji-bounce 1.25s ease-in-out infinite; }
.big-emoji.sad { animation:emoji-sad 2s ease-in-out infinite; }
.big-emoji.angry { animation:emoji-shake .55s ease-in-out infinite; }
.big-emoji.fear { animation:emoji-pulse 1.05s ease-in-out infinite; }
.big-emoji.surprise { animation:emoji-pop 1.25s ease-in-out infinite; }
.big-emoji.disgust { animation:emoji-wiggle 1.4s ease-in-out infinite; }
.big-emoji.neutral { animation:emoji-blink 2.8s ease-in-out infinite; }
.emotion-message { text-align:center; color:#535A70; font-size:.88rem; margin-top:.25rem; }
.emoji-gallery { display:grid; grid-template-columns:repeat(7,minmax(0,1fr)); gap:.35rem; margin-top:.75rem; }
.emoji-chip { display:flex; flex-direction:column; align-items:center; justify-content:center; gap:.15rem;
  padding:.45rem .1rem; border-radius:12px; background:#EAECF2; opacity:.55; transition:all .2s ease; }
.emoji-chip.active { opacity:1; background:#E6E7FF; outline:2px solid #7777F5; transform:translateY(-3px);
  box-shadow:0 4px 12px rgba(91,91,240,.13); }
.emoji-chip .icon { font-size:1.45rem; }
.emoji-chip .label { font-size:.58rem; color:#555B70; font-weight:700; }
@keyframes emoji-bounce { 0%,100%{transform:translateY(0) rotate(0)} 50%{transform:translateY(-9px) rotate(-5deg)} }
@keyframes emoji-sad { 0%,100%{transform:translateY(0)} 50%{transform:translateY(4px) scale(.96)} }
@keyframes emoji-shake { 0%,100%{transform:translateX(0) rotate(0)} 25%{transform:translateX(-4px) rotate(-5deg)} 75%{transform:translateX(4px) rotate(5deg)} }
@keyframes emoji-pulse { 0%,100%{transform:scale(1)} 50%{transform:scale(1.13)} }
@keyframes emoji-pop { 0%,100%{transform:scale(1)} 45%{transform:scale(1.2)} 60%{transform:scale(.96)} }
@keyframes emoji-wiggle { 0%,100%{transform:rotate(0)} 25%{transform:rotate(-8deg)} 75%{transform:rotate(8deg)} }
@keyframes emoji-blink { 0%,88%,100%{transform:scaleY(1)} 92%{transform:scaleY(.82)} 96%{transform:scaleY(1)} }
@media(max-width:600px){.big-emoji{font-size:3.5rem}.emoji-chip .label{font-size:.5rem}}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def render_bars(probs: dict, top: str) -> str:
    rows = []
    for k, v in sorted(probs.items(), key=lambda kv: -kv[1]):
        color = _hex(k) if k == top else "#AEB3C2"
        rows.append(
            f'<div class="bar{" top" if k == top else ""}"><span>{config.LABELS_ID[k]}</span>'
            f'<div class="track"><div class="fill" style="width:{v*100:.1f}%;background:{color}"></div></div>'
            f'<span class="pct">{v:.0%}</span></div>')
    return f'<div class="bars">{"".join(rows)}</div>'



EMOTION_MESSAGES = {
    "happy": "Wah, kamu terlihat bahagia hari ini!",
    "sad": "Sepertinya kamu sedang sedih. Semoga harimu membaik.",
    "angry": "Sepertinya kamu sedang marah. Yuk, tarik napas dulu.",
    "fear": "Terlihat sedikit takut. Tetap tenang, ya!",
    "surprise": "Wah, ada sesuatu yang mengejutkan!",
    "disgust": "Sepertinya ada sesuatu yang kurang menyenangkan.",
    "neutral": "Ekspresimu terlihat tenang dan netral.",
}


def render_emotion_panel(label: str, confidence: float, probabilities: dict | None = None) -> str:
    """Panel emoji animasi dan galeri ekspresi aktif."""
    emoji = config.EMOJI[label]
    name = config.LABELS_ID[label]
    message = EMOTION_MESSAGES.get(label, "Ekspresi berhasil dikenali.")
    chips = []
    for emotion in config.CLASS_NAMES:
        active = " active" if emotion == label else ""
        chips.append(
            f'<div class="emoji-chip{active}"><span class="icon">{config.EMOJI[emotion]}</span>'
            f'<span class="label">{config.LABELS_ID[emotion]}</span></div>'
        )
    bars = render_bars(probabilities, label) if probabilities else ""
    return (
        '<div class="emoji-stage">'
        f'<div class="big-emoji {label}">{emoji}</div>'
        f'<div class="name">{name}</div>'
        f'<div class="conf">Tingkat keyakinan {confidence:.1%}</div>'
        f'<div class="emotion-message">{message}</div>'
        '</div>'
        '<div class="emoji-gallery">' + "".join(chips) + '</div>'
        + bars
    )


def page_header(title: str, sub: str):
    st.markdown(f'<h1 class="page-title">{title}</h1><p class="page-sub">{sub}</p>',
                unsafe_allow_html=True)


# ------------------------------------------------------------------ halaman prediksi
def prediction_tab(min_neighbors: int):
    page_header("Prediksi ekspresi",
                "Unggah foto, wajah dideteksi otomatis lalu diklasifikasi ke 7 ekspresi.")
    if not config.MODEL_PATH.exists():
        st.error("Model belum ditemukan. Latih dulu dengan "
                 "`python -m src.training.train`.")
        return

    tab_up, tab_cam = st.tabs(["Unggah foto", "Ambil dari kamera"])
    with tab_up:
        uploaded = st.file_uploader("Unggah foto wajah", type=["jpg", "jpeg", "png"],
                                    label_visibility="collapsed")
    with tab_cam:
        snapshot = st.camera_input("Ambil foto wajah", label_visibility="collapsed")
    file = snapshot or uploaded
    if file is None:
        return

    image = read_image(file)
    with st.spinner("Menganalisis ekspresi..."):
        annotated, results = get_predictor().predict_image(image, min_neighbors)

    st.write("")
    a, b = st.columns(2, gap="medium")
    with a:
        st.markdown('<span class="pill">Foto asli</span>', unsafe_allow_html=True)
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width="stretch")
    with b:
        st.markdown('<span class="pill">Hasil deteksi</span>', unsafe_allow_html=True)
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch")

    if not results:
        st.warning("Tidak ada wajah terdeteksi. Coba foto yang lebih jelas "
                   "atau ubah pengaturan deteksi ke Longgar.")
        return

    st.markdown(f'<div class="count"><b>{len(results)}</b> wajah terdeteksi</div>',
                unsafe_allow_html=True)
    cols = st.columns(min(len(results), 2), gap="medium")
    for i, r in enumerate(results, 1):
        with cols[(i - 1) % len(cols)].container(border=True):
            c1, c2 = st.columns([1, 2], gap="medium")
            c1.image(r.face_rgb, width="stretch")
            c2.markdown(
                f'<div class="verdict"><div class="emo" style="background:{_hex(r.label)}33">'
                f'{config.EMOJI[r.label]}</div><div>'
                f'<div class="name">{config.LABELS_ID[r.label]}</div>'
                f'<div class="conf">Wajah {i} &bull; yakin {r.confidence:.1%}</div></div></div>',
                unsafe_allow_html=True)
            st.markdown(render_emotion_panel(r.label, r.confidence, r.probabilities),
                        unsafe_allow_html=True)


# ------------------------------------------------------------------ halaman kamera langsung
STICKER_DIR = config.BASE_DIR / "assets" / "emojis"


def _alpha_paste_bgr(frame: np.ndarray, rgba: Image.Image, left: int, top: int) -> None:
    """Komposit PNG RGBA ke frame BGR dengan clipping aman."""
    h, w = frame.shape[:2]
    rgba = rgba.convert("RGBA")
    sw, sh = rgba.size
    x1, y1 = max(0, left), max(0, top)
    x2, y2 = min(w, left + sw), min(h, top + sh)
    if x1 >= x2 or y1 >= y2:
        return
    crop = rgba.crop((x1-left, y1-top, x2-left, y2-top))
    base = Image.fromarray(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)).convert("RGBA")
    base.alpha_composite(crop)
    frame[y1:y2, x1:x2] = cv2.cvtColor(np.asarray(base.convert("RGB")), cv2.COLOR_RGB2BGR)


def _behind_head_mask(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Perkiraan siluet kepala untuk membuat stiker tampak berada di belakang kepala."""
    h, w = frame.shape[:2]
    x, y, fw, fh = box
    mask = np.zeros((h, w), dtype=np.uint8)
    center = (int(x + fw * .5), int(y + fh * .58))
    axes = (max(2, int(fw * .78)), max(2, int(fh * .98)))
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1, cv2.LINE_AA)
    # Perhalus tepi agar komposit tidak tampak seperti potongan kotak.
    return cv2.GaussianBlur(mask, (0, 0), max(2, int(fw * .035)))


def _draw_mood_effects(frame: np.ndarray, label: str, box: tuple[int, int, int, int], tick: int) -> None:
    """Partikel dekoratif di area sekitar kepala; tidak menutupi bagian tengah wajah."""
    h, w = frame.shape[:2]
    x, y, fw, fh = box
    cx, cy = int(x + fw / 2), int(y + fh * .55)
    phase = tick * .12
    layer = frame.copy()

    if label == "happy":
        # Confetti warna-warni jatuh di sisi dan atas kepala.
        colors = [(0, 190, 255), (255, 90, 170), (70, 220, 90), (255, 190, 40), (210, 90, 255)]
        for i in range(34):
            px = int(cx + np.sin(i * 2.17 + phase) * fw * (0.72 + (i % 4) * .12))
            py = int((tick * (3 + i % 4) + i * 29) % max(h, 1))
            if abs(px-cx) < fw*.58 and abs(py-cy) < fh*.78:
                continue
            col = colors[i % len(colors)]
            if i % 2:
                cv2.circle(layer, (px, py), max(2, fw//65), col, -1, cv2.LINE_AA)
            else:
                cv2.line(layer, (px, py), (px+max(3,fw//25), py+max(4,fw//18)), col, max(2,fw//90), cv2.LINE_AA)
    elif label == "sad":
        # Hujan biru jatuh di belakang kepala.
        for i in range(42):
            px = int((i * 47 + tick * 5) % w)
            py = int((i * 67 + tick * 13) % h)
            if abs(px-cx) < fw*.62 and abs(py-cy) < fh*.85:
                continue
            cv2.line(layer, (px, py), (px-5, py+max(8, fh//5)), (230, 170, 70), max(1, fw//100), cv2.LINE_AA)
        cv2.ellipse(layer, (cx, max(10, y-int(fh*.62))), (int(fw*.9), max(8,int(fh*.22))), 0, 180, 360, (95,95,105), -1, cv2.LINE_AA)
    elif label == "angry":
        # Api kecil berdenyut di tepi kiri dan kanan.
        for side in (-1, 1):
            for i in range(7):
                px = int(cx + side * (fw*.68 + (i%3)*fw*.12))
                py = int(cy + np.sin(phase+i)*fh*.55 + (i-3)*fh*.12)
                cv2.circle(layer, (px, py), max(3, int(fw*(.035+(i%2)*.018))),
                           (0, 95 + (i%3)*45, 255), -1, cv2.LINE_AA)
    elif label == "fear":
        # Kilatan petir di luar kontur kepala.
        for side in (-1, 1):
            px = int(cx + side*fw*.95)
            py = int(cy - fh*.65 + (tick % 8)*3)
            pts = np.array([[px,py],[px-side*fw*.12,py+fh*.28],[px+side*fw*.02,py+fh*.25],
                            [px-side*fw*.08,py+fh*.52]], np.int32)
            cv2.polylines(layer, [pts], False, (255,235,120), max(2,fw//45), cv2.LINE_AA)
    elif label == "disgust":
        # Gelembung kehijauan di sisi kepala.
        for i in range(14):
            px = int(cx + np.sin(i*2.3+phase)*fw*.95)
            py = int(cy + np.cos(i*1.7+phase)*fh*.85)
            if abs(px-cx) < fw*.58 and abs(py-cy) < fh*.75:
                continue
            r = max(2, fw//65 + i%4)
            cv2.circle(layer, (px,py), r, (80,180,90), 2, cv2.LINE_AA)
    elif label == "surprise":
        # Bintang/garis radial singkat.
        for i in range(12):
            ang = i * np.pi/6 + phase*.18
            r1, r2 = fw*.72, fw*(.88 + .06*np.sin(phase+i))
            p1=(int(cx+np.cos(ang)*r1),int(cy+np.sin(ang)*r1))
            p2=(int(cx+np.cos(ang)*r2),int(cy+np.sin(ang)*r2))
            cv2.line(layer,p1,p2,(80,190,255),max(2,fw//65),cv2.LINE_AA)
    else:
        # Netral: kilau lembut, tidak ramai.
        for side in (-1, 1):
            px=int(cx+side*fw*.83); py=int(cy-fh*.65)
            cv2.circle(layer,(px,py),max(3,fw//35),(210,220,245),2,cv2.LINE_AA)

    # Efek dekoratif dibuat semi-transparan.
    cv2.addWeighted(layer, .72, frame, .28, 0, dst=frame)


def overlay_sticker(frame_bgr: np.ndarray, label: str, box: tuple[int, int, int, int], tick: int = 0) -> np.ndarray:
    """Tampilkan stiker besar di belakang kepala plus efek ekspresi di sekelilingnya."""
    sticker_path = STICKER_DIR / f"{label}.png"
    if not sticker_path.exists():
        return frame_bgr

    x, y, fw, fh = box
    original = frame_bgr.copy()
    h, w = frame_bgr.shape[:2]
    sticker = Image.open(sticker_path).convert("RGBA")
    # Stiker lebih besar dari wajah dan berada agak di belakang/bawah kepala.
    size = max(90, int(fw * 1.85))
    sticker.thumbnail((size, size), Image.Resampling.LANCZOS)
    sx = int(x + fw/2 - sticker.width/2)
    sy = int(y - fh*.18 - sticker.height*.12)

    # Tempel stiker terlebih dahulu, lalu pulihkan siluet kepala dari frame asli
    # sehingga stiker terlihat berada di belakang orang, bukan menutupi wajah.
    _alpha_paste_bgr(frame_bgr, sticker, sx, sy)
    mask = _behind_head_mask(frame_bgr, box).astype(np.float32) / 255.0
    mask3 = mask[:, :, None]
    frame_bgr[:] = (original.astype(np.float32)*mask3 + frame_bgr.astype(np.float32)*(1-mask3)).astype(np.uint8)

    _draw_mood_effects(frame_bgr, label, box, tick)
    # Pastikan area wajah tetap bersih dan terbaca setelah efek dekoratif.
    frame_bgr[:] = (original.astype(np.float32)*mask3 + frame_bgr.astype(np.float32)*(1-mask3)).astype(np.uint8)
    return frame_bgr


class EmotionVideoProcessor(VideoProcessorBase):
    """Memproses frame browser WebRTC dan menempelkan stiker/efek ekspresi."""

    def __init__(self, min_neighbors: int = 5):
        self.min_neighbors = min_neighbors
        self.predictor = get_predictor()
        self.frame_count = 0

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")
        image = cv2.flip(image, 1)
        annotated, results = self.predictor.predict_image(image, self.min_neighbors)
        self.frame_count += 1

        # Gunakan wajah terbesar agar efek filter mengikuti subjek utama.
        if results:
            main_face = results[0]
            annotated = overlay_sticker(annotated, main_face.label, main_face.box, self.frame_count)

        return av.VideoFrame.from_ndarray(annotated, format="bgr24")



# ------------------------------------------------------------------ konfigurasi koneksi WebRTC
@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_cloudflare_ice_servers(key_id: str, api_token: str):
    """Ambil kredensial TURN sementara dari Cloudflare (disimpan di cache 1 jam)."""
    import requests

    response = requests.post(
        f"https://rtc.live.cloudflare.com/v1/turn/keys/{key_id}/credentials/generate-ice-servers",
        headers={"Authorization": f"Bearer {api_token}"},
        json={"ttl": 7200},
        timeout=15,
    )
    response.raise_for_status()
    return response.json()["iceServers"]


def get_rtc_configuration():
    """Pakai TURN Cloudflare jika kredensial tersedia; jika tidak, coba STUN gratis."""
    key_id = os.getenv("CLOUDFLARE_TURN_KEY_ID", "")
    api_token = os.getenv("CLOUDFLARE_TURN_KEY_API_TOKEN", "")

    # Streamlit Community Cloud menyimpan rahasia melalui st.secrets.
    try:
        key_id = key_id or str(st.secrets.get("CLOUDFLARE_TURN_KEY_ID", ""))
        api_token = api_token or str(st.secrets.get("CLOUDFLARE_TURN_KEY_API_TOKEN", ""))
    except Exception:
        pass

    if key_id and api_token:
        try:
            return {"iceServers": _fetch_cloudflare_ice_servers(key_id, api_token)}
        except Exception as exc:
            st.warning(
                "Kredensial TURN Cloudflare belum dapat digunakan. "
                f"Aplikasi mencoba koneksi STUN biasa. Detail: {type(exc).__name__}"
            )

    # STUN saja cukup pada sebagian jaringan. Pada jaringan yang membatasi WebRTC,
    # TURN diperlukan agar kamera bisa tersambung ke Streamlit Cloud.
    return {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}


# ------------------------------------------------------------------ kamera langsung
def live_tab(min_neighbors: int):
    """Menjalankan kamera WebRTC dan prediksi ekspresi secara real-time.

    Kamera hanya dibuka pada halaman ini; halaman Prediksi tetap memakai
    unggah foto/ambil foto satu kali sehingga kedua alur tidak berjalan bersamaan.
    """
    page_header("Kamera langsung", "Ekspresi dikenali terus-menerus dari kamera laptop.")

    if not config.MODEL_PATH.exists():
        st.error("Model belum ditemukan. Periksa kembali file model di folder models.")
        return

    st.info("Tekan **START** untuk mengizinkan akses kamera. Tekan **STOP** sebelum berpindah halaman.")

    webrtc_ctx = webrtc_streamer(
        key="klasifikasi-ekspresi-live",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=lambda: EmotionVideoProcessor(min_neighbors),
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
        rtc_configuration=get_rtc_configuration(),
    )

    if webrtc_ctx.state.playing:
        st.success("Kamera aktif. Arahkan wajah ke kamera untuk melihat stiker dan efek ekspresi.")
    else:
        st.caption("Kamera belum aktif. Izinkan akses kamera pada browser, lalu tekan START.")


# ------------------------------------------------------------------ tab 2
def evaluation_tab():
    summary_path = config.REPORTS_DIR / "summary.json"
    if not summary_path.exists():
        st.info("Belum ada laporan evaluasi. Jalankan "
                "`python -m src.evaluation.evaluate` (atau selesaikan training).")
        return

    s = json.loads(summary_path.read_text())
    st.write("")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{s['accuracy']:.1%}")
    c2.metric("Macro F1", f"{s['macro_f1']:.3f}")
    c3.metric("Weighted F1", f"{s['weighted_f1']:.3f}")
    c4.metric("Data uji", f"{s['n_test']:,}")

    st.subheader("Metrik per kelas")
    table_path = config.REPORTS_DIR / "per_class_metrics.csv"
    if table_path.exists():
        df = pd.read_csv(table_path, index_col=0)
        left, right = st.columns([3, 2], gap="large")
        left.dataframe(df.round(3), width="stretch")
        f1_col = next(c for c in df.columns if "f1" in str(c).lower())
        right.bar_chart(df.reindex(config.CLASS_NAMES)[f1_col], height=300, color="#5B5BF0")

    st.subheader("Confusion matrix")
    cm_img = config.REPORTS_DIR / "confusion_matrix.png"
    if cm_img.exists():
        st.image(str(cm_img), width="stretch")

    st.subheader("Ekspresi yang paling sering tertukar")
    pairs_path = config.REPORTS_DIR / "confused_pairs.csv"
    if pairs_path.exists():
        st.dataframe(pd.read_csv(pairs_path).head(10), width="stretch",
                     hide_index=True)

    st.subheader("Kurva training")
    hist_img = config.REPORTS_DIR / "training_history.png"
    if hist_img.exists():
        st.image(str(hist_img), width="stretch")

    st.subheader("Confusion matrix (dinormalisasi)")
    cm_norm_img = config.REPORTS_DIR / "confusion_matrix_normalized.png"
    if cm_norm_img.exists():
        st.image(str(cm_norm_img), width="stretch")


# ------------------------------------------------------------------ main
def main():
    inject_css()

    with st.sidebar:
        st.markdown('<div class="brand"><div class="logo">😊</div><div><b>Klasifikasi Ekspresi</b>'
                    '<span>VGG16 &bull; RAF-DB + CK+</span></div></div>', unsafe_allow_html=True)

        st.markdown('<div class="side-label">Menu</div>', unsafe_allow_html=True)
        with st.container(key="nav"):
            page = st.radio("Menu", ["Prediksi", "Kamera langsung", "Evaluasi model"],
                            label_visibility="collapsed")

        st.markdown('<div class="side-label">Ketelitian deteksi wajah</div>', unsafe_allow_html=True)
        preset = st.select_slider(
            "Ketelitian", options=list(PRESETS), value="Seimbang",
            label_visibility="collapsed",
            help="Ketat = lebih sedikit salah deteksi, tapi wajah kecil bisa terlewat.")

        st.markdown('<div class="side-label">Ekspresi yang dikenali</div>', unsafe_allow_html=True)
        st.markdown('<div class="side-card"><div class="legend">' + "".join(
            f'<span><i class="dot" style="background:{_hex(c)}"></i>{config.LABELS_ID[c]}</span>'
            for c in config.CLASS_NAMES) + '</div></div>', unsafe_allow_html=True)

    if page == "Prediksi":
        prediction_tab(PRESETS[preset])
    elif page == "Kamera langsung":
        live_tab(PRESETS[preset])
    else:
        page_header("Evaluasi model", "Performa model pada data uji RAF-DB.")
        evaluation_tab()


main()

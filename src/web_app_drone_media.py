"""Giri Loka parking: single Streamlit application for image and video inference.
Place this file in src/ beside the shared hog_features.py module.
"""
from contextlib import contextmanager
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import tempfile
import warnings

import cv2
import joblib
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from hog_features import preprocess_image, extract_hog

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / 'models/hog_svm_baseline.joblib'
ROI_PATH = ROOT / 'data/annotations/giri_loka_drone_rois.json'
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000


def decode_image(raw):
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError('Ukuran gambar maksimum 10 MB.')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw)) as im:
                if im.format not in {'JPEG', 'PNG'}:
                    raise ValueError('Gunakan gambar JPEG atau PNG.')
                if im.width * im.height > MAX_PIXELS:
                    raise ValueError('Resolusi gambar terlalu besar.')
                if getattr(im, 'n_frames', 1) != 1:
                    raise ValueError('Gunakan satu gambar statis.')
                rgb = np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError('Gambar tidak dapat dibaca atau terlalu besar.') from exc


def load_rois(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    w, h = int(data['frame_width']), int(data['frame_height'])
    slots = []
    seen = set()
    for slot in data['slots']:
        sid = str(slot['id'])
        p = np.asarray(slot['points'], dtype=np.int32)
        if (sid in seen or p.shape != (4, 2) or not cv2.isContourConvex(p)
                or cv2.contourArea(p) <= 0 or np.any(p < 0)
                or np.any(p[:, 0] >= w) or np.any(p[:, 1] >= h)):
            raise ValueError('Konfigurasi ROI tidak valid.')
        seen.add(sid)
        slots.append((sid, p))
    if not slots:
        raise ValueError('Tidak ada ROI.')
    return w, h, slots


def load_model(path):
    # ONLY the trusted model shipped by the developer; never accept model uploads.
    model = joblib.load(path)['model']
    if model.n_features_in_ != 1764 or set(model.classes_) != {0, 1}:
        raise ValueError('Model tidak kompatibel dengan konfigurasi HOG-SVM.')
    return model


def warp_roi(frame, p):
    # Same perspective transformation as preview_roi.py: TL, BL, BR, TR.
    tl, bl, br, tr = p.astype(np.float32)
    w = max(2, round(max(np.linalg.norm(tr-tl), np.linalg.norm(br-bl))))
    h = max(2, round(max(np.linalg.norm(bl-tl), np.linalg.norm(br-tr))))
    dst = np.float32([[0, 0], [0, h-1], [w-1, h-1], [w-1, 0]])
    return cv2.warpPerspective(frame, cv2.getPerspectiveTransform(p.astype(np.float32), dst), (w, h))


def check_dimensions(frame, config):
    w, h, _ = config
    if frame.shape[:2] != (h, w):
        raise ValueError(f'Gambar harus beresolusi {w} × {h} piksel sesuai ROI tetap. Resolusi gambar: {frame.shape[1]} × {frame.shape[0]}.')


def draw_overlay(frame, slots, predictions=None):
    out = frame.copy()
    for i, (sid, p) in enumerate(slots):
        color = (0, 220, 255) if predictions is None else ((0, 200, 0) if predictions[i] == 0 else (0, 0, 255))
        cv2.polylines(out, [p], True, color, 3, cv2.LINE_AA)
        center = tuple(p.mean(axis=0).astype(int))
        label = sid.replace('slot_', '')
        cv2.putText(out, label, center, cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, label, center, cv2.FONT_HERSHEY_SIMPLEX, .55, color, 1, cv2.LINE_AA)
    return out


def classify(frame, config, model):
    check_dimensions(frame, config)
    _, _, slots = config
    features = np.stack([extract_hog(preprocess_image(warp_roi(frame, p))) for _, p in slots])
    if features.shape != (len(slots), 1764) or not np.isfinite(features).all():
        raise ValueError('Fitur HOG tidak valid.')
    preds = np.asarray(model.predict(features))
    if preds.shape != (len(slots),) or not set(preds).issubset({0, 1}):
        raise ValueError('Prediksi model tidak valid.')
    return draw_overlay(frame, slots, preds), int(np.sum(preds == 0)), int(np.sum(preds == 1))


MAX_VIDEO_BYTES = 1024 * 1024 * 1024
MAX_SAMPLES = 60
MAX_RESULT_BYTES = 48 * 1024 * 1024


@contextmanager
def open_video(uploaded):
    if not 0 < uploaded.size <= MAX_VIDEO_BYTES:
        raise ValueError(
            f'Ukuran video maksimum {MAX_VIDEO_BYTES // (1024 * 1024)} MiB.'
        )
    suffix = Path(uploaded.name).suffix.lower()
    if suffix not in {'.mp4', '.mov', '.avi'}:
        raise ValueError('Format video tidak didukung.')
    # Unique temporary directory, removed even if decoding fails.
    with tempfile.TemporaryDirectory(prefix='parking_video_') as tmp:
        path = Path(tmp) / ('input' + suffix)
        with path.open('wb') as f:
            uploaded.seek(0)
            try:
                while chunk := uploaded.read(1024 * 1024):
                    f.write(chunk)
            finally:
                uploaded.seek(0)
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError('Video tidak dapat dibaca. Coba MP4 H.264.')
            yield cap
        finally:
            cap.release()


def video_info(cap, config):
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not all(math.isfinite(x) and x > 0 for x in (fps, count, width, height)):
        raise ValueError('Metadata FPS, resolusi, atau jumlah frame tidak valid.')
    n, w, h = int(count), int(width), int(height)
    if n < 1 or w*h > MAX_PIXELS or (w,h) != tuple(config[:2]):
        raise ValueError(f'Resolusi video harus {config[0]} × {config[1]} sesuai anotasi ROI (maks. {MAX_PIXELS:,} piksel).')
    return fps, n


def sample_indices(fps, count, interval, start=0):
    if not math.isfinite(fps) or fps <= 0 or count < 1:
        raise ValueError('Metadata video tidak valid.')
    if not math.isfinite(interval) or interval <= 0 or interval*fps < 1 or not math.isfinite(start) or start < 0:
        raise ValueError('Interval dan waktu mulai tidak valid.')
    indices = []
    for k in range(MAX_SAMPLES + 1):
        idx = round((start + k*interval)*fps)
        if idx >= count:
            break
        indices.append(idx)
    if not indices:
        raise ValueError('Waktu mulai berada di luar video.')
    if len(indices) > MAX_SAMPLES:
        raise ValueError(f'Maksimum {MAX_SAMPLES} frame per proses. Perbesar interval atau pilih waktu mulai lebih akhir.')
    return indices


def read_frame(cap, idx, config):
    if not cap.set(cv2.CAP_PROP_POS_FRAMES, idx):
        raise ValueError(f'Gagal mencari frame {idx}.')
    ok, frame = cap.read()
    if not ok or frame is None:
        raise ValueError(f'Gagal membaca frame {idx}.')
    pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
    if not math.isfinite(pos) or round(pos)-1 != idx:
        raise ValueError(f'Decoder tidak dapat memastikan indeks frame {idx}.')
    check_dimensions(frame, config)
    return frame


def encode(frame, ext='.jpg'):
    params = [cv2.IMWRITE_JPEG_QUALITY, 88] if ext == '.jpg' else []
    ok, data = cv2.imencode(ext, frame, params)
    if not ok:
        raise ValueError('Gagal membuat gambar hasil.')
    return data.tobytes()


def classify_video(cap, config, model, interval, start=0, progress=None):
    fps, count = video_info(cap, config)
    indices = sample_indices(fps, count, interval, start)
    results = []
    total_bytes = 0
    for i, idx in enumerate(indices):
        frame = read_frame(cap, idx, config)
        overlay, free, busy = classify(frame, config, model)
        # JPEG is used only for displayed/downloadable outputs, NOT model input.
        original = encode(frame)
        annotated = encode(overlay)
        total_bytes += len(original) + len(annotated)
        if total_bytes > MAX_RESULT_BYTES:
            raise ValueError('Hasil melebihi batas memori aplikasi (48 MiB). Perbesar interval.')
        results.append(dict(index=idx, second=idx/fps, original=original,
                            annotated=annotated, free=free, busy=busy))
        if progress is not None:
            progress(i+1, len(indices))
    return results


def time_label(t):
    m, s = divmod(t, 60)
    h, m = divmod(int(m), 60)
    return f'{h:02d}:{m:02d}:{s:06.3f}'



# UI-only helpers. Native Streamlit widgets remain keyboard accessible.
def compact_time(t):
    sec = max(0, int(t + 0.5))
    h, rem = divmod(sec, 3600)
    m, sec = divmod(rem, 60)
    return f'{h:02d}:{m:02d}:{sec:02d}' if h else f'{m:02d}:{sec:02d}'


def thumbnail(raw):
    with Image.open(BytesIO(raw)) as im:
        im.thumbnail((320, 180))
        out = BytesIO()
        im.convert('RGB').save(out, format='JPEG', quality=76)
        return out.getvalue()


# Original vector illustration, embedded so no additional asset is needed.
ILLUSTRATION = '''<svg class="parking-art" viewBox="0 0 270 225" role="img" aria-label="Ilustrasi drone di atas area parkir" xmlns="http://www.w3.org/2000/svg">
<defs><linearGradient id="asphalt" x2="1" y2="1"><stop stop-color="#9eacc0"/><stop offset="1" stop-color="#5b6c82"/></linearGradient><linearGradient id="body" x2="0" y2="1"><stop stop-color="#cde3fa"/><stop offset="1" stop-color="#4b83bf"/></linearGradient></defs>
<ellipse cx="145" cy="193" rx="108" ry="17" fill="#334155" opacity=".14"/>
<path d="M29 138L147 88 249 139 130 201Z" fill="url(#asphalt)" stroke="#94a3b8" stroke-width="2"/><path d="M29 138V150L130 213 249 150V139L130 201Z" fill="#65758b"/>
<path d="M48 145L165 94M84 167L201 115M122 188L236 134" stroke="#f8fafc" stroke-width="3" opacity=".9"/>
<g transform="translate(77 119) rotate(-25)"><rect x="0" y="0" width="63" height="29" rx="9" fill="#edf3fa" stroke="#778ba5"/><path d="M19 3H43L50 8V21L43 26H19L12 21V8Z" fill="#516b86"/><rect x="23" y="4" width="17" height="21" rx="4" fill="#cbd9e7"/><path d="M2 5H9M2 24H9" stroke="#fff" stroke-width="3"/></g>
<g transform="translate(146 150) rotate(-25)"><rect width="64" height="30" rx="9" fill="#4085c9" stroke="#23568a"/><path d="M18 3H44L51 9V21L44 27H18L11 21V9Z" fill="#203f5c"/><rect x="22" y="4" width="18" height="22" rx="4" fill="#69a6df"/></g>
<g fill="#61a34e"><circle cx="224" cy="99" r="22"/><circle cx="239" cy="112" r="16"/><circle cx="210" cy="115" r="18"/></g><path d="M224 117V139" stroke="#75593e" stroke-width="5"/>
<g transform="translate(94 27)" stroke="#486581" stroke-width="5" stroke-linecap="round"><path d="M14 15L76 47M76 15L14 47"/><path d="M0 15H28M62 15H90M0 47H28M62 47H90" stroke="#8199b7" stroke-width="3"/><ellipse cx="45" cy="31" rx="22" ry="14" fill="url(#body)"/><rect x="38" y="41" width="14" height="10" rx="4" fill="#1f3b58" stroke="none"/><circle cx="45" cy="46" r="3" fill="#92d7f8" stroke="none"/></g>
<path d="M117 91Q139 108 161 91M124 85Q139 96 154 85" stroke="#3b82f6" stroke-width="2" fill="none" opacity=".7"/>
</svg>'''


def install_styles(st):
    # Derive custom surfaces from inherited Streamlit text color so changing
    # the native theme also changes these elements immediately (no theme JS).
    st.html('''<style>
    :root {
      --pk-ink:currentColor;
      --pk-muted:color-mix(in srgb,currentColor 76%,transparent);
      --pk-line:color-mix(in srgb,currentColor 17%,transparent);
      --pk-panel:color-mix(in srgb,#3778c4 9%,transparent);
      --pk-blue:color-mix(in srgb,#2276d2 64%,currentColor);
      --pk-green:color-mix(in srgb,#14954a 60%,currentColor);
      --pk-red:color-mix(in srgb,#d53c47 65%,currentColor);
      --pk-bluebg:color-mix(in srgb,#2879d5 12%,transparent);
      --pk-greenbg:color-mix(in srgb,#25a957 13%,transparent);
      --pk-redbg:color-mix(in srgb,#d64a53 12%,transparent);
    }
    .block-container, [data-testid="stMainBlockContainer"] {max-width:1440px; padding-top:5.25rem; padding-bottom:2.5rem;}
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.8rem;}
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {border:1px dashed var(--pk-line); border-radius:12px; min-height:104px;}
    [data-testid="stImage"] img {border-radius:10px;}
    .pk-brand {display:flex; align-items:center; gap:.7rem; color:var(--pk-ink); margin:.1rem 0 .75rem;}
    .pk-logo {display:grid; place-items:center; flex:0 0 43px; height:43px; border-radius:10px; color:#fff; background:linear-gradient(145deg,#277dea,#104c9a); font-size:1.65rem; font-weight:800; box-shadow:0 3px 8px #0b4caa22;}
    .pk-brand strong {display:block; font-size:1.03rem; line-height:1.22;}
    .pk-brand small {display:block; color:var(--pk-muted); font-size:.73rem; line-height:1.45;}
    .pk-kicker {font-size:.72rem; font-weight:750; letter-spacing:.1em; color:var(--pk-blue); margin-bottom:.35rem;}
    .pk-title {margin:0 0 .35rem; padding:0; color:var(--pk-ink); font-size:clamp(1.65rem,2.8vw,2.4rem); line-height:1.18; letter-spacing:-.035em; font-weight:760;}
    .pk-subtitle {margin:0 0 .6rem; color:var(--pk-muted); font-size:.96rem; line-height:1.5;}
    .pk-home {display:grid; grid-template-columns:minmax(0,1.2fr) minmax(150px,.8fr); align-items:center; gap:1rem; background:var(--pk-panel); border:1px solid var(--pk-line); padding:clamp(1rem,2vw,1.9rem); border-radius:16px;}
    .pk-steps {display:grid; gap:1.1rem;}
    .pk-step {display:flex; gap:.75rem; align-items:flex-start;}
    .pk-number {display:grid; place-items:center; flex:0 0 30px; height:30px; border-radius:50%; background:#1764ba; color:white; font-weight:750; font-size:.88rem;}
    .pk-step strong {display:block; color:var(--pk-ink); font-size:.98rem; line-height:1.35;}
    .pk-step p {margin:.24rem 0 0; color:var(--pk-muted); font-size:.87rem; line-height:1.45;}
    .parking-art {width:100%; max-height:255px;}
    .pk-legend {display:flex; gap:.85rem 1.4rem; flex-wrap:wrap; align-items:center; color:var(--pk-ink); font-size:.88rem;}
    .pk-legend.home {border:1px solid var(--pk-line); padding:.9rem 1.1rem; border-radius:12px; margin-top:.1rem;}
    .pk-dot {display:inline-block; width:.8rem; height:.8rem; border:2px solid; border-radius:3px; vertical-align:-.08rem; margin-right:.4rem;}
    .pk-metrics {display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.8rem;}
    .pk-metric {display:flex; align-items:center; gap:.85rem; border:1px solid var(--pk-line); border-radius:12px; padding:clamp(.7rem,1.4vw,1.1rem); min-width:0;}
    .pk-metric.total {background:var(--pk-bluebg); color:var(--pk-blue);}
    .pk-metric.free {background:var(--pk-greenbg); color:var(--pk-green);}
    .pk-metric.busy {background:var(--pk-redbg); color:var(--pk-red);}
    .pk-metric svg {width:30px;height:30px;flex:0 0 30px;}
    .pk-metric label {display:block; color:var(--pk-ink); font-weight:600; font-size:.83rem; line-height:1.4;}
    .pk-metric strong {display:block; font-size:clamp(1.6rem,3vw,2.1rem); line-height:1.2; font-weight:760; font-variant-numeric:tabular-nums;}
    .pk-tech {background:var(--pk-panel); color:var(--pk-muted); border:1px solid var(--pk-line); border-radius:10px; padding:.75rem; font-size:.76rem; line-height:1.5;}
    @media(max-width:700px){
      .block-container,[data-testid="stMainBlockContainer"]{padding-top:5.25rem;padding-left:1rem;padding-right:1rem;}
      .pk-home{grid-template-columns:1fr;} .parking-art{max-height:155px;}
      .pk-metrics{gap:.4rem;} .pk-metric{display:block;padding:.65rem;} .pk-metric svg{width:22px;height:22px;}
      .pk-metric label{font-size:.75rem;}
    }
    </style>''')


def page_heading(st, title, subtitle):
    # Only static titles and generated numeric text are passed here.
    st.html(f'<div class="pk-kicker">GIRI LOKA · PARKING CLASSIFICATION</div><h1 class="pk-title">{title}</h1><p class="pk-subtitle">{subtitle}</p>')


def legend(st, n=None):
    meta = f'<span>· &nbsp; {n} slot parkir</span>' if n is not None else ''
    st.html(f'<div class="pk-legend{" home" if n is not None else ""}"><span><i class="pk-dot" style="border-color:#00c800"></i>Kosong</span><span><i class="pk-dot" style="border-color:#ff3030"></i>Terisi</span>{meta}</div>')


def home(st, count):
    page_heading(st, 'Monitoring keterisian parkir', 'Klasifikasi slot parkir dari foto atau video drone secara otomatis.')
    st.html('''<section class="pk-home"><div class="pk-steps">
      <div class="pk-step"><span class="pk-number">1</span><div><strong>Unggah media</strong><p>Pilih foto atau video drone dari panel Pengaturan.</p></div></div>
      <div class="pk-step"><span class="pk-number">2</span><div><strong>Proses klasifikasi</strong><p>Periksa kesesuaian ROI dan jalankan prediksi HOG-SVM.</p></div></div>
      <div class="pk-step"><span class="pk-number">3</span><div><strong>Lihat hasil</strong><p>Amati prediksi slot kosong dan terisi pada setiap frame.</p></div></div>
      </div>'''+ILLUSTRATION+'</section>')
    legend(st, count)


def metrics(st, r):
    icon = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m5 9 1.5-4h11L19 9M4 16v3m16-3v3M3 10l2-1h14l2 1v6H3zM6 13h2m8 0h2"/></svg>'
    cards = [('total','Total slot',r['free']+r['busy']),('free','Kosong',r['free']),('busy','Terisi',r['busy'])]
    st.html('<div class="pk-metrics">'+''.join(f'<div class="pk-metric {css}">{icon}<div><label>{label}</label><strong>{int(value)}</strong></div></div>' for css,label,value in cards)+'</div>')


def main():
    import streamlit as st
    st.set_page_config(page_title='Giri Loka | Parking Classification', page_icon='🅿️', layout='wide', initial_sidebar_state='expanded')
    install_styles(st)

    @st.cache_resource
    def assets():
        return load_rois(ROI_PATH), load_model(MODEL_PATH)

    try:
        config, model = assets()
    except Exception:
        st.error('Model atau konfigurasi ROI tidak tersedia atau tidak kompatibel. Hubungi pengelola aplikasi.')
        return
    w, h, slots = config
    with st.sidebar:
        st.html('<div class="pk-brand"><span class="pk-logo" aria-hidden="true">P</span><div><strong>Giri Loka</strong><small>Parking Classification</small></div></div>')
        st.subheader('Pengaturan')
        mode = st.radio('Jenis media', ['Gambar', 'Video'], horizontal=True)
        allowed = ['jpg','jpeg','png'] if mode == 'Gambar' else ['mp4','mov','avi']
        limit = MAX_BYTES if mode == 'Gambar' else MAX_VIDEO_BYTES
        uploaded = st.file_uploader(f'Unggah {mode.lower()}', type=allowed, key=f'upload_{mode}', max_upload_size=limit//(1024*1024), help=f'Maksimum {limit//(1024*1024)} MiB per file.')
        if mode == 'Video':
            interval = int(st.number_input('Interval pengambilan frame (detik)', min_value=1, max_value=3600, value=30, step=10, help='Contoh 30: ambil satu frame setiap 30 detik.'))
            start = float(st.number_input('Mulai dari detik', min_value=0.0, value=0.0, step=1.0))
        else:
            interval, start = None, 0.0
        actions = st.container()
        with st.expander('Petunjuk penggunaan'):
            st.write(f'Gunakan citra drone {w} × {h} piksel dari posisi, arah, dan zoom yang sesuai dengan anotasi {len(slots)} slot.')
            st.write('Periksa poligon kuning. Sistem tidak mencari atau melacak slot secara otomatis. Pada video, pastikan posisi kamera sesuai di setiap frame.')
            st.write(f'Video diproses sebagai gambar sampel, maksimal {MAX_SAMPLES} frame per proses; bukan video keluaran penuh.')
            st.caption('Tema: buka menu ⋮ di kanan atas, lalu pilih Light atau Dark.')
        st.html(f'<div class="pk-tech"><b>HOG-SVM · CNRPark</b><br>Perspective warp · {len(slots)} slot</div>')

    def clear_media():
        for k in ('media_key','media_preview','media_result','media_params','parking_frame_index'):
            st.session_state.pop(k, None)

    if uploaded is None or not 0 < uploaded.size <= limit:
        clear_media()
        if uploaded is not None:
            st.error('Ukuran file melebihi batas atau file kosong.')
        else:
            home(st, len(slots))
        return
    # Content identity; never keep a second raw copy of the entire video.
    with uploaded.getbuffer() as buf:
        digest = hashlib.sha256(buf).hexdigest()
    key = (mode, digest)
    if st.session_state.get('media_key') != key:
        clear_media()
        st.session_state['media_key'] = key
    params = (key, interval, start)
    if st.session_state.get('media_params') != params:
        st.session_state.pop('media_result', None)
        st.session_state['parking_frame_index'] = 0
        st.session_state['media_params'] = params

    try:
        cached = st.session_state.get('media_preview')
        preview_key = (key, start)
        if cached is None or cached[0] != preview_key:
            if mode == 'Gambar':
                frame = decode_image(uploaded.getvalue())
                check_dimensions(frame, config)
                preview = encode(draw_overlay(frame, slots))
                fps, n = None, None
            else:
                with open_video(uploaded) as cap:
                    fps, n = video_info(cap, config)
                    idx = round(start*fps)
                    if idx >= n:
                        raise ValueError('Waktu mulai berada di luar video.')
                    preview = encode(draw_overlay(read_frame(cap, idx, config), slots))
            cached = (preview_key, fps, n, preview)
            st.session_state['media_preview'] = cached
        _, fps, n, preview = cached
        with actions:
            if mode == 'Video':
                indices = sample_indices(fps, n, interval, start)
                st.caption(f'Durasi {compact_time(n/fps)} · {len(indices)} frame sampel')
            else:
                st.caption(f'{w} × {h} piksel · {len(slots)} slot')
            confirmed = st.checkbox('Posisi ROI sudah sesuai', key=f'confirm_{mode}_{digest}_{start}', help='Periksa garis kuning pada pratinjau. Untuk video, posisi ROI harus sesuai sepanjang sampel.')
            has_result = bool(st.session_state.get('media_result'))
            run = st.button('Proses ulang' if has_result else f'Proses {mode.lower()}', type='primary', width='stretch', disabled=not confirmed, key='process_media')
        if run:
            st.session_state.pop('media_result', None)
            with st.spinner('Memproses media dengan HOG-SVM...'):
                if mode == 'Gambar':
                    frame = decode_image(uploaded.getvalue())
                    overlay, free, busy = classify(frame, config, model)
                    results = [dict(index=0, second=0., original=encode(frame), annotated=encode(overlay,'.png'), free=free, busy=busy)]
                else:
                    bar = st.progress(0.0)
                    try:
                        with open_video(uploaded) as cap:
                            results = classify_video(cap, config, model, interval, start, lambda i,n:bar.progress(i/n))
                    finally:
                        bar.empty()
                st.session_state['media_result'] = results
                st.session_state['parking_frame_index'] = 0
            st.rerun()
    except (ValueError, OSError, cv2.error) as exc:
        st.session_state.pop('media_result', None)
        st.error(str(exc))
        return
    except Exception:
        st.session_state.pop('media_result', None)
        st.error('Pemrosesan gagal. Periksa file, codec, dan kompatibilitas model.')
        return

    results = st.session_state.get('media_result')
    if not results or not confirmed:
        page_heading(st, 'Periksa area parkir', 'Pastikan garis kuning mengikuti batas slot, lalu konfirmasi dan proses media melalui panel Pengaturan.')
        st.image(preview, width='stretch')
        return

    count = len(results)
    i = max(0, min(count-1, int(st.session_state.get('parking_frame_index',0))))
    r = results[i]
    page_heading(st, f'Hasil klasifikasi ({mode.lower()})', f'{count} frame berhasil diproses · interval {interval} detik' if mode == 'Video' else 'Prediksi keterisian slot parkir pada gambar yang diunggah.')
    metrics(st, r)

    def select_frame(j):
        st.session_state['parking_frame_index'] = max(0,min(count-1,j))

    if mode == 'Video':
        with st.container(border=True):
            prev, mid, nxt = st.columns([1,5,1], vertical_alignment='center')
            prev.button('←', key='frame_prev', help='Frame sebelumnya', disabled=i==0, on_click=select_frame, args=(i-1,), width='stretch')
            mid.markdown(f'<div style="text-align:center;font-weight:650">Frame {i+1} / {count} · {compact_time(r["second"])}</div>', unsafe_allow_html=True)
            nxt.button('→', key='frame_next', help='Frame berikutnya', disabled=i==count-1, on_click=select_frame, args=(i+1,), width='stretch')
            # Explicit key per active result: selecting thumbnails/arrows keeps the jump control in sync.
            jump_key = f'jump_{digest}_{interval}_{start}_{i}'
            def jump():
                select_frame(st.session_state[jump_key])
            st.selectbox('Lompat ke frame', range(count), index=i, format_func=lambda j:f'{j+1:02d} · {compact_time(results[j]["second"])}', key=jump_key, on_change=jump)

    with st.container(border=True):
        left, right = st.columns([3,2], vertical_alignment='center')
        with left:
            show = st.segmented_control('Tampilan gambar', ['Hasil klasifikasi','Gambar asli','Bandingkan'], default='Hasil klasifikasi', key='parking_view', label_visibility='collapsed', selection_mode='single') or 'Hasil klasifikasi'
        ext = 'jpg' if mode == 'Video' else 'png'
        right.download_button('Unduh hasil', r['annotated'], f'hasil_frame_{r["index"]:08d}.{ext}', f'image/{"jpeg" if ext=="jpg" else "png"}', width='stretch')
        if show == 'Bandingkan':
            a,b = st.columns(2)
            a.image(r['original'], caption='Gambar asli', width='stretch')
            b.image(r['annotated'], caption='Hasil klasifikasi', width='stretch')
        elif show == 'Gambar asli':
            st.image(r['original'], width='stretch')
        else:
            st.image(r['annotated'], width='stretch')
        legend(st)
        if mode == 'Video':
            st.caption('Pilih waktu pada thumbnail untuk berpindah frame.')
            # Only five thumbnails are decoded/displayed at a time.
            first = max(0,min(i-2,count-5))
            visible = list(range(first,min(count,first+5)))
            for col,j in zip(st.columns(len(visible)),visible):
                col.image(thumbnail(results[j]['annotated']), width='stretch')
                col.button(compact_time(results[j]['second']), key=f'thumb_{j}', type='primary' if j==i else 'secondary', on_click=select_frame, args=(j,), width='stretch', help=f'Frame {j+1} dari {count}')
    with st.expander('Periksa kesesuaian ROI'):
        st.caption('Pratinjau ROI kuning pada frame awal yang dipilih.')
        st.image(preview, width='stretch')
    st.caption('Hasil merupakan prediksi. Pada video, waktu dihitung dari indeks frame/FPS (nominal). Periksa kesesuaian ROI setiap frame.')


if __name__ == '__main__':
    main()

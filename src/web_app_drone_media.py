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


MAX_VIDEO_BYTES = 200 * 1024 * 1024
MAX_SAMPLES = 60
MAX_RESULT_BYTES = 48 * 1024 * 1024


@contextmanager
def open_video(uploaded):
    if not 0 < uploaded.size <= MAX_VIDEO_BYTES:
        raise ValueError('Ukuran video maksimum 200 MiB.')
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



def main():
    import streamlit as st
    st.set_page_config(page_title='Giri Loka | Parking', page_icon='🅿️', layout='wide', initial_sidebar_state='expanded')
    st.markdown('''<style>
    .block-container {max-width: 1480px; padding-top: 2.3rem; padding-bottom: 2rem;}
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap: .8rem;}
    [data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.24); border-radius: 12px; padding: .65rem .9rem;}
    [data-testid="stImage"] img {border-radius: 9px;}
    .parking-kicker {font-size: .74rem; letter-spacing: .13em; font-weight: 700; opacity: .67; margin-bottom: .2rem;}
    .parking-subtitle {opacity: .75; font-size: .91rem; margin: .1rem 0 .6rem;}
    .parking-legend {display:flex; gap: 1.2rem; flex-wrap: wrap; font-size: .88rem; margin: .3rem 0 .8rem;}
    .parking-dot {display:inline-block; width: .7rem; height: .7rem; border-radius: 2px; margin-right: .4rem;}
    .parking-empty {border: 1px dashed rgba(128,128,128,.55); border-radius: 14px; text-align: center; padding: 3.2rem 1rem; margin-top: 1rem;}
    .parking-empty h3 {margin: 0 0 .45rem; padding: 0;}
    .parking-empty p {opacity: .75; margin:0;}
    @media (max-width: 640px) {.block-container {padding-top: 2rem;} .parking-empty {padding: 2rem .8rem;}}
    </style>''', unsafe_allow_html=True)
    st.markdown('<div class="parking-kicker">GIRI LOKA · PARKING CLASSIFICATION</div>', unsafe_allow_html=True)
    st.title('Keterisian parkir')
    st.markdown('<div class="parking-subtitle">Unggah foto atau video drone untuk mengetahui prediksi slot kosong dan terisi.</div>', unsafe_allow_html=True)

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
        st.header('Pengaturan')
        mode = st.radio('Jenis media', ['Gambar', 'Video'], horizontal=True)
        allowed = ['jpg','jpeg','png'] if mode == 'Gambar' else ['mp4','mov','avi']
        limit = MAX_BYTES if mode == 'Gambar' else MAX_VIDEO_BYTES
        uploaded = st.file_uploader(f'Unggah {mode.lower()}', type=allowed, key=f'upload_{mode}', help=f'Maksimum {limit//(1024*1024)} MiB per file.')
        if mode == 'Video':
            interval = int(st.number_input('Interval frame (detik)', min_value=1, max_value=3600, value=30, step=10, help='Contoh 30: ambil satu frame setiap 30 detik.'))
            start = float(st.number_input('Mulai pada detik', min_value=0.0, value=0.0, step=1.0))
        else:
            interval, start = None, 0.0
        with st.expander('Petunjuk penggunaan'):
            st.write(f'Gunakan citra drone {w} × {h} piksel dari posisi, arah, dan zoom yang sesuai dengan anotasi {len(slots)} slot.')
            st.write('Periksa poligon kuning. Sistem tidak mencari atau melacak slot secara otomatis. Pada video, pastikan posisi kamera sesuai di setiap frame.')
            st.write(f'Video diproses sebagai gambar sampel, maksimal {MAX_SAMPLES} frame per proses; bukan video keluaran penuh.')
        st.caption('HOG-SVM · CNRPark · Perspective warp')

    def clear_media():
        for k in ('media_key', 'media_preview', 'media_result', 'media_params'):
            st.session_state.pop(k, None)

    if uploaded is None or not 0 < uploaded.size <= limit:
        clear_media()
        if uploaded is not None:
            st.error('Ukuran file melebihi batas atau file kosong.')
        else:
            st.markdown('<div class="parking-empty"><h3>Belum ada media</h3><p>Pilih gambar atau video melalui panel Pengaturan untuk memulai.</p></div>', unsafe_allow_html=True)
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
        if mode == 'Video':
            indices = sample_indices(fps, n, interval, start)
            with st.sidebar:
                st.caption(f'Durasi nominal {time_label(n/fps)} · {fps:.2f} FPS')
                st.write(f'**{len(indices)} frame** · {len(indices)*len(slots)} prediksi slot')
        else:
            with st.sidebar:
                st.caption(f'{w} × {h} piksel · {len(slots)} slot')
        with st.sidebar:
            confirmed = st.checkbox('Posisi ROI sudah sesuai', key=f'confirm_{mode}_{digest}_{start}', help='Periksa garis kuning pada pratinjau. Untuk video, posisi ROI harus sesuai sepanjang sampel.')
            run = st.button('Proses media', type='primary', use_container_width=True, disabled=not confirmed)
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
                st.session_state[f'frame_select_{digest}_{interval}_{start}'] = 0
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
        st.subheader('Pratinjau area parkir')
        st.caption('Periksa apakah garis kuning mengikuti batas slot. Konfirmasi melalui panel Pengaturan, lalu pilih Proses media.')
        st.image(preview, use_container_width=True)
        return

    heading, view = st.columns([2, 1])
    with heading:
        st.subheader('Hasil klasifikasi')
        if mode == 'Video':
            st.caption(f'{len(results)} frame berhasil diproses · interval {interval} detik')
        else:
            st.caption('1 gambar berhasil diproses')
    with view:
        show = st.radio('Tampilan gambar', ['Hasil', 'Asli', 'Bandingkan'], horizontal=True, label_visibility='collapsed', key=f'view_{digest}_{interval}_{start}')

    if mode == 'Video':
        selection_key = f'frame_select_{digest}_{interval}_{start}'
        if selection_key not in st.session_state or not 0 <= st.session_state[selection_key] < len(results):
            st.session_state[selection_key] = 0
        def move(delta):
            st.session_state[selection_key] = max(0, min(len(results)-1, st.session_state[selection_key]+delta))
        pos = st.session_state[selection_key]
        prev, selector, nxt = st.columns([1, 6, 1])
        with prev:
            st.button('←', key=f'prev_{selection_key}', help='Frame sebelumnya', disabled=pos==0, on_click=move, args=(-1,), use_container_width=True)
        with selector:
            i = st.selectbox('Waktu frame', list(range(len(results))), format_func=lambda j: f'{j+1}/{len(results)}  ·  {time_label(results[j]["second"])}', key=selection_key, label_visibility='collapsed')
        with nxt:
            st.button('→', key=f'next_{selection_key}', help='Frame berikutnya', disabled=pos==len(results)-1, on_click=move, args=(1,), use_container_width=True)
    else:
        i = 0
    r = results[i]
    total = r['free'] + r['busy']
    a,b,c = st.columns(3)
    a.metric('Total slot', total)
    b.metric('Prediksi kosong', r['free'])
    c.metric('Prediksi terisi', r['busy'])
    st.markdown('<div class="parking-legend"><span><i class="parking-dot" style="background:#00c800"></i>Kosong</span><span><i class="parking-dot" style="background:#ff0000"></i>Terisi</span></div>', unsafe_allow_html=True)
    if show == 'Bandingkan':
        a,b = st.columns(2)
        a.image(r['original'], caption='Gambar asli', use_container_width=True)
        b.image(r['annotated'], caption='Hasil klasifikasi', use_container_width=True)
    elif show == 'Asli':
        st.image(r['original'], use_container_width=True)
    else:
        st.image(r['annotated'], use_container_width=True)
    ext = 'jpg' if mode == 'Video' else 'png'
    st.download_button('Unduh hasil klasifikasi', r['annotated'], f'hasil_frame_{r["index"]:08d}.{ext}', f'image/{"jpeg" if ext=="jpg" else "png"}')
    with st.expander('Periksa kesesuaian ROI'):
        # The preview always represents the initial sampling frame, not the selected result.
        st.caption('Pratinjau ROI kuning pada frame awal yang dipilih.')
        st.image(preview, use_container_width=True)
    st.caption('Hasil merupakan prediksi. Untuk video, waktu dihitung dari indeks frame/FPS (nominal); periksa kesesuaian ROI setiap frame.')


if __name__ == '__main__':
    main()

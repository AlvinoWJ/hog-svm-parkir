"""Pilot comparison of ROI preprocessing on one frame; run from src/."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
from src.hog_features import preprocess_image, extract_hog

ROOT = Path(__file__).resolve().parents[2]
METHODS = ('bounding', 'masking', 'warp')


def crops(frame, points):
    p = np.asarray(points, dtype=np.int32)
    h, w = frame.shape[:2]
    if p.shape != (4, 2) or not cv2.isContourConvex(p) or cv2.contourArea(p) <= 0:
        raise ValueError(f'Poligon tidak valid: {points}')
    if np.any(p < 0) or np.any(p[:, 0] >= w) or np.any(p[:, 1] >= h):
        raise ValueError('ROI di luar frame.')
    x, y, bw, bh = cv2.boundingRect(p)
    bounding = frame[y:y+bh, x:x+bw].copy()
    mask = np.zeros((bh, bw), dtype=np.uint8)
    cv2.fillConvexPoly(mask, p - [x, y], 255)
    masking = cv2.bitwise_and(bounding, bounding, mask=mask)
    # Urutan pada JSON Giri Loka: kiri atas, kiri bawah, kanan bawah, kanan atas.
    tl, bl, br, tr = p.astype(np.float32)
    ww = max(2, round(max(np.linalg.norm(tr-tl), np.linalg.norm(br-bl))))
    hh = max(2, round(max(np.linalg.norm(bl-tl), np.linalg.norm(br-tr))))
    dst = np.float32([[0, 0], [0, hh-1], [ww-1, hh-1], [ww-1, 0]])
    warp = cv2.warpPerspective(frame, cv2.getPerspectiveTransform(p.astype(np.float32), dst), (ww, hh))
    return dict(zip(METHODS, (bounding, masking, warp)))


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Gagal menyimpan {path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rois', type=Path, default=ROOT/'data/annotations/giri_loka_rois.json')
    parser.add_argument('--video', type=Path, default=None)
    parser.add_argument('--model', type=Path, default=ROOT/'models/hog_svm_baseline.joblib')
    parser.add_argument('--frame', type=int, default=None)
    args = parser.parse_args()
    data = json.loads(args.rois.read_text(encoding='utf-8'))
    video = args.video or ROOT / data['video']
    index = data['frame_index'] if args.frame is None else args.frame
    if index < 0:
        raise ValueError('Indeks frame harus nonnegatif.')
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise OSError(f'Video tidak dapat dibuka: {video}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise OSError('Gagal menuju frame yang dipilih.')
        ok, frame = cap.read()
        if not ok:
            raise OSError(f'Gagal membaca frame {index}.')
    finally:
        cap.release()
    if frame.shape[:2] != (data['frame_height'], data['frame_width']):
        raise ValueError('Resolusi video tidak sesuai anotasi ROI.')
    bundle = joblib.load(args.model)  # Hanya gunakan model lokal yang dipercaya.
    model = bundle['model']
    expected = model.n_features_in_
    if expected != 1764 or set(model.classes_) != {0, 1}:
        raise ValueError('Model tidak sesuai konfigurasi HOG-SVM proyek.')
    out = ROOT/'outputs'/'roi_comparison'/f'frame_{index:06d}'
    out.mkdir(parents=True, exist_ok=True)
    rows, panels = [], []
    overlays = {m: frame.copy() for m in METHODS}
    for slot in data['slots']:
        sid = slot['id']
        points = np.asarray(slot['points'], dtype=np.int32)
        images = crops(frame, points)
        cells = []
        for method, image in images.items():
            gray = preprocess_image(image)
            feature = extract_hog(gray)
            if feature.shape != (expected,) or not np.isfinite(feature).all():
                raise ValueError(f'Fitur tidak valid: {sid}, {method}')
            pred = int(model.predict(feature.reshape(1, -1))[0])
            score = float(model.decision_function(feature.reshape(1, -1))[0])
            rows.append([index, sid, method, pred, f'{score:.6f}', ''])
            color = (0, 200, 0) if pred == 0 else (0, 0, 255)
            status = 'Kosong' if pred == 0 else 'Terisi'
            cv2.polylines(overlays[method], [points], True, color, 2)
            center = tuple(points.mean(axis=0).astype(int))
            cv2.putText(overlays[method], sid[-3:]+' '+str(pred), center, cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
            save_image(out/f'{sid}_{method}.png', gray)
            cell = np.full((166, 220, 3), 245, np.uint8)
            cell[26:154, 46:174] = cv2.cvtColor(cv2.resize(gray, (128,128), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
            cv2.putText(cell, f'{sid} {method}', (5, 17), cv2.FONT_HERSHEY_SIMPLEX, .48, (20,20,20), 1, cv2.LINE_AA)
            cv2.putText(cell, f'{status} ({pred})', (5, 164), cv2.FONT_HERSHEY_SIMPLEX, .4, (0,120,0) if pred == 0 else (0,0,190), 1, cv2.LINE_AA)
            cells.append(cell)
        panels.append(np.hstack(cells))
    for method, image in overlays.items():
        save_image(out/f'overview_{method}.jpg', image)
    save_image(out/'comparison.png', np.vstack(panels))
    with (out/'predictions.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['frame_index','slot_id','crop_method','prediction','decision_score','ground_truth'])
        writer.writerows(rows)
    print(f'Frame: {index}; FPS: {fps:.3f}; Slot: {len(data["slots"])}')
    print(f'Jumlah prediksi: {len(rows)}; fitur per citra: {expected}')
    print(f'Output: {out}')
    print('Belum menghitung akurasi: ground truth harus diverifikasi manual.')


if __name__ == '__main__':
    main()

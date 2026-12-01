"""Evaluate ROI methods with manually verified development labels.
Place beside preview_roi.py and hog_features.py in src/.
Commands: prepare, label, evaluate. Run only on development recordings.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, f1_score,
                             confusion_matrix)
from preview_roi import crops, METHODS, ROOT, save_image
from hog_features import preprocess_image, extract_hog

FIELDS = ['frame_index', 'second', 'slot_id', 'ground_truth']


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def frame_path(out, index):
    return out / 'frames' / f'frame_{index:06d}.png'


def load_frame(out, index, data):
    frame = cv2.imread(str(frame_path(out, index)))
    if frame is None or frame.shape[:2] != (data['frame_height'], data['frame_width']):
        raise ValueError(f'Frame {index} hilang atau resolusi berbeda.')
    return frame


def prepare(args):
    out = args.output
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Folder sudah berisi data: {out}. Gunakan --output baru agar label tidak tertimpa.')
    data = json.loads(args.rois.read_text(encoding='utf-8'))
    video = (args.video or ROOT / data['video']).resolve()
    slots = data['slots']
    if not slots or len({s['id'] for s in slots}) != len(slots):
        raise ValueError('ROI kosong atau ID slot duplikat.')
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise OSError(f'Video tidak dapat dibuka: {video}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps <= 0 or count <= 0:
            raise ValueError('Metadata FPS/jumlah frame tidak valid.')
        if args.samples < 1 or args.start < 0:
            raise ValueError('samples >= 1, start >= 0.')
        end = (count - 1) / fps if args.end is None else args.end
        if not np.isfinite(end) or end < args.start:
            raise ValueError('Rentang waktu tidak valid.')
        start_idx = int(np.ceil(args.start * fps))
        end_idx = min(count - 1, int(round(end * fps)))
        if start_idx > end_idx or args.samples > end_idx - start_idx + 1:
            raise ValueError('Rentang terlalu pendek untuk jumlah sampel.')
        indices = np.rint(np.linspace(start_idx, end_idx, args.samples)).astype(int)
        (out / 'frames').mkdir(parents=True, exist_ok=True)
        rows = []
        for idx in indices:
            idx = int(idx)
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, idx):
                raise OSError(f'Gagal seek frame {idx}.')
            ok, frame = cap.read()
            if not ok:
                raise OSError(f'Gagal membaca frame {idx}.')
            if frame.shape[:2] != (data['frame_height'], data['frame_width']):
                raise ValueError('Resolusi video berbeda dari anotasi.')
            # Validate all ROI geometry using the same helper as the pilot.
            for s in slots:
                crops(frame, s['points'])
            save_image(frame_path(out, idx), frame)
            rows.extend(dict(frame_index=idx, second=f'{idx/fps:.3f}', slot_id=s['id'], ground_truth='') for s in slots)
            print(f'Frame {idx} ({idx/fps:.2f}s) disimpan.')
    finally:
        cap.release()
    meta = dict(purpose='development_only', video=str(video), fps=fps,
                indices=[int(i) for i in indices], rois=data,
                note='Fixed ROI; verify camera alignment for every sampled frame.')
    (out/'session.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    write_csv(out/'ground_truth.csv', rows, FIELDS)
    print(f'{len(indices)} frame, {len(rows)} label. Output: {out}')


def load_session(out):
    meta = json.loads((out/'session.json').read_text(encoding='utf-8'))
    rows = read_csv(out/'ground_truth.csv')
    slots = {s['id']: s for s in meta['rois']['slots']}
    expected = {(i, sid) for i in meta['indices'] for sid in slots}
    seen = [(int(r['frame_index']), r['slot_id']) for r in rows]
    if len(seen) != len(expected) or set(seen) != expected:
        raise ValueError('ground_truth.csv tidak cocok dengan session.json.')
    for r in rows:
        r['ground_truth'] = r['ground_truth'].strip().lower()
        if r['ground_truth'] not in ('', '0', '1', 'x'):
            raise ValueError(f'Label tidak valid: {r}')
    return meta, rows, slots


def label_panel(frame, points, row, pos, total):
    h, w = frame.shape[:2]
    p = np.asarray(points, np.int32)
    annotated = frame.copy()
    cv2.polylines(annotated, [p], True, (0, 255, 255), 5)
    # Provide both full scene and an unmasked zoom, without model predictions.
    x,y,bw,bh = cv2.boundingRect(p)
    pad = max(20, int(max(bw,bh)*0.25))
    x0,y0,x1,y1 = max(0,x-pad),max(0,y-pad),min(w,x+bw+pad),min(h,y+bh+pad)
    zoom = annotated[y0:y1,x0:x1]
    canvas = np.full((720, 1280, 3), 35, np.uint8)
    def place(img, left, top, width, height):
        scale = min(width/img.shape[1], height/img.shape[0])
        nw,nh = max(1,round(img.shape[1]*scale)),max(1,round(img.shape[0]*scale))
        canvas[top:top+nh,left:left+nw] = cv2.resize(img,(nw,nh))
    place(annotated, 10, 75, 850, 520)
    place(zoom, 875, 75, 395, 520)
    lines = [f'{pos+1}/{total} | Frame {row["frame_index"]} | {row["second"]}s | {row["slot_id"]} | Label: {row["ground_truth"] or "-"}',
             '0 = kosong | 1 = terisi | X = tidak pasti / ROI tidak valid | B = kembali | N = lewati | Q = simpan & keluar']
    cv2.putText(canvas, lines[0], (12, 35), cv2.FONT_HERSHEY_SIMPLEX, .8, (255,255,255), 2, cv2.LINE_AA)
    cv2.putText(canvas, lines[1], (12, 665), cv2.FONT_HERSHEY_SIMPLEX, .57, (255,255,255), 1, cv2.LINE_AA)
    return canvas


def label(args):
    out = args.output
    meta, rows, slots = load_session(out)
    first = next((i for i,r in enumerate(rows) if not r['ground_truth']), None)
    if first is None and not args.review:
        print('Semua label sudah terisi. Gunakan label --review untuk mengubah label.'); return
    pos = 0 if args.review else first
    name = 'Ground truth Giri Loka (tanpa prediksi)'
    cached_index, frame = None, None
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(name, 1280, 720)
    try:
        while pos < len(rows):
            row = rows[pos]
            index = int(row['frame_index'])
            if index != cached_index:
                frame = load_frame(out, index, meta['rois'])
                cached_index = index
            cv2.imshow(name, label_panel(frame, slots[row['slot_id']]['points'], row, pos, len(rows)))
            key = cv2.waitKey(0) & 255
            if key in (ord('q'),ord('Q'),27): break
            if key in (ord('b'),ord('B')): pos=max(0,pos-1); continue
            if key in (ord('n'),ord('N')): pos+=1; continue
            if key in (ord('0'),ord('1'),ord('x'),ord('X')):
                row['ground_truth']=chr(key).lower()
                write_csv(out/'ground_truth.csv', rows, FIELDS)
                pos+=1
    finally:
        cv2.destroyAllWindows()
    counts={k:sum(r['ground_truth']==k for r in rows) for k in ('0','1','x','')}
    print(f'Kosong={counts["0"]}, terisi={counts["1"]}, tidak pasti={counts["x"]}, belum dilabel={counts[""]}.')


def evaluate(args):
    out=args.output
    meta, rows, slots=load_session(out)
    if any(not r['ground_truth'] for r in rows):
        raise ValueError('Masih ada label kosong. Selesaikan anotasi; gunakan X jika tidak dapat dipastikan.')
    valid=[r for r in rows if r['ground_truth'] in ('0','1')]
    if {r['ground_truth'] for r in valid} != {'0','1'}:
        raise ValueError('Evaluasi membutuhkan contoh kedua kelas yang valid.')
    model=joblib.load(args.model)['model']
    if model.n_features_in_ != 1764 or list(model.classes_) != [0,1]:
        raise ValueError('Model tidak cocok dengan HOG-SVM 1764 fitur dan label 0/1.')
    cached_index, frame = None, None
    results=[]
    for r in valid:
        idx=int(r['frame_index'])
        if idx != cached_index:
            frame=load_frame(out,idx,meta['rois']); cached_index=idx
        for method, image in crops(frame, slots[r['slot_id']]['points']).items():
            feat=np.asarray(extract_hog(preprocess_image(image)))
            if feat.shape != (1764,) or not np.isfinite(feat).all():
                raise ValueError(f'Fitur tidak valid: {r}, {method}')
            X=feat.reshape(1,-1)
            results.append(dict(**r,crop_method=method,prediction=int(model.predict(X)[0]),decision_score=float(model.decision_function(X)[0])))
    summaries=[]
    for m in METHODS:
        subset=[r for r in results if r['crop_method']==m]
        y=[int(r['ground_truth']) for r in subset]; pred=[r['prediction'] for r in subset]
        tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
        summaries.append(dict(method=m,n=len(y),correct=tn+tp,accuracy=accuracy_score(y,pred),
                              balanced_accuracy=balanced_accuracy_score(y,pred),
                              precision_occupied=precision_score(y,pred,zero_division=0),
                              recall_occupied=recall_score(y,pred,zero_division=0),
                              f1_occupied=f1_score(y,pred,zero_division=0),
                              macro_f1=f1_score(y,pred,average='macro',zero_division=0),
                              tn=tn,fp=fp,fn=fn,tp=tp))
    write_csv(out/'predictions.csv',results,FIELDS+['crop_method','prediction','decision_score'])
    write_csv(out/'metrics.csv',summaries,list(summaries[0]))
    report=dict(purpose='development_only',n_frames=len(meta['indices']),n_total=len(rows),n_valid=len(valid),
                n_excluded=len(rows)-len(valid),model=str(args.model.resolve()),
                model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),metrics=summaries)
    (out/'evaluation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'Valid: {len(valid)}/{len(rows)}; X dikeluarkan: {len(rows)-len(valid)}')
    for s in summaries:
        print(f'{s["method"]:10s} | accuracy={s["accuracy"]:.2%} | macro F1={s["macro_f1"]:.2%} | FP={s["fp"]} FN={s["fn"]}')
    print(f'Output: {out / "metrics.csv"}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='command',required=True)
    for name,func in [('prepare',prepare),('label',label),('evaluate',evaluate)]:
        p=subs.add_parser(name)
        p.add_argument('--output',type=Path,default=ROOT/'outputs/roi_method_evaluation/dev_01')
        p.set_defaults(func=func)
        if name=='prepare':
            p.add_argument('--rois',type=Path,default=ROOT/'data/annotations/giri_loka_rois.json')
            p.add_argument('--video',type=Path)
            p.add_argument('--samples',type=int,default=15)
            p.add_argument('--start',type=float,default=5)
            p.add_argument('--end',type=float)
        elif name=='label':
            p.add_argument('--review',action='store_true')
        else:
            p.add_argument('--model',type=Path,default=ROOT/'models/hog_svm_baseline.joblib')
    args=parser.parse_args(); args.func(args)


if __name__=='__main__':
    main()

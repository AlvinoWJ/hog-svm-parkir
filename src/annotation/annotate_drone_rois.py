"""Place beside annotate_rois.py in src/. Reuses its annotation UI."""
import cv2
from . import annotate_rois as roi

ROOT = roi.ROOT
roi.DEFAULT_VIDEO = ROOT / 'data/raw/giri-loka/drone/parkir_drone.mp4'
roi.CONFIG_FILE = ROOT / 'data/annotations/giri_loka_drone_rois.json'
roi.OVERVIEW_FILE = ROOT / 'outputs/drone/roi_overview.jpg'
roi.CROP_DIR = ROOT / 'outputs/drone/roi_crops'
roi.WINDOW = 'Anotasi ROI - Drone Giri Loka'
REFERENCE = ROOT / 'outputs/drone/reference_frame.jpg'
original_save = roi.save_annotations


def save_with_reference(frame, slots, video_path, frame_index, second):
    saved = original_save(frame, slots, video_path, frame_index, second)
    if saved:
        if not cv2.imwrite(str(REFERENCE), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f'Gagal menyimpan gambar referensi: {REFERENCE}')
        print(f'Gambar asli untuk web: {REFERENCE}')
    return saved


roi.save_annotations = save_with_reference

if __name__ == '__main__':
    roi.main()

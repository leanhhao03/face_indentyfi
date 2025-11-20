import cv2
import mediapipe as mp
import os
from utils import ensure_dir, save_img_array
import numpy as np

mp_face = mp.solutions.face_detection
mp_face_mesh = mp.solutions.face_mesh

def extract_faces_from_image(img_path, out_dir, only_first=True, size=(224,224)):
    ensure_dir(out_dir)
    img = cv2.imread(img_path)
    if img is None:
        return 0
    with mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5) as detector:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = detector.process(rgb)
        count = 0
        if results.detections:
            for det in results.detections:
                bbox = det.location_data.relative_bounding_box
                h, w, _ = img.shape
                x1 = int(bbox.xmin * w)
                y1 = int(bbox.ymin * h)
                bw = int(bbox.width * w)
                bh = int(bbox.height * h)
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x1 + bw)
                y2 = min(h, y1 + bh)
                face = img[y1:y2, x1:x2]
                if face.size == 0:
                    continue
                face = cv2.resize(face, size)
                out_path = os.path.join(out_dir, f"{os.path.basename(img_path).split('.')[0]}_{count}.jpg")
                save_img_array(cv2.cvtColor(face, cv2.COLOR_BGR2RGB), out_path)
                print(f"Saved {out_path}")  
                count += 1
                if only_first:
                    break
        return count

def batch_process(input_dir, out_base, label=None):
    # if label provided, store in out_base/label/*.jpg
    for root, _, files in os.walk(input_dir):
        for f in files:
            if f.lower().endswith(('.jpg','.png','.jpeg')):
                in_path = os.path.join(root, f)
                out_dir = out_base if label is None else os.path.join(out_base, label)
                ensure_dir(out_dir)
                extract_faces_from_image(in_path, out_dir)

if __name__ == "__main__":
    # python preprocess.py <input_dir> <out_dir> <label_optional>
    import sys
    if len(sys.argv) < 3:
        print("Usage: python preprocess.py <input_dir> <out_dir> [label]")
        sys.exit(1)
    input_dir = sys.argv[1]
    out_dir = sys.argv[2]
    label = sys.argv[3] if len(sys.argv) > 3 else None
    batch_process(input_dir, out_dir, label)
    print("Done")

import cv2
import numpy as np
from PIL import Image
import os

def load_img(path, target_size=(224,224)):
    img = Image.open(path).convert('RGB')
    img = img.resize(target_size)
    arr = np.array(img).astype('float32') / 255.0
    return arr

def save_img_array(arr, path):
    img = (arr * 255).astype('uint8')
    Image.fromarray(img).save(path)

def ensure_dir(d):
    if not os.path.exists(d):
        os.makedirs(d)

def preprocess_for_model(face_img, size=(224,224)):
    # face_img: BGR (OpenCV) or RGB? assume RGB
    if isinstance(face_img, np.ndarray):
        # if BGR -> convert outside before call
        img = cv2.resize(face_img, size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.shape[2]==3 else img
        arr = img.astype('float32') / 255.0
        return arr
    else:
        raise ValueError("face_img must be numpy array")

import insightface
import numpy as np
import cv2
from sklearn.svm import SVC
import joblib
import os

# load insightface model (ArcFace)
# note insightface provides ready models; we'll use the default ONNX / model zoo loader
from insightface import model_zoo

class FaceRecognizer:
    def __init__(self, svm_path="models/svm_recog.pkl"):
        self.embedder = model_zoo.get_model('arcface_r100_v1')  # heavy; if too big, use r50
        self.embedder.prepare(ctx_id=-1)  # CPU mode
        self.svm_path = svm_path
        self.clf = None
        if os.path.exists(svm_path):
            self.clf = joblib.load(svm_path)
            print("Loaded SVM from", svm_path)
        else:
            print("SVM not found, run training script to build svm_recog.pkl")

    def get_embedding(self, face_rgb):
        # face_rgb: HxWx3 RGB, aligned crop, 112x112 recommended
        img = cv2.resize(face_rgb, (112,112))
        emb = self.embedder.get_embedding(img)  # returns 512-D
        return emb

    def predict(self, face_rgb):
        emb = self.get_embedding(face_rgb)
        if self.clf is None:
            return None, None
        probs = self.clf.predict_proba([emb])[0]
        idx = np.argmax(probs)
        name = self.clf.classes_[idx]
        return name, float(probs[idx])

# Utility to train SVM from a folder of person subfolders (data/recog/<person>/*.jpg)
def train_svm_from_folder(data_dir="data/recog", out_path="models/svm_recog.pkl"):
    embedder = model_zoo.get_model('arcface_r100_v1')
    embedder.prepare(ctx_id=-1)
    X = []
    y = []
    for person in os.listdir(data_dir):
        pdir = os.path.join(data_dir, person)
        if not os.path.isdir(pdir):
            continue
        for f in os.listdir(pdir):
            if f.lower().endswith(('.jpg','.png','.jpeg')):
                path = os.path.join(pdir, f)
                img = cv2.imread(path)
                if img is None:
                    continue
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                try:
                    emb = embedder.get_embedding(cv2.resize(rgb,(112,112)))
                except Exception as e:
                    print("embed error", path, e)
                    continue
                X.append(emb)
                y.append(person)
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    clf = SVC(kernel='linear', probability=True)
    clf.fit(X, y)
    # save with joblib
    joblib.dump(clf, out_path)
    print("Saved SVM to", out_path)

if __name__ == "__main__":
    # train utility
    import sys
    if len(sys.argv)>1 and sys.argv[1]=="train":
        train_svm_from_folder()
    else:
        fr = FaceRecognizer()
        # usage demo: load sample image
        # img = cv2.imread('sample.jpg'); rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # print(fr.predict(rgb))

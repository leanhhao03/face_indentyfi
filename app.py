from flask import Flask, render_template, Response, jsonify
import cv2
import mediapipe as mp
from utils import preprocess_for_model
import numpy as np
import tensorflow as tf
import time
from face_recog import FaceRecognizer
import os

app = Flask(__name__)

# load models
EMOTION_MODEL_PATH = "models/emotion_model.h5"
SPOOF_MODEL_PATH = "models/spoof_model.h5"

emotion_model = None
spoof_model = None
if os.path.exists(EMOTION_MODEL_PATH):
    emotion_model = tf.keras.models.load_model(EMOTION_MODEL_PATH)
    print("Loaded emotion model")
else:
    print("Emotion model not found; run train_emotion.py")

if os.path.exists(SPOOF_MODEL_PATH):
    spoof_model = tf.keras.models.load_model(SPOOF_MODEL_PATH)
    print("Loaded spoof model")
else:
    print("Spoof model not found; run train_spoof.py")

face_recognizer = FaceRecognizer()

mp_face = mp.solutions.face_detection

# emotion labels (adapt if your dataset different)
EMO_LABELS = ['angry','disgust','fear','happy','sad','surprise','neutral']

cap = cv2.VideoCapture(0)

def gen_frames():
    with mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5) as detector:
        while True:
            success, frame = cap.read()
            if not success:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = detector.process(rgb)
            if results.detections:
                for det in results.detections:
                    bbox = det.location_data.relative_bounding_box
                    h, w, _ = frame.shape
                    x1 = max(0, int(bbox.xmin * w))
                    y1 = max(0, int(bbox.ymin * h))
                    bw = int(bbox.width * w)
                    bh = int(bbox.height * h)
                    x2 = min(w, x1 + bw)
                    y2 = min(h, y1 + bh)
                    face = frame[y1:y2, x1:x2]
                    if face.size == 0:
                        continue
                    # prepare for models
                    face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                    # Emotion
                    emotion_text = "N/A"
                    if emotion_model is not None:
                        em_in = cv2.resize(face_rgb, (224,224)).astype('float32')/255.0
                        em_pred = emotion_model.predict(np.expand_dims(em_in,0))[0]
                        idx = np.argmax(em_pred)
                        emotion_text = EMO_LABELS[idx] if idx < len(EMO_LABELS) else str(idx)
                    # Spoof
                    spoof_text = "N/A"
                    if spoof_model is not None:
                        sp_in = cv2.resize(face_rgb, (224,224)).astype('float32')/255.0
                        sp_pred = spoof_model.predict(np.expand_dims(sp_in,0))[0][0]
                        spoof_text = "Real" if sp_pred > 0.5 else "Fake"
                    # Recog
                    name_text = "Unknown"
                    prob = 0.0
                    try:
                        name, prob = face_recognizer.predict(face_rgb)
                        if name is not None:
                            name_text = f"{name} ({prob:.2f})"
                    except Exception as e:
                        # embedding may fail for small faces
                        pass

                    # draw
                    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                    cv2.putText(frame, name_text, (x1, y1-30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                    cv2.putText(frame, emotion_text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
                    cv2.putText(frame, spoof_text, (x1, y2+20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255) if spoof_text=="Fake" else (0,255,0), 2)
            # encode
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return """
    <html>
      <head><title>Face Demo</title></head>
      <body>
        <h1>Face Recognition + Emotion + Anti-spoof (CPU)</h1>
        <img src="/video_feed">
      </body>
    </html>
    """

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=False)

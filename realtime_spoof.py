import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model
from utils import preprocess_for_model

MODEL_PATH = "face_pj/models/spoof_model.h5"
model = load_model(MODEL_PATH)
print("Loaded spoof detection model.")

# Sử dụng Mediapipe Face Detection
mp_face = mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.5)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")


REAL_THRESH = 0.6
SPOOF_THRESH = 0.4

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = mp_face.process(rgb_frame)

    if results.detections:
        for det in results.detections:
            bbox = det.location_data.relative_bounding_box
            h, w, _ = frame.shape
            x1 = int(bbox.xmin * w)
            y1 = int(bbox.ymin * h)
            bw = int(bbox.width * w)
            bh = int(bbox.height * h)

            # Crop face
            face = frame[y1:y1+bh, x1:x1+bw]
            if face.size != 0:
                # Preprocess & predict
                face_input = np.expand_dims(preprocess_for_model(face), axis=0)
                pred = model.predict(face_input, verbose=0)[0][0]

                # Xác định label & màu
                if pred >= REAL_THRESH:
                    label = "REAL"
                    color = (0, 255, 0)
                elif pred <= SPOOF_THRESH:
                    label = "SPOOF"
                    color = (0, 0, 255)
                else:
                    label = "UNCERTAIN"
                    color = (0, 255, 255)

                # Hiển thị label + xác suất
                label_text = f"{label} ({pred*100:.1f}%)"
                cv2.rectangle(frame, (x1, y1), (x1+bw, y1+bh), color, 2)
                cv2.putText(frame, label_text, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imshow("Realtime Spoof Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

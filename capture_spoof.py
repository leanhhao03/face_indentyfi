import cv2
import os

os.makedirs("face_pj/data/spoof/fake", exist_ok=True)

cap = cv2.VideoCapture(0)
count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Capture SPOOF (press S to save)", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        cv2.imwrite(f"face_pj/data/spoof/fake/spoof_{count}.jpg", frame)
        print("Saved SPOOF:", count)
        count += 1

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

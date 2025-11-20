import cv2
import os

os.makedirs("face_pj/data/spoof/real", exist_ok=True)

cap = cv2.VideoCapture(0)
count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Capture REAL face (press S to save)", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):  
        cv2.imwrite(f"face_pj/data/spoof/real/real_{count}.jpg", frame)
        print("Saved REAL:", count)
        count += 1

    if key == ord('q'): 
        break

cap.release()
cv2.destroyAllWindows()


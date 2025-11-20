# Face Project - Multitask + Anti-spoofing (CPU)

## Yêu cầu
- Python 3.8+
- CPU (không cần GPU)

## Cài đặt
1. Tạo virtualenv (khuyến nghị)
2. `pip install -r requirements.txt`

## Chuẩn bị dữ liệu
- Đặt ảnh face đã crop vào:
  - `data/emotion/<label>/*.jpg`  (ví dụ happy, sad...)
  - `data/spoof/real/*` và `data/spoof/fake/*`
  - `data/recog/<person>/*.jpg` cho nhận diện tên

Bạn có thể dùng `preprocess.py` để trích mặt từ ảnh gốc:
`python preprocess.py <input_dir> <out_dir> [label]`

## Train
1. Train emotion:
`python train_emotion.py`
2. Train spoof:
`python train_spoof.py`
3. Train SVM cho nhận diện:
`python face_recog.py train` (sử dụng data/recog)

## Chạy demo
`python app.py`
Mở browser: http://localhost:5000

## Ghi chú
- Để tăng tốc trên CPU: giảm batch, dùng MobileNetV2 frozen base.
- Nếu insightface model nặng, thử thay `arcface_r50` hoặc dùng lightweight embedding.

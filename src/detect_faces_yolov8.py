import os
import sys
import cv2
from ultralytics import YOLO

# ======== Command Line Arguments =========
# Usage: python detect_yolov8.py <input_folder> <output_folder> <model_path>
if len(sys.argv) != 4:
    print("Usage: python detect_yolov8.py <input_folder> <output_folder> <model_path>")
    sys.exit(1)

input_folder = sys.argv[1]
output_folder = sys.argv[2]
model_path = sys.argv[3]

os.makedirs(output_folder, exist_ok=True)

# ======== Load YOLOv8 Model =========
model = YOLO(model_path)

# ======== Helper: Process Images =========
def process_image(filepath):
    results = model(filepath)
    # Get annotated image
    annotated_img = results[0].plot()
    output_path = os.path.join(output_folder, os.path.basename(filepath))
    cv2.imwrite(output_path, annotated_img)
    print(f"[Image] Processed: {os.path.basename(filepath)}")

# ======== Helper: Process Videos =========
def process_video(filepath):
    cap = cv2.VideoCapture(filepath)
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out_path = os.path.join(output_folder, f"{os.path.splitext(os.path.basename(filepath))[0]}_out.avi")
    out = cv2.VideoWriter(out_path, fourcc, 20.0, (int(cap.get(3)), int(cap.get(4))))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        # YOLOv8 expects images in RGB format
        results = model(frame[..., ::-1])  # BGR -> RGB
        annotated_frame = results[0].plot()
        out.write(annotated_frame)
    
    cap.release()
    out.release()
    print(f"[Video] Processed: {os.path.basename(filepath)}")

# ======== Process All Files =========
for filename in os.listdir(input_folder):
    filepath = os.path.join(input_folder, filename)
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        process_image(filepath)
    elif filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        process_video(filepath)

print("All files processed! Output saved in:", output_folder)

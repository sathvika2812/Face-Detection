import cv2
import dlib
import os
import sys
from mtcnn import MTCNN

# ======= COMMAND LINE ARGUMENTS =======
# python detect_faces.py <input_folder> <method> <output_folder>
if len(sys.argv) != 4:
    print("Usage: python detect_faces.py <input_folder> <method> <output_folder>")
    sys.exit(1)

input_folder = sys.argv[1]       
method = sys.argv[2].lower()     # 'dlib', 'mtcnn', or 'haar'
output_dir = sys.argv[3]          # output folder

os.makedirs(output_dir, exist_ok=True)

# ======= INITIALIZE DETECTORS =======
if method == "dlib":
    detector = dlib.get_frontal_face_detector()
elif method == "mtcnn":
    detector = MTCNN()
elif method == "haar":
    detector = cv2.CascadeClassifier('models/haarcascade_frontalface_default.xml')
else:
    raise ValueError("Invalid method! Choose from: dlib, mtcnn, haar")

# ======= FACE DETECTION FUNCTION =======
def detect_faces(image):
    if method == "dlib":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = detector(gray)
        for face in faces:
            x, y, w, h = face.left(), face.top(), face.width(), face.height()
            cv2.rectangle(image, (x, y), (x+w, y+h), (0,255,0), 2)
    elif method == "mtcnn":
        faces = detector.detect_faces(image)
        for face in faces:
            x, y, w, h = face['box']
            cv2.rectangle(image, (x, y), (x+w, y+h), (0,0,255), 2)
    elif method == "haar":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            cv2.rectangle(image, (x, y), (x+w, y+h), (255,0,0), 2)
    return image

# ======= PROCESS FILES =======
for filename in os.listdir(input_folder):
    filepath = os.path.join(input_folder, filename)
    
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        img = cv2.imread(filepath)
        out_img = detect_faces(img)
        cv2.imwrite(os.path.join(output_dir, filename), out_img)
        print(f"[Image] Processed: {filename}")
        
    elif filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        cap = cv2.VideoCapture(filepath)
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out_path = os.path.join(output_dir, f"{os.path.splitext(filename)[0]}_out.avi")
        out = cv2.VideoWriter(out_path, fourcc, 20.0,
                              (int(cap.get(3)), int(cap.get(4))))
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            out.write(detect_faces(frame))
        cap.release()
        out.release()
        print(f"[Video] Processed: {filename}")

print("All files processed! Output saved in:", output_dir)

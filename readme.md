Problem Statement - Detect Faces in the Images/Videos
# Create Environment :
python -m venv face_detection
# Install Requirements :
pip install -r requirements.txt


# if any error download dlib 
# Install CMake and build essentials
sudo apt update
sudo apt install -y cmake build-essential

# Optional: Python dev headers
sudo apt install -y python3-dev

# Then install dlib via pip
pip install dlib

# run 
python detect_faces.py <input_folder> <method> <output_folder>

# yolov8 models download link 
https://github.com/YapaLab/yolo-face?tab=readme-ov-file
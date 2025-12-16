import cv2
import numpy as np
import mediapipe as mp
import os
from datetime import datetime

# =========================
# MediaPipe FaceMesh Setup
# =========================
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(
    static_image_mode=False,   # IMPORTANT for video
    max_num_faces=1,
    refine_landmarks=True
)

# =========================
# Load Known Faces
# =========================
IMAGE_PATH = "C:\\Users\\ARIJIT\\Downloads\\Attendance_System_Us\\Attendance_System_Us\\Images_Attendance"
images = []
classNames = []

if not os.path.exists(IMAGE_PATH):
    raise Exception("Images_Attendance folder not found")

for file in os.listdir(IMAGE_PATH):
    img = cv2.imread(f"{IMAGE_PATH}/{file}")
    if img is not None:
        images.append(img)
        classNames.append(os.path.splitext(file)[0])

print("[INFO] Loaded faces:", classNames)

# =========================
# Face Encoding
# =========================
def get_face_encoding(img):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(img_rgb)

    if not result.multi_face_landmarks:
        return None

    landmarks = result.multi_face_landmarks[0]
    encoding = []

    for lm in landmarks.landmark:
        encoding.extend([lm.x, lm.y, lm.z])

    return np.array(encoding)

def encode_known_faces(images):
    encodings = []
    for img in images:
        enc = get_face_encoding(img)
        if enc is not None:
            encodings.append(enc)
    return encodings

encodeListKnown = encode_known_faces(images)
print("[INFO] Face encodings ready")

# =========================
# Attendance Logic
# =========================
def markAttendance(name):
    file_exists = os.path.exists("Attendance.csv")

    with open("Attendance.csv", "a+") as f:
        if not file_exists:
            f.write("Name,Time,Date\n")

        f.seek(0)
        names = [line.split(",")[0] for line in f.readlines()]

        if name not in names:
            now = datetime.now()
            f.write(f"{name},{now.strftime('%H:%M:%S')},{now.strftime('%d/%m/%Y')}\n")

# =========================
# Face Recognition API
# =========================
THRESHOLD = 1.3

def recognize_face(frame):
    encoding = get_face_encoding(frame)
    if encoding is None:
        return None

    distances = np.linalg.norm(encodeListKnown - encoding, axis=1)
    min_index = np.argmin(distances)

    if distances[min_index] < THRESHOLD:
        name = classNames[min_index].upper()
        markAttendance(name)
        return name

    return None

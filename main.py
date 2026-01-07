import cv2
import numpy as np
import os
import face_recognition as fr
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware # Required for web
from datetime import datetime
from fastapi.responses import FileResponse
import csv

app = FastAPI()


@app.get("/")
async def main():
    return FileResponse("index.html")

    
# --- NEW: ALLOW BROWSER ACCESS (CORS) ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

PATH = "images"
CSV_FILE = "attendance.csv"

# --- 1. PRE-LOAD AND ENCODE KNOWN FACES ---
images = []
class_names = []
if not os.path.exists(PATH):
    os.makedirs(PATH)

for i in os.listdir(PATH):
    imgpath = os.path.join(PATH, i)
    current_img = cv2.imread(imgpath)
    if current_img is not None:
        images.append(current_img)
        class_names.append(i.split(".")[0])

def face_encoding(images_list):
    encode_list = []
    for img in images_list:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodings = fr.face_encodings(img_rgb)
        if encodings:
            encode_list.append(encodings[0])
    return encode_list

print("Encoding faces... please wait.")
encode_list_knownface = face_encoding(images)
print(f"Encoding complete! Loaded {len(class_names)} faces.")

# --- 2. ATTENDANCE LOGGING LOGIC ---
def log_attendance(name):
    file_exists = os.path.isfile(CSV_FILE)
    with open(CSV_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Name", "Time"])
        time_now = datetime.now().strftime("%H:%M:%S")
        writer.writerow([name, time_now])

# --- 3. THE API ENDPOINT ---
@app.post("/recognize")
async def recognize_face(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # Optimization: Resize for faster recognition
    img_small = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    img_rgb = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)
    
    face_locs = fr.face_locations(img_rgb)
    face_encodes = fr.face_encodings(img_rgb, face_locs)
    
    detected_names = []

    for encode in face_encodes:
        matches = fr.compare_faces(encode_list_knownface, encode)
        distance = fr.face_distance(encode_list_knownface, encode)
        
        if len(distance) > 0:
            index = np.argmin(distance)
            if matches[index]:
                name = class_names[index].upper()
                log_attendance(name)
            else:
                name = "UNKNOWN"
            detected_names.append(name)

    return {
        "status": "success",
        "detected": detected_names,
        "count": len(detected_names)
    }
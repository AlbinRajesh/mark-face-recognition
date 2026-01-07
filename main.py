import cv2
import numpy as np
import os
import face_recognition as fr
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from datetime import datetime
import mysql.connector
import csv

app = FastAPI()

# --- 1. MIDDLEWARE ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 2. CONFIGURATION ---
CSV_FILE = "attendance.csv"

def get_db_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="root", 
        database="attendance_db"
    )

# --- 3. PAGE ROUTES ---
@app.get("/")
async def serve_welcome():
    return FileResponse("welcome.html")

@app.get("/attendance")
async def serve_attendance():
    return FileResponse("index.html")

@app.get("/upload")
async def serve_upload():
    return FileResponse("upload.html")

# --- 4. ATTENDANCE LOGIC ---
def log_attendance(name):
    file_exists = os.path.isfile(CSV_FILE)
    with open(CSV_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Name", "Time"])
        time_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        writer.writerow([name, time_now])

# --- 5. REGISTER ENDPOINT (Cleaned up) ---
@app.post("/register")
async def register_person(name: str = Form(...), file: UploadFile = File(...)):
    try:
        clean_name = name.strip().lower()
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None: return {"status": "error", "message": "Invalid image"}

        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodings = fr.face_encodings(rgb_img)

        if not encodings: return {"status": "error", "message": "No face detected"}

        face_encoding_bytes = encodings[0].tobytes()

        db = get_db_connection()
        cursor = db.cursor()
        query = """
            INSERT INTO known_faces (name, encoding) 
            VALUES (%s, %s) 
            ON DUPLICATE KEY UPDATE encoding = VALUES(encoding)
        """
        cursor.execute(query, (clean_name, face_encoding_bytes))
        db.commit()
        action = "updated" if cursor.rowcount == 2 else "registered"
        cursor.close()
        db.close()

        return {"status": "success", "message": f"{clean_name.title()} {action}!"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

# --- 6. RECOGNIZE ENDPOINT (The logic for index.html) ---
@app.post("/recognize")
async def recognize_person(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Optimize: Resize for faster recognition
        small_img = cv2.resize(img, (0, 0), fx=0.25, fy=0.25)
        rgb_small_img = cv2.cvtColor(small_img, cv2.COLOR_BGR2RGB)
        
        face_encodings = fr.face_encodings(rgb_small_img)
        
        db = get_db_connection()
        cursor = db.cursor()
        cursor.execute("SELECT name, encoding FROM known_faces")
        rows = cursor.fetchall()
        cursor.close()
        db.close()

        known_names = []
        known_encodes = []
        for name, enc_bytes in rows:
            known_names.append(name)
            known_encodes.append(np.frombuffer(enc_bytes, dtype=np.float64))

        detected_names = []
        for face_encoding in face_encodings:
            if len(known_encodes) > 0:
                # Tolerance 0.5 for better accuracy
                matches = fr.compare_faces(known_encodes, face_encoding, tolerance=0.5)
                name = "UNKNOWN"
                if True in matches:
                    first_match_index = matches.index(True)
                    name = known_names[first_match_index]
                    log_attendance(name)
                detected_names.append(name)

        return {"status": "success", "detected": detected_names}
    except Exception as e:
        return {"status": "error", "message": str(e)}

# --- 7. SERVER START ---
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
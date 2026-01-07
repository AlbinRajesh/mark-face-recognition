import cv2
import numpy as np
import os
import face_recognition as fr
from fastapi import FastAPI, UploadFile, File, Form  # Added Form here
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from datetime import datetime
import mysql.connector
import csv
import io

app = FastAPI()

# --- 1. MIDDLEWARE (Must be defined before routes) ---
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
        password="root",  # Ensure this matches your MySQL password
        database="attendance_db"
    )

# --- 3. PAGE ROUTES ---
# The Home/Welcome Page
@app.get("/")
async def serve_welcome():
    return FileResponse("welcome.html")

# The Live Camera Page (Linked to /attendance)
@app.get("/attendance")
async def serve_attendance():
    return FileResponse("index.html")

#  The Registration Page (Linked to /upload)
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
        time_now = datetime.now().strftime("%H:%M:%S")
        writer.writerow([name, time_now])

# --- 5. REGISTER ENDPOINT (To MySQL) ---
@app.post("/register")
async def register_person(name: str = Form(...), file: UploadFile = File(...)):
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return {"status": "error", "message": "Invalid image file."}

        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodings = fr.face_encodings(rgb_img)

        if not encodings:
            return {"status": "error", "message": "No face detected in the photo."}

        face_encoding_bytes = encodings[0].tobytes()

        db = get_db_connection()
        cursor = db.cursor()
        query = "INSERT INTO known_faces (name, encoding) VALUES (%s, %s)"
        cursor.execute(query, (name, face_encoding_bytes))
        db.commit()
        cursor.close()
        db.close()

        return {"status": "success", "message": f"{name} registered in MySQL!"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

# --- 6. RECOGNIZE ENDPOINT (From MySQL) ---
@app.post("/register")
async def register_person(name: str = Form(...), file: UploadFile = File(...)):
    try:
        # Clean the name (remove extra spaces)
        clean_name = name.strip().lower()

        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return {"status": "error", "message": "Invalid image file."}

        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodings = fr.face_encodings(rgb_img)

        if not encodings:
            return {"status": "error", "message": "No face detected in the photo."}

        face_encoding_bytes = encodings[0].tobytes()

        # --- DATABASE OPERATION ---
        db = get_db_connection()
        cursor = db.cursor()
        
        # This query handles the duplicate check automatically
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

        return {
            "status": "success", 
            "message": f"{clean_name.title()} {action} successfully!"
        }

    except Exception as e:
        return {"status": "error", "message": str(e)}

# --- 7. SERVER START ---
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
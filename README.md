# Mark | AI Face Recognition Attendance System 🤖

**Mark** is a high-performance automated attendance management system. It leverages Deep Learning to identify registered individuals through a 128-dimension facial encoding process and logs their presence in real-time.

---

## 🧠 How the AI Works
The system utilizes **Deep Metric Learning** to ensure high accuracy even with changes in lighting or facial expressions:

1. **Face Detection:** Uses HOG (Histogram of Oriented Gradients) to locate faces in an image frame.
2. **Landmark Mapping:** Identifies 68 specific points (eyes, nose, mouth) to normalize the face.
3. **Neural Encoding:** A Deep Neural Network converts facial features into a unique **128-bit vector**.
4. **Verification:** The system calculates the **Euclidean Distance** between the live face and the database. If the distance is below the threshold (0.5), the identity is confirmed.



---

## 🛠️ Tech Stack
- **Backend:** [FastAPI](https://fastapi.tiangolo.com/) (Asynchronous Python Framework)
- **AI/ML:** OpenCV, `face_recognition` (dlib)
- **Database:** MySQL (Storage for biometric BLOB encodings)
- **Frontend:** HTML5, CSS3 (Glassmorphism UI), JavaScript (Fetch API)

---

## 🚀 Features
- **Biometric Registry:** Securely onboard new identities into the neural database.
- **Fast Recognition:** Optimized image processing (0.25x scaling) for near-instant results.
- **Auto-Logging:** Generates and updates a `attendance.csv` file with timestamps.
- **Smart Updates:** Automatically handles record updates via `ON DUPLICATE KEY UPDATE`.

---

## 📂 Project Structure
```text
.
├── main.py              # FastAPI Backend logic
├── attendance.csv       # Generated attendance logs
│── index.html       # Recognition interface
│── upload.html      # Registration interface
│── welcome.html     # Landing page
└── requirements.txt     # Python dependencies

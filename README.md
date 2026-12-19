# 📸 Face Recognition Attendance System

Marks attendance by recognising faces. Add one photo per person, point a camera at them, and their name and time are saved to `attendance.csv`. Each person is marked **once per day**, so walking past the camera twice doesn't create duplicates.

## Three ways to run it

| File | Interface | Best for |
|---|---|---|
| `face_attendance.py` | OpenCV window with live webcam | Quick local use — press **q** to quit |
| `face_attendance_app.py` | Streamlit web app | A simple browser UI |
| `face_attendance_gradio.py` | Gradio web app | Upload a photo or use the webcam, then view the attendance log |

## How it works

1. Every image in `known_faces/` is turned into a 128-number face encoding. The file name becomes the person's name (`pragati.jpg` → `pragati`).
2. Each frame or photo is scanned for faces, and each face is encoded the same way.
3. The new encoding is compared with the known ones. The closest match within the tolerance wins; otherwise it's `Unknown`.
4. Recognised names are written to `attendance.csv` with a timestamp, once per person per day.

## Setup

You need Python 3.9+ and a webcam. The `face_recognition` library needs **dlib**, which needs CMake and a C++ compiler (on Windows, install "Desktop development with C++" from Visual Studio Build Tools first).

```bash
git clone https://github.com/pragatiii27/face_recognition_system.git
cd face_recognition_system
pip install face_recognition opencv-python pandas numpy pillow streamlit gradio
mkdir known_faces      # add one clear, front-facing photo per person: name.jpg
```

Run one of:

```bash
python face_attendance.py
streamlit run face_attendance_app.py
python face_attendance_gradio.py
```

## Built with

Python · face_recognition (dlib) · OpenCV · pandas · Streamlit · Gradio

## Note on privacy

Face photos and attendance logs are personal data. Keep `known_faces/` out of public repos and only add people who have agreed to it.

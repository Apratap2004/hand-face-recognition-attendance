# Hand & Face Recognition Attendance System

A contactless smart attendance web app. A person stands in front of a camera, the system **recognises their face** and checks that a **hand is raised**, then marks attendance automatically. It also includes a **Capture Studio** where any user can pick a camera or microphone on their own computer and take photos or record video and voice.

BCA Final Year Major Project - Goel Institute of Higher Studies Mahavidyalaya, Lucknow (University of Lucknow), 2026.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7)
![License](https://img.shields.io/badge/License-MIT-green)

**Live demo:** _add your link here after deploying_

![Attendance screen](docs/screenshot-attendance.png)

## Features

- **Face recognition** using OpenCV YuNet (detection) and SFace (recognition)
- **Hand verification** using MediaPipe Hands. Attendance is marked only when a registered face and a hand are seen together
- **One attendance per person per day**, with date and time (IST)
- **Voice greeting** in the browser: says the person's name when recognised, and a different message for unknown people
- **Register users** from the browser (6 photos captured automatically, duplicate faces rejected)
- **Records page** with date filter, and user management
- **Capture Studio**: choose any camera or microphone, take photos, record video or voice, download them. Nothing is uploaded
- **Admin PIN** protects registering, records and deleting
- **Privacy by design**: only a numeric face embedding is stored, never the face photo
- Works with SQLite locally and PostgreSQL when deployed. Docker ready

## How it works

```
Browser camera --frame (JPEG)--> FastAPI server
                                   |- YuNet: find face
                                   |- SFace: face -> 128 numbers, cosine match with stored users
                                   |- MediaPipe: is a hand visible?
                                   '- match + hand -> save attendance, activity and system log
```

## Tech stack

| Part | Technology |
|------|-----------|
| Backend | Python, FastAPI, SQLAlchemy |
| Face | OpenCV (YuNet + SFace ONNX models) |
| Hand | MediaPipe Hands |
| Database | SQLite (local), PostgreSQL (deployed) |
| Frontend | HTML, CSS, JavaScript (camera via `getUserMedia`, `MediaRecorder`, Web Speech API) |
| Deploy | Docker (Hugging Face Spaces / Render) |

## Run locally

Use Python 3.10, 3.11 or 3.12 (MediaPipe does not support 3.13 or newer yet).

```bash
git clone https://github.com/<your-username>/hand-face-recognition-attendance.git
cd hand-face-recognition-attendance
python -m venv venv
venv\Scripts\activate          # Windows   (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
python download_models.py
uvicorn app.main:app --reload-dir app
```

Open http://localhost:8000 and allow the camera.

## Settings

| Variable | Meaning |
|----------|---------|
| `DATABASE_URL` | PostgreSQL URL for deployment. Not set means local SQLite |
| `ADMIN_PIN` | Protects Register, Records and Delete |
| `MATCH_THRESHOLD` | Face match strictness, default `0.363` |

## Database

`users`, `attendance` (unique per user per day), `activity_log`, `system_log`.

## Project structure

```
app/main.py            API endpoints
app/vision.py          face + hand logic
app/db.py              tables
app/static/index.html  web interface
Dockerfile             deployment
```

## Limitations

- No liveness detection yet, so a printed photo of a registered person could fool the face check. The hand check only confirms a hand is visible
- Accuracy depends on lighting and camera quality
- Built for small groups (all stored faces are compared on each request)

## Future scope

Liveness / anti-spoofing, deep-learning models, multi-person tracking, voice authentication, mobile app, cloud storage, suspicious activity alerts.

## Author

**Ayushman Pratap Singh** - BCA, Goel Institute of Higher Studies Mahavidyalaya, Lucknow
Guide: Puspendra Sir, Assistant Professor

## License

MIT. See [LICENSE](LICENSE).

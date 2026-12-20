import hmac
import os
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List, Optional

import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from . import vision
from .db import (ActivityLog, Attendance, Base, SessionLocal, SystemLog, User,
                 engine, now_local)

Base.metadata.create_all(bind=engine)

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
ADMIN_PIN = os.getenv("ADMIN_PIN", "")  # if set, register/records/delete need this PIN


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=vision.warmup, daemon=True).start()
    yield


app = FastAPI(title="Hand & Face Recognition Attendance", lifespan=lifespan)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def require_admin(x_admin_pin: Optional[str] = Header(default=None)):
    if ADMIN_PIN and not hmac.compare_digest(x_admin_pin or "", ADMIN_PIN):
        raise HTTPException(status_code=401, detail="Admin PIN required")


def _log(db: Session, message: str, user_id: Optional[int] = None):
    db.add(SystemLog(user_id=user_id, message=message[:300], timestamp=now_local()))
    db.commit()


# ---------------------------------------------------------------- pages
@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/health")
def health():
    return {"ok": True, "admin_pin_required": bool(ADMIN_PIN)}


@app.get("/api/config")
def config():
    return {"admin_pin_required": bool(ADMIN_PIN)}


# ------------------------------------------------------------- register
@app.post("/api/register", dependencies=[Depends(require_admin)])
def register(
    name: str = Form(...),
    email: Optional[str] = Form(None),
    frames: List[UploadFile] = File(...),
    db: Session = Depends(get_db),
):
    name = name.strip()
    if not name:
        raise HTTPException(400, "Name is required")

    embs = []
    for f in frames:
        try:
            img = vision.decode_image(f.file.read())
        except ValueError:
            continue
        r = vision.face_embedding(img)
        if r:
            embs.append(r[0])

    if len(embs) < 3:
        raise HTTPException(
            400,
            f"Face was clearly detected in only {len(embs)} of {len(frames)} frames. "
            "Face the camera in good light and try again.")

    mean_emb = np.mean(embs, axis=0).astype(np.float32)

    existing = [(u.id, u.name, np.frombuffer(u.embedding, dtype=np.float32))
                for u in db.query(User).all()]
    dup = vision.best_match(mean_emb, existing)
    if dup:
        raise HTTPException(409, f"This face is already registered as '{dup[1]}'.")

    user = User(name=name, email=(email or "").strip() or None,
                embedding=mean_emb.tobytes(), created_at=now_local())
    db.add(user)
    db.commit()
    _log(db, f"User registered: {name}", user.id)
    return {"ok": True, "id": user.id, "name": user.name,
            "message": f"{user.name} registered successfully."}


# ------------------------------------------------------------ recognize
@app.post("/api/recognize")
def recognize(frame: UploadFile = File(...), db: Session = Depends(get_db)):
    try:
        img = vision.decode_image(frame.file.read())
    except ValueError:
        raise HTTPException(400, "Invalid image")

    out = {"face_found": False, "hand_found": False, "recognized": False,
           "name": None, "score": None, "status": "no_face", "message": ""}

    r = vision.face_embedding(img)
    if r is None:
        out["message"] = "No face detected. Look at the camera."
        return out
    out["face_found"] = True

    users = [(u.id, u.name, np.frombuffer(u.embedding, dtype=np.float32))
             for u in db.query(User).all()]
    if not users:
        out["status"] = "no_users"
        out["message"] = "No registered users yet. Register first."
        return out

    m = vision.best_match(r[0], users)
    if m is None:
        out["status"] = "unknown"
        out["message"] = "Face not recognized."
        return out

    uid, name, score = m
    out.update(recognized=True, name=name, score=round(score, 3))

    if not vision.hand_present(img):
        out["status"] = "show_hand"
        out["message"] = f"Hello {name}! Raise your hand to confirm."
        return out
    out["hand_found"] = True

    now = now_local()
    exists = (db.query(Attendance)
              .filter(Attendance.user_id == uid, Attendance.date == now.date()).first())
    if exists:
        out["status"] = "already"
        out["message"] = f"{name}, your attendance is already marked today at {exists.time.strftime('%H:%M:%S')}."
        return out

    db.add(Attendance(user_id=uid, date=now.date(), time=now.time().replace(microsecond=0),
                      status="Present"))
    db.add(ActivityLog(user_id=uid, activity_type="Face + hand verified (active)",
                       timestamp=now))
    db.commit()
    _log(db, f"Attendance marked: {name}", uid)
    out["status"] = "marked"
    out["message"] = f"Attendance marked for {name} at {now.strftime('%H:%M:%S')}."
    return out


# -------------------------------------------------------------- records
@app.get("/api/attendance", dependencies=[Depends(require_admin)])
def list_attendance(date: Optional[str] = None, db: Session = Depends(get_db)):
    q = db.query(Attendance, User).join(User, User.id == Attendance.user_id)
    if date:
        try:
            q = q.filter(Attendance.date == datetime.strptime(date, "%Y-%m-%d").date())
        except ValueError:
            raise HTTPException(400, "date must be YYYY-MM-DD")
    rows = q.order_by(Attendance.date.desc(), Attendance.time.desc()).limit(500).all()
    return [{"id": a.id, "name": u.name, "date": a.date.isoformat(),
             "time": a.time.strftime("%H:%M:%S"), "status": a.status} for a, u in rows]


@app.get("/api/users", dependencies=[Depends(require_admin)])
def list_users(db: Session = Depends(get_db)):
    return [{"id": u.id, "name": u.name, "email": u.email,
             "created_at": u.created_at.strftime("%Y-%m-%d %H:%M") if u.created_at else ""}
            for u in db.query(User).order_by(User.id).all()]


@app.delete("/api/users/{user_id}", dependencies=[Depends(require_admin)])
def delete_user(user_id: int, db: Session = Depends(get_db)):
    u = db.get(User, user_id)
    if not u:
        raise HTTPException(404, "User not found")
    db.query(Attendance).filter(Attendance.user_id == user_id).delete()
    db.query(ActivityLog).filter(ActivityLog.user_id == user_id).delete()
    name = u.name
    db.delete(u)
    db.commit()
    _log(db, f"User deleted: {name}")
    return {"ok": True}


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

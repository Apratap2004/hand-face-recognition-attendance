"""Face (OpenCV YuNet + SFace) and hand (MediaPipe) logic."""
import os
import threading
import urllib.request

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"

# filename -> (download url, minimum valid size in bytes)
MODELS = {
    "face_detection_yunet_2023mar.onnx": (
        f"{ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx", 100_000),
    "face_recognition_sface_2021dec.onnx": (
        f"{ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx", 1_000_000),
}

MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "0.363"))  # cosine similarity
MAX_SIDE = 640  # frames larger than this are downscaled (faster on free servers)

_lock = threading.Lock()
_detector = None
_recognizer = None
_hands = None


def ensure_models():
    """Download the ONNX models if they are missing."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    for fname, (url, min_size) in MODELS.items():
        path = os.path.join(MODEL_DIR, fname)
        if os.path.exists(path) and os.path.getsize(path) >= min_size:
            continue
        print(f"[models] downloading {fname} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        tmp = path + ".part"
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    out.write(chunk)
        except Exception as e:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise RuntimeError(
                f"Could not download {fname} ({e}). Check your internet, or download it "
                f"manually from {url} and put it in the 'models' folder.") from e
        if os.path.getsize(tmp) < min_size:
            os.remove(tmp)
            raise RuntimeError(f"Downloaded {fname} looks invalid. Check your internet and retry.")
        os.replace(tmp, path)
        print(f"[models] saved {path}")


def _init():
    global _detector, _recognizer, _hands
    if _detector is not None:
        return
    ensure_models()
    import mediapipe as mp  # imported here so the server starts fast

    _detector = cv2.FaceDetectorYN.create(
        os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx"),
        "", (320, 320), 0.9, 0.3, 5000)
    _recognizer = cv2.FaceRecognizerSF.create(
        os.path.join(MODEL_DIR, "face_recognition_sface_2021dec.onnx"), "")
    _hands = mp.solutions.hands.Hands(
        static_image_mode=True, max_num_hands=2,
        model_complexity=0, min_detection_confidence=0.6)


def warmup():
    try:
        with _lock:
            _init()
        print("[vision] models ready")
    except Exception as e:  # don't crash the server on startup
        print("[vision] warmup failed:", e)


def decode_image(data: bytes):
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image")
    h, w = img.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    return img


def face_embedding(img):
    """Returns (embedding[128], detection_score) for the largest face, or None."""
    with _lock:
        _init()
        h, w = img.shape[:2]
        _detector.setInputSize((w, h))
        _, faces = _detector.detect(img)
        if faces is None or len(faces) == 0:
            return None
        idx = int(np.argmax(faces[:, 2] * faces[:, 3]))
        face = faces[idx]
        aligned = _recognizer.alignCrop(img, face)
        feat = _recognizer.feature(aligned)
    return feat.flatten().astype(np.float32), float(face[-1])


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def best_match(emb: np.ndarray, users):
    """users: iterable of (id, name, embedding). Returns (id, name, score) or None."""
    best = None
    for uid, name, uemb in users:
        s = cosine(emb, uemb)
        if best is None or s > best[2]:
            best = (uid, name, s)
    if best and best[2] >= MATCH_THRESHOLD:
        return best
    return None


def hand_present(img) -> bool:
    with _lock:
        _init()
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = _hands.process(rgb)
    return bool(res.multi_hand_landmarks)

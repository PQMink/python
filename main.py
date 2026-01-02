# backend/main.py
"""
FaceQuiz Backend - Full (detailed/verbose) version
- FastAPI app implementing:
  * face endpoints: save_batch (save 20 images), recognize, list users
  * quiz endpoints: list, load, submit
  * history endpoints: list history
  * utilities: train from saved images, embedding persistence
- Uses MTCNN + FaceNet (keras-facenet) to extract embeddings.
- Stores:
  * raw user images: data/raw_faces/<username>/
  * embeddings: data/models/embeddings.json
  * history DB: data/history.db (sqlite)
- Robust error handling and verbose logging for debugging.
- Author: Assistant (generated) - adapted for your project style.
"""

import os
import io
import sys
import json
import time
import base64
import traceback
import sqlite3
import logging
from typing import List, Dict, Optional, Any
from pathlib import Path
from datetime import datetime

# HTTP / FastAPI
from fastapi import FastAPI, HTTPException, Request, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Image / numeric processing
import numpy as np
import cv2
from PIL import Image

# Try import face libs, give clear error if missing
try:
    # MTCNN (for face detection)
    from mtcnn.mtcnn import MTCNN
    # keras-facenet wrapper
    from keras_facenet import FaceNet
except Exception as e:
    # We won't raise here - we handle later in init_models to give friendlier message
    MTCNN = None
    FaceNet = None
    FACE_LIB_IMPORT_ERROR = e

# -----------------------
# Logging configuration
# -----------------------
LOG = logging.getLogger("facequiz_backend")
LOG.setLevel(logging.DEBUG)
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s"))
LOG.addHandler(handler)

# -----------------------
# Paths and config
# -----------------------
ROOT = Path(__file__).resolve().parent  # backend/
PROJECT_ROOT = ROOT.parent                # project root
DATA_DIR = PROJECT_ROOT / "data"
RAW_FACES_DIR = DATA_DIR / "raw_faces"   # store raw captured images per user
MODELS_DIR = DATA_DIR / "models"         # store embeddings json file here
EMBED_PATH = MODELS_DIR / "embeddings.json"
DB_PATH = DATA_DIR / "history.db"
QUESTIONS_DIR = PROJECT_ROOT / "questions"
TRAC_DIR = QUESTIONS_DIR / "trac_nghiem"
TU_DIR = QUESTIONS_DIR / "tu_luan"

# Creation of directories (safe)
for p in (DATA_DIR, RAW_FACES_DIR, MODELS_DIR, QUESTIONS_DIR, TRAC_DIR, TU_DIR):
    try:
        p.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        LOG.warning(f"Could not create {p}: {e}")

# -----------------------
# App init
# -----------------------
app = FastAPI(title="FaceQuiz Backend (Verbose)", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# -----------------------
# Helper dataclasses (Pydantic)
# -----------------------
class ImageBatchPayload(BaseModel):
    username: str
    images: List[str]  # base64 data URLs

class RecognizePayload(BaseModel):
    img: str  # base64 dataURL

class QuizSubmitPayload(BaseModel):
    username: str
    quiz_type: str
    quiz_file: str
    answers: Dict[str, Any]

# -----------------------
# Face model wrappers
# -----------------------
# We keep these globals to reuse models (avoid heavy re-load)
_MTCNN = None
_FACENET = None
_DEVICE = None

def init_models(force=False):
    """
    Lazy init models. Wrap import errors gracefully and show meaningful logs.
    """
    global _MTCNN, _FACENET, _DEVICE
    if (not force) and _MTCNN is not None and _FACENET is not None:
        return _MTCNN, _FACENET

    LOG.info("Initializing face detection/embedding models...")
    if MTCNN is None or FaceNet is None:
        LOG.error("FaceNet/MTCNN imports failed. Please install required packages.")
        LOG.error("Install: pip install mtcnn keras-facenet")
        raise ImportError("Missing face libs (mtcnn or keras-facenet). See logs.")

    try:
        # MTCNN detector (defaults work well)
        _MTCNN = MTCNN()
        # FaceNet wrapper (keras-facenet) returns embeddings via .embeddings()
        _FACENET = FaceNet()
        LOG.info("Models initialized successfully.")
    except Exception as e:
        LOG.exception("Failed to initialize models: %s", e)
        raise

    return _MTCNN, _FACENET

# -----------------------
# Image helpers
# -----------------------
def decode_base64_image(data_url: str) -> Optional[np.ndarray]:
    """
    Accept data URL like "data:image/jpeg;base64,...."
    Return OpenCV BGR image (np.ndarray) or None on failure.
    """
    try:
        if "," in data_url:
            header, b64 = data_url.split(",", 1)
        else:
            b64 = data_url
        raw = base64.b64decode(b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, flags=cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        LOG.debug("decode_base64_image failed: %s", e)
        return None

def bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

def rgb_to_bgr(img_rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

# -----------------------
# Face detection + extraction
# -----------------------
def detect_faces_opencv_bgr(img_bgr: np.ndarray) -> List[Dict[str,int]]:
    """
    Use MTCNN to detect faces then return bounding boxes in BGR coords.
    Returns list of dicts: {"box": (x,y,w,h), "confidence": float}
    """
    detector, facenet = init_models()
    # MTCNN expects RGB arrays
    img_rgb = bgr_to_rgb(img_bgr)
    try:
        detections = detector.detect_faces(img_rgb)
    except Exception as e:
        LOG.exception("MTCNN detection error: %s", e)
        return []

    boxes = []
    for det in detections:
        box = det.get("box")  # [x,y,w,h]
        score = det.get("confidence", 0.0)
        if box and box[2] > 10 and box[3] > 10:
            boxes.append({"box": tuple(box), "confidence": float(score)})
    return boxes

def extract_face_crop(img_bgr: np.ndarray, box: tuple, margin:int=10) -> Optional[np.ndarray]:
    """
    Crop and return a square RGB face image sized to 160x160 for FaceNet.
    """
    x, y, w, h = box
    # add margin on each side
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(img_bgr.shape[1], x + w + margin)
    y2 = min(img_bgr.shape[0], y + h + margin)
    crop = img_bgr[y1:y2, x1:x2]
    if crop is None or crop.size == 0:
        return None
    # convert to RGB for facenet
    crop_rgb = bgr_to_rgb(crop)
    # resize to 160x160
    try:
        resized = cv2.resize(crop_rgb, (160,160))
    except Exception as e:
        LOG.debug("Failed resize face crop: %s", e)
        return None
    return resized

# -----------------------
# Embedding helpers
# -----------------------
def get_embedding_from_rgb(face_rgb: np.ndarray) -> Optional[np.ndarray]:
    """
    face_rgb: numpy array shape (H,W,3) (RGB), values 0-255
    returns 1D numpy array embedding (float32) or None
    """
    try:
        _, facenet = init_models()
    except Exception as e:
        LOG.exception("get_embedding: init_models error: %s", e)
        return None

    try:
        arr = np.asarray(face_rgb).astype('float32')
        # keras-facenet expects shape (n, H, W, 3)
        emb = facenet.embeddings([arr])  # returns list/ndarray shape (1,512)
        emb = np.array(emb).reshape(-1)
        return emb.astype(np.float32)
    except Exception as e:
        LOG.exception("get_embedding_from_rgb failed: %s", e)
        return None

# -----------------------
# Embedding persistence
# -----------------------
def load_embeddings() -> Dict[str, np.ndarray]:
    """
    Load embeddings JSON and return dict username -> np.array
    """
    if not EMBED_PATH.exists():
        return {}
    try:
        raw = json.loads(EMBED_PATH.read_text(encoding="utf-8"))
        out = {}
        for k,v in raw.items():
            out[k] = np.array(v, dtype=float)
        return out
    except Exception as e:
        LOG.exception("Failed to load embeddings JSON: %s", e)
        return {}

def save_embeddings(mapping: Dict[str, np.ndarray]) -> bool:
    """
    Persist mapping username -> embedding (1D arrays) to EMBED_PATH as lists
    """
    try:
        EMBED_PATH.parent.mkdir(parents=True, exist_ok=True)
        serial = {k: v.tolist() for k,v in mapping.items()}
        with open(EMBED_PATH, "w", encoding="utf-8") as f:
            json.dump(serial, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        LOG.exception("Failed to save embeddings: %s", e)
        return False

# -----------------------
# Train user embeddings from raw images
# -----------------------
def train_user_from_images(username: str, min_faces:int=1) -> Optional[np.ndarray]:
    """
    For a username, scan RAW_FACES_DIR/<username> images, detect faces, compute embedding for each,
    average them and store into embeddings.json. Return averaged embedding or None if training failed.
    """
    user_dir = RAW_FACES_DIR / username
    if not user_dir.exists():
        LOG.info("train_user_from_images: user_dir not found: %s", user_dir)
        return None

    embeddings_list = []
    files = sorted([p for p in user_dir.iterdir() if p.suffix.lower() in (".jpg",".jpeg",".png")])
    if not files:
        LOG.info("No images found to train for user %s", username)
        return None

    for p in files:
        try:
            bgr = cv2.imread(str(p))
            if bgr is None:
                LOG.debug("Skipping unreadable image %s", p)
                continue
            boxes = detect_faces_opencv_bgr(bgr)
            if not boxes:
                LOG.debug("No face detected in %s", p)
                continue
            # take first face
            face_rgb = extract_face_crop(bgr, boxes[0]['box'])
            if face_rgb is None:
                continue
            emb = get_embedding_from_rgb(face_rgb)
            if emb is not None:
                embeddings_list.append(emb)
        except Exception as e:
            LOG.exception("Error processing image %s: %s", p, e)
            continue

    if len(embeddings_list) < min_faces:
        LOG.warning("Not enough embeddings for user %s: got %d (min required %d)", username, len(embeddings_list), min_faces)
        return None

    # average embeddings
    try:
        avg = np.mean(np.vstack(embeddings_list), axis=0)
    except Exception as e:
        LOG.exception("Failed to average embeddings: %s", e)
        return None

    # load existing, update
    all_emb = load_embeddings()
    all_emb[username] = avg
    save_success = save_embeddings(all_emb)
    if not save_success:
        LOG.error("Could not save embeddings after training for %s", username)
        return None
    LOG.info("Trained and saved embedding for user %s (images used: %d)", username, len(embeddings_list))
    return avg

# -----------------------
# Recognition: compare with stored embeddings
# -----------------------
def recognize_embedding(emb: np.ndarray, threshold: float = 0.55) -> Dict[str,Any]:
    """
    Given emb (1d array), compare to stored embeddings and return best match info.
    Returns dict: {match:bool, user:optional, score:float, detail: dict}
    """
    all_emb = load_embeddings()
    if not all_emb:
        return {"match": False, "reason": "no_embeddings"}

    best_user = None
    best_score = -2.0
    for user, e in all_emb.items():
        try:
            # cosine similarity
            a = emb / (np.linalg.norm(emb) + 1e-10)
            b = e / (np.linalg.norm(e) + 1e-10)
            score = float(np.dot(a,b))
            if score > best_score:
                best_score = score
                best_user = user
        except Exception as e:
            LOG.debug("skipping user %s in recognition: %s", user, e)
            continue

    matched = (best_score >= threshold)
    return {"match": bool(matched), "user": best_user if matched else None, "score": float(best_score)}

# -----------------------
# Database helpers (history)
# -----------------------
def init_history_db():
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT,
                quiz_file TEXT,
                quiz_type TEXT,
                score REAL,
                total INTEGER,
                details TEXT,
                created_at TEXT
            )
        """)
        conn.commit()
        conn.close()
    except Exception as e:
        LOG.exception("init_history_db failed: %s", e)

def save_history_row(username: str, quiz_file: str, quiz_type: str, score: float, total: int, details: Optional[dict]):
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO history (username, quiz_file, quiz_type, score, total, details, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (username, quiz_file, quiz_type, float(score), int(total), json.dumps(details, ensure_ascii=False), datetime.now().isoformat()))
        conn.commit()
        conn.close()
    except Exception as e:
        LOG.exception("save_history_row failed: %s", e)

def get_history_rows(limit:int=200):
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT username, quiz_file, quiz_type, score, total, details, created_at FROM history ORDER BY id DESC LIMIT ?", (limit,))
        rows = cur.fetchall()
        conn.close()
        out = []
        for r in rows:
            out.append({"username": r[0], "quiz": r[1], "type": r[2], "score": r[3], "total": r[4], "details": json.loads(r[5]) if r[5] else None, "date": r[6]})
        return out
    except Exception as e:
        LOG.exception("get_history_rows failed: %s", e)
        return []

# Ensure DB exists at startup
init_history_db()

# -----------------------
# Utility: save raw image from base64
# -----------------------
def save_base64_to_file(data_url: str, filepath: Path) -> bool:
    """
    Save base64 dataURL to file path (binary). Return True on success.
    """
    try:
        if "," in data_url:
            _, b64 = data_url.split(",", 1)
        else:
            b64 = data_url
        raw = base64.b64decode(b64)
        with open(filepath, "wb") as f:
            f.write(raw)
        return True
    except Exception as e:
        LOG.exception("save_base64_to_file failed: %s", e)
        return False

# -----------------------
# API Endpoints (detailed)
# -----------------------

async def face_save_batch(payload: ImageBatchPayload):
    """
    Receive username + list of images (base64), store them under RAW_FACES_DIR/username,
    then call train_user_from_images to compute averaged embedding and persist.
    Returns detailed status JSON.
    """
    try:
        username = payload.username.strip()
        if not username:
            return JSONResponse(status_code=400, content={"ok": False, "error": "Invalid username"})
        images = payload.images or []
        if len(images) == 0:
            return JSONResponse(status_code=400, content={"ok": False, "error": "No images provided"})

        user_dir = RAW_FACES_DIR / username
        user_dir.mkdir(parents=True, exist_ok=True)

        saved = 0
        for idx, data_url in enumerate(images):
            fname = user_dir / f"{int(time.time())}_{idx}.jpg"
            ok = save_base64_to_file(data_url, fname)
            if ok:
                saved += 1

        if saved == 0:
            return {"ok": False, "error": "No images saved successfully."}

        # Train embeddings from saved images
        emb = train_user_from_images(username, min_faces=1)
        if emb is None:
            return {"ok": False, "saved": saved, "error": "Training failed or no face detected in images."}

        return {"ok": True, "saved": saved, "message": "Saved and trained embedding for user", "user": username}

    except Exception as e:
        LOG.exception("face_save_batch exception: %s", e)
        return JSONResponse(status_code=500, content={"ok": False, "error": "Server error", "detail": str(e)})

# 2) Quick check: capture endpoint returns whether a face exists in single frame (useful for frontend)
@app.post("/face/check")
async def face_check(payload: RecognizePayload):
    try:
        img = decode_base64_image(payload.img)
        if img is None:
            return {"found": False, "reason": "decode_failed"}
        boxes = detect_faces_opencv_bgr(img)
        return {"found": bool(boxes), "count": len(boxes), "boxes": boxes}
    except Exception as e:
        LOG.exception("face_check error: %s", e)
        return {"found": False, "error": str(e)}

# 3) Recognize single frame - return best match or not
@app.post("/face/recognize")
async def face_recognize(payload: RecognizePayload):
    try:
        img = decode_base64_image(payload.img)
        if img is None:
            return JSONResponse(status_code=400, content={"match": False, "error": "decode_failed"})

        boxes = detect_faces_opencv_bgr(img)
        if not boxes:
            return {"match": False, "reason": "no_face_detected"}

        # extract first face
        face_rgb = extract_face_crop(img, boxes[0]['box'])
        if face_rgb is None:
            return {"match": False, "reason": "crop_failed"}

        emb = get_embedding_from_rgb(face_rgb)
        if emb is None:
            return {"match": False, "reason": "embed_failed"}

        res = recognize_embedding(emb, threshold=0.55)
        return res
    except Exception as e:
        LOG.exception("face_recognize exception: %s", e)
        return JSONResponse(status_code=500, content={"match": False, "error": str(e)})

# 4) List users that have embeddings
@app.get("/face/list")
def face_list():
    try:
        em = load_embeddings()
        return list(em.keys())
    except Exception as e:
        LOG.exception("face_list error: %s", e)
        return []

# -----------------------
# Quiz endpoints
# -----------------------
@app.get("/quiz/list")
def quiz_list():
    """
    List quiz files in tracer and tu_luan directories.
    Returns JSON object { trac_nghiem: [file1.json,...], tu_luan: [...] }
    """
    try:
        trac = []
        tu = []
        if TRAC_DIR.exists():
            trac = [p.name for p in TRAC_DIR.glob("*.json")]
        if TU_DIR.exists():
            tu = [p.name for p in TU_DIR.glob("*.json")]
        return {"trac_nghiem": trac, "tu_luan": tu}
    except Exception as e:
        LOG.exception("quiz_list error: %s", e)
        return {"trac_nghiem": [], "tu_luan": []}

@app.get("/quiz/load")
def quiz_load(quiz_type: str, file: str):
    """
    Load quiz json. quiz_type in (trac_nghiem, tu_luan)
    file is filename.
    """
    try:
        if quiz_type not in ("trac_nghiem","tu_luan"):
            raise HTTPException(status_code=400, detail="Invalid quiz type")
        path = (TRAC_DIR if quiz_type=="trac_nghiem" else TU_DIR) / file
        if not path.exists():
            raise HTTPException(status_code=404, detail="Quiz not found")
        raw = path.read_text(encoding="utf-8")
        return json.loads(raw)
    except HTTPException:
        raise
    except Exception as e:
        LOG.exception("quiz_load error: %s", e)
        raise HTTPException(status_code=500, detail="Server error loading quiz")

@app.post("/quiz/submit")
def quiz_submit(payload: QuizSubmitPayload):
    """
    Evaluate (if trac_nghiem) or store (if tu_luan). Save history row.
    """
    try:
        # Validate quiz file exists
        qtype = payload.quiz_type
        qfile = payload.quiz_file
        path = (TRAC_DIR if qtype=="trac_nghiem" else TU_DIR) / qfile
        if not path.exists():
            raise HTTPException(status_code=404, detail="Quiz not found")

        quiz = json.loads(path.read_text(encoding="utf-8"))
        questions = quiz.get("questions", [])
        total = len(questions)
        score = 0
        details = []

        if qtype == "trac_nghiem":
            # multiple choice grading; expect payload.answers keys as string indices
            for i,q in enumerate(questions):
                ans = payload.answers.get(str(i), "")
                correct = q.get("answer")
                ok = False
                # allow numeric/string comparison
                try:
                    ok = str(ans).strip() == str(correct).strip()
                except:
                    ok = False
                if ok:
                    score += 1
                details.append({"index": i, "ans": ans, "correct": correct, "ok": ok})
        else:
            # For tu_luan we just store answers; score = 0 by default
            for i,q in enumerate(questions):
                ans = payload.answers.get(str(i), "")
                details.append({"index": i, "ans": ans})

        # Save history
        save_history_row(payload.username, qfile, qtype, score, total, details)

        return {"score": score, "total": total, "details": details}
    except HTTPException:
        raise
    except Exception as e:
        LOG.exception("quiz_submit error: %s", e)
        raise HTTPException(status_code=500, detail="Server error saving quiz result")

# -----------------------
# History API
# -----------------------
@app.get("/history")
def get_history(limit: int = 200):
    """
    Return latest history rows
    """
    try:
        rows = get_history_rows(limit)
        return rows
    except Exception as e:
        LOG.exception("get_history error: %s", e)
        return []

# -----------------------
# Admin / util endpoints (optional)
# -----------------------
@app.post("/admin/train_user")
def admin_train_user(username: str):
    """
    Admin endpoint to force re-train embeddings for a username from raw images.
    """
    try:
        emb = train_user_from_images(username, min_faces=1)
        if emb is None:
            return {"ok": False, "error": "Training failed (no faces)"}
        return {"ok": True, "user": username}
    except Exception as e:
        LOG.exception("admin_train_user error: %s", e)
        return {"ok": False, "error": str(e)}

@app.post("/admin/delete_user")
def admin_delete_user(username: str):
    """
    Remove stored embedding and optionally delete raw images.
    """
    try:
        em = load_embeddings()
        removed = False
        if username in em:
            del em[username]
            save_embeddings(em)
            removed = True
        # delete raw images dir if exists
        user_dir = RAW_FACES_DIR / username
        if user_dir.exists():
            # remove files
            for p in user_dir.glob("*"):
                try:
                    p.unlink()
                except:
                    pass
            try:
                user_dir.rmdir()
            except:
                pass
        return {"ok": True, "removed_embedding": removed}
    except Exception as e:
        LOG.exception("admin_delete_user error: %s", e)
        return {"ok": False, "error": str(e)}

# -----------------------
# Start message if run directly
# -----------------------
if __name__ == "__main__":
    LOG.info("Starting FaceQuiz Backend (verbose edition)...")
    LOG.info(f"Project root: {PROJECT_ROOT}")
    LOG.info(f"Data dir: {DATA_DIR}")
    LOG.info(f"Questions dir: {QUESTIONS_DIR}")
    LOG.info("Make sure to run from project root, and that required packages are installed (mtcnn, keras-facenet).")
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)

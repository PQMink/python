import cv2
import numpy as np
import joblib
from .facenet import get_embedding

EMB_PATH = "backend/data/embeddings.npy"
LBL_PATH = "backend/data/labels.npy"
KNN_PATH = "backend/data/knn_model.pkl"

embeddings = np.load(EMB_PATH)
labels = np.load(LBL_PATH)
knn = joblib.load(KNN_PATH)

def recognize_face(frame):
    # detect face
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = det.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        return None

    x,y,w,h = faces[0]
    face_img = frame[y:y+h, x:x+w]

    emb = get_embedding(face_img)
    pred = knn.predict([emb])[0]

    return pred

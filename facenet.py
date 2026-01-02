import numpy as np
from keras_facenet import FaceNet
from mtcnn import MTCNN
import cv2

embedder = FaceNet()
detector = MTCNN()

def get_embedding(image):
    # image: BGR frame of OpenCV

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    boxes = detector.detect_faces(rgb)

    if not boxes:
        return None

    x, y, w, h = boxes[0]["box"]
    face = rgb[y:y+h, x:x+w]

    emb = embedder.embeddings([face])[0]  # 512D vector
    return emb

import cv2
import numpy as np
import tensorflow as tf

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from src.config import *

model = tf.keras.models.load_model(MODEL_PATH)

cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(80, 80)
    )

    label = "NO FACE"
    color = (255, 255, 0)

    for (x, y, w, h) in faces:
        
        y2 = y + int(0.5 * h)
        face_crop = frame[y:y2, x:x + w]

        if face_crop.size == 0:
            continue

        face_crop = cv2.resize(face_crop, IMG_SIZE)

        face_crop = face_crop.astype("float32")
        face_crop = preprocess_input(face_crop)
        face_crop = np.expand_dims(face_crop, axis=0)

        pred = model.predict(face_crop, verbose=0)[0][0]
        print(f"Prediction: {pred:.4f}")

        if pred > THRESHOLD:
            label = "DROWSY"
            color = (0, 0, 255)
        else:
            label = "ALERT"
            color = (0, 255, 0)

       
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        break 
    cv2.putText(
        frame,
        label,
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2
    )

    cv2.imshow("Driver Drowsiness Detection", frame)

  
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

import cv2
import tensorflow as tf
from src.utils import preprocess_image
from src.config import *

model = tf.keras.models.load_model(MODEL_PATH)

img = cv2.imread("test.jpg")
img = preprocess_image(img)

pred = model.predict(img)[0][0]

print("DROWSY" if pred > THRESHOLD else "NON-DROWSY")

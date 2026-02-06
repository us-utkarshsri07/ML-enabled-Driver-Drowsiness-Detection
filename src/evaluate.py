import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
from src.config import *

datagen = ImageDataGenerator(rescale=1./255)

val_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

model = tf.keras.models.load_model(MODEL_PATH)

preds = (model.predict(val_gen) > THRESHOLD).astype(int)

print(confusion_matrix(val_gen.classes, preds))
print(classification_report(val_gen.classes, preds))

from tensorflow import keras
import numpy as np
import cv2

IMG_SIZE = 128

classes = [
    "lung_aca",
    "lung_n",
    "lung_scc"
]


model = keras.models.load_model(
    "lung_cancer_model.keras"
)

image_path = input("Enter image path: ")

img = cv2.imread(image_path)

if img is None:
    print("Image not found!")
    exit()

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

img = img.astype(np.float32) / 255.0

img = np.expand_dims(img, axis=0)

prediction = model.predict(img)

class_index = np.argmax(prediction)

confidence = np.max(prediction) * 100

print("\nPrediction:", classes[class_index])
print(f"Confidence: {confidence:.2f}%")
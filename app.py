import streamlit as st
from tensorflow import keras
import numpy as np
import cv2
from PIL import Image

IMG_SIZE = 128

classes = [
    "lung_aca",
    "lung_n",
    "lung_scc"
]

@st.cache_resource
def load_model():
    return keras.models.load_model("lung_cancer_model.keras")

model = load_model()

st.title("Lung Cancer Detection System")

uploaded_file = st.file_uploader(
    "Upload Lung Histopathology Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", use_container_width=True)

    img = np.array(image)

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    img = img.astype(np.float32) / 255.0

    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    class_index = np.argmax(prediction)

    confidence = np.max(prediction) * 100

    st.success(
        f"Prediction: {classes[class_index]}"
    )

    st.write(
        f"Confidence: {confidence:.2f}%"
    )
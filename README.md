# Lung Cancer Detection System

## Overview

A Deep Learning based Lung Cancer Detection System built using TensorFlow and InceptionV3 Transfer Learning.

The model classifies histopathological lung tissue images into:

* Lung Adenocarcinoma (lung_aca)
* Normal Lung Tissue (lung_n)
* Lung Squamous Cell Carcinoma (lung_scc)

---

## Features

* Image preprocessing using OpenCV
* Transfer Learning with InceptionV3
* Multi-class classification
* Model evaluation using Classification Report and Confusion Matrix
* Real-time image prediction
* Streamlit web application

---

## Technologies Used

* Python
* TensorFlow
* Keras
* OpenCV
* NumPy
* Pandas
* Scikit-Learn
* Matplotlib
* Streamlit

---

## Model Performance

| Metric              | Value |
| ------------------- | ----- |
| Validation Accuracy | 96%   |
| Precision           | 96%   |
| Recall              | 96%   |
| F1-Score            | 96%   |

---

## Classes

* lung_aca → Lung Adenocarcinoma
* lung_n → Normal Lung Tissue
* lung_scc → Lung Squamous Cell Carcinoma

---

## Project Structure

```text
lung-cancer-detection-system/
│
├── app.py
├── build_model.py
├── callbacks.py
├── config.py
├── evaluate_model.py
├── import_libraries.py
├── load_data.py
├── main.py
├── predict.py
├── preprocess.py
├── train.py
├── visualize_data.py
└── README.md
```

## Run Training

```bash
python main.py
```

## Run Prediction

```bash
python predict.py
```

## Run Streamlit App

```bash
streamlit run app.py
```

---

## Results

The trained model achieved approximately **96% classification accuracy** on the validation dataset and successfully predicts lung tissue categories from histopathological images.

---

## Author

**Shatakshi Tiwari**

AI/ML Enthusiast | Deep Learning | Data Analytics

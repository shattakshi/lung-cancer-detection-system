from import_libraries import *
from tensorflow import keras

from preprocess import preprocess_data
from load_data import classes

model = keras.models.load_model(
    "lung_cancer_model.keras"
)
import gc
gc.collect()
X_train, X_val, Y_train, Y_val = preprocess_data()

Y_pred = model.predict(X_val)

Y_val = np.argmax(Y_val, axis=1)

Y_pred = np.argmax(Y_pred, axis=1)

print(
    metrics.classification_report(
        Y_val,
        Y_pred,
        target_names=classes
    )
)

print(
    metrics.confusion_matrix(
        Y_val,
        Y_pred
    )
)
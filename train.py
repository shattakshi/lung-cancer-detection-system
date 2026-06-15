from preprocess import preprocess_data
from build_model import create_model

from callbacks import (
    es,
    lr,
    myCallback
)

from config import (
    EPOCHS,
    BATCH_SIZE
)

print("Preparing dataset...")

X_train, X_val, Y_train, Y_val = preprocess_data()

print("Building model...")

model = create_model()

print("Training started...")

history = model.fit(
    X_train,
    Y_train,
    validation_data=(X_val, Y_val),
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    verbose=1,
    callbacks=[es, lr, myCallback()]
)

model.save("lung_cancer_model.keras")

print("Model training completed")
from import_libraries import *
from config import IMG_SIZE

from tensorflow.keras.applications.inception_v3 import InceptionV3

def create_model():

    pre_trained_model = InceptionV3(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        weights='imagenet',
        include_top=False
    )

    for layer in pre_trained_model.layers:
        layer.trainable = False

    last_layer = pre_trained_model.get_layer('mixed7')

    last_output = last_layer.output

    x = layers.Flatten()(last_output)

    x = layers.Dense(
        256,
        activation='relu'
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.Dense(
        128,
        activation='relu'
    )(x)

    x = layers.Dropout(0.3)(x)

    x = layers.BatchNormalization()(x)

    output = layers.Dense(
        3,
        activation='softmax'
    )(x)

    model = keras.Model(
        pre_trained_model.input,
        output
    )

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model
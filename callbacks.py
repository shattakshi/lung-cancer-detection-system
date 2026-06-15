from import_libraries import *

from keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)

class myCallback(tf.keras.callbacks.Callback):

    def on_epoch_end(self, epoch, logs={}):

        if logs.get('val_accuracy') > 0.90:

            print(
                '\nValidation accuracy reached 90%'
            )

            self.model.stop_training = True

es = EarlyStopping(
    patience=3,
    monitor='val_accuracy',
    restore_best_weights=True
)

lr = ReduceLROnPlateau(
    monitor='val_loss',
    patience=2,
    factor=0.5,
    verbose=1
)
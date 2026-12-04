"""Shared CNN architecture for baseline and both search strategies."""
from tensorflow import keras

BASELINE = dict(filters=32, units=128, dropout=0.2, activation='relu', learning_rate=0.001)


def build_model(filters=32, units=128, dropout=0.2, activation='relu', learning_rate=0.001):
    model = keras.Sequential([
        keras.Input(shape=(32, 32, 3)),
        keras.layers.Conv2D(filters, 3, padding='same', activation=activation),
        keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(filters, 3, padding='same', activation=activation),
        keras.layers.MaxPooling2D(),
        keras.layers.Flatten(),
        keras.layers.Dense(units, activation=activation),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(10, activation='softmax'),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


def model_builder(hp):
    return build_model(
        filters=hp.Choice('filters', [32, 64, 128]),
        units=hp.Choice('units', [64, 128, 256]),
        dropout=hp.Choice('dropout', [0.2, 0.3, 0.5]),
        activation=hp.Choice('activation', ['relu', 'tanh']),
        learning_rate=hp.Choice('learning_rate', [0.001, 0.0001, 0.01]),
    )

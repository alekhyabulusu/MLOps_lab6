"""Load CIFAR-10 and create a shared stratified validation split."""
import numpy as np
from sklearn.model_selection import train_test_split


def split_data(x, y, seed=42, quick=False):
    y = np.asarray(y).reshape(-1)
    if quick:
        x, _, y, _ = train_test_split(x, y, train_size=2000, stratify=y, random_state=seed)
    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=seed)
    return (x_train.astype('float32') / 255, y_train), (x_val.astype('float32') / 255, y_val)


def load_data(seed=42, quick=False):
    from tensorflow import keras
    (x, y), (xt, yt) = keras.datasets.cifar10.load_data()
    train, val = split_data(x, y, seed, quick)
    if quick:
        xt, _, yt, _ = train_test_split(xt, yt.reshape(-1), train_size=500,
                                       stratify=yt.reshape(-1), random_state=seed)
    return train, val, (xt.astype('float32') / 255, yt.reshape(-1))

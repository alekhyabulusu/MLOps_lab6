import numpy as np
from tuning.data import split_data


def test_split():
    x = np.full((100, 32, 32, 3), 255, dtype=np.uint8)
    y = np.repeat(np.arange(10), 10)
    (a, b), (c, d) = split_data(x, y)
    assert a.shape == (80, 32, 32, 3)
    assert c.shape[0] == 20
    assert a.max() == 1
    assert np.bincount(b).tolist() == [8] * 10
    assert np.bincount(d).tolist() == [2] * 10

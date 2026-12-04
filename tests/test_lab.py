import pytest
pytest.importorskip('tensorflow')
kt = pytest.importorskip('keras_tuner')
from tuning.lab import make_tuner


def test_tuners(tmp_path):
    assert isinstance(make_tuner('hyperband', tmp_path, 3, 2, 42), kt.Hyperband)
    assert isinstance(make_tuner('random', tmp_path, 3, 2, 42), kt.RandomSearch)

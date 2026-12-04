import pytest
pytest.importorskip('tensorflow')
kt = pytest.importorskip('keras_tuner')
from tuning.models import model_builder


def test_search_space():
    hp = kt.HyperParameters()
    model = model_builder(hp)
    assert model.output_shape == (None, 10)
    assert set(hp.values) == {'filters', 'units', 'dropout', 'activation', 'learning_rate'}

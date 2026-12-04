from tuning.compare import save_results


def test_outputs(tmp_path):
    save_results([dict(model='baseline', validation_accuracy=.5, test_accuracy=.4,
                       test_loss=1.2, search_seconds=0)], {'baseline': {}}, tmp_path)
    for name in ['comparison.csv', 'comparison.png', 'best_hyperparameters.json']:
        assert (tmp_path / name).stat().st_size > 0

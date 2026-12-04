"""Run the baseline and automated hyperparameter searches."""
from time import perf_counter
import keras_tuner as kt
from tensorflow import keras
from .models import BASELINE, build_model, model_builder


def make_tuner(strategy, output, epochs, trials, seed):
    common = dict(hypermodel=model_builder, objective='val_accuracy', seed=seed,
                  directory=str(output / 'search'), project_name=strategy, overwrite=True)
    if strategy == 'hyperband':
        return kt.Hyperband(**common, max_epochs=epochs, factor=3)
    if strategy == 'random':
        return kt.RandomSearch(**common, max_trials=trials)
    raise ValueError(f'Unknown strategy: {strategy}')


def callbacks(path):
    return [keras.callbacks.EarlyStopping(monitor='val_accuracy', mode='max', patience=2,
                                          restore_best_weights=True),
            keras.callbacks.TensorBoard(log_dir=str(path))]


def run_experiment(strategy, train, val, test, output, search_epochs, trials, final_epochs, seed):
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    params = BASELINE.copy()
    elapsed = 0.0
    count = 0
    search_score = None
    if strategy != 'baseline':
        tuner = make_tuner(strategy, output, search_epochs, trials, seed)
        start = perf_counter()
        tuner.search(*train, validation_data=val, epochs=search_epochs, batch_size=64,
                     callbacks=callbacks(output / 'logs' / strategy / 'search'))
        elapsed = perf_counter() - start
        best = tuner.get_best_hyperparameters(1)[0]
        params = {key: best.get(key) for key in BASELINE}
        count = sum(t.status == 'COMPLETED' for t in tuner.oracle.trials.values())
        search_score = float(tuner.oracle.get_best_trials(1)[0].score)
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = build_model(**params)
    model.fit(*train, validation_data=val, epochs=final_epochs, batch_size=64,
              callbacks=callbacks(output / 'logs' / strategy / 'final'))
    validation = model.evaluate(*val, return_dict=True, verbose=0)
    evaluation = model.evaluate(*test, return_dict=True, verbose=0)
    return dict(model=strategy, validation_accuracy=float(validation['accuracy']),
                test_accuracy=float(evaluation['accuracy']), test_loss=float(evaluation['loss']),
                search_seconds=elapsed, completed_trials=count, search_best_accuracy=search_score), params

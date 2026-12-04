import argparse
from pathlib import Path
from datetime import datetime, timezone


def main():
    parser = argparse.ArgumentParser(description='Compare CIFAR-10 hyperparameter searches')
    parser.add_argument('--strategy', choices=['all', 'hyperband', 'random'], default='all')
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    from .data import load_data
    from .lab import run_experiment
    from .compare import save_results
    from tensorflow import keras
    keras.utils.set_random_seed(args.seed)
    train, val, test = load_data(args.seed, args.quick)
    output = Path('results/cifar10') / ('quick' if args.quick else 'full') / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True)
    strategies = ['baseline'] + (['hyperband', 'random'] if args.strategy == 'all' else [args.strategy])
    rows, params = [], {}
    for strategy in strategies:
        row, params[strategy] = run_experiment(strategy, train, val, test, output,
            search_epochs=3 if args.quick else 9, trials=2 if args.quick else 6,
            final_epochs=2 if args.quick else 10, seed=args.seed)
        rows.append(row)
    save_results(rows, params, output)
    print(f'Completed. Results: {output}')


if __name__ == '__main__':
    main()

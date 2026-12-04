"""Save actual experiment metrics and comparison plots."""
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def save_results(rows, params, output):
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'comparison.csv', index=False)
    (output / 'best_hyperparameters.json').write_text(json.dumps(params, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    frame.plot.bar(x='model', y=['validation_accuracy', 'test_accuracy'], ax=axes[0], rot=0)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel('Accuracy')
    frame.plot.bar(x='model', y='search_seconds', ax=axes[1], rot=0, legend=False)
    axes[1].set_ylabel('Search time (seconds)')
    fig.tight_layout()
    fig.savefig(output / 'comparison.png', dpi=150)
    plt.close(fig)
    print(frame.to_string(index=False))

# MLOps Lab 6: Hyperparameter Tuning

This lab extends the original Hyperparameter Tuning lab by implementing and comparing two automated hyperparameter optimization strategies: Hyperband and Random Search.

The modified implementation uses the CIFAR-10 dataset, a Convolutional Neural Network (CNN), an expanded search space, and automated experiment evaluation.

The objective is to investigate how different hyperparameter tuning strategies affect model performance and computational efficiency.

## Changes to the Original Lab

The original `Keras_Tuner.ipynb` notebook is preserved in the `original/` directory for reference. The modified implementation is organized as a modular Python package under the `tuning/` directory.

| Component | Original Lab | Modified Lab |
|---|---|---|
| Dataset | Fashion MNIST | CIFAR-10 |
| Model architecture | Dense Neural Network | CNN |
| Tuning algorithm | Hyperband | Hyperband and Random Search |
| Tunable hyperparameters | 2 | 5 |
| Dropout | Fixed | Tunable |
| Activation function | Fixed | Tunable |
| Data splitting | Validation split | Stratified train-validation split |
| Reproducibility | Limited | Fixed random seeds |
| Evaluation | Accuracy | Accuracy, loss, search time and trial count |
| Experiment tracking | TensorBoard | TensorBoard, CSV, JSON and plots |
| Code organization | Jupyter Notebook | Modular Python package |
| Automated testing | None | Pytest |

The primary modification to the core concept of the lab is the introduction of Random Search alongside Hyperband and the expansion of the hyperparameter search space. Both algorithms are evaluated using the same dataset and model-building function.

## Repository Structure

```text
MLOps_lab6/
├── original/
│   └── Keras_Tuner.ipynb
├── tuning/
│   ├── __init__.py
│   ├── __main__.py
│   ├── data.py
│   ├── models.py
│   ├── lab.py
│   └── compare.py
├── tests/
│   ├── test_data.py
│   ├── test_models.py
│   ├── test_lab.py
│   └── test_compare.py
├── results/
├── screenshots/
├── requirements.txt
├── .gitignore
└── README.md
```

### Module Description

- `data.py`: Loads CIFAR-10, normalizes images and creates stratified training and validation splits.
- `models.py`: Defines the baseline CNN and the tunable CNN with an expanded hyperparameter search space.
- `lab.py`: Implements Hyperband, Random Search, early stopping, model training and evaluation.
- `compare.py`: Generates comparison tables, plots and hyperparameter reports.
- `__main__.py`: Provides the command-line interface for running experiments.
- `tests/`: Contains automated tests for individual pipeline components.
- `results/`: Stores experimental outputs.
- `screenshots/`: Contains TensorBoard visualizations.
- `original/`: Preserves the original lab notebook.

## Dataset

The modified lab uses CIFAR-10, which consists of 60,000 RGB images of size 32 × 32 pixels distributed across 10 classes:

- Airplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

The dataset is automatically downloaded through the Keras datasets API. No manual dataset download is required.

### Data Preprocessing

- Normalize pixel values from the range [0, 255] to [0, 1].
- Create a stratified training and validation split.
- Use fixed random seeds for reproducibility.
- Keep the test dataset separate from hyperparameter selection.

The full experiment uses the following dataset split:

| Dataset Split | Number of Images |
|---|---:|
| Training | 40,000 |
| Validation | 10,000 |
| Testing | 10,000 |

## Hyperparameter Optimization

### Hyperband

Hyperband is a resource-efficient hyperparameter optimization algorithm that allocates training epochs adaptively.

It initially evaluates multiple configurations using smaller training budgets and allocates additional resources to promising configurations while eliminating poorly performing ones.

### Random Search

Random Search randomly samples hyperparameter configurations from a predefined search space.

Each sampled configuration is trained and evaluated using validation accuracy. Unlike Hyperband, Random Search does not use successive halving to allocate training resources.

### Hyperparameter Search Space

Both tuning algorithms use the same search space.

| Hyperparameter | Search Space |
|---|---|
| Convolutional filters | 32, 64, 128 |
| Dense units | 64, 128, 256 |
| Dropout rate | 0.2, 0.3, 0.5 |
| Activation function | ReLU, Tanh |
| Learning rate | 0.01, 0.001, 0.0001 |
| Optimizer | Adam (fixed) |
| Optimization objective | Validation accuracy |

The best hyperparameter configuration from each search algorithm is used to build and retrain a final model.

## Experiment Workflow

```mermaid
graph TD
    A[CIFAR-10 Dataset] --> B[Data Preprocessing]
    B --> C[Baseline CNN]
    B --> D[Tunable CNN]
    D --> E[Hyperband]
    D --> F[Random Search]
    E --> G[Best Hyperparameters]
    F --> H[Best Hyperparameters]
    G --> I[Retrain Hyperband Model]
    H --> J[Retrain Random Search Model]
    C --> K[Test Evaluation]
    I --> K
    J --> K
    K --> L[Performance Comparison]
    L --> M[CSV, JSON and Plots]
```

## Installation and Environment Setup

### Prerequisites

The following software must be installed before running the project:

- Python 3.13 (verified using Python 3.13.18)
- Git
- pip

A GPU is optional. The project can be executed on a CPU, although the full experiment may take longer.

Python can be downloaded from:

https://www.python.org/downloads/

Git can be downloaded from:

https://git-scm.com/downloads

### Verified Environment

The full experiment and automated tests were successfully executed on macOS.

| Software | Version |
|---|---|
| Python | 3.13.18 |
| TensorFlow | 2.20.0 |
| Keras | 3.11.3 |
| Keras Tuner | 1.4.7 |
| NumPy | 2.2.6 |
| Pandas | 2.3.3 |
| Scikit-learn | 1.7.2 |
| Matplotlib | 3.10.6 |
| TensorBoard | 2.20.0 |
| Pytest | 8.4.2 |
| Setuptools | 80.9.0 |

### Step 1: Clone the Repository

```bash
git clone https://github.com/alekhyabulusu/MLOps_lab6.git
cd MLOps_lab6
```

### Step 2: Create a Virtual Environment

Check the installed Python version:

```bash
python3 --version
```

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

For Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Check for dependency conflicts:

```bash
python -m pip check
```

The expected output is:

```text
No broken requirements found.
```

## Running the Project

All commands should be executed from the repository root directory with the virtual environment activated.

### Quick Experiment

The quick mode uses a smaller subset of CIFAR-10 and reduced training budgets to verify that the complete pipeline works.

```bash
python -m tuning --quick
```

This is recommended before running the full experiment.

### Full Experiment

To train the baseline CNN and execute both hyperparameter tuning algorithms:

```bash
python -m tuning
```

### Run Hyperband Individually

```bash
python -m tuning --strategy hyperband
```

### Run Random Search Individually

```bash
python -m tuning --strategy random
```

### Experiment Configuration

| Configuration | Quick Mode | Full Mode |
|---|---:|---:|
| Training samples | 1,600 | 40,000 |
| Validation samples | 400 | 10,000 |
| Test samples | 500 | 10,000 |
| Maximum search epochs | 3 | 9 |
| Random Search trials | 2 | 6 |
| Final training epochs | 2 | 10 |

Hyperband determines its own number of trials based on its resource allocation strategy.

On an Apple Silicon Mac, the full experiment takes approximately 45 minutes. Execution time may vary depending on hardware and available computational resources.

## Expected Output

During execution, the terminal displays:

- Dataset loading and preprocessing information.
- Baseline CNN training progress.
- Hyperparameter configurations for individual trials.
- Training and validation accuracy.
- Training and validation loss.
- Best validation accuracy during the search.
- Final model evaluation results.

A successful execution completes model training and evaluation without errors and generates the experimental comparison files.

The full experiment generates outputs under:

```text
results/
└── cifar10/
    └── full/
        └── <run_timestamp>/
            ├── comparison.csv
            ├── comparison.png
            ├── best_hyperparameters.json
            ├── logs/
            └── search/
```

The quick experiment generates its outputs under the corresponding quick-mode directory.

### Generated Artifacts

| Artifact | Description |
|---|---|
| `comparison.csv` | Model performance and search efficiency metrics |
| `comparison.png` | Visual comparison of experimental results |
| `best_hyperparameters.json` | Selected hyperparameter configurations |
| `logs/` | TensorBoard experiment logs |
| `search/` | Intermediate hyperparameter tuning artifacts |

The reported experimental results are available in `results/cifar10/full/20261203T205303324314Z/`. Intermediate tuning checkpoints are excluded from the repository to reduce its size and are regenerated during execution.

## Experimental Results

The full experiment was successfully executed using CIFAR-10.

### Model Performance Comparison

| Metric | Baseline | Hyperband | Random Search |
|---|---:|---:|---:|
| Validation accuracy | 68.94% | 71.09% | 71.09% |
| Test accuracy | 68.39% | 70.39% | 70.39% |
| Test loss | 0.9351 | 0.8647 | 0.8647 |
| Search time (seconds) | N/A | 1024.99 | 1160.41 |
| Search duration | N/A | 17m 05s | 19m 20s |
| Completed trials | N/A | 23 | 6 |
| Best search validation accuracy | N/A | 70.53% | 71.47% |

### Best Hyperparameters

| Hyperparameter | Baseline | Hyperband | Random Search |
|---|---|---|---|
| Convolutional filters | 32 | 128 | 128 |
| Dense units | 128 | 128 | 128 |
| Dropout rate | 0.2 | 0.3 | 0.3 |
| Activation function | ReLU | ReLU | ReLU |
| Learning rate | 0.001 | 0.001 | 0.001 |

### Results and Discussion

Both Hyperband and Random Search improved the baseline CNN's test accuracy from 68.39% to 70.39%, representing an improvement of 2 percentage points.

Validation accuracy improved from 68.94% to 71.09%, while test loss decreased from 0.9351 to 0.8647, representing a reduction of approximately 7.53%.

Both optimization algorithms selected the same hyperparameter configuration. Compared with the baseline model, the selected configuration increased the number of convolutional filters from 32 to 128 and the dropout rate from 0.2 to 0.3.

Increasing the number of convolutional filters provides greater capacity for learning image features, while increasing dropout provides stronger regularization. The experiment demonstrates the benefit of the selected configuration as a whole, rather than isolating the individual contribution of each hyperparameter.

Since both algorithms selected identical hyperparameters and the final training process uses fixed random seeds, the final models achieved identical evaluation results in this experiment.

### Computational Efficiency

Hyperband completed 23 trials in approximately 17 minutes and 5 seconds, whereas Random Search completed 6 trials in approximately 19 minutes and 20 seconds.

Hyperband required approximately 11.67% less search time than Random Search, saving around 2 minutes and 15 seconds.

This demonstrates the potential computational benefit of Hyperband's adaptive resource allocation. However, the algorithms use different search budgets, and Hyperband trials may represent different training stages of the same configuration. Therefore, trial counts alone should not be interpreted as a direct comparison of computational effort.

Random Search achieved a slightly higher validation accuracy during the search phase, but both algorithms achieved identical final model performance after retraining.

## TensorBoard Visualization

TensorBoard is used to monitor model training and compare experimental runs.

To launch TensorBoard:

```bash
python -m tensorboard.main --logdir results/cifar10
```

Open the following URL in a web browser:

```text
http://localhost:6006
```

Navigate to the Scalars or Time Series tab to visualize:

- Training accuracy
- Validation accuracy
- Training loss
- Validation loss

Select the final training runs for the baseline, Hyperband and Random Search models. Individual hyperparameter search trials can be deselected to make the comparison easier to interpret.

Because Hyperband and Random Search selected identical hyperparameters, their final training curves may overlap.

### Training and Validation Visualizations

TensorBoard screenshots from the successful experiment are available in the [screenshots](screenshots/) directory.

The visualizations provide additional evidence of successful model training and allow comparison of convergence and generalization across the three models.

To stop TensorBoard, press `Ctrl + C` in the terminal.

## Automated Testing

The project includes automated unit tests using Pytest to verify the functionality of individual pipeline components.

To execute all tests:

```bash
python -m pytest -v
```

### Test Coverage

| Test File | Test Function | Description | Status |
|---|---|---|---|
| `test_data.py` | `test_split` | Verifies dataset preprocessing and splitting | PASSED |
| `test_models.py` | `test_search_space` | Verifies the expanded hyperparameter search space | PASSED |
| `test_lab.py` | `test_tuners` | Verifies initialization of both tuning algorithms | PASSED |
| `test_compare.py` | `test_outputs` | Verifies generation of comparison artifacts | PASSED |

### Actual Test Results

```text
tests/test_compare.py::test_outputs PASSED
tests/test_data.py::test_split PASSED
tests/test_lab.py::test_tuners PASSED
tests/test_models.py::test_search_space PASSED

4 passed, 14 warnings in 9.36s
```

All four automated tests passed successfully, with no failures or skipped tests.

The 14 warnings were non-blocking deprecation warnings originating from Matplotlib's Pyparsing dependency. These warnings did not affect successful test execution.

## Troubleshooting

### TensorBoard: ModuleNotFoundError for pkg_resources

The following error may occur when launching TensorBoard:

```text
ModuleNotFoundError: No module named 'pkg_resources'
```

This occurs when the installed version of Setuptools does not provide the `pkg_resources` module required by TensorBoard.

Install a compatible version:

```bash
python -m pip install setuptools==80.9.0
```

Verify the installation:

```bash
python -c "import pkg_resources; print('Import successful')"
```

Restart TensorBoard:

```bash
python -m tensorboard.main --logdir results/cifar10
```

The compatible Setuptools version is included in `requirements.txt` to prevent this issue.

### TensorFlow Installation Issues

Ensure that the virtual environment is activated and that the installed Python version is supported by the specified TensorFlow version.

Check the TensorFlow installation:

```bash
python -c "import tensorflow as tf; print(tf.__version__)"
```

Expected version:

```text
2.20.0
```

### Long Training Time

Hyperparameter optimization requires training multiple model configurations, making it more computationally expensive than training a single model.

If the full experiment takes too long, use quick mode:

```bash
python -m tuning --quick
```

Alternatively, run the tuning algorithms individually.

### Dataset Download Issues

CIFAR-10 is downloaded automatically during the first execution. Ensure that an internet connection is available and sufficient disk space exists.

### TensorBoard Port Already in Use

If port 6006 is occupied, use another port:

```bash
python -m tensorboard.main --logdir results/cifar10 --port 6007
```

Open:

```text
http://localhost:6007
```

## Reproducibility

The following practices are implemented to improve reproducibility:

- Fixed random seeds.
- Stratified training and validation splits.
- Identical hyperparameter search spaces for both algorithms.
- Consistent validation and test datasets.
- Version-pinned dependencies.
- Automated experiment reporting.
- Separate experiment output directories.
- Automated unit testing.

Exact training results and execution times may vary across hardware platforms and software environments.

The full experiment and tests were verified in the documented macOS environment. Installation on other operating systems has not been independently verified.

## Limitations

- The experiment was conducted using a single random seed.
- Hyperband and Random Search use different computational budgets.
- The hyperparameter search space is intentionally limited to reduce computational cost.
- Results are specific to the CIFAR-10 dataset and the selected CNN architecture.
- Search duration depends on hardware and system resources.
- A single experiment is insufficient to establish that one tuning algorithm is universally superior.
- The individual effects of each selected hyperparameter were not evaluated through ablation studies.

## Conclusion

This modified lab demonstrates the practical application of automated hyperparameter optimization using Hyperband and Random Search.

Both algorithms successfully improved the baseline CNN's test accuracy from 68.39% to 70.39% while reducing test loss.

Although both algorithms selected identical optimal configurations within the explored search space, Hyperband achieved the same final model performance with approximately 11.67% less hyperparameter search time in this experiment.

The project also incorporates important MLOps practices, including modular code organization, reproducible experiments, dependency management, automated testing, experiment tracking and automated result generation.

Overall, the lab demonstrates the importance of considering both predictive performance and computational efficiency when selecting a hyperparameter optimization strategy.

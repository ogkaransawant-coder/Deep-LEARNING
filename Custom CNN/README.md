# Task 2 — Custom CNN for Road Sign Occlusion Detection

A dual-head Convolutional Neural Network built with TensorFlow/Keras to jointly perform **43-class traffic sign classification** and **binary occlusion detection** (clean vs. synthetically occluded signs) on the German Traffic Sign Recognition Benchmark (GTSRB).

## Project Structure

```text
task2/
├── data/               # Auto-downloaded GTSRB training and test sets
├── plots/              # Generated visualization PNGs
├── main.py             # End-to-end download, preprocessing, training, evaluation, and plotting
├── requirements.txt    # Python package dependencies
├── README.md           # Installation and execution instructions
└── report.md           # Technical report and experimental results
```

## Installation

1. Navigate to the `task2` directory:
   ```bash
   cd task2
   ```

2. (Optional) Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Execution

Run the end-to-end training, evaluation, and visualization pipeline:

```bash
python main.py
```

### What `main.py` Does

1. **Dataset Download**: Automatically downloads and extracts the official GTSRB training and test archives into `data/` if they are not already present locally (requires internet access on first run).
2. **Leakage-Free Splitting**: Splits the training data 80/20 by physical sign track (`StratifiedGroupKFold`) into training and validation sets, and keeps the official GTSRB test set separate—all before applying any synthetic occlusions.
3. **Preprocessing & Synthetic Occlusion**: Resizes images to `32 × 32` RGB, normalizes pixel values to `[0, 1]`, and generates balanced (50% clean / 50% occluded) datasets per split using synthetic leaves, mud patches, and graffiti.
4. **Model Training**: Trains a custom `32 → 64 → 128` CNN with a shared dense layer and two output heads (Softmax for 43-class sign classification; Sigmoid for binary occlusion detection) for 16 epochs using Adam (`batch_size=32`, fixed seed `42`).
5. **Evaluation & Visualization**: Evaluates on the unseen test set (accuracy, precision, recall, F1-score, and confusion matrix at threshold `0.5`) and saves six plots inside `plots/`:
   - `original_and_occluded_examples.png`
   - `loss_curves.png`
   - `sign_accuracy_curves.png`
   - `occlusion_accuracy_curves.png`
   - `occlusion_confusion_matrix.png`
   - `sample_test_predictions.png`

# Task 1: Model Validation Suite with Regularization Experiments

This project builds and compares three TensorFlow/Keras neural network models on the Breast Cancer Wisconsin dataset to detect overfitting and evaluate the impact of Dropout and L2 regularization.

## Project Structure

```text
task1/
├── main.py
├── requirements.txt
├── README.md
├── report.md
└── plots/
    ├── baseline_loss.png
    ├── dropout_loss.png
    ├── l2_loss.png
    └── accuracy_comparison.png
```

## Setup and Execution

1. Navigate to the `task1` directory (or run from the repository root):

   ```bash
   cd task1
   ```

2. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the experiment suite:

   ```bash
   python3 main.py
   ```

Running `main.py` will:
- Load and preprocess the Breast Cancer Wisconsin dataset (70% train / 15% validation / 15% test split, fitting imputation and standardization only on the training set).
- Train the Baseline, Dropout (`rate=0.3`), and L2 (`lambda=0.01`) models for 100 epochs with a fixed random seed (`42`).
- Save learning curve plots to `task1/plots/`.
- Print a comparison table of training accuracy, validation accuracy, test accuracy, and unpenalized test predictive loss.

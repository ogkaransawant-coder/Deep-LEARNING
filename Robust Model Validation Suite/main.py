"""Model validation suite comparing Baseline, Dropout, and L2-regularized MLPs."""

import os
import random
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Input, Sequential, layers, regularizers

RANDOM_SEED = 42
EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001
HIDDEN_UNITS = (128, 64, 32)
DROPOUT_RATE = 0.3
L2_LAMBDA = 0.01

PLOTS_DIR = Path(__file__).resolve().parent / "plots"


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds across Python, NumPy, and TensorFlow for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def load_and_preprocess_data(seed: int = RANDOM_SEED):
    """Load dataset, split into 70/15/15 train/val/test, and fit preprocessing on train only."""
    dataset = load_breast_cancer()
    features, targets = dataset.data, dataset.target

    missing_count = int(np.isnan(features).sum())
    print(f"Dataset: Breast Cancer Wisconsin (samples={features.shape[0]}, features={features.shape[1]})")
    print(f"Missing values detected: {missing_count}")
    print(
        f"Class distribution: malignant(0)={int((targets == 0).sum())}, "
        f"benign(1)={int((targets == 1).sum())}"
    )

    # Stratified split: 70% train, 15% validation, 15% test
    x_train, x_temp, y_train, y_temp = train_test_split(
        features,
        targets,
        test_size=0.30,
        stratify=targets,
        random_state=seed,
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=seed,
    )

    # Fit imputer and scaler strictly on training data to prevent data leakage
    imputer = SimpleImputer(strategy="median")
    x_train = imputer.fit_transform(x_train)
    x_val = imputer.transform(x_val)
    x_test = imputer.transform(x_test)

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_val = scaler.transform(x_val)
    x_test = scaler.transform(x_test)

    print(
        f"Split sizes -> Train: {len(x_train)} ({len(x_train) / len(features):.1%}), "
        f"Val: {len(x_val)} ({len(x_val) / len(features):.1%}), "
        f"Test: {len(x_test)} ({len(x_test) / len(features):.1%})"
    )
    return x_train, x_val, x_test, y_train, y_val, y_test


def build_model(
    input_dim: int,
    dropout_rate: float = 0.0,
    l2_lambda: float = 0.0,
) -> tf.keras.Model:
    """Build and compile an MLP with optional Dropout or L2 regularization."""
    reg = regularizers.l2(l2_lambda) if l2_lambda > 0.0 else None

    model_layers = [Input(shape=(input_dim,))]
    for units in HIDDEN_UNITS:
        model_layers.append(
            layers.Dense(units, activation="relu", kernel_regularizer=reg)
        )
        if dropout_rate > 0.0:
            model_layers.append(layers.Dropout(dropout_rate))
    model_layers.append(layers.Dense(1, activation="sigmoid"))

    model = Sequential(model_layers)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_model(
    name: str,
    model: tf.keras.Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
):
    """Train a compiled Keras model and return its training history."""
    print(f"\nTraining {name}...")
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0,
    )
    print(
        f"  Final Epoch ({EPOCHS}) -> "
        f"loss: {history.history['loss'][-1]:.4f}, "
        f"acc: {history.history['accuracy'][-1]:.4f}, "
        f"val_loss: {history.history['val_loss'][-1]:.4f}, "
        f"val_acc: {history.history['val_accuracy'][-1]:.4f}"
    )
    return history


def plot_loss_curve(
    history,
    title: str,
    output_path: Path,
    ylabel: str = "Binary Cross-Entropy Loss",
) -> None:
    """Plot training and validation loss curves for a single model."""
    epochs = range(1, len(history.history["loss"]) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history.history["loss"], label="Training Loss", linewidth=2)
    ax.plot(
        epochs,
        history.history["val_loss"],
        label="Validation Loss",
        linewidth=2,
        linestyle="--",
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_accuracy_comparison(histories: dict, output_path: Path) -> None:
    """Plot training and validation accuracy across all models side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    colors = {
        "Baseline": "#1f77b4",
        "Dropout": "#2ca02c",
        "L2 Regularization": "#d62728",
    }

    for name, history in histories.items():
        epochs = range(1, len(history.history["accuracy"]) + 1)
        color = colors.get(name)
        axes[0].plot(
            epochs,
            history.history["accuracy"],
            label=name,
            color=color,
            linewidth=2,
        )
        axes[1].plot(
            epochs,
            history.history["val_accuracy"],
            label=name,
            color=color,
            linewidth=2,
        )

    axes[0].set_title("Training Accuracy Comparison", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, linestyle=":", alpha=0.6)

    axes[1].set_title("Validation Accuracy Comparison", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, linestyle=":", alpha=0.6)

    fig.suptitle(
        "Model Accuracy Across Epochs (Baseline vs. Dropout vs. L2)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_model(
    model: tf.keras.Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Compute train/val/test accuracy and unpenalized test binary cross-entropy loss."""
    _, train_acc = model.evaluate(x_train, y_train, verbose=0)
    _, val_acc = model.evaluate(x_val, y_val, verbose=0)
    _, test_acc = model.evaluate(x_test, y_test, verbose=0)

    # Compute predictive binary cross-entropy directly from probabilities so L2 penalty is excluded
    y_test_prob = model(x_test, training=False).numpy().ravel()
    bce_fn = tf.keras.losses.BinaryCrossentropy()
    test_pred_loss = float(bce_fn(y_test, y_test_prob).numpy())

    return {
        "train_acc": float(train_acc),
        "val_acc": float(val_acc),
        "test_acc": float(test_acc),
        "test_loss": test_pred_loss,
    }


def print_results_table(results: dict) -> None:
    """Print a formatted comparison table of evaluation metrics."""
    header = (
        f"{'Model':<20} | {'Train Acc':>10} | {'Val Acc':>10} | "
        f"{'Test Acc':>10} | {'Test Pred Loss':>14}"
    )
    separator = "-" * len(header)
    print("\n" + separator)
    print(header)
    print(separator)
    for name, metrics in results.items():
        print(
            f"{name:<20} | "
            f"{metrics['train_acc']:>10.4f} | "
            f"{metrics['val_acc']:>10.4f} | "
            f"{metrics['test_acc']:>10.4f} | "
            f"{metrics['test_loss']:>14.4f}"
        )
    print(separator)


def main() -> None:
    """Run data preprocessing, model experiments, plotting, and test evaluation."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    set_global_seed(RANDOM_SEED)

    x_train, x_val, x_test, y_train, y_val, y_test = load_and_preprocess_data(RANDOM_SEED)
    input_dim = x_train.shape[1]

    experiments = [
        ("Baseline", {"dropout_rate": 0.0, "l2_lambda": 0.0}),
        ("Dropout", {"dropout_rate": DROPOUT_RATE, "l2_lambda": 0.0}),
        ("L2 Regularization", {"dropout_rate": 0.0, "l2_lambda": L2_LAMBDA}),
    ]

    models = {}
    histories = {}
    results = {}

    for name, config in experiments:
        # Reset seed before each model so initial weights and batch shuffling are identical
        set_global_seed(RANDOM_SEED)
        model = build_model(input_dim=input_dim, **config)
        history = train_model(name, model, x_train, y_train, x_val, y_val)
        models[name] = model
        histories[name] = history

    # Save required learning curve plots
    plot_loss_curve(
        histories["Baseline"],
        "Baseline Model: Training vs. Validation Loss",
        PLOTS_DIR / "baseline_loss.png",
    )
    plot_loss_curve(
        histories["Dropout"],
        f"Dropout Model (rate={DROPOUT_RATE}): Training vs. Validation Loss",
        PLOTS_DIR / "dropout_loss.png",
    )
    plot_loss_curve(
        histories["L2 Regularization"],
        f"L2 Model (lambda={L2_LAMBDA}): Training vs. Validation Loss",
        PLOTS_DIR / "l2_loss.png",
        ylabel="Total Loss (BCE + L2 Penalty)",
    )
    plot_accuracy_comparison(histories, PLOTS_DIR / "accuracy_comparison.png")

    # Evaluate all models on train, validation, and test splits
    for name, model in models.items():
        results[name] = evaluate_model(
            model, x_train, y_train, x_val, y_val, x_test, y_test
        )

    print_results_table(results)

    # Report minimum validation loss epoch for each model to aid overfitting analysis
    print("\nValidation Loss Summary (Best Epoch):")
    for name, history in histories.items():
        val_losses = history.history["val_loss"]
        best_epoch = int(np.argmin(val_losses)) + 1
        print(
            f"  {name:<20} -> min val_loss: {val_losses[best_epoch - 1]:.4f} "
            f"at epoch {best_epoch}, final val_loss: {val_losses[-1]:.4f}"
        )


if __name__ == "__main__":
    main()

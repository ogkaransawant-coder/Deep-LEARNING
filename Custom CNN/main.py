"""Custom multi-head CNN for GTSRB traffic sign classification and occlusion detection."""

from __future__ import annotations

import csv
import os
import random
import urllib.request
import zipfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
IMG_SIZE = 32
NUM_CLASSES = 43
BATCH_SIZE = 32
EPOCHS = 16
OCCLUSION_TYPES = ("leaf", "mud", "graffiti")

GTSRB_BASE_URL = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370"
GTSRB_ARCHIVES = (
    ("GTSRB_Final_Training_Images.zip", "GTSRB/Final_Training/Images"),
    ("GTSRB_Final_Test_Images.zip", "GTSRB/Final_Test/Images"),
    ("GTSRB_Final_Test_GT.zip", "GT-final_test.csv"),
)

# Standard GTSRB 43-class names for readable visualization labels.
SIGN_NAMES = (
    "Speed 20", "Speed 30", "Speed 50", "Speed 60", "Speed 70",
    "Speed 80", "End Speed 80", "Speed 100", "Speed 120", "No Passing",
    "No Pass >3.5t", "Right of Way", "Priority Road", "Yield", "Stop",
    "No Vehicles", "No >3.5t", "No Entry", "Caution", "Curve Left",
    "Curve Right", "Double Curve", "Bumpy Road", "Slippery Road", "Narrow Right",
    "Road Work", "Traffic Signal", "Pedestrians", "Children", "Bicycles",
    "Ice/Snow", "Wild Animals", "End Limits", "Turn Right", "Turn Left",
    "Ahead Only", "Straight/Right", "Straight/Left", "Keep Right", "Keep Left",
    "Roundabout", "End No Pass", "End No >3.5t",
)


def set_global_seed(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def ensure_gtsrb_dataset(data_dir: Path) -> None:
    """Download and extract GTSRB training and test archives if not already present."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for archive_name, expected_rel_path in GTSRB_ARCHIVES:
        expected_path = data_dir / expected_rel_path
        if expected_path.exists():
            continue

        zip_path = data_dir / archive_name
        url = f"{GTSRB_BASE_URL}/{archive_name}"
        print(f"Downloading {archive_name} from {url} ...")
        urllib.request.urlretrieve(url, zip_path)

        print(f"Extracting {archive_name} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)
        zip_path.unlink(missing_ok=True)

        if not expected_path.exists():
            raise FileNotFoundError(
                f"Expected '{expected_path}' after extracting {archive_name}."
            )


def load_gtsrb_metadata(
    data_dir: Path,
) -> tuple[list[tuple[Path, int, str]], list[tuple[Path, int]]]:
    """Read image paths, class IDs, and physical track IDs from GTSRB CSV annotations."""
    train_root = data_dir / "GTSRB" / "Final_Training" / "Images"
    train_records: list[tuple[Path, int, str]] = []
    for class_id in range(NUM_CLASSES):
        class_dir = train_root / f"{class_id:05d}"
        gt_csv = class_dir / f"GT-{class_id:05d}.csv"
        with gt_csv.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                filename = row["Filename"]
                track_prefix = filename.split("_")[0]
                group_id = f"{class_id:05d}_{track_prefix}"
                train_records.append((class_dir / filename, int(row["ClassId"]), group_id))

    test_root = data_dir / "GTSRB" / "Final_Test" / "Images"
    test_csv = data_dir / "GT-final_test.csv"
    test_records: list[tuple[Path, int]] = []
    with test_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            test_records.append((test_root / row["Filename"], int(row["ClassId"])))

    return train_records, test_records


def split_records_by_track(
    train_records: list[tuple[Path, int, str]],
    seed: int = SEED,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Split training records 80/20 into train and val while keeping physical tracks intact."""
    labels = np.array([rec[1] for rec in train_records], dtype=np.int32)
    groups = np.array([rec[2] for rec in train_records])
    indices = np.arange(len(train_records))

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, val_idx = next(splitter.split(indices, labels, groups))

    train_split = [(train_records[i][0], train_records[i][1]) for i in train_idx]
    val_split = [(train_records[i][0], train_records[i][1]) for i in val_idx]
    return train_split, val_split


def _blend_with_mask(
    base_img: np.ndarray, overlay: np.ndarray, alpha_mask: np.ndarray
) -> np.ndarray:
    """Alpha-blend an RGB overlay onto a uint8 base image using a 2D float mask in [0, 1]."""
    alpha = alpha_mask[..., np.newaxis]
    blended = base_img.astype(np.float32) * (1.0 - alpha) + overlay.astype(np.float32) * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def _add_leaf_occlusion(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Overlay 1-2 synthetic leaf shapes with subtle vein and texture."""
    h, w = image.shape[:2]
    overlay = image.copy()
    mask = np.zeros((h, w), dtype=np.float32)

    num_leaves = int(rng.integers(1, 3))
    for _ in range(num_leaves):
        cx = int(rng.integers(5, w - 4))
        cy = int(rng.integers(5, h - 4))
        axis_major = int(rng.integers(4, 10))
        axis_minor = int(rng.integers(2, max(3, axis_major // 2 + 2)))
        angle = float(rng.uniform(0.0, 180.0))

        # Mix healthy green and autumn olive-brown leaf hues.
        if rng.random() < 0.7:
            color = (
                int(rng.integers(25, 80)),
                int(rng.integers(95, 165)),
                int(rng.integers(15, 55)),
            )
        else:
            color = (
                int(rng.integers(115, 175)),
                int(rng.integers(90, 140)),
                int(rng.integers(20, 50)),
            )

        leaf_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(leaf_mask, (cx, cy), (axis_major, axis_minor), angle, 0, 360, 255, -1)

        leaf_patch = np.full_like(image, color, dtype=np.int16)
        noise = rng.integers(-14, 15, size=image.shape, dtype=np.int16)
        leaf_patch = np.clip(leaf_patch + noise, 0, 255).astype(np.uint8)

        # Draw subtle central leaf vein along the major axis.
        rad = np.deg2rad(angle)
        dx = int(round(np.cos(rad) * max(axis_major - 1, 1)))
        dy = int(round(np.sin(rad) * max(axis_major - 1, 1)))
        vein_color = tuple(max(0, c - 30) for c in color)
        cv2.line(leaf_patch, (cx - dx, cy - dy), (cx + dx, cy + dy), vein_color, 1, cv2.LINE_AA)

        active = leaf_mask > 0
        overlay[active] = leaf_patch[active]
        opacity = float(rng.uniform(0.84, 0.98))
        mask = np.maximum(mask, (leaf_mask / 255.0) * opacity)

    return _blend_with_mask(image, overlay, mask)


def _add_mud_occlusion(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Overlay an irregular mottled mud patch with feathered splatter edges."""
    h, w = image.shape[:2]
    cx = int(rng.integers(6, w - 5))
    cy = int(rng.integers(6, h - 5))

    mud_mask = np.zeros((h, w), dtype=np.uint8)
    num_blobs = int(rng.integers(4, 8))
    for _ in range(num_blobs):
        ox = int(np.clip(cx + rng.integers(-5, 6), 1, w - 2))
        oy = int(np.clip(cy + rng.integers(-5, 6), 1, h - 2))
        rx = int(rng.integers(2, 6))
        ry = int(rng.integers(2, 6))
        angle = float(rng.uniform(0.0, 180.0))
        cv2.ellipse(mud_mask, (ox, oy), (rx, ry), angle, 0, 360, 255, -1)

    # Add small surrounding mud droplets.
    for _ in range(int(rng.integers(2, 6))):
        dx = int(np.clip(cx + rng.integers(-9, 10), 1, w - 2))
        dy = int(np.clip(cy + rng.integers(-9, 10), 1, h - 2))
        cv2.circle(mud_mask, (dx, dy), int(rng.integers(1, 3)), 255, -1)

    base_color = (
        int(rng.integers(75, 125)),
        int(rng.integers(50, 88)),
        int(rng.integers(25, 55)),
    )
    mud_patch = np.full_like(image, base_color, dtype=np.int16)
    texture = rng.integers(-20, 21, size=image.shape, dtype=np.int16)
    mud_patch = np.clip(mud_patch + texture, 0, 255).astype(np.uint8)

    soft_mask = cv2.GaussianBlur(mud_mask.astype(np.float32) / 255.0, (3, 3), 0.7)
    soft_mask *= float(rng.uniform(0.80, 0.96))
    return _blend_with_mask(image, mud_patch, soft_mask)


def _add_graffiti_occlusion(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Overlay spray-paint/marker graffiti strokes and paint speckles."""
    h, w = image.shape[:2]
    palette = (
        (235, 30, 145),
        (20, 215, 240),
        (245, 225, 25),
        (250, 110, 20),
        (75, 240, 35),
        (240, 240, 240),
        (25, 25, 25),
    )

    overlay = image.copy()
    mask = np.zeros((h, w), dtype=np.uint8)
    num_strokes = int(rng.integers(2, 5))

    for _ in range(num_strokes):
        color = palette[int(rng.integers(0, len(palette)))]
        num_pts = int(rng.integers(3, 6))
        x_start = int(rng.integers(2, w - 8))
        y_start = int(rng.integers(2, h - 8))
        pts = [[x_start, y_start]]
        for _ in range(num_pts - 1):
            nx = int(np.clip(pts[-1][0] + rng.integers(-10, 11), 1, w - 2))
            ny = int(np.clip(pts[-1][1] + rng.integers(-10, 11), 1, h - 2))
            pts.append([nx, ny])

        poly = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        thickness = int(rng.integers(1, 3))
        cv2.polylines(overlay, [poly], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)
        cv2.polylines(mask, [poly], isClosed=False, color=255, thickness=thickness, lineType=cv2.LINE_AA)

        # Add light spray-paint speckles near stroke vertices.
        for px, py in pts:
            for _ in range(int(rng.integers(3, 7))):
                sx = int(np.clip(px + rng.integers(-3, 4), 0, w - 1))
                sy = int(np.clip(py + rng.integers(-3, 4), 0, h - 1))
                overlay[sy, sx] = color
                mask[sy, sx] = 200

    alpha_mask = (mask.astype(np.float32) / 255.0) * float(rng.uniform(0.84, 0.98))
    return _blend_with_mask(image, overlay, alpha_mask)


def apply_synthetic_occlusion(
    image: np.ndarray, occlusion_type: str, rng: np.random.Generator
) -> np.ndarray:
    """Apply the specified synthetic occlusion type to a 32x32 RGB uint8 image."""
    dispatch = {
        "leaf": _add_leaf_occlusion,
        "mud": _add_mud_occlusion,
        "graffiti": _add_graffiti_occlusion,
    }
    if occlusion_type not in dispatch:
        raise ValueError(f"Unknown occlusion type: {occlusion_type}")
    return dispatch[occlusion_type](image, rng)


def _assign_balanced_occlusion_flags(
    labels: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Assign 50/50 binary occlusion flags stratified across traffic sign classes."""
    flags = np.zeros(len(labels), dtype=np.int32)
    remainder_flip = 0
    for class_id in np.unique(labels):
        cls_indices = np.where(labels == class_id)[0]
        rng.shuffle(cls_indices)
        half = len(cls_indices) // 2
        if len(cls_indices) % 2 == 1:
            half += remainder_flip
            remainder_flip = 1 - remainder_flip
        flags[cls_indices[:half]] = 1
    return flags


def build_split_dataset(
    records: list[tuple[Path, int]],
    seed: int,
    capture_examples: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray, int, str]]]:
    """Load, resize, balance occlusion labels, apply synthetic occlusions, and normalize."""
    rng = np.random.default_rng(seed)
    n_samples = len(records)
    images = np.empty((n_samples, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    sign_labels = np.empty(n_samples, dtype=np.int32)

    for idx, (img_path, class_id) in enumerate(records):
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to read image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        images[idx] = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        sign_labels[idx] = class_id

    occ_labels = _assign_balanced_occlusion_flags(sign_labels, rng)
    occ_indices = np.where(occ_labels == 1)[0]
    rng.shuffle(occ_indices)

    examples: list[tuple[np.ndarray, np.ndarray, int, str]] = []
    captured_types: dict[str, int] = {t: 0 for t in OCCLUSION_TYPES}
    target_per_type = max(1, (capture_examples + len(OCCLUSION_TYPES) - 1) // len(OCCLUSION_TYPES))

    for pos, idx in enumerate(occ_indices):
        occ_type = OCCLUSION_TYPES[pos % len(OCCLUSION_TYPES)]
        clean_copy = images[idx].copy()
        occluded = apply_synthetic_occlusion(clean_copy, occ_type, rng)
        images[idx] = occluded

        if capture_examples > 0 and len(examples) < capture_examples:
            if captured_types[occ_type] < target_per_type:
                examples.append((clean_copy, occluded, int(sign_labels[idx]), occ_type))
                captured_types[occ_type] += 1

    normalized_images = images.astype(np.float32) / 255.0
    return normalized_images, sign_labels, occ_labels.astype(np.float32), examples


def build_dual_head_cnn(num_classes: int = NUM_CLASSES) -> keras.Model:
    """Create a 32-64-128 ConvNet with shared dense features and two task heads."""
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image_input")
    x = inputs
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, (3, 3), padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Flatten()(x)
    shared = layers.Dense(256, activation="relu", name="shared_dense")(x)
    shared = layers.Dropout(0.3)(shared)

    sign_output = layers.Dense(num_classes, activation="softmax", name="sign_output")(shared)
    occlusion_output = layers.Dense(1, activation="sigmoid", name="occlusion_output")(shared)

    model = keras.Model(
        inputs=inputs,
        outputs={"sign_output": sign_output, "occlusion_output": occlusion_output},
        name="gtsrb_occlusion_cnn",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss={
            "sign_output": "sparse_categorical_crossentropy",
            "occlusion_output": "binary_crossentropy",
        },
        metrics={
            "sign_output": "accuracy",
            "occlusion_output": "accuracy",
        },
    )
    return model


def save_original_and_occluded_plot(
    examples: list[tuple[np.ndarray, np.ndarray, int, str]], out_path: Path
) -> None:
    """Save side-by-side examples of original and synthetically occluded traffic signs."""
    n = min(len(examples), 6)
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 5.8))
    for col in range(n):
        orig, occ, class_id, occ_type = examples[col]
        axes[0, col].imshow(orig)
        axes[0, col].set_title(f"Original\n{SIGN_NAMES[class_id]} ({class_id})", fontsize=9)
        axes[0, col].axis("off")

        axes[1, col].imshow(occ)
        axes[1, col].set_title(f"Occluded: {occ_type.title()}", fontsize=9)
        axes[1, col].axis("off")

    fig.suptitle("Original vs. Synthetic Occlusion Examples (32x32)", fontsize=12, fontweight="bold")
    fig.tight_layout(h_pad=1.4, rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_loss_curves_plot(history: dict[str, list[float]], out_path: Path) -> None:
    """Plot training and validation loss curves for total, sign, and occlusion losses."""
    epochs = np.arange(1, len(history["loss"]) + 1)
    specs = (
        ("Total Loss", "loss", "val_loss"),
        ("Sign Classification Loss", "sign_output_loss", "val_sign_output_loss"),
        ("Occlusion Detection Loss", "occlusion_output_loss", "val_occlusion_output_loss"),
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, (title, train_key, val_key) in zip(axes, specs):
        ax.plot(epochs, history[train_key], marker="o", markersize=3, label="Train")
        ax.plot(epochs, history[val_key], marker="s", markersize=3, label="Validation")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    fig.suptitle("Training and Validation Loss Curves", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_accuracy_curve_plot(
    history: dict[str, list[float]],
    train_key: str,
    val_key: str,
    title: str,
    out_path: Path,
) -> None:
    """Save a training vs. validation accuracy curve plot."""
    epochs = np.arange(1, len(history[train_key]) + 1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, history[train_key], marker="o", markersize=4, label="Train Accuracy")
    ax.plot(epochs, history[val_key], marker="s", markersize=4, label="Validation Accuracy")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix_plot(cm: np.ndarray, out_path: Path) -> None:
    """Save an annotated 2x2 confusion matrix for occlusion detection."""
    labels = ["Non-Occluded (0)", "Occluded (1)"]
    total = cm.sum()
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted Label",
        ylabel="True Label",
        title="Occlusion Detection Confusion Matrix (Test Set)",
    )

    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            pct = 100.0 * cm[i, j] / total if total > 0 else 0.0
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_sample_predictions_plot(
    x_test: np.ndarray,
    y_sign_true: np.ndarray,
    y_occ_true: np.ndarray,
    sign_preds: np.ndarray,
    occ_probs: np.ndarray,
    out_path: Path,
    seed: int = SEED,
) -> None:
    """Save a 3x4 grid of test samples with true vs. predicted sign and occlusion labels."""
    rng = np.random.default_rng(seed)
    clean_idx = np.where(y_occ_true == 0)[0]
    occ_idx = np.where(y_occ_true == 1)[0]
    chosen = np.concatenate([
        rng.choice(clean_idx, size=6, replace=False),
        rng.choice(occ_idx, size=6, replace=False),
    ])
    rng.shuffle(chosen)

    fig, axes = plt.subplots(3, 4, figsize=(13, 9.5))
    for ax, idx in zip(axes.ravel(), chosen):
        ax.imshow(x_test[idx])
        t_sign = int(y_sign_true[idx])
        p_sign = int(sign_preds[idx])
        t_occ = int(y_occ_true[idx])
        p_prob = float(occ_probs[idx])
        p_occ = int(p_prob >= 0.5)

        sign_ok = t_sign == p_sign
        occ_ok = t_occ == p_occ
        title_color = "darkgreen" if (sign_ok and occ_ok) else "crimson"

        ax.set_title(
            f"Sign T:{SIGN_NAMES[t_sign]} | P:{SIGN_NAMES[p_sign]}\n"
            f"Occ T:{t_occ} | P:{p_occ} ({p_prob:.2f})",
            fontsize=8.5,
            color=title_color,
        )
        ax.axis("off")

    fig.suptitle("Sample Test Predictions (Sign Class & Occlusion Status)", fontsize=13, fontweight="bold")
    fig.tight_layout(h_pad=1.4, rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run the full GTSRB occlusion detection pipeline."""
    set_global_seed(SEED)
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"
    plots_dir = base_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("1. Checking/downloading GTSRB dataset...")
    ensure_gtsrb_dataset(data_dir)
    train_records_all, test_records = load_gtsrb_metadata(data_dir)

    print("2. Splitting original images before occlusion generation (track-grouped 80/20)...")
    train_records, val_records = split_records_by_track(train_records_all, seed=SEED)
    print(
        f"Split sizes -> Train: {len(train_records)}, Val: {len(val_records)}, Test: {len(test_records)}"
    )

    print("3. Preprocessing images and generating balanced synthetic occlusions...")
    x_train, y_sign_train, y_occ_train, train_examples = build_split_dataset(
        train_records, seed=SEED, capture_examples=6
    )
    x_val, y_sign_val, y_occ_val, _ = build_split_dataset(
        val_records, seed=SEED + 1
    )
    x_test, y_sign_test, y_occ_test, _ = build_split_dataset(
        test_records, seed=SEED + 2
    )

    for split_name, y_occ in (("Train", y_occ_train), ("Val", y_occ_val), ("Test", y_occ_test)):
        occ_count = int(y_occ.sum())
        clean_count = len(y_occ) - occ_count
        print(f"   {split_name} balance -> Non-occluded: {clean_count}, Occluded: {occ_count}")

    save_original_and_occluded_plot(
        train_examples, plots_dir / "original_and_occluded_examples.png"
    )

    print("4. Building and training dual-head custom CNN...")
    model = build_dual_head_cnn(NUM_CLASSES)
    model.summary()

    # Shuffle training set consistently with fixed seed before fitting.
    perm = np.random.default_rng(SEED).permutation(len(x_train))
    x_train = x_train[perm]
    y_sign_train = y_sign_train[perm]
    y_occ_train = y_occ_train[perm]

    history_obj = model.fit(
        x_train,
        {"sign_output": y_sign_train, "occlusion_output": y_occ_train},
        validation_data=(
            x_val,
            {"sign_output": y_sign_val, "occlusion_output": y_occ_val},
        ),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        verbose=2,
    )
    history = history_obj.history

    print("5. Generating training and validation curve plots...")
    save_loss_curves_plot(history, plots_dir / "loss_curves.png")
    save_accuracy_curve_plot(
        history,
        "sign_output_accuracy",
        "val_sign_output_accuracy",
        "Traffic Sign Classification Accuracy Curves",
        plots_dir / "sign_accuracy_curves.png",
    )
    save_accuracy_curve_plot(
        history,
        "occlusion_output_accuracy",
        "val_occlusion_output_accuracy",
        "Occlusion Detection Accuracy Curves",
        plots_dir / "occlusion_accuracy_curves.png",
    )

    print("6. Evaluating model on unseen test dataset...")
    preds = model.predict(x_test, batch_size=BATCH_SIZE, verbose=0)
    sign_probs = preds["sign_output"]
    occ_probs = preds["occlusion_output"].ravel()

    sign_preds = np.argmax(sign_probs, axis=1)
    occ_preds = (occ_probs >= 0.5).astype(np.int32)
    y_occ_int = y_occ_test.astype(np.int32)

    sign_acc = accuracy_score(y_sign_test, sign_preds)
    clean_mask = y_occ_int == 0
    occ_mask = y_occ_int == 1
    sign_acc_clean = accuracy_score(y_sign_test[clean_mask], sign_preds[clean_mask])
    sign_acc_occ = accuracy_score(y_sign_test[occ_mask], sign_preds[occ_mask])

    occ_acc = accuracy_score(y_occ_int, occ_preds)
    occ_prec = precision_score(y_occ_int, occ_preds, zero_division=0)
    occ_rec = recall_score(y_occ_int, occ_preds, zero_division=0)
    occ_f1 = f1_score(y_occ_int, occ_preds, zero_division=0)
    cm = confusion_matrix(y_occ_int, occ_preds)

    print("\n=== Unseen Test Set Evaluation ===")
    print(f"Sign Classification Accuracy (Overall):      {sign_acc:.4f}")
    print(f"Sign Classification Accuracy (Non-Occluded): {sign_acc_clean:.4f}")
    print(f"Sign Classification Accuracy (Occluded):     {sign_acc_occ:.4f}")
    print(f"Occlusion Detection Accuracy:                {occ_acc:.4f}")
    print(f"Occlusion Detection Precision:               {occ_prec:.4f}")
    print(f"Occlusion Detection Recall:                  {occ_rec:.4f}")
    print(f"Occlusion Detection F1-score:                {occ_f1:.4f}")
    print(f"Occlusion Confusion Matrix:\n{cm}")

    print("\nFinal Epoch Training / Validation Metrics:")
    for key in (
        "loss", "val_loss",
        "sign_output_loss", "val_sign_output_loss",
        "occlusion_output_loss", "val_occlusion_output_loss",
        "sign_output_accuracy", "val_sign_output_accuracy",
        "occlusion_output_accuracy", "val_occlusion_output_accuracy",
    ):
        print(f"   {key}: {history[key][-1]:.4f}")

    save_confusion_matrix_plot(cm, plots_dir / "occlusion_confusion_matrix.png")
    save_sample_predictions_plot(
        x_test,
        y_sign_test,
        y_occ_int,
        sign_preds,
        occ_probs,
        plots_dir / "sample_test_predictions.png",
        seed=SEED,
    )
    print(f"\nAll 6 plots saved to: {plots_dir}")


if __name__ == "__main__":
    main()

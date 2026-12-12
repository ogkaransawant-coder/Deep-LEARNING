# Task 2 Report — Custom CNN for Road Sign Occlusion Detection

## 1. Dataset and Leakage-Free Splitting

This project uses the **German Traffic Sign Recognition Benchmark (GTSRB)** dataset comprising **43 traffic sign classes**:

- **Training/Validation Source (`Final_Training`)**: 39,209 annotated images organized into physical sign tracks (sequential frames of the same physical traffic sign).
- **Test Source (`Final_Test`)**: 12,630 unseen test images annotated in `GT-final_test.csv`.

Because GTSRB contains multiple frames per physical sign track, a naive random split would place near-identical frames of the same sign into both training and validation sets (data leakage). To prevent this, the pipeline splits `Final_Training` using `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by physical track ID (`<class_id>_<track_prefix>`). All splits are performed **before** synthetic occlusion generation, and each split uses an independent random generator seed (`42`, `43`, `44`):

| Split | Total Images | Non-Occluded (0) | Occluded (1) |
| :--- | ---: | ---: | ---: |
| **Train** | 31,349 | 15,675 | 15,674 |
| **Validation** | 7,860 | 3,930 | 3,930 |
| **Test** | 12,630 | 6,315 | 6,315 |

## 2. Preprocessing and Synthetic Occlusion

All images are loaded in color, converted from BGR to RGB, resized to **32 × 32** pixels using area interpolation (`cv2.INTER_AREA`), and normalized to `[0.0, 1.0]` (`float32`).

To maintain an exact 50/50 balance between clean and occluded samples within every traffic sign class, `_assign_balanced_occlusion_flags` selects half of each class's samples for occlusion. Occluded samples cycle evenly across three synthetic occlusion types (`leaf`, `mud`, `graffiti`) with randomized positions, sizes, colors, and blending opacities:

1. **Synthetic Leaves**: 1–2 rotated elliptical leaf overlays in green or autumn olive-brown tones with per-pixel texture noise, a central leaf vein, and alpha opacity in `[0.84, 0.98]`.
2. **Synthetic Mud Patches**: 4–7 overlapping mottled brown ellipses with 2–5 surrounding splatter droplets, textured noise, Gaussian-feathered edges (`3 × 3` blur), and opacity in `[0.80, 0.96]`.
3. **Synthetic Graffiti**: 2–4 multi-vertex spray-paint/marker polylines sampled from a 7-color palette with nearby paint speckles and opacity in `[0.84, 0.98]`.

Each sample receives two labels:
- `sign_output`: integer traffic sign class ID (`0`–`42`).
- `occlusion_output`: binary occlusion status (`0` = clean, `1` = occluded).

![Original and Occluded Examples](plots/original_and_occluded_examples.png)

## 3. Custom CNN Architecture and Dual Output Heads

The model (`gtsrb_occlusion_cnn`, implemented in `main.py`) is a lightweight multi-task CNN with **629,996 total parameters** (`629,548` trainable, `448` non-trainable):

- **Convolutional Backbone**: Three sequential blocks with **32**, **64**, and **128** `3 × 3` filters (`padding="same"`, `ReLU`), each followed by `BatchNormalization` and `MaxPooling2D((2, 2))`, reducing spatial resolution from `32 × 32` down to `4 × 4 × 128`.
- **Shared Dense Representation**: `Flatten()` (`2,048` features) → `Dense(256, activation="relu")` → `Dropout(0.3)`.
- **Dual Output Heads**:
  - **Sign Classification Head (`sign_output`)**: `Dense(43, activation="softmax")`, compiled with `sparse_categorical_crossentropy` loss.
  - **Occlusion Detection Head (`occlusion_output`)**: `Dense(1, activation="sigmoid")`, compiled with `binary_crossentropy` loss.

Both heads are trained simultaneously for **16 epochs** using the **Adam** optimizer (`learning_rate=1e-3`), **batch size 32**, and fixed random seed **42** on CPU.

## 4. Training Progression and Unseen Test Results

### Final Epoch (Epoch 16/16) Training & Validation Metrics

| Metric | Training | Validation |
| :--- | ---: | ---: |
| **Total Loss** | 0.0919 | 0.9049 |
| **Sign Classification Loss** | 0.0767 | 0.8049 |
| **Occlusion Detection Loss** | 0.0151 | 0.1004 |
| **Sign Classification Accuracy** | 97.60% | 86.28% |
| **Occlusion Detection Accuracy** | 99.55% | 97.60% |

Training curves show rapid convergence on occlusion detection (validation accuracy reaching up to 99.12% at epoch 13 and finishing at 97.60%) alongside steady sign classification generalization (validation accuracy reaching 86.28% at epoch 16), though sign validation loss rises after epoch 3 (`0.6421` → `0.8049`), indicating mild overfitting to the training sign appearances.

| Loss Curves | Sign Accuracy Curves | Occlusion Accuracy Curves |
| :---: | :---: | :---: |
| ![Loss Curves](plots/loss_curves.png) | ![Sign Accuracy](plots/sign_accuracy_curves.png) | ![Occlusion Accuracy](plots/occlusion_accuracy_curves.png) |

### Unseen Test Set Evaluation (`n = 12,630`, threshold = `0.5`)

| Task / Metric | Score |
| :--- | ---: |
| **Sign Classification Accuracy (Overall)** | **85.81%** |
| **Sign Classification Accuracy (Non-Occluded, `n = 6,315`)** | **93.79%** |
| **Sign Classification Accuracy (Occluded, `n = 6,315`)** | **77.83%** |
| **Occlusion Detection Accuracy** | **97.83%** |
| **Occlusion Detection Precision** | **96.31%** |
| **Occlusion Detection Recall** | **99.48%** |
| **Occlusion Detection F1-score** | **97.87%** |

### Occlusion Detection Confusion Matrix

| True \ Predicted | Non-Occluded (0) | Occluded (1) |
| :--- | ---: | ---: |
| **Non-Occluded (0)** | **6,074** (48.1%) | **241** (1.9%) |
| **Occluded (1)** | **33** (0.3%) | **6,282** (49.7%) |

![Confusion Matrix](plots/occlusion_confusion_matrix.png)
![Sample Test Predictions](plots/sample_test_predictions.png)

## 5. Importance of Precision and Recall

In a perception pipeline that flags degraded or obstructed traffic signs, **precision** and **recall** carry distinct operational trade-offs beyond overall accuracy:

- **Recall (`99.48%`)** measures the fraction of truly occluded signs that the detector successfully catches (`6,282 / 6,315`, with only `33` false negatives). High recall is critical because occluded signs suffer a `15.96` percentage-point drop in sign classification accuracy (`93.79%` clean vs. `77.83%` occluded). Failing to flag an occluded sign (false negative) can leave a downstream system overconfident in a misclassified sign (such as misreading a `Speed 120` sign as `Speed 70`, as seen in the sample predictions).
- **Precision (`96.31%`)** measures how often a predicted occlusion flag corresponds to an actual occlusion (`6,282 / 6,523`, with `241` false positives). Maintaining high precision avoids excessive false alarms on clean signs, which would otherwise trigger unnecessary fallback logic, sensor re-queries, or degraded confidence warnings.

## 6. Limitations

1. **Synthetic vs. Real-World Occlusions**: Synthetic leaves, mud, and graffiti generated with OpenCV primitives have sharper geometric boundaries and more uniform color/texture statistics than natural weather, dirt accumulation, shadows, specular glare, snow, or partial physical obstructions.
2. **No Natural Occlusion Ground Truth**: GTSRB images that already contain real-world blur, low lighting, or background clutter are labeled `0` (non-occluded) unless synthetic occlusion is applied, which likely accounts for many of the `241` false positives.
3. **CPU Training & Fixed Hyperparameters**: Training ran on CPU in ~29 minutes 42 seconds without data augmentation, learning-rate scheduling, or loss-weight tuning between the 43-class softmax head and the binary sigmoid head.
4. **Low Input Resolution (`32 × 32`)**: Downsampling to `32 × 32` removes fine inner symbol details (e.g., speed limit digits), making occluded sign recognition substantially harder (`77.83%` vs. `93.79%`).
5. **No Real-World Reliability Claim**: High synthetic occlusion detection metrics (`97.83%` accuracy, `0.9787` F1) do **not** demonstrate real-world autonomous driving reliability; field deployment would require evaluation on naturally occluded road scenes, temporal multi-frame tracking, and hardware-in-the-loop safety validation.

## 7. Conclusion

A compact dual-head CNN (`629,996` parameters) trained jointly on GTSRB achieved **97.83%** occlusion detection accuracy (**96.31%** precision, **99.48%** recall, **97.87%** F1) and **85.81%** overall traffic sign classification accuracy (**93.79%** on clean signs and **77.83%** on synthetically occluded signs) on the unseen test set. Separating physical sign tracks prior to occlusion generation prevented data leakage, and the dual-head design demonstrates that a single shared convolutional backbone can simultaneously recognize sign semantics and flag visual obstructions.

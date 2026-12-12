# Model Validation and Regularization Report

## 1. Dataset and Preprocessing

No dataset file was present in the workspace, so the **Breast Cancer Wisconsin (Diagnostic)** dataset from Scikit-learn (`load_breast_cancer`) was used.

- **Dataset Size:** 569 samples with 30 numerical input features and binary target labels (`212` malignant / class `0`, `357` benign / class `1`).
- **Missing Values:** `0` missing values were detected. A median `SimpleImputer` was still included in the preprocessing pipeline and fit only on the training data.
- **Data Splitting:** The dataset was split into stratified subsets using a fixed random seed (`42`):
  - **Training set:** 398 samples (69.9%)
  - **Validation set:** 85 samples (14.9%)
  - **Test set:** 86 samples (15.1%)
- **Feature Scaling:** Features were standardized using `StandardScaler`. Both the imputer and scaler were fit strictly on the training set and then applied to the validation and test sets to prevent data leakage.

## 2. Neural Network Architecture

All three models share the same core Multilayer Perceptron (MLP) architecture and training configuration:

- **Input Layer:** 30 features
- **Hidden Layers:** Dense(128, ReLU) -> Dense(64, ReLU) -> Dense(32, ReLU)
- **Output Layer:** Dense(1, Sigmoid) for binary classification
- **Optimizer:** Adam (`learning_rate = 0.001`)
- **Loss Function:** Binary Cross-Entropy
- **Training Parameters:** `100` epochs, `batch_size = 32`, random seed `42` reset before each model so initial weights and batch shuffling are consistent across experiments.

## 3. Regularization Techniques Used

1. **Baseline Model:** Uses the core architecture above with no regularization.
2. **Model 1 — Dropout Regularization:** Adds a `Dropout(0.3)` layer after each of the three hidden Dense layers (`30%` of activations randomly dropped during training).
3. **Model 2 — L2 Regularization:** Applies an L2 weight penalty (`kernel_regularizer=l2(0.01)`) to each of the three hidden Dense layers to discourage large weights.

## 4. Learning Curve Observations

- **Baseline (`plots/baseline_loss.png`):** Training loss drops rapidly to `0.0000` (with `1.0000` training accuracy by around epoch 20). Validation loss reaches its minimum of `0.0375` at epoch 10, then steadily increases to `0.1087` by epoch 100.
- **Dropout (`plots/dropout_loss.png`):** Training loss decreases more gradually and reaches `0.0006` at epoch 100. Validation loss reaches a lower minimum of `0.0189` at epoch 15 (delaying overfitting slightly compared to the baseline), but later rises with noticeable epoch-to-epoch fluctuations to `0.1242` by epoch 100.
- **L2 Regularization (`plots/l2_loss.png`):** Because Keras adds the L2 weight penalty to the reported `loss` and `val_loss` during training, the curves start higher (`~2.25` training loss, `~1.99` validation loss at epoch 1) and decline smoothly together. Validation loss decreases continuously to `0.0916` at epoch 100 (`0.0781` training loss) with virtually no gap or upward divergence between the two curves.
- **Accuracy Comparison (`plots/accuracy_comparison.png`):** Baseline and Dropout both reach `1.0000` training accuracy, whereas L2 levels off at `0.9899`. On validation accuracy, Baseline stabilizes at `0.9882`, while Dropout and L2 both finish at `0.9765`.

## 5. Does the Baseline Model Show Overfitting?

**Yes.** Although the baseline model maintains high validation accuracy (`0.9882`), its validation loss clearly diverges after epoch 10—climbing from `0.0375` at epoch 10 to `0.1087` at epoch 100 while training loss stays near `0.0000` and training accuracy stays at `1.0000`. This growing gap between training and validation loss, combined with the higher test predictive loss (`0.2022`), indicates that the baseline model overfits by becoming overconfident on the small training set (`398` samples).

## 6. Performance Comparison

All models were evaluated after training on the held-out test set. For fair comparison, **Test Pred Loss** is computed purely from predicted probabilities using Binary Cross-Entropy, excluding any L2 regularization penalty.

| Model | Train Accuracy | Validation Accuracy | Test Accuracy | Test Predictive Loss (excl. L2) |
| :--- | :---: | :---: | :---: | :---: |
| Baseline | 1.0000 | 0.9882 | 0.9651 | 0.2022 |
| Dropout (`rate=0.3`) | 1.0000 | 0.9765 | 0.9651 | 0.2178 |
| L2 Regularization (`lambda=0.01`) | 0.9899 | 0.9765 | 0.9535 | 0.0976 |

## 7. Which Regularization Technique Performed Better?

**L2 regularization performed better overall for controlling overfitting and improving probability calibration**, though there is a minor accuracy trade-off:

- **Generalization and Loss Calibration:** L2 regularization completely eliminated the validation loss divergence seen in both Baseline and Dropout, and achieved a test predictive loss of `0.0976`—less than half of Baseline (`0.2022`) and Dropout (`0.2178`).
- **Classification Accuracy:** Dropout matched Baseline on test accuracy (`0.9651`, corresponding to 83/86 correct predictions) and reached the lowest single-epoch validation loss (`0.0189` at epoch 15), but over 100 epochs on this small dataset it still overfitted (`1.0000` training accuracy and `0.2178` test predictive loss). L2 regularization achieved `0.9535` test accuracy (82/86 correct predictions—one sample fewer than Baseline/Dropout) while keeping training, validation, and test performance tightly aligned.

## 8. Final Conclusion

On the Breast Cancer Wisconsin dataset, an unregularized 3-hidden-layer MLP easily memorizes the 398 training samples and exhibits classic loss overfitting after epoch 10. Adding `Dropout(0.3)` delays the minimum validation loss from epoch 10 to epoch 15 and preserves `0.9651` test accuracy, but does not prevent late-epoch loss inflation when trained for 100 epochs. Adding `L2(0.01)` regularization constrains weight magnitudes, eliminates loss divergence across all 100 epochs, and cuts test predictive loss by more than 50% (`0.0976` vs. `0.2022`), producing much better-calibrated predictions with only a 1-sample (`1.16%`) difference in test accuracy.

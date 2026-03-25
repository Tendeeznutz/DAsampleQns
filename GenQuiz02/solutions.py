##############################################################################
# CSC3105 Data Analytics - GenQuiz02 Solutions
# Theme: PCA + SVM + Random Forest
##############################################################################

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

##############################################################################
# Question 1: Data Exploration (15 marks)
##############################################################################

# 1a) Load dataset and display basic info
df = pd.read_csv(r"C:\Users\urnot\CSC3105\SampleQuiz\sampletestdata1.csv")

print("=" * 60)
print("Q1a) First 5 rows:")
print(df.head())
print(f"\nShape: {df.shape}")
print(f"\nData types:\n{df.dtypes}")

# 1b) Check missing values
print("\n" + "=" * 60)
print("Q1b) Missing values per column:")
print(df.isnull().sum())
print(f"Total missing values: {df.isnull().sum().sum()}")

# 1c) Check for constant features (zero variance)
print("\n" + "=" * 60)
print("Q1c) Feature variances:")
feature_cols = ["Feature 1", "Feature 2", "Feature 3"]
for col in feature_cols:
    var = df[col].var()
    print(f"  {col}: variance = {var:.6f}" + (" (CONSTANT - zero variance)" if var == 0 else ""))

constant_features = [col for col in feature_cols if df[col].var() == 0]
print(f"\nConstant features identified: {constant_features}")

# 1d) Correlation matrix heatmap with annotations (matplotlib only)
print("\n" + "=" * 60)
print("Q1d) Correlation matrix:")
corr_matrix = df[feature_cols].corr()
print(corr_matrix)

fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(corr_matrix.values, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(feature_cols)))
ax.set_yticks(range(len(feature_cols)))
ax.set_xticklabels(feature_cols, rotation=45, ha="right")
ax.set_yticklabels(feature_cols)
# Annotate each cell with the correlation value
for i in range(len(feature_cols)):
    for j in range(len(feature_cols)):
        val = corr_matrix.values[i, j]
        text_color = "white" if abs(val) > 0.5 else "black"
        # Handle NaN values from constant features
        display_val = f"{val:.3f}" if not np.isnan(val) else "NaN"
        ax.text(j, i, display_val, ha="center", va="center",
                color=text_color, fontsize=10)
plt.colorbar(im, ax=ax, label="Correlation")
ax.set_title("Correlation Matrix Heatmap")
plt.tight_layout()
plt.savefig("q1d_correlation_heatmap.png", dpi=150)
plt.show()

print("Note: Feature 3 is constant (value=2), so its correlation with other")
print("features is NaN. Features 1 and 2 show their pairwise correlation.")

##############################################################################
# Question 2: Principal Component Analysis (20 marks)
##############################################################################

# 2a) Standardize features
print("\n" + "=" * 60)
print("Q2a) Standardization")
print("Standardization is necessary before PCA because PCA is sensitive to")
print("the scale of features. Without standardization, features with larger")
print("magnitudes would dominate the principal components.")

# Remove constant features before standardization and PCA
non_constant_features = [col for col in feature_cols if col not in constant_features]
print(f"\nFeatures used (after removing constants): {non_constant_features}")

X = df[non_constant_features].values
y = df["Class Label"].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Scaled data shape: {X_scaled.shape}")
print(f"Mean after scaling (should be ~0): {X_scaled.mean(axis=0).round(6)}")
print(f"Std after scaling (should be ~1):  {X_scaled.std(axis=0).round(6)}")

# 2b) Apply PCA
print("\n" + "=" * 60)
print("Q2b) PCA on standardized features (excluding constant Feature 3)")

pca_full = PCA(random_state=42)
X_pca_full = pca_full.fit_transform(X_scaled)

print("Explained variance ratio per component:")
for i, ratio in enumerate(pca_full.explained_variance_ratio_):
    print(f"  PC{i+1}: {ratio:.4f} ({ratio*100:.2f}%)")

# 2c) Determine number of components for >= 70% variance
print("\n" + "=" * 60)
print("Q2c) Selecting components for >= 70% cumulative variance")

cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)
n_components_70 = np.argmax(cumulative_variance >= 0.70) + 1

print(f"Cumulative variance ratios: {cumulative_variance}")
print(f"Number of components for >= 70% variance: {n_components_70}")
print(f"Cumulative variance with {n_components_70} component(s): "
      f"{cumulative_variance[n_components_70 - 1]*100:.2f}%")

# Apply PCA with selected number of components
pca = PCA(n_components=n_components_70, random_state=42)
X_pca = pca.fit_transform(X_scaled)
print(f"PCA-transformed data shape: {X_pca.shape}")

# 2d) Scree plot with cumulative variance and 70% threshold line
print("\n" + "=" * 60)
print("Q2d) Scree plot")

fig, ax = plt.subplots(figsize=(8, 5))
components = range(1, len(pca_full.explained_variance_ratio_) + 1)
ax.bar(components, pca_full.explained_variance_ratio_, alpha=0.6,
       label="Individual Explained Variance", color="steelblue")
ax.plot(components, cumulative_variance, "ro-",
        label="Cumulative Explained Variance")
ax.axhline(y=0.70, color="green", linestyle="--", linewidth=2,
           label="70% Threshold")
ax.set_xlabel("Principal Component")
ax.set_ylabel("Explained Variance Ratio")
ax.set_title("Scree Plot with Cumulative Variance")
ax.set_xticks(list(components))
ax.legend()
plt.tight_layout()
plt.savefig("q2d_scree_plot.png", dpi=150)
plt.show()

##############################################################################
# Question 3: Support Vector Machine Classification (20 marks)
##############################################################################

# 3a) Train/test split (70/30)
print("\n" + "=" * 60)
print("Q3a) Train/Test Split on PCA data")

X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.3, random_state=42
)

print(f"Training set size: {X_train.shape[0]}")
print(f"Test set size:     {X_test.shape[0]}")

# 3b) SVM with different C values
print("\n" + "=" * 60)
print("Q3b) SVM Linear Kernel - Tuning C parameter")

C_values = [0.01, 0.1, 1, 10, 100]
svm_train_acc = []
svm_test_acc = []

for C in C_values:
    svm = SVC(kernel="linear", C=C, random_state=42)
    svm.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, svm.predict(X_train))
    test_acc = accuracy_score(y_test, svm.predict(X_test))
    svm_train_acc.append(train_acc)
    svm_test_acc.append(test_acc)
    print(f"  C={C:6.2f} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")

# 3c) Plot C vs accuracy (log scale x-axis)
print("\n" + "=" * 60)
print("Q3c) C vs Accuracy plot")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(C_values, svm_train_acc, "bo-", label="Training Accuracy")
ax.plot(C_values, svm_test_acc, "rs-", label="Test Accuracy")
ax.set_xscale("log")
ax.set_xlabel("C (Regularization Parameter) - Log Scale")
ax.set_ylabel("Accuracy")
ax.set_title("SVM Linear Kernel: C vs Accuracy")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("q3c_svm_c_vs_accuracy.png", dpi=150)
plt.show()

# 3d) Best C value
best_svm_idx = np.argmax(svm_test_acc)
best_C = C_values[best_svm_idx]

print("\n" + "=" * 60)
print("Q3d) Best SVM model")
print(f"Best C value: {best_C}")
print(f"Training accuracy: {svm_train_acc[best_svm_idx]:.4f}")
print(f"Test accuracy:     {svm_test_acc[best_svm_idx]:.4f}")

# Train best SVM model
best_svm = SVC(kernel="linear", C=best_C, random_state=42)
best_svm.fit(X_train, y_train)

##############################################################################
# Question 4: Random Forest Classification (25 marks)
##############################################################################

# 4a) Random Forest with different n_estimators
print("\n" + "=" * 60)
print("Q4a) Random Forest - Tuning n_estimators")

n_estimators_values = [10, 25, 50, 100, 150, 200]
rf_train_acc = []
rf_test_acc = []

for n_est in n_estimators_values:
    rf = RandomForestClassifier(n_estimators=n_est, random_state=42)
    rf.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, rf.predict(X_train))
    test_acc = accuracy_score(y_test, rf.predict(X_test))
    rf_train_acc.append(train_acc)
    rf_test_acc.append(test_acc)
    print(f"  n_estimators={n_est:4d} | Train Acc: {train_acc:.4f} | "
          f"Test Acc: {test_acc:.4f}")

# 4b) Plot n_estimators vs accuracy
print("\n" + "=" * 60)
print("Q4b) n_estimators vs Accuracy plot")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(n_estimators_values, rf_train_acc, "bo-", label="Training Accuracy")
ax.plot(n_estimators_values, rf_test_acc, "rs-", label="Test Accuracy")
ax.set_xlabel("n_estimators")
ax.set_ylabel("Accuracy")
ax.set_title("Random Forest: n_estimators vs Accuracy")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("q4b_rf_n_estimators_vs_accuracy.png", dpi=150)
plt.show()

# 4c) Best n_estimators
best_rf_idx = np.argmax(rf_test_acc)
best_n_est = n_estimators_values[best_rf_idx]

print("\n" + "=" * 60)
print("Q4c) Best Random Forest model")
print(f"Best n_estimators: {best_n_est}")
print(f"Training accuracy: {rf_train_acc[best_rf_idx]:.4f}")
print(f"Test accuracy:     {rf_test_acc[best_rf_idx]:.4f}")

# Train best RF model
best_rf = RandomForestClassifier(n_estimators=best_n_est, random_state=42)
best_rf.fit(X_train, y_train)

# 4d) Decision boundary plot for best Random Forest using meshgrid
print("\n" + "=" * 60)
print("Q4d) Decision boundary for best Random Forest")

# Use first 2 PCs for decision boundary visualization
if X_train.shape[1] >= 2:
    X_train_2d = X_train[:, :2]
    X_test_2d = X_test[:, :2]
else:
    # If only 1 PC, create a dummy second dimension of zeros for visualization
    X_train_2d = np.c_[X_train[:, 0], np.zeros(X_train.shape[0])]
    X_test_2d = np.c_[X_test[:, 0], np.zeros(X_test.shape[0])]

# Retrain on 2D data for decision boundary visualization
rf_2d = RandomForestClassifier(n_estimators=best_n_est, random_state=42)
rf_2d.fit(X_train_2d, y_train)

# Create meshgrid for decision boundary
x_min, x_max = X_test_2d[:, 0].min() - 1, X_test_2d[:, 0].max() + 1
y_min, y_max = X_test_2d[:, 1].min() - 1, X_test_2d[:, 1].max() + 1
xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300),
)

# CRITICAL: Use np.c_[...] NOT np.c_(...)
Z = rf_2d.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

fig, ax = plt.subplots(figsize=(9, 6))
ax.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
scatter = ax.scatter(
    X_test_2d[:, 0], X_test_2d[:, 1],
    c=y_test, cmap="coolwarm", edgecolors="k", s=30, alpha=0.8
)
plt.colorbar(scatter, ax=ax, label="Class Label")
ax.set_xlabel("Principal Component 1")
ax.set_ylabel("Principal Component 2")
ax.set_title(f"Random Forest Decision Boundary (n_estimators={best_n_est})")
plt.tight_layout()
plt.savefig("q4d_rf_decision_boundary.png", dpi=150)
plt.show()

##############################################################################
# Question 5: Model Comparison (20 marks)
##############################################################################

# 5a) Confusion matrices side by side using matplotlib subplots
print("\n" + "=" * 60)
print("Q5a) Confusion Matrices")

y_pred_svm = best_svm.predict(X_test)
y_pred_rf = best_rf.predict(X_test)

cm_svm = confusion_matrix(y_test, y_pred_svm)
cm_rf = confusion_matrix(y_test, y_pred_rf)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ConfusionMatrixDisplay(cm_svm, display_labels=["Class 0", "Class 1"]).plot(
    ax=axes[0], cmap="Blues", colorbar=False
)
axes[0].set_title(f"SVM (C={best_C})")

ConfusionMatrixDisplay(cm_rf, display_labels=["Class 0", "Class 1"]).plot(
    ax=axes[1], cmap="Greens", colorbar=False
)
axes[1].set_title(f"Random Forest (n_estimators={best_n_est})")

plt.suptitle("Confusion Matrices: SVM vs Random Forest", fontsize=14,
             fontweight="bold")
plt.tight_layout()
plt.savefig("q5a_confusion_matrices.png", dpi=150)
plt.show()

print("\nSVM Confusion Matrix:")
print(cm_svm)
print("\nRandom Forest Confusion Matrix:")
print(cm_rf)

# 5b) Classification reports and accuracy comparison
print("\n" + "=" * 60)
print("Q5b) Classification Reports")

svm_accuracy = accuracy_score(y_test, y_pred_svm)
rf_accuracy = accuracy_score(y_test, y_pred_rf)

print("\n--- SVM Classification Report ---")
print(classification_report(y_test, y_pred_svm, target_names=["Class 0", "Class 1"]))
print(f"SVM Overall Test Accuracy: {svm_accuracy:.4f}")

print("\n--- Random Forest Classification Report ---")
print(classification_report(y_test, y_pred_rf, target_names=["Class 0", "Class 1"]))
print(f"Random Forest Overall Test Accuracy: {rf_accuracy:.4f}")

# 5c) Accuracy comparison table and conclusion
print("\n" + "=" * 60)
print("Q5c) Model Comparison and Conclusion")
print("-" * 50)
print(f"{'Metric':<25} {'SVM':>10} {'Random Forest':>15}")
print("-" * 50)
print(f"{'Test Accuracy':<25} {svm_accuracy:>10.4f} {rf_accuracy:>15.4f}")

svm_report = classification_report(y_test, y_pred_svm, output_dict=True)
rf_report = classification_report(y_test, y_pred_rf, output_dict=True)

print(f"{'Macro Avg Precision':<25} "
      f"{svm_report['macro avg']['precision']:>10.4f} "
      f"{rf_report['macro avg']['precision']:>15.4f}")
print(f"{'Macro Avg Recall':<25} "
      f"{svm_report['macro avg']['recall']:>10.4f} "
      f"{rf_report['macro avg']['recall']:>15.4f}")
print(f"{'Macro Avg F1-Score':<25} "
      f"{svm_report['macro avg']['f1-score']:>10.4f} "
      f"{rf_report['macro avg']['f1-score']:>15.4f}")
print("-" * 50)

# Printed conclusion
if rf_accuracy > svm_accuracy:
    winner = "Random Forest"
    loser = "SVM"
    w_acc = rf_accuracy
    l_acc = svm_accuracy
elif svm_accuracy > rf_accuracy:
    winner = "SVM"
    loser = "Random Forest"
    w_acc = svm_accuracy
    l_acc = rf_accuracy
else:
    winner = None

print("\nConclusion:")
if winner:
    print(f"  {winner} ({w_acc:.4f}) outperforms {loser} ({l_acc:.4f}) on this dataset.")
    if winner == "Random Forest":
        print("  Random Forest captures non-linear decision boundaries through its")
        print("  ensemble of decision trees, which may better fit the data distribution.")
        print("  SVM with a linear kernel is limited to linear boundaries, which may")
        print("  not be sufficient for this dataset's class separation.")
    else:
        print("  SVM with a linear kernel achieves better generalization on this dataset,")
        print("  suggesting the decision boundary between classes is approximately linear.")
        print("  Random Forest may be overfitting the training data despite tuning.")
else:
    print("  Both models achieve identical test accuracy. The choice between them")
    print("  may depend on other factors such as interpretability, training time,")
    print("  and specific precision/recall requirements.")

print("\n" + "=" * 60)
print("GenQuiz02 Solutions Complete.")

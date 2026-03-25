"""
CSC3105 Data Analytics - GenQuiz07 Solutions
Theme: PCA + KNN + MLP Neural Network
Dataset: sampletestdata1.csv
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# ============================================================
# Question 1 - Data Normalization (15 marks)
# ============================================================

# (a) Load dataset and separate features from target
df = pd.read_csv(r"C:\Users\urnot\CSC3105\SampleQuiz\sampletestdata1.csv")
X = df[["Feature 1", "Feature 2", "Feature 3"]].values
y = df["Class Label"].values

print("=" * 60)
print("QUESTION 1 - Data Normalization")
print("=" * 60)
print("\n(a) First 5 rows of features:")
print(pd.DataFrame(X, columns=["Feature 1", "Feature 2", "Feature 3"]).head())
print(f"\nDataset shape: Features = {X.shape}, Target = {y.shape}")
print(f"Class distribution: {np.bincount(y)}")

# (b) Statistics before normalization
print("\n(b) Descriptive statistics BEFORE normalization:")
df_before = pd.DataFrame(X, columns=["Feature 1", "Feature 2", "Feature 3"])
print(df_before.describe())

# (c) Apply MinMaxScaler
scaler = MinMaxScaler()
X_normalized = scaler.fit_transform(X)

print("\n(c) Descriptive statistics AFTER normalization:")
df_after = pd.DataFrame(X_normalized, columns=["Feature 1", "Feature 2", "Feature 3"])
print(df_after.describe())

# (d) Verify range [0, 1]
print("\n(d) Verification of [0, 1] range:")
feature_names = ["Feature 1", "Feature 2", "Feature 3"]
for i, name in enumerate(feature_names):
    fmin = X_normalized[:, i].min()
    fmax = X_normalized[:, i].max()
    print(f"  {name}: min = {fmin:.4f}, max = {fmax:.4f} -> {'PASS' if np.isclose(fmin, 0) and np.isclose(fmax, 1) else 'CHECK'}")

print("\n  Note: Feature 3 is constant (value=2). After MinMaxScaler, all values become 0")
print("  (or NaN in some implementations) since max - min = 0. This feature carries no")
print("  discriminative information and PCA will effectively discard it.")

# ============================================================
# Question 2 - Principal Component Analysis (20 marks)
# ============================================================

print("\n" + "=" * 60)
print("QUESTION 2 - Principal Component Analysis")
print("=" * 60)

# (a) Standardize before PCA
std_scaler = StandardScaler()
X_standardized = std_scaler.fit_transform(X)

print("\n(a) Standardization applied before PCA.")
print("  Reason: PCA finds directions of maximum variance. Even after MinMax normalization,")
print("  features may have different variance distributions. StandardScaler ensures each")
print("  feature has mean=0 and std=1, so PCA is not biased toward high-variance features.")

# (b) Apply PCA retaining all components
pca_full = PCA()
X_pca_full = pca_full.fit_transform(X_standardized)

print("\n(b) Explained variance ratio for each component:")
for i, ratio in enumerate(pca_full.explained_variance_ratio_):
    print(f"  PC{i+1}: {ratio:.4f} ({ratio*100:.2f}%)")

# (c) Cumulative variance plot
cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)
print(f"\n(c) Cumulative variance: {cumulative_variance}")

plt.figure(figsize=(8, 5))
plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, "bo-", linewidth=2, markersize=8)
plt.xlabel("Number of Principal Components", fontsize=12)
plt.ylabel("Cumulative Explained Variance", fontsize=12)
plt.title("Cumulative Explained Variance vs Number of Components", fontsize=13)
plt.xticks(range(1, len(cumulative_variance) + 1))
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3)

# Annotate thresholds
thresholds = [0.65, 0.75, 0.90]
colors = ["green", "orange", "red"]
for threshold, color in zip(thresholds, colors):
    plt.axhline(y=threshold, color=color, linestyle="--", alpha=0.7)
    plt.annotate(f"{int(threshold*100)}%", xy=(0.5, threshold), fontsize=10,
                 color=color, fontweight="bold",
                 xytext=(0.2, threshold + 0.02))

plt.tight_layout()
plt.savefig(r"C:\Users\urnot\CSC3105\SampleQns\GenQuiz07\q2_cumulative_variance.png", dpi=150)
plt.show()

# (d) Choose PCs >= 65% variance
n_components = np.argmax(cumulative_variance >= 0.65) + 1
print(f"\n(d) Minimum components for >= 65% variance: {n_components}")

pca = PCA(n_components=n_components)
X_pca = pca.fit_transform(X_standardized)
print(f"  Transformed data shape: {X_pca.shape}")
print(f"  Variance explained: {sum(pca.explained_variance_ratio_)*100:.2f}%")

# ============================================================
# Question 3 - KNN on PCA Data (20 marks)
# ============================================================

print("\n" + "=" * 60)
print("QUESTION 3 - K-Nearest Neighbors on PCA Data")
print("=" * 60)

# (a) 70/30 split
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.3, random_state=42, stratify=y
)
print(f"\n(a) Training samples: {X_train.shape[0]}, Testing samples: {X_test.shape[0]}")

# (b) Tune K=1-15 with 5-fold CV
k_range = range(1, 16)
cv_means = []
cv_stds = []

print("\n(b) K vs Cross-Validation Accuracy:")
for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_train, y_train, cv=5, scoring="accuracy")
    cv_means.append(scores.mean())
    cv_stds.append(scores.std())
    print(f"  K={k:2d}: Mean Accuracy = {scores.mean():.4f} (+/- {scores.std():.4f})")

cv_means = np.array(cv_means)
cv_stds = np.array(cv_stds)

# (c) Plot K vs mean CV accuracy with error bars
optimal_k = k_range[np.argmax(cv_means)]
print(f"\n(c) Optimal K = {optimal_k} with mean CV accuracy = {cv_means.max():.4f}")

plt.figure(figsize=(8, 5))
plt.errorbar(k_range, cv_means, yerr=cv_stds, fmt="o-", capsize=4, linewidth=2, markersize=6)
plt.axvline(x=optimal_k, color="red", linestyle="--", alpha=0.7, label=f"Optimal K={optimal_k}")
plt.xlabel("K (Number of Neighbors)", fontsize=12)
plt.ylabel("Mean Cross-Validation Accuracy", fontsize=12)
plt.title("KNN: K vs Mean CV Accuracy (5-Fold)", fontsize=13)
plt.xticks(k_range)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r"C:\Users\urnot\CSC3105\SampleQns\GenQuiz07\q3_knn_cv.png", dpi=150)
plt.show()

# (d) Train final KNN and evaluate on test set
knn_best = KNeighborsClassifier(n_neighbors=optimal_k)
knn_best.fit(X_train, y_train)
knn_test_acc = accuracy_score(y_test, knn_best.predict(X_test))
print(f"\n(d) KNN (K={optimal_k}) Test Accuracy: {knn_test_acc:.4f}")

# ============================================================
# Question 4 - MLP Neural Network (25 marks)
# ============================================================

print("\n" + "=" * 60)
print("QUESTION 4 - MLP Neural Network")
print("=" * 60)

# (a) Train MLP with different architectures
architectures = [(10,), (50,), (100,), (50, 25), (100, 50)]
arch_names = ["(10,)", "(50,)", "(100,)", "(50,25)", "(100,50)"]
mlp_accuracies = []

print("\n(a) MLP Architecture Comparison:")
best_mlp = None
best_mlp_acc = 0
best_arch_name = ""
best_arch_tuple = None

for arch, name in zip(architectures, arch_names):
    mlp = MLPClassifier(hidden_layer_sizes=arch, random_state=42, max_iter=1000)
    mlp.fit(X_train, y_train)
    acc = accuracy_score(y_test, mlp.predict(X_test))
    mlp_accuracies.append(acc)
    print(f"  Architecture {name:>10s}: Test Accuracy = {acc:.4f}")
    if acc > best_mlp_acc:
        best_mlp_acc = acc
        best_mlp = mlp
        best_arch_name = name
        best_arch_tuple = arch

print(f"\n  Best architecture: {best_arch_name} with accuracy {best_mlp_acc:.4f}")

# (b) Bar chart of accuracy per architecture
plt.figure(figsize=(9, 5))
bars = plt.bar(arch_names, mlp_accuracies, color=["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"],
               edgecolor="black", linewidth=0.8)
for bar, acc in zip(bars, mlp_accuracies):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
             f"{acc:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
plt.xlabel("Hidden Layer Architecture", fontsize=12)
plt.ylabel("Test Accuracy", fontsize=12)
plt.title("MLP: Test Accuracy by Architecture", fontsize=13)
plt.ylim(min(mlp_accuracies) - 0.05, max(mlp_accuracies) + 0.03)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(r"C:\Users\urnot\CSC3105\SampleQns\GenQuiz07\q4_mlp_bar.png", dpi=150)
plt.show()

# (c) Decision boundary for best MLP
print(f"\n(c) Plotting decision boundary for best MLP ({best_arch_name})...")

# Use first 2 PCs for decision boundary visualization
X_plot = X_test[:, :2] if X_test.shape[1] >= 2 else X_test

# Retrain best architecture on first 2 PCs for boundary visualization
mlp_boundary = MLPClassifier(hidden_layer_sizes=best_arch_tuple,
                              random_state=42, max_iter=1000)
X_train_2d = X_train[:, :2] if X_train.shape[1] >= 2 else X_train
X_test_2d = X_test[:, :2] if X_test.shape[1] >= 2 else X_test
mlp_boundary.fit(X_train_2d, y_train)

# Create mesh grid
x_min, x_max = X_test_2d[:, 0].min() - 0.5, X_test_2d[:, 0].max() + 0.5
y_min, y_max = X_test_2d[:, 1].min() - 0.5, X_test_2d[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                      np.linspace(y_min, y_max, 300))
Z = mlp_boundary.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, Z, alpha=0.3, cmap="RdYlBu")
plt.contour(xx, yy, Z, colors="black", linewidths=0.5, alpha=0.5)
scatter = plt.scatter(X_test_2d[:, 0], X_test_2d[:, 1], c=y_test, cmap="RdYlBu",
                      edgecolors="black", linewidth=0.5, s=30, alpha=0.8)
plt.colorbar(scatter, label="Class Label")
plt.xlabel("PC1", fontsize=12)
plt.ylabel("PC2", fontsize=12)
plt.title(f"MLP Decision Boundary (Best: {best_arch_name})", fontsize=13)
plt.tight_layout()
plt.savefig(r"C:\Users\urnot\CSC3105\SampleQns\GenQuiz07\q4_decision_boundary.png", dpi=150)
plt.show()

# ============================================================
# Question 5 - Learning Curve Comparison (20 marks)
# ============================================================

print("\n" + "=" * 60)
print("QUESTION 5 - Learning Curve Comparison")
print("=" * 60)

train_sizes = np.linspace(0.1, 1.0, 10)

# (a) Compute learning curves for KNN and MLP
print("\n(a) Computing learning curves...")

# KNN learning curve
knn_lc = KNeighborsClassifier(n_neighbors=optimal_k)
knn_train_sizes, knn_train_scores, knn_val_scores = learning_curve(
    knn_lc, X_pca, y, train_sizes=train_sizes, cv=5, random_state=42, scoring="accuracy"
)

# MLP learning curve
mlp_lc = MLPClassifier(hidden_layer_sizes=best_arch_tuple,
                        random_state=42, max_iter=1000)
mlp_train_sizes, mlp_train_scores, mlp_val_scores = learning_curve(
    mlp_lc, X_pca, y, train_sizes=train_sizes, cv=5, random_state=42, scoring="accuracy"
)

print("  KNN Learning Curve:")
for i in range(len(knn_train_sizes)):
    print(f"    Train size={knn_train_sizes[i]:4d}: "
          f"Train Acc={knn_train_scores[i].mean():.4f}, "
          f"Val Acc={knn_val_scores[i].mean():.4f}")

print("  MLP Learning Curve:")
for i in range(len(mlp_train_sizes)):
    print(f"    Train size={mlp_train_sizes[i]:4d}: "
          f"Train Acc={mlp_train_scores[i].mean():.4f}, "
          f"Val Acc={mlp_val_scores[i].mean():.4f}")

# (b) Plot learning curves
knn_train_mean = knn_train_scores.mean(axis=1)
knn_train_std = knn_train_scores.std(axis=1)
knn_val_mean = knn_val_scores.mean(axis=1)
knn_val_std = knn_val_scores.std(axis=1)

mlp_train_mean = mlp_train_scores.mean(axis=1)
mlp_train_std = mlp_train_scores.std(axis=1)
mlp_val_mean = mlp_val_scores.mean(axis=1)
mlp_val_std = mlp_val_scores.std(axis=1)

plt.figure(figsize=(10, 6))

# KNN curves
plt.plot(knn_train_sizes, knn_train_mean, "o-", color="blue", label=f"KNN (K={optimal_k}) - Training")
plt.fill_between(knn_train_sizes, knn_train_mean - knn_train_std,
                 knn_train_mean + knn_train_std, alpha=0.1, color="blue")
plt.plot(knn_train_sizes, knn_val_mean, "o--", color="blue", label=f"KNN (K={optimal_k}) - Validation")
plt.fill_between(knn_train_sizes, knn_val_mean - knn_val_std,
                 knn_val_mean + knn_val_std, alpha=0.1, color="blue")

# MLP curves
plt.plot(mlp_train_sizes, mlp_train_mean, "s-", color="red", label=f"MLP {best_arch_name} - Training")
plt.fill_between(mlp_train_sizes, mlp_train_mean - mlp_train_std,
                 mlp_train_mean + mlp_train_std, alpha=0.1, color="red")
plt.plot(mlp_train_sizes, mlp_val_mean, "s--", color="red", label=f"MLP {best_arch_name} - Validation")
plt.fill_between(mlp_train_sizes, mlp_val_mean - mlp_val_std,
                 mlp_val_mean + mlp_val_std, alpha=0.1, color="red")

plt.xlabel("Training Set Size", fontsize=12)
plt.ylabel("Accuracy", fontsize=12)
plt.title("Learning Curves: KNN vs MLP", fontsize=13)
plt.legend(loc="lower right", fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r"C:\Users\urnot\CSC3105\SampleQns\GenQuiz07\q5_learning_curves.png", dpi=150)
plt.show()

# (c) Conclusion
print("\n(c) Conclusion:")
knn_gap = (knn_train_mean[-1] - knn_val_mean[-1])
mlp_gap = (mlp_train_mean[-1] - mlp_val_mean[-1])
print(f"  KNN - Final train-val gap: {knn_gap:.4f}")
print(f"  MLP - Final train-val gap: {mlp_gap:.4f}")
print(f"\n  Analysis:")
print(f"  - A smaller gap between training and validation accuracy indicates better generalization.")
print(f"  - KNN train-val gap = {knn_gap:.4f}, MLP train-val gap = {mlp_gap:.4f}.")
if mlp_gap < knn_gap:
    print(f"  - MLP shows a smaller generalization gap, suggesting it generalizes better.")
    print(f"  - MLP can learn complex non-linear boundaries and tends to improve with more data.")
else:
    print(f"  - KNN shows a smaller generalization gap, suggesting it generalizes better.")
    print(f"  - However, KNN's performance depends heavily on the choice of K and distance metric.")
print(f"  - Both models benefit from increasing training data, as seen by improving validation accuracy.")
print(f"  - The model with higher validation accuracy at the largest training size is preferred for deployment.")

print("\n" + "=" * 60)
print("All questions completed successfully.")
print("=" * 60)

"""
CSC3105 GenQuiz09 - PCA Reconstruction + KNN Weighted + Logistic Regression Regularization
Dataset: sampletestdata1.csv (Feature 1, Feature 2, Feature 3 [constant=2], Class Label; 999 rows)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from matplotlib.colors import ListedColormap

# ============================================================
# Load and prepare data
# ============================================================
df = pd.read_csv(r"C:\Users\urnot\CSC3105\SampleQuiz\sampletestdata1.csv")
print("Dataset shape:", df.shape)
print(df.head())
print("\nClass distribution:")
print(df["Class Label"].value_counts())

X = df[["Feature 1", "Feature 2", "Feature 3"]].values
y = df["Class Label"].values

# Standardize features
scaler = StandardScaler()
X_std = scaler.fit_transform(X)

# ============================================================
# Question 1: PCA with n_components = 1, 2, 3
# Print transformed shapes and explained variance for each
# ============================================================
print("\n" + "=" * 60)
print("QUESTION 1: PCA Component Analysis")
print("=" * 60)

for n in [1, 2, 3]:
    pca = PCA(n_components=n, random_state=42)
    X_pca = pca.fit_transform(X_std)
    print(f"\nn_components = {n}")
    print(f"  Transformed shape: {X_pca.shape}")
    print(f"  Explained variance ratio: {pca.explained_variance_ratio_}")
    print(f"  Cumulative explained variance: {np.cumsum(pca.explained_variance_ratio_)}")
    print(f"  Total explained variance: {np.sum(pca.explained_variance_ratio_):.4f}")

print("\n[Note] Feature 3 is constant (value=2). After standardization its std=0,")
print("so it becomes all zeros. One PC will have ~0 variance. Effective dimensionality is 2.")

# ============================================================
# Question 2: PCA Reconstruction Error (MSE)
# For n_components=1,2,3: fit, transform, inverse_transform
# Compute MSE between original standardized data and reconstructed
# Bar chart of n_components vs reconstruction MSE
# ============================================================
print("\n" + "=" * 60)
print("QUESTION 2: PCA Reconstruction Error")
print("=" * 60)

mse_values = []
n_components_list = [1, 2, 3]

for n in n_components_list:
    pca = PCA(n_components=n, random_state=42)
    X_transformed = pca.fit_transform(X_std)
    X_reconstructed = pca.inverse_transform(X_transformed)
    mse = np.mean((X_std - X_reconstructed) ** 2)
    mse_values.append(mse)
    print(f"n_components={n}: Reconstruction MSE = {mse:.6f}")

plt.figure(figsize=(8, 5))
bars = plt.bar([str(n) for n in n_components_list], mse_values,
               color=["#e74c3c", "#3498db", "#2ecc71"])
plt.xlabel("Number of Principal Components")
plt.ylabel("Reconstruction MSE")
plt.title("Q2: PCA Reconstruction Error vs Number of Components")
for bar, mse in zip(bars, mse_values):
    plt.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.005,
             f"{mse:.4f}", ha="center", va="bottom", fontweight="bold")
plt.tight_layout()
plt.savefig(r"C:\Users\urnot\CSC3105\SampleQns\GenQuiz09\q2_reconstruction_mse.png", dpi=150)
plt.show()

print("\n[Note] With n_components=3, MSE should be ~0 (perfect reconstruction).")
print("With n_components=2, MSE is still ~0 because Feature 3 has zero variance.")
print("With n_components=1, we lose information from one meaningful feature.")

# ============================================================
# Question 3: KNN Weighted Voting
# 70/30 split on PCA data (>=65% variance -> 2 PCs)
# Compare weights='distance' vs 'uniform' for K=1..15
# Plot both accuracy curves, find best K for each
# ============================================================
print("\n" + "=" * 60)
print("QUESTION 3: KNN Weighted vs Uniform Voting")
print("=" * 60)

# Use 2 PCs (captures >=65% variance since Feature 3 is constant)
pca_2 = PCA(n_components=2, random_state=42)
X_pca2 = pca_2.fit_transform(X_std)
cum_var = np.sum(pca_2.explained_variance_ratio_)
print(f"Using 2 PCs, cumulative explained variance: {cum_var:.4f}")

X_train, X_test, y_train, y_test = train_test_split(
    X_pca2, y, test_size=0.3, random_state=42
)
print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

k_range = range(1, 16)
acc_uniform = []
acc_distance = []

for k in k_range:
    # Uniform
    knn_u = KNeighborsClassifier(n_neighbors=k, weights="uniform")
    knn_u.fit(X_train, y_train)
    acc_uniform.append(accuracy_score(y_test, knn_u.predict(X_test)))

    # Distance-weighted
    knn_d = KNeighborsClassifier(n_neighbors=k, weights="distance")
    knn_d.fit(X_train, y_train)
    acc_distance.append(accuracy_score(y_test, knn_d.predict(X_test)))

best_k_uniform = list(k_range)[np.argmax(acc_uniform)]
best_k_distance = list(k_range)[np.argmax(acc_distance)]
print(f"\nBest K (uniform):  K={best_k_uniform}, Accuracy={max(acc_uniform):.4f}")
print(f"Best K (distance): K={best_k_distance}, Accuracy={max(acc_distance):.4f}")

plt.figure(figsize=(10, 6))
plt.plot(list(k_range), acc_uniform, "o-",
         label=f"Uniform (best K={best_k_uniform})", color="#e74c3c")
plt.plot(list(k_range), acc_distance, "s--",
         label=f"Distance (best K={best_k_distance})", color="#3498db")
plt.xlabel("K (Number of Neighbors)")
plt.ylabel("Test Accuracy")
plt.title("Q3: KNN - Uniform vs Distance Weighted Voting")
plt.xticks(list(k_range))
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r"C:\Users\urnot\CSC3105\SampleQns\GenQuiz09\q3_knn_comparison.png", dpi=150)
plt.show()

print("\n[Comment] Distance weighting gives closer neighbors more influence,")
print("which can help when decision boundaries are not cleanly separated.")

# ============================================================
# Question 4: Logistic Regression - L1 vs L2 Regularization
# L1 with solver='saga', L2 with solver='lbfgs'
# Tune C = [0.01, 0.1, 1, 10, 100]
# Plot C vs accuracy (log scale) for both penalties
# Decision boundary for best config of each
# ============================================================
print("\n" + "=" * 60)
print("QUESTION 4: Logistic Regression - L1 vs L2 Regularization")
print("=" * 60)

C_values = [0.01, 0.1, 1, 10, 100]
acc_l1 = []
acc_l2 = []

for C in C_values:
    # L1 with saga solver
    lr_l1 = LogisticRegression(
        penalty="l1", C=C, solver="saga", max_iter=1000, random_state=42
    )
    lr_l1.fit(X_train, y_train)
    acc_l1.append(accuracy_score(y_test, lr_l1.predict(X_test)))

    # L2 with lbfgs solver
    lr_l2 = LogisticRegression(
        penalty="l2", C=C, solver="lbfgs", max_iter=1000, random_state=42
    )
    lr_l2.fit(X_train, y_train)
    acc_l2.append(accuracy_score(y_test, lr_l2.predict(X_test)))

best_C_l1 = C_values[np.argmax(acc_l1)]
best_C_l2 = C_values[np.argmax(acc_l2)]

print("\nC values and accuracies:")
for i, C in enumerate(C_values):
    print(f"  C={C:>6}: L1={acc_l1[i]:.4f}, L2={acc_l2[i]:.4f}")
print(f"\nBest L1: C={best_C_l1}, Accuracy={max(acc_l1):.4f}")
print(f"Best L2: C={best_C_l2}, Accuracy={max(acc_l2):.4f}")

# Plot C vs accuracy (log scale)
plt.figure(figsize=(10, 6))
plt.plot(C_values, acc_l1, "o-", label=f"L1/saga (best C={best_C_l1})", color="#e74c3c")
plt.plot(C_values, acc_l2, "s--", label=f"L2/lbfgs (best C={best_C_l2})", color="#3498db")
plt.xscale("log")
plt.xlabel("Regularization Strength C (log scale)")
plt.ylabel("Test Accuracy")
plt.title("Q4: Logistic Regression - L1 vs L2 Penalty")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r"C:\Users\urnot\CSC3105\SampleQns\GenQuiz09\q4_lr_c_vs_accuracy.png", dpi=150)
plt.show()


# Decision boundary helper
def plot_decision_boundary(model, X_data, y_data, title, ax):
    h = 0.05
    x_min, x_max = X_data[:, 0].min() - 1, X_data[:, 0].max() + 1
    y_min, y_max = X_data[:, 1].min() - 1, X_data[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    cmap_light = ListedColormap(["#FFAAAA", "#AAAAFF"])
    cmap_bold = ListedColormap(["#FF0000", "#0000FF"])
    ax.contourf(xx, yy, Z, alpha=0.4, cmap=cmap_light)
    ax.scatter(X_data[:, 0], X_data[:, 1], c=y_data, cmap=cmap_bold,
               edgecolors="k", s=20, alpha=0.7)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(title)


# Best L1 model
best_lr_l1 = LogisticRegression(
    penalty="l1", C=best_C_l1, solver="saga", max_iter=1000, random_state=42
)
best_lr_l1.fit(X_train, y_train)

# Best L2 model
best_lr_l2 = LogisticRegression(
    penalty="l2", C=best_C_l2, solver="lbfgs", max_iter=1000, random_state=42
)
best_lr_l2.fit(X_train, y_train)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
plot_decision_boundary(best_lr_l1, X_test, y_test,
                       f"L1/saga (C={best_C_l1})", axes[0])
plot_decision_boundary(best_lr_l2, X_test, y_test,
                       f"L2/lbfgs (C={best_C_l2})", axes[1])
plt.suptitle("Q4: Decision Boundaries - Best L1 vs Best L2", fontsize=14)
plt.tight_layout()
plt.savefig(r"C:\Users\urnot\CSC3105\SampleQns\GenQuiz09\q4_decision_boundaries.png", dpi=150)
plt.show()

print(f"\nBest L1 coefficients: {best_lr_l1.coef_}, intercept: {best_lr_l1.intercept_}")
print(f"Best L2 coefficients: {best_lr_l2.coef_}, intercept: {best_lr_l2.intercept_}")
print("\n[Comment] L1 (Lasso) tends to shrink some coefficients to exactly zero,")
print("performing implicit feature selection. L2 (Ridge) shrinks all coefficients")
print("but keeps them non-zero. Both help prevent overfitting.")

# ============================================================
# Question 5: StratifiedKFold Cross-Validation (5-fold)
# cross_val_score for best KNN and best LR
# Box plot of fold accuracies side by side
# Print means and stds, conclude
# ============================================================
print("\n" + "=" * 60)
print("QUESTION 5: Stratified 5-Fold Cross-Validation")
print("=" * 60)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Best KNN from Q3
if max(acc_distance) >= max(acc_uniform):
    best_knn_weights = "distance"
    best_knn_k = best_k_distance
else:
    best_knn_weights = "uniform"
    best_knn_k = best_k_uniform

best_knn = KNeighborsClassifier(n_neighbors=best_knn_k, weights=best_knn_weights)
knn_scores = cross_val_score(best_knn, X_pca2, y, cv=skf, scoring="accuracy")

# Best LR from Q4
if max(acc_l1) >= max(acc_l2):
    best_lr_penalty = "l1"
    best_lr_C = best_C_l1
    best_lr_solver = "saga"
    best_lr_label = f"LR (L1, C={best_C_l1})"
else:
    best_lr_penalty = "l2"
    best_lr_C = best_C_l2
    best_lr_solver = "lbfgs"
    best_lr_label = f"LR (L2, C={best_C_l2})"

best_lr = LogisticRegression(
    penalty=best_lr_penalty, C=best_lr_C, solver=best_lr_solver,
    max_iter=1000, random_state=42
)
lr_scores = cross_val_score(best_lr, X_pca2, y, cv=skf, scoring="accuracy")

print(f"\nBest KNN: K={best_knn_k}, weights='{best_knn_weights}'")
print(f"  Fold accuracies: {knn_scores}")
print(f"  Mean: {knn_scores.mean():.4f}, Std: {knn_scores.std():.4f}")

print(f"\n{best_lr_label}:")
print(f"  Fold accuracies: {lr_scores}")
print(f"  Mean: {lr_scores.mean():.4f}, Std: {lr_scores.std():.4f}")

# Box plot
plt.figure(figsize=(8, 6))
knn_box_label = f"KNN (K={best_knn_k}, {best_knn_weights})"
bp = plt.boxplot(
    [knn_scores, lr_scores],
    labels=[knn_box_label, best_lr_label],
    patch_artist=True
)
bp["boxes"][0].set_facecolor("#3498db")
bp["boxes"][1].set_facecolor("#e74c3c")
plt.ylabel("Accuracy")
plt.title("Q5: Stratified 5-Fold CV - KNN vs Logistic Regression")
plt.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(r"C:\Users\urnot\CSC3105\SampleQns\GenQuiz09\q5_cv_boxplot.png", dpi=150)
plt.show()

# Conclusion
print("\n" + "=" * 60)
print("CONCLUSION")
print("=" * 60)
if knn_scores.mean() > lr_scores.mean():
    print(f"KNN (K={best_knn_k}, {best_knn_weights}) outperforms Logistic Regression")
    print(f"with a mean CV accuracy of {knn_scores.mean():.4f} vs {lr_scores.mean():.4f}.")
elif lr_scores.mean() > knn_scores.mean():
    print(f"Logistic Regression ({best_lr_label}) outperforms KNN")
    print(f"with a mean CV accuracy of {lr_scores.mean():.4f} vs {knn_scores.mean():.4f}.")
else:
    print("Both models achieve similar mean CV accuracy.")

print(f"\nKNN std: {knn_scores.std():.4f}, LR std: {lr_scores.std():.4f}")
if knn_scores.std() < lr_scores.std():
    print("KNN shows more consistent performance (lower variance) across folds.")
else:
    print("Logistic Regression shows more consistent performance (lower variance) across folds.")

print("\nKey takeaways:")
print("- Feature 3 is constant (=2), contributing zero variance after standardization.")
print("- PCA with 2 components captures all meaningful variance from Features 1 and 2.")
print("- Distance-weighted KNN can outperform uniform when boundaries are complex.")
print("- L1 regularization performs feature selection; L2 shrinks all coefficients evenly.")
print("- Stratified K-Fold ensures balanced class representation in each fold.")

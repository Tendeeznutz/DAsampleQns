"""
CSC3105 Data Analytics — GenQuiz05 Solutions
Theme: Scaling Impact + PCA + SVM Kernels
Dataset: sampletestdata1.csv
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ============================================================
# Question 1 — Feature Scaling Analysis (15 marks)
# ============================================================

# (a) Load data and display statistics before scaling
df = pd.read_csv(r"C:\Users\urnot\CSC3105\SampleQuiz\sampletestdata1.csv")
print("=== Dataset Shape ===")
print(df.shape)
print("\n=== Class Distribution ===")
print(df["Class Label"].value_counts())

X = df[["Feature 1", "Feature 2", "Feature 3"]].values
y = df["Class Label"].values

print("\n=== Q1(a): Descriptive Statistics BEFORE Scaling ===")
df_features = df[["Feature 1", "Feature 2", "Feature 3"]]
print(df_features.describe().loc[["mean", "std", "min", "max"]])
print("\nObservation: Feature 2 has a much larger scale than Feature 1.")
print("Feature 3 is constant (=2), so it has zero variance.")

# (b) Apply StandardScaler and display statistics after scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n=== Q1(b): Descriptive Statistics AFTER Scaling ===")
df_scaled = pd.DataFrame(X_scaled, columns=["Feature 1", "Feature 2", "Feature 3"])
print(df_scaled.describe().loc[["mean", "std", "min", "max"]])
print("\nVerification: Mean ~ 0 and Std ~ 1 for Features 1 and 2.")
print("Feature 3 becomes NaN/0 after scaling since it has zero variance.")

# (c) Side-by-side histograms before and after scaling (2x3 grid)
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
feature_names = ["Feature 1", "Feature 2", "Feature 3"]

for i, fname in enumerate(feature_names):
    axes[0, i].hist(df_features[fname], bins=30, color="steelblue", edgecolor="black")
    axes[0, i].set_title(f"{fname} (Before Scaling)")
    axes[0, i].set_xlabel(fname)
    axes[0, i].set_ylabel("Frequency")

    axes[1, i].hist(df_scaled[fname].dropna(), bins=30, color="coral", edgecolor="black")
    axes[1, i].set_title(f"{fname} (After Scaling)")
    axes[1, i].set_xlabel(fname)
    axes[1, i].set_ylabel("Frequency")

plt.suptitle("Q1(c): Feature Distributions Before vs After Scaling", fontsize=14)
plt.tight_layout()
plt.savefig(r"C:\Users\urnot\CSC3105\SampleQns\GenQuiz05\q1_scaling_histograms.png", dpi=150)
plt.show()

print("\nScaling is important for PCA and SVM because:")
print("- PCA finds directions of max variance; unscaled features with larger ranges dominate.")
print("- SVM uses distance-based calculations; features on different scales bias the kernel.")

# ============================================================
# Question 2 — PCA (20 marks)
# ============================================================

# (a) PCA with all 3 components on scaled data
pca_full = PCA(n_components=3, random_state=42)
X_pca_full = pca_full.fit_transform(X_scaled)

print("\n=== Q2(a): PCA on Scaled Data (All 3 Components) ===")
print(f"Eigenvalues: {pca_full.explained_variance_}")
print(f"Explained Variance Ratio: {pca_full.explained_variance_ratio_}")
print(f"Cumulative Variance Ratio: {np.cumsum(pca_full.explained_variance_ratio_)}")

# (b) Minimum PCs for >= 65% variance
cumulative = np.cumsum(pca_full.explained_variance_ratio_)
n_components_65 = np.argmax(cumulative >= 0.65) + 1
print(f"\n=== Q2(b): Minimum PCs for >= 65% variance: {n_components_65} ===")
print(f"Cumulative variance with {n_components_65} PC(s): {cumulative[n_components_65 - 1]:.4f}")

# (c) Transform using chosen number of PCs
pca = PCA(n_components=n_components_65, random_state=42)
X_pca = pca.fit_transform(X_scaled)

print(f"\n=== Q2(c): First 5 rows of PCA-transformed data ({n_components_65} PCs) ===")
pc_cols = [f"PC{i+1}" for i in range(n_components_65)]
df_pca = pd.DataFrame(X_pca, columns=pc_cols)
print(df_pca.head())

# (d) PCA on unscaled data for comparison
pca_unscaled = PCA(n_components=3, random_state=42)
pca_unscaled.fit(X)

print("\n=== Q2(d): PCA on UNSCALED Data ===")
print(f"Explained Variance Ratio (unscaled): {pca_unscaled.explained_variance_ratio_}")
print(f"Explained Variance Ratio (scaled):   {pca_full.explained_variance_ratio_}")
print("\nDiscussion: Without scaling, Feature 2 (larger range) dominates the first PC.")
print("The constant Feature 3 contributes nothing. Scaling ensures all features")
print("contribute proportionally to the variance captured by PCA.")

# Scree plots: scaled vs unscaled PCA side by side
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
components = [1, 2, 3]

ax1.bar(components, pca_full.explained_variance_ratio_, color="steelblue", edgecolor="black")
ax1.plot(components, np.cumsum(pca_full.explained_variance_ratio_), "ro-", label="Cumulative")
ax1.axhline(y=0.65, color="green", linestyle="--", label="65% threshold")
ax1.set_xlabel("Principal Component")
ax1.set_ylabel("Explained Variance Ratio")
ax1.set_title("Scree Plot (Scaled Data)")
ax1.set_xticks(components)
ax1.legend()

ax2.bar(components, pca_unscaled.explained_variance_ratio_, color="coral", edgecolor="black")
ax2.plot(components, np.cumsum(pca_unscaled.explained_variance_ratio_), "ro-", label="Cumulative")
ax2.axhline(y=0.65, color="green", linestyle="--", label="65% threshold")
ax2.set_xlabel("Principal Component")
ax2.set_ylabel("Explained Variance Ratio")
ax2.set_title("Scree Plot (Unscaled Data)")
ax2.set_xticks(components)
ax2.legend()

plt.suptitle("Q2(d): Scree Plot Comparison — Scaled vs Unscaled PCA", fontsize=14)
plt.tight_layout()
plt.savefig(r"C:\Users\urnot\CSC3105\SampleQns\GenQuiz05\q2_scree_plots.png", dpi=150)
plt.show()

# ============================================================
# Question 3 — SVM with RBF Kernel (20 marks)
# ============================================================

# (a) Train/test split 70/30
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.3, random_state=42
)
print(f"\n=== Q3(a): Train/Test Split ===")
print(f"Training samples: {X_train.shape[0]}")
print(f"Test samples:     {X_test.shape[0]}")

# (b) Tune gamma for RBF kernel
gammas = [0.001, 0.01, 0.1, 1, 10]
rbf_train_accs = []
rbf_test_accs = []

print("\n=== Q3(b): SVM RBF — Gamma Tuning ===")
print(f"{'Gamma':<10} {'Train Acc':<15} {'Test Acc':<15}")
print("-" * 40)

for g in gammas:
    svm_rbf = SVC(kernel="rbf", gamma=g, random_state=42)
    svm_rbf.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, svm_rbf.predict(X_train))
    test_acc = accuracy_score(y_test, svm_rbf.predict(X_test))
    rbf_train_accs.append(train_acc)
    rbf_test_accs.append(test_acc)
    print(f"{g:<10} {train_acc:<15.4f} {test_acc:<15.4f}")

best_gamma_idx = np.argmax(rbf_test_accs)
best_gamma = gammas[best_gamma_idx]
print(f"\nBest gamma (by test accuracy): {best_gamma}")

# (c) Plot gamma vs accuracy
plt.figure(figsize=(8, 5))
plt.plot(gammas, rbf_train_accs, "o-", label="Training Accuracy")
plt.plot(gammas, rbf_test_accs, "s-", label="Test Accuracy")
plt.xscale("log")
plt.xlabel("Gamma")
plt.ylabel("Accuracy")
plt.title("Q3(c): RBF SVM — Gamma vs Accuracy")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r"C:\Users\urnot\CSC3105\SampleQns\GenQuiz05\q3_rbf_gamma_vs_accuracy.png", dpi=150)
plt.show()

# (d) Decision boundary for best RBF gamma
best_rbf_svm = SVC(kernel="rbf", gamma=best_gamma, random_state=42)
best_rbf_svm.fit(X_train, y_train)


def plot_decision_boundary(model, X, y, title, ax=None):
    """Plot decision boundary using the first 2 dimensions of X."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300),
    )

    if X.shape[1] == 1:
        grid = xx.ravel().reshape(-1, 1)
    else:
        grid = np.c_[xx.ravel(), yy.ravel()]
        if X.shape[1] > 2:
            extra = np.zeros((grid.shape[0], X.shape[1] - 2))
            grid = np.c_[grid, extra]

    Z = model.predict(grid)
    Z = Z.reshape(xx.shape)

    ax.contourf(xx, yy, Z, alpha=0.3, cmap="RdYlBu")
    ax.contour(xx, yy, Z, colors="k", linewidths=0.5)
    scatter = ax.scatter(
        X[:, 0], X[:, 1], c=y, cmap="RdYlBu", edgecolors="k", s=20, alpha=0.7
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2" if X.shape[1] >= 2 else "")
    ax.set_title(title)
    return ax


if X_pca.shape[1] >= 2:
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_decision_boundary(
        best_rbf_svm, X_test, y_test,
        f"Q3(d): RBF SVM Decision Boundary (gamma={best_gamma})", ax
    )
    plt.tight_layout()
    plt.savefig(r"C:\Users\urnot\CSC3105\SampleQns\GenQuiz05\q3_rbf_decision_boundary.png", dpi=150)
    plt.show()
else:
    print("Only 1 PC selected — 2D decision boundary not applicable.")
    print("Showing 1D decision boundary instead.")
    fig, ax = plt.subplots(figsize=(8, 4))
    x_range = np.linspace(X_test[:, 0].min() - 0.5, X_test[:, 0].max() + 0.5, 500).reshape(-1, 1)
    y_pred_line = best_rbf_svm.predict(x_range)
    ax.scatter(X_test[:, 0], y_test, c=y_test, cmap="RdYlBu", edgecolors="k", s=40)
    ax.set_xlabel("PC1")
    ax.set_ylabel("Class Label")
    ax.set_title(f"Q3(d): RBF SVM (gamma={best_gamma}) — 1D View")
    plt.tight_layout()
    plt.savefig(r"C:\Users\urnot\CSC3105\SampleQns\GenQuiz05\q3_rbf_decision_boundary.png", dpi=150)
    plt.show()

# ============================================================
# Question 4 — SVM with Polynomial Kernel (25 marks)
# ============================================================

# (a) Tune degree for Polynomial kernel
degrees = [1, 2, 3, 4, 5, 6]
poly_train_accs = []
poly_test_accs = []

print("\n=== Q4(a): SVM Polynomial — Degree Tuning ===")
print(f"{'Degree':<10} {'Train Acc':<15} {'Test Acc':<15}")
print("-" * 40)

for d in degrees:
    svm_poly = SVC(kernel="poly", degree=d, random_state=42)
    svm_poly.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, svm_poly.predict(X_train))
    test_acc = accuracy_score(y_test, svm_poly.predict(X_test))
    poly_train_accs.append(train_acc)
    poly_test_accs.append(test_acc)
    print(f"{d:<10} {train_acc:<15.4f} {test_acc:<15.4f}")

best_degree_idx = np.argmax(poly_test_accs)
best_degree = degrees[best_degree_idx]
print(f"\nBest degree (by test accuracy): {best_degree}")

# (b) Plot degree vs accuracy
plt.figure(figsize=(8, 5))
plt.plot(degrees, poly_train_accs, "o-", label="Training Accuracy")
plt.plot(degrees, poly_test_accs, "s-", label="Test Accuracy")
plt.xlabel("Polynomial Degree")
plt.ylabel("Accuracy")
plt.title("Q4(b): Polynomial SVM — Degree vs Accuracy")
plt.xticks(degrees)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r"C:\Users\urnot\CSC3105\SampleQns\GenQuiz05\q4_poly_degree_vs_accuracy.png", dpi=150)
plt.show()

# (c) Decision boundary for best polynomial degree
best_poly_svm = SVC(kernel="poly", degree=best_degree, random_state=42)
best_poly_svm.fit(X_train, y_train)

if X_pca.shape[1] >= 2:
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_decision_boundary(
        best_poly_svm, X_test, y_test,
        f"Q4(c): Polynomial SVM Decision Boundary (degree={best_degree})", ax
    )
    plt.tight_layout()
    plt.savefig(r"C:\Users\urnot\CSC3105\SampleQns\GenQuiz05\q4_poly_decision_boundary.png", dpi=150)
    plt.show()
else:
    print("Only 1 PC selected — showing 1D view.")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(X_test[:, 0], y_test, c=y_test, cmap="RdYlBu", edgecolors="k", s=40)
    ax.set_xlabel("PC1")
    ax.set_ylabel("Class Label")
    ax.set_title(f"Q4(c): Poly SVM (degree={best_degree}) — 1D View")
    plt.tight_layout()
    plt.savefig(r"C:\Users\urnot\CSC3105\SampleQns\GenQuiz05\q4_poly_decision_boundary.png", dpi=150)
    plt.show()

# (d) Discussion
print("\n=== Q4(d): Discussion ===")
print("Increasing polynomial degree does NOT always improve performance.")
print("Higher degrees can lead to overfitting — the model memorizes training data")
print("but fails to generalize to unseen test data. This is visible when training")
print("accuracy is high but test accuracy drops. Very high degree polynomials also")
print("create overly complex, irregular decision boundaries.")

# ============================================================
# Question 5 — Model Comparison: RBF vs Polynomial SVM (20 marks)
# ============================================================

# (a) Side-by-side decision boundary plots
if X_pca.shape[1] >= 2:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Determine shared axis limits
    x_min = X_test[:, 0].min() - 0.5
    x_max = X_test[:, 0].max() + 0.5
    y_min = X_test[:, 1].min() - 0.5
    y_max = X_test[:, 1].max() + 0.5

    plot_decision_boundary(
        best_rbf_svm, X_test, y_test,
        f"RBF SVM (gamma={best_gamma})", ax1
    )
    ax1.set_xlim(x_min, x_max)
    ax1.set_ylim(y_min, y_max)

    plot_decision_boundary(
        best_poly_svm, X_test, y_test,
        f"Polynomial SVM (degree={best_degree})", ax2
    )
    ax2.set_xlim(x_min, x_max)
    ax2.set_ylim(y_min, y_max)

    plt.suptitle("Q5(a): Decision Boundary Comparison — RBF vs Polynomial SVM", fontsize=14)
    plt.tight_layout()
    plt.savefig(r"C:\Users\urnot\CSC3105\SampleQns\GenQuiz05\q5_comparison_boundaries.png", dpi=150)
    plt.show()
else:
    print("Only 1 PC — side-by-side 2D boundaries not applicable.")

# (b) Comparison table
rbf_test_acc = accuracy_score(y_test, best_rbf_svm.predict(X_test))
rbf_train_acc = accuracy_score(y_train, best_rbf_svm.predict(X_train))
poly_test_acc = accuracy_score(y_test, best_poly_svm.predict(X_test))
poly_train_acc = accuracy_score(y_train, best_poly_svm.predict(X_train))

print("\n=== Q5(b): Model Comparison Table ===")
comparison = pd.DataFrame({
    "Metric": ["Training Accuracy", "Test Accuracy", "Support Vectors", "Key Hyperparameter"],
    "RBF SVM": [
        f"{rbf_train_acc:.4f}",
        f"{rbf_test_acc:.4f}",
        f"{sum(best_rbf_svm.n_support_)}",
        f"gamma={best_gamma}",
    ],
    "Polynomial SVM": [
        f"{poly_train_acc:.4f}",
        f"{poly_test_acc:.4f}",
        f"{sum(best_poly_svm.n_support_)}",
        f"degree={best_degree}",
    ],
})
print(comparison.to_string(index=False))

# (c) Conclusion
print("\n=== Q5(c): Conclusion ===")
if rbf_test_acc > poly_test_acc:
    print(f"The RBF kernel (test acc={rbf_test_acc:.4f}) outperforms the Polynomial kernel")
    print(f"(test acc={poly_test_acc:.4f}) on this dataset.")
    print("RBF is recommended as it provides better generalization with a smooth,")
    print("flexible decision boundary controlled by the gamma parameter.")
elif poly_test_acc > rbf_test_acc:
    print(f"The Polynomial kernel (test acc={poly_test_acc:.4f}) outperforms the RBF kernel")
    print(f"(test acc={rbf_test_acc:.4f}) on this dataset.")
    print("Polynomial SVM is recommended as it captures the data structure effectively")
    print("with a simpler, more interpretable decision boundary.")
else:
    print(f"Both kernels achieve equal test accuracy ({rbf_test_acc:.4f}).")
    print("Either kernel is suitable. RBF may be preferred for its smoother boundaries,")
    print("while Polynomial may be preferred for interpretability.")

print("\nKey considerations:")
print("- Accuracy alone is insufficient; generalization gap (train-test difference) matters.")
print("- Fewer support vectors generally indicate a simpler, more generalizable model.")
print("- RBF is more flexible but requires careful gamma tuning to avoid overfitting.")
print("- Polynomial kernel complexity grows with degree, risking overfitting at high degrees.")

print("\n=== All questions completed. ===")

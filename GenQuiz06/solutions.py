import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score

# ============================================================
# Load Dataset
# ============================================================
df = pd.read_csv(r"C:\Users\urnot\CSC3105\SampleQuiz\sampletestdata1.csv")
print("Shape:", df.shape)
print(df.head())

X = df[["Feature 1", "Feature 2", "Feature 3"]].values
y = df["Class Label"].values
feature_names = ["Feature 1", "Feature 2", "Feature 3"]

# ============================================================
# Question 1 — Correlation Heatmap (matplotlib imshow + text)
# ============================================================
print("\n" + "=" * 60)
print("Question 1: Correlation Heatmap")
print("=" * 60)

corr_matrix = df[feature_names].corr()
print("\nCorrelation Matrix:")
print(corr_matrix)

fig, ax = plt.subplots(figsize=(8, 6))
corr_values = corr_matrix.values
im = ax.imshow(corr_values, cmap="coolwarm", vmin=-1, vmax=1)

# Annotate each cell with the correlation value
for i in range(len(feature_names)):
    for j in range(len(feature_names)):
        val = corr_values[i, j]
        text = f"{val:.2f}" if not np.isnan(val) else "NaN"
        color = "white" if abs(val) > 0.7 and not np.isnan(val) else "black"
        ax.text(j, i, text, ha="center", va="center", fontsize=12,
                fontweight="bold", color=color)

ax.set_xticks(range(len(feature_names)))
ax.set_yticks(range(len(feature_names)))
ax.set_xticklabels(feature_names, rotation=45, ha="right")
ax.set_yticklabels(feature_names)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_title("Correlation Heatmap of Features")
plt.tight_layout()
plt.savefig("q1_correlation_heatmap.png", dpi=150)
plt.show()

print("\nDiscussion:")
print("- Feature 3 is constant (all values = 2), so its correlation")
print("  with Feature 1 and Feature 2 is NaN (undefined).")
print("  A constant has zero variance, making Pearson correlation undefined.")
print("- The most correlated pair is Feature 1 and Feature 2.")
print("- The least correlated pairs involve Feature 3 (NaN due to zero variance).")

# ============================================================
# Question 2 — PCA Biplot
# ============================================================
print("\n" + "=" * 60)
print("Question 2: PCA Biplot")
print("=" * 60)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

print(f"\nExplained variance ratio: {pca.explained_variance_ratio_}")
print(f"Total explained variance: {sum(pca.explained_variance_ratio_):.4f}")
assert sum(pca.explained_variance_ratio_) >= 0.65, "Total variance < 65%"

# 70/30 split on PCA-transformed data
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.3, random_state=42
)

# Biplot
fig, ax = plt.subplots(figsize=(10, 8))

# Plot data points colored by class
for label, color, marker in zip([0, 1], ["blue", "red"], ["o", "s"]):
    mask = y == label
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], c=color, label=f"Class {label}",
               alpha=0.5, edgecolors="k", linewidth=0.3, marker=marker, s=30)

# Overlay eigenvector arrows
loadings = pca.components_.T  # shape (n_features, n_components)
scale_factor = max(np.abs(X_pca).max(axis=0)) * 0.8

for i, fname in enumerate(feature_names):
    ax.arrow(0, 0,
             loadings[i, 0] * scale_factor,
             loadings[i, 1] * scale_factor,
             head_width=0.1, head_length=0.05, fc="black", ec="black", linewidth=2)
    ax.text(loadings[i, 0] * scale_factor * 1.15,
            loadings[i, 1] * scale_factor * 1.15,
            fname, fontsize=11, fontweight="bold", color="darkgreen")

ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
ax.set_title("PCA Biplot")
ax.legend()
ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
ax.axvline(0, color="grey", linewidth=0.5, linestyle="--")
plt.tight_layout()
plt.savefig("q2_pca_biplot.png", dpi=150)
plt.show()

# ============================================================
# Question 3 — Decision Tree: Gini vs Entropy (on PCA data)
# ============================================================
print("\n" + "=" * 60)
print("Question 3: Decision Tree — Gini vs Entropy")
print("=" * 60)

depths = range(1, 11)
gini_train_acc = []
gini_test_acc = []
entropy_train_acc = []
entropy_test_acc = []

for d in depths:
    # Gini
    dt_gini = DecisionTreeClassifier(criterion="gini", max_depth=d, random_state=42)
    dt_gini.fit(X_train, y_train)
    gini_train_acc.append(accuracy_score(y_train, dt_gini.predict(X_train)))
    gini_test_acc.append(accuracy_score(y_test, dt_gini.predict(X_test)))

    # Entropy
    dt_ent = DecisionTreeClassifier(criterion="entropy", max_depth=d, random_state=42)
    dt_ent.fit(X_train, y_train)
    entropy_train_acc.append(accuracy_score(y_train, dt_ent.predict(X_train)))
    entropy_test_acc.append(accuracy_score(y_test, dt_ent.predict(X_test)))

print("\nmax_depth | Gini Train | Gini Test | Entropy Train | Entropy Test")
print("-" * 70)
for d, gt, g, et, e in zip(depths, gini_train_acc, gini_test_acc,
                             entropy_train_acc, entropy_test_acc):
    print(f"    {d:2d}    |   {gt:.4f}   |  {g:.4f}   |    {et:.4f}     |   {e:.4f}")

best_gini_depth = list(depths)[np.argmax(gini_test_acc)]
best_entropy_depth = list(depths)[np.argmax(entropy_test_acc)]
print(f"\nBest Gini depth: {best_gini_depth} (test acc={max(gini_test_acc):.4f})")
print(f"Best Entropy depth: {best_entropy_depth} (test acc={max(entropy_test_acc):.4f})")

# Use the overall best depth for Q5
best_dt_depth = best_gini_depth if max(gini_test_acc) >= max(entropy_test_acc) else best_entropy_depth

# Plot all 4 lines: train+test for Gini and Entropy
plt.figure(figsize=(10, 6))
plt.plot(list(depths), gini_train_acc, "b^-", label="Gini Train", markersize=7)
plt.plot(list(depths), gini_test_acc, "bo--", label="Gini Test", markersize=7)
plt.plot(list(depths), entropy_train_acc, "r^-", label="Entropy Train", markersize=7)
plt.plot(list(depths), entropy_test_acc, "rs--", label="Entropy Test", markersize=7)
plt.xlabel("max_depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree: Gini vs Entropy — Train & Test Accuracy by max_depth")
plt.xticks(list(depths))
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("q3_gini_vs_entropy.png", dpi=150)
plt.show()

print("\nDiscussion:")
print(f"- Gini and Entropy often produce similar accuracies across depths.")
print(f"- The optimal depth for Gini is {best_gini_depth}, for Entropy is {best_entropy_depth}.")
print(f"- For this dataset the two criteria behave comparably.")
print("- Training accuracy increases with depth while test accuracy may plateau")
print("  or decrease, indicating overfitting at higher depths.")

# ============================================================
# Question 4 — AdaBoost Classifier
# ============================================================
print("\n" + "=" * 60)
print("Question 4: AdaBoost Classifier")
print("=" * 60)

n_estimators_list = [10, 25, 50, 75, 100, 150, 200]
ada_train_acc = []
ada_test_acc = []

for n_est in n_estimators_list:
    ada = AdaBoostClassifier(n_estimators=n_est, random_state=42, algorithm="SAMME")
    ada.fit(X_train, y_train)
    ada_train_acc.append(accuracy_score(y_train, ada.predict(X_train)))
    ada_test_acc.append(accuracy_score(y_test, ada.predict(X_test)))

print("\nn_estimators | Train Acc | Test Acc")
print("-" * 40)
for n, tr, te in zip(n_estimators_list, ada_train_acc, ada_test_acc):
    print(f"    {n:3d}      |  {tr:.4f}   |  {te:.4f}")

best_n_idx = np.argmax(ada_test_acc)
best_n_est = n_estimators_list[best_n_idx]
print(f"\nBest n_estimators: {best_n_est} (test acc={ada_test_acc[best_n_idx]:.4f})")

# (b) Plot n_estimators vs accuracy (train + test)
plt.figure(figsize=(10, 6))
plt.plot(n_estimators_list, ada_train_acc, "g^-", label="Train Accuracy", markersize=8, linewidth=2)
plt.plot(n_estimators_list, ada_test_acc, "go--", label="Test Accuracy", markersize=8, linewidth=2)
plt.xlabel("n_estimators")
plt.ylabel("Accuracy")
plt.title("AdaBoost: n_estimators vs Accuracy")
plt.xticks(n_estimators_list)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("q4_adaboost_accuracy.png", dpi=150)
plt.show()

# (c) Decision boundary using PCA components (PC1 and PC2)
ada_best = AdaBoostClassifier(n_estimators=best_n_est, random_state=42, algorithm="SAMME")
ada_best.fit(X_train, y_train)

h = 0.05
x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                      np.arange(y_min, y_max, h))
Z = ada_best.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(10, 8))
plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdBu)
plt.scatter(X_test[y_test == 0, 0], X_test[y_test == 0, 1],
            c="blue", label="Class 0", edgecolors="k", s=30)
plt.scatter(X_test[y_test == 1, 0], X_test[y_test == 1, 1],
            c="red", label="Class 1", edgecolors="k", s=30)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title(f"AdaBoost Decision Boundary (n_estimators={best_n_est})")
plt.legend()
plt.tight_layout()
plt.savefig("q4_adaboost_decision_boundary.png", dpi=150)
plt.show()

# ============================================================
# Question 5 — Feature Importance Comparison
# ============================================================
print("\n" + "=" * 60)
print("Question 5: Feature Importance Comparison")
print("=" * 60)

pc_names = ["PC1", "PC2"]

# Decision Tree with best depth (on PCA data)
dt_final = DecisionTreeClassifier(max_depth=best_dt_depth, random_state=42)
dt_final.fit(X_train, y_train)
dt_importances = dt_final.feature_importances_

# AdaBoost with best n_estimators (on PCA data)
ada_final = AdaBoostClassifier(n_estimators=best_n_est, random_state=42, algorithm="SAMME")
ada_final.fit(X_train, y_train)
ada_importances = ada_final.feature_importances_

print("\nFeature Importances:")
print(f"{'Feature':<10} {'Decision Tree':>15} {'AdaBoost':>15}")
print("-" * 42)
for i, fname in enumerate(pc_names):
    print(f"{fname:<10} {dt_importances[i]:>15.4f} {ada_importances[i]:>15.4f}")

# Side-by-side bar charts
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

x_pos = np.arange(len(pc_names))

axes[0].bar(x_pos, dt_importances, color="steelblue", edgecolor="black")
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(pc_names)
axes[0].set_ylabel("Importance")
axes[0].set_title(f"Decision Tree (max_depth={best_dt_depth})")
axes[0].set_ylim(0, 1.05)
for i, v in enumerate(dt_importances):
    axes[0].text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")

axes[1].bar(x_pos, ada_importances, color="coral", edgecolor="black")
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(pc_names)
axes[1].set_ylabel("Importance")
axes[1].set_title(f"AdaBoost (n_estimators={best_n_est})")
axes[1].set_ylim(0, 1.05)
for i, v in enumerate(ada_importances):
    axes[1].text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")

plt.suptitle("Feature Importance Comparison (PCA Components)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("q5_feature_importance.png", dpi=150)
plt.show()

print("\nConclusions:")
print("- Since we used PCA-transformed data (PC1 and PC2), the importances")
print("  reflect which principal component is more useful for classification.")
print("- PC1 typically captures the most variance and is often the most important.")
print("- Both Decision Tree and AdaBoost should agree on the dominant component,")
print("  though exact importance values may differ between the two models.")
print("- The original Feature 3 (constant=2) contributed nothing to PCA and")
print("  was effectively eliminated during standardization (zero variance).")

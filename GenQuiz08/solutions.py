import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# ==============================================================================
# Load Dataset
# ==============================================================================
df = pd.read_csv(r"C:\Users\urnot\CSC3105\SampleQuiz\sampletestdata1.csv")
print("Dataset shape:", df.shape)
print(df.head())
print("\nClass distribution:")
print(df["Class Label"].value_counts())

feature_names = ["Feature 1", "Feature 2", "Feature 3"]
X = df[feature_names].values
y = df["Class Label"].values

# ==============================================================================
# Question 1: Outlier Detection using IQR Method
# ==============================================================================
print("\n" + "=" * 60)
print("Question 1: Outlier Detection using IQR Method")
print("=" * 60)

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Box Plots per Feature (Outlier Detection - IQR Method)")

for i, feat in enumerate(feature_names):
    col = df[feat]
    Q1 = col.quantile(0.25)
    Q3 = col.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = col[(col < lower_bound) | (col > upper_bound)]

    print(f"\n{feat}:")
    print(f"  Q1 = {Q1:.4f}, Q3 = {Q3:.4f}, IQR = {IQR:.4f}")
    print(f"  Lower Bound = {lower_bound:.4f}, Upper Bound = {upper_bound:.4f}")
    print(f"  Number of Outliers = {len(outliers)}")

    axes[i].boxplot(col, vert=True)
    axes[i].set_title(feat)
    axes[i].set_ylabel("Value")

plt.tight_layout()
plt.savefig("q1_boxplots.png", dpi=150)
plt.show()

print("\nNote: Feature 3 is constant (value=2), so IQR=0 and there are no outliers.")

# ==============================================================================
# Question 2: PCA Loadings Analysis
# ==============================================================================
print("\n" + "=" * 60)
print("Question 2: PCA Loadings Analysis")
print("=" * 60)

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA to ALL components
pca_all = PCA()
pca_all.fit(X_scaled)

print(f"\nExplained variance ratios: {pca_all.explained_variance_ratio_}")
print(f"Cumulative variance: {np.cumsum(pca_all.explained_variance_ratio_)}")

# Loadings table: each original feature's loading on each PC
n_all = pca_all.n_components_
pc_labels_all = [f"PC{i+1}" for i in range(n_all)]
loadings_df = pd.DataFrame(
    pca_all.components_.T,
    index=feature_names,
    columns=pc_labels_all
)
print("\nPCA Loadings Table:")
print(loadings_df.round(4).to_string())

# Interpret which features dominate PC1 and PC2
for pc_idx, pc_name in enumerate(["PC1", "PC2"]):
    abs_loadings = np.abs(pca_all.components_[pc_idx])
    dominant_idx = np.argmax(abs_loadings)
    print(f"\n{pc_name} is dominated by: {feature_names[dominant_idx]} "
          f"(loading = {pca_all.components_[pc_idx][dominant_idx]:.4f})")

print("\nNote: Feature 3 (constant=2) has near-zero loadings across all PCs")
print("because after standardization its variance is 0.")

# ==============================================================================
# Question 3: Random Forest with PCA (>=65% variance), tune max_depth
# ==============================================================================
print("\n" + "=" * 60)
print("Question 3: Random Forest - max_depth Tuning")
print("=" * 60)

# Select components explaining >= 65% variance
cumvar = np.cumsum(pca_all.explained_variance_ratio_)
n_components = np.argmax(cumvar >= 0.65) + 1
print(f"\nNumber of PCA components for >=65% variance: {n_components}")
print(f"Cumulative variance with {n_components} component(s): {cumvar[n_components-1]:.4f}")

pca_selected = PCA(n_components=n_components)
X_pca = pca_selected.fit_transform(X_scaled)

# 70/30 split
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.3, random_state=42
)
print(f"Training set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")

# Tune max_depth from 1 to 10
depths = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
train_accs = []
test_accs = []
models = {}

for d in depths:
    rf = RandomForestClassifier(n_estimators=100, max_depth=d, random_state=42)
    rf.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, rf.predict(X_train))
    test_acc = accuracy_score(y_test, rf.predict(X_test))
    train_accs.append(train_acc)
    test_accs.append(test_acc)
    models[d] = rf
    print(f"  max_depth={d:2d}  Train Acc={train_acc:.4f}  Test Acc={test_acc:.4f}")

best_depth = depths[np.argmax(test_accs)]
best_test_acc = max(test_accs)
print(f"\nBest max_depth = {best_depth} (Test Accuracy = {best_test_acc:.4f})")

# Plot depth vs accuracy (train + test)
plt.figure(figsize=(8, 5))
plt.plot(depths, train_accs, 'o-', label="Train Accuracy")
plt.plot(depths, test_accs, 's-', label="Test Accuracy")
plt.axvline(x=best_depth, color="red", linestyle="--", alpha=0.5, label=f"Best depth={best_depth}")
plt.xlabel("max_depth")
plt.ylabel("Accuracy")
plt.title("Random Forest: max_depth vs Accuracy (Train & Test)")
plt.xticks(depths)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("q3_depth_vs_accuracy.png", dpi=150)
plt.show()

# ==============================================================================
# Question 4: Best RF Model - Confusion Matrix & Classification Report
# ==============================================================================
print("\n" + "=" * 60)
print("Question 4: Best RF Model Evaluation")
print("=" * 60)

best_rf = models[best_depth]
y_pred = best_rf.predict(X_test)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Confusion matrix heatmap using imshow (matplotlib only)
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
ax.figure.colorbar(im, ax=ax)
classes = np.unique(y)
ax.set(xticks=np.arange(cm.shape[1]),
       yticks=np.arange(cm.shape[0]),
       xticklabels=[f"Class {c}" for c in classes],
       yticklabels=[f"Class {c}" for c in classes],
       xlabel="Predicted Label",
       ylabel="True Label",
       title=f"Confusion Matrix (max_depth={best_depth})")

# Annotate each cell
thresh = cm.max() / 2.0
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=14)

plt.tight_layout()
plt.savefig("q4_confusion_matrix.png", dpi=150)
plt.show()

# Classification report with precision, recall, F1 per class
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Class 0", "Class 1"]))

# ==============================================================================
# Question 5: Cross-Validation (k=5 and k=10)
# ==============================================================================
print("\n" + "=" * 60)
print("Question 5: Cross-Validation (k=5 and k=10)")
print("=" * 60)

cv5_scores = cross_val_score(best_rf, X_pca, y, cv=5, scoring="accuracy")
cv10_scores = cross_val_score(best_rf, X_pca, y, cv=10, scoring="accuracy")

print(f"\n5-Fold CV Accuracies:  {np.round(cv5_scores, 4)}")
print(f"5-Fold CV Mean Accuracy:  {cv5_scores.mean():.4f} (Std: {cv5_scores.std():.4f})")
print(f"\n10-Fold CV Accuracies: {np.round(cv10_scores, 4)}")
print(f"10-Fold CV Mean Accuracy: {cv10_scores.mean():.4f} (Std: {cv10_scores.std():.4f})")

# Box plot: k=5 vs k=10 side by side
fig, ax = plt.subplots(figsize=(8, 5))
ax.boxplot([cv5_scores, cv10_scores], labels=["k=5", "k=10"])
ax.set_ylabel("Accuracy")
ax.set_title("Cross-Validation Accuracy: k=5 vs k=10")
ax.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("q5_cv_boxplot.png", dpi=150)
plt.show()

print("\nDone.")

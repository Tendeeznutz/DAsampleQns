"""
CSC3105 Data Analytics - GenQuiz04 Solutions
Theme: Feature Analysis + KNN Variants + Gradient Boosting
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report

# =============================================================================
# Question 1 - Load Data, Pairwise Scatter Plot Matrix (matplotlib subplots)
# =============================================================================
print("=" * 60)
print("Question 1: Data Loading & Pairwise Scatter Plot Matrix")
print("=" * 60)

df = pd.read_csv(r"C:\Users\urnot\CSC3105\SampleQuiz\sampletestdata1.csv")
print("\nFirst 5 rows of the dataset:")
print(df.head())
print(f"\nShape of dataset: {df.shape}")

feature_names = ["Feature 1", "Feature 2", "Feature 3"]
classes = sorted(df["Class Label"].unique())
colors = {0: "blue", 1: "red"}
class_labels_map = {0: "Class 0", 1: "Class 1"}

fig, axes = plt.subplots(3, 3, figsize=(12, 10))
fig.suptitle("Question 1: Pairwise Scatter Plot Matrix", fontsize=14, fontweight="bold")

for i in range(3):
    for j in range(3):
        ax = axes[i][j]
        if i == j:
            # Diagonal: histogram
            for c in classes:
                subset = df[df["Class Label"] == c]
                ax.hist(subset[feature_names[i]], bins=20, alpha=0.6,
                        color=colors[c], label=class_labels_map[c], edgecolor="black")
            ax.set_ylabel("Frequency")
        else:
            # Off-diagonal: scatter
            for c in classes:
                subset = df[df["Class Label"] == c]
                ax.scatter(subset[feature_names[j]], subset[feature_names[i]],
                           alpha=0.4, s=10, color=colors[c], label=class_labels_map[c])

        if i == 2:
            ax.set_xlabel(feature_names[j])
        if j == 0 and i != j:
            ax.set_ylabel(feature_names[i])

        if i == 0 and j == 2:
            ax.legend(loc="upper right", fontsize=8)

plt.tight_layout()
plt.savefig("q1_pairwise_scatter_matrix.png", dpi=150, bbox_inches="tight")
plt.show()

# Comment on Feature 3
print("\n--- Comment on Feature 3 ---")
print("Feature 3 is a CONSTANT feature (value = 2 for all rows).")
print("It provides ZERO discriminative power between classes and is therefore useless")
print("for classification. It has zero variance, so it contributes no information.")
print("It should be excluded from any model or analysis.")

# =============================================================================
# Question 2 - StandardScaler, PCA, Scree Plot
# =============================================================================
print("\n" + "=" * 60)
print("Question 2: PCA & Scree Plot")
print("=" * 60)

X_all = df[feature_names].values
y = df["Class Label"].values

scaler = StandardScaler()
X_all_scaled = scaler.fit_transform(X_all)

pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_all_scaled)

variance_ratios = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(variance_ratios)

print("\nPCA Explained Variance Ratios:")
for i, (var, cum) in enumerate(zip(variance_ratios, cumulative_variance)):
    print(f"  PC{i+1}: {var:.4f} ({var*100:.2f}%)  |  Cumulative: {cum:.4f} ({cum*100:.2f}%)")

# Determine number of PCs for >= 80% variance
n_components_80 = np.argmax(cumulative_variance >= 0.80) + 1
print(f"\nNumber of PCs needed for >= 80% cumulative variance: {n_components_80}")

# Scree Plot: bar chart of individual variance + line of cumulative
fig, ax = plt.subplots(figsize=(8, 5))
fig.suptitle("Question 2: Scree Plot", fontsize=14, fontweight="bold")

x_pos = np.arange(1, 4)
ax.bar(x_pos, variance_ratios * 100, color="steelblue", alpha=0.7,
       label="Individual Variance (%)", edgecolor="black")
ax.plot(x_pos, cumulative_variance * 100, "ro-", linewidth=2,
        markersize=8, label="Cumulative Variance (%)")

# Annotate cumulative percentages
for i, cum in enumerate(cumulative_variance):
    ax.annotate(f"{cum*100:.1f}%", (x_pos[i], cum * 100),
                textcoords="offset points", xytext=(0, 10),
                ha="center", fontsize=10, fontweight="bold")

# 80% threshold dashed line
ax.axhline(y=80, color="green", linestyle="--", linewidth=1.5, label="80% Threshold")

ax.set_xlabel("Principal Component")
ax.set_ylabel("Explained Variance (%)")
ax.set_xticks(x_pos)
ax.set_xticklabels(["PC1", "PC2", "PC3"])
ax.legend(loc="center right")
ax.set_ylim(0, 110)

plt.tight_layout()
plt.savefig("q2_scree_plot.png", dpi=150, bbox_inches="tight")
plt.show()

# =============================================================================
# Question 3 - KNN with Euclidean & Manhattan (Feature 1 & 2 only, standardized)
# =============================================================================
print("\n" + "=" * 60)
print("Question 3: KNN Classification (Euclidean & Manhattan)")
print("=" * 60)

# Use only Feature 1 and Feature 2, standardized (NOT PCA)
X_f12 = df[["Feature 1", "Feature 2"]].values
scaler_f12 = StandardScaler()
X_f12_scaled = scaler_f12.fit_transform(X_f12)

X_train, X_test, y_train, y_test = train_test_split(
    X_f12_scaled, y, test_size=0.3, random_state=42
)

k_values = range(1, 16)
euclidean_accuracies = []
manhattan_accuracies = []

for k in k_values:
    # Euclidean
    knn_euc = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    knn_euc.fit(X_train, y_train)
    euclidean_accuracies.append(accuracy_score(y_test, knn_euc.predict(X_test)))

    # Manhattan
    knn_man = KNeighborsClassifier(n_neighbors=k, metric="manhattan")
    knn_man.fit(X_train, y_train)
    manhattan_accuracies.append(accuracy_score(y_test, knn_man.predict(X_test)))

best_k_euc = list(k_values)[np.argmax(euclidean_accuracies)]
best_acc_euc = max(euclidean_accuracies)
best_k_man = list(k_values)[np.argmax(manhattan_accuracies)]
best_acc_man = max(manhattan_accuracies)

print(f"\nBest K (Euclidean): K={best_k_euc}, Accuracy={best_acc_euc:.4f}")
print(f"Best K (Manhattan): K={best_k_man}, Accuracy={best_acc_man:.4f}")

fig, ax = plt.subplots(figsize=(10, 6))
fig.suptitle("Question 3: KNN Accuracy vs K (Euclidean & Manhattan)",
             fontsize=14, fontweight="bold")

ax.plot(list(k_values), euclidean_accuracies, "bo-", label="Euclidean", linewidth=2)
ax.plot(list(k_values), manhattan_accuracies, "rs-", label="Manhattan", linewidth=2)

# Mark best K for each
ax.plot(best_k_euc, best_acc_euc, "b*", markersize=20,
        label=f"Best Euclidean (K={best_k_euc}, Acc={best_acc_euc:.4f})")
ax.plot(best_k_man, best_acc_man, "r*", markersize=20,
        label=f"Best Manhattan (K={best_k_man}, Acc={best_acc_man:.4f})")

ax.set_xlabel("K (Number of Neighbors)")
ax.set_ylabel("Accuracy")
ax.set_xticks(list(k_values))
ax.legend(loc="best", fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("q3_knn_accuracy.png", dpi=150, bbox_inches="tight")
plt.show()

# Determine best KNN model for Q5
if best_acc_euc >= best_acc_man:
    best_knn_metric = "euclidean"
    best_knn_k = best_k_euc
else:
    best_knn_metric = "manhattan"
    best_knn_k = best_k_man

best_knn = KNeighborsClassifier(n_neighbors=best_knn_k, metric=best_knn_metric)
best_knn.fit(X_train, y_train)
y_pred_knn = best_knn.predict(X_test)

# =============================================================================
# Question 4 - Gradient Boosting Classifier
# =============================================================================
print("\n" + "=" * 60)
print("Question 4: Gradient Boosting Classifier")
print("=" * 60)

learning_rates = [0.01, 0.05, 0.1, 0.5, 1.0]
gb_accuracies = []

for lr in learning_rates:
    gb = GradientBoostingClassifier(n_estimators=100, learning_rate=lr, random_state=42)
    gb.fit(X_train, y_train)
    acc = accuracy_score(y_test, gb.predict(X_test))
    gb_accuracies.append(acc)
    print(f"  Learning Rate={lr:.2f}, Accuracy={acc:.4f}")

best_lr_idx = np.argmax(gb_accuracies)
best_lr = learning_rates[best_lr_idx]
best_gb_acc = gb_accuracies[best_lr_idx]
print(f"\nBest Learning Rate: {best_lr}, Accuracy: {best_gb_acc:.4f}")

# Retrain best model
best_gb = GradientBoostingClassifier(n_estimators=100, learning_rate=best_lr, random_state=42)
best_gb.fit(X_train, y_train)
y_pred_gb = best_gb.predict(X_test)

# Plot LR vs Accuracy (log scale x) + Decision Boundary
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Question 4: Gradient Boosting Analysis", fontsize=14, fontweight="bold")

# Left: LR vs Accuracy
ax1 = axes[0]
ax1.plot(learning_rates, gb_accuracies, "go-", linewidth=2, markersize=8)
ax1.plot(best_lr, best_gb_acc, "r*", markersize=20,
         label=f"Best LR={best_lr}, Acc={best_gb_acc:.4f}")
ax1.set_xscale("log")
ax1.set_xlabel("Learning Rate (log scale)")
ax1.set_ylabel("Accuracy")
ax1.set_title("Learning Rate vs Accuracy")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Right: Decision boundary for best model
ax2 = axes[1]
h = 0.05
x_min, x_max = X_train[:, 0].min() - 1, X_train[:, 0].max() + 1
y_min, y_max = X_train[:, 1].min() - 1, X_train[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
Z = best_gb.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

ax2.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdBu)
for c in classes:
    mask = y_test == c
    ax2.scatter(X_test[mask, 0], X_test[mask, 1], s=15, alpha=0.6,
                color=colors[c], label=class_labels_map[c], edgecolors="black", linewidths=0.3)
ax2.set_xlabel("Feature 1 (Standardized)")
ax2.set_ylabel("Feature 2 (Standardized)")
ax2.set_title(f"Decision Boundary (LR={best_lr})")
ax2.legend()

plt.tight_layout()
plt.savefig("q4_gradient_boosting.png", dpi=150, bbox_inches="tight")
plt.show()

# =============================================================================
# Question 5 - Classification Report & Model Comparison
# =============================================================================
print("\n" + "=" * 60)
print("Question 5: Classification Report & Model Comparison")
print("=" * 60)

print(f"\n--- Classification Report: Best KNN (K={best_knn_k}, {best_knn_metric}) ---")
report_knn = classification_report(y_test, y_pred_knn, output_dict=True)
print(classification_report(y_test, y_pred_knn))

print(f"\n--- Classification Report: Best Gradient Boosting (LR={best_lr}) ---")
report_gb = classification_report(y_test, y_pred_gb, output_dict=True)
print(classification_report(y_test, y_pred_gb))

# Grouped bar chart comparing precision, recall, F1 for both classes
metrics = ["precision", "recall", "f1-score"]
metric_labels = ["Precision", "Recall", "F1-Score"]

knn_class0 = [report_knn["0"][m] for m in metrics]
knn_class1 = [report_knn["1"][m] for m in metrics]
gb_class0 = [report_gb["0"][m] for m in metrics]
gb_class1 = [report_gb["1"][m] for m in metrics]

x = np.arange(len(metrics))
width = 0.2

fig, ax = plt.subplots(figsize=(10, 6))
fig.suptitle("Question 5: Model Comparison - Precision / Recall / F1-Score",
             fontsize=14, fontweight="bold")

bars1 = ax.bar(x - 1.5 * width, knn_class0, width, label="KNN - Class 0",
               color="cornflowerblue", edgecolor="black")
bars2 = ax.bar(x - 0.5 * width, knn_class1, width, label="KNN - Class 1",
               color="royalblue", edgecolor="black")
bars3 = ax.bar(x + 0.5 * width, gb_class0, width, label="GB - Class 0",
               color="salmon", edgecolor="black")
bars4 = ax.bar(x + 1.5 * width, gb_class1, width, label="GB - Class 1",
               color="firebrick", edgecolor="black")

# Add value labels on bars
for bars in [bars1, bars2, bars3, bars4]:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f"{height:.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)

ax.set_xlabel("Metric")
ax.set_ylabel("Score")
ax.set_xticks(x)
ax.set_xticklabels(metric_labels)
ax.set_ylim(0, 1.15)
ax.legend(loc="upper right", fontsize=9)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("q5_model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()

# Printed conclusion
knn_acc = accuracy_score(y_test, y_pred_knn)
gb_acc = accuracy_score(y_test, y_pred_gb)

print("\n--- Conclusion ---")
print(f"Best KNN Model: K={best_knn_k}, metric={best_knn_metric} -> Accuracy: {knn_acc:.4f}")
print(f"Best Gradient Boosting Model: LR={best_lr} -> Accuracy: {gb_acc:.4f}")
if gb_acc > knn_acc:
    print(f"Gradient Boosting outperforms KNN by {(gb_acc - knn_acc)*100:.2f}%.")
    print("Gradient Boosting is the recommended model for this dataset.")
elif knn_acc > gb_acc:
    print(f"KNN outperforms Gradient Boosting by {(knn_acc - gb_acc)*100:.2f}%.")
    print("KNN is the recommended model for this dataset.")
else:
    print("Both models perform equally well on this dataset.")
print("Feature 3 (constant=2) was correctly excluded as it provides no discriminative power.")
print("Using only Feature 1 and Feature 2 was sufficient for good classification performance.")
print("Standardization was critical for KNN (distance-based) and beneficial for PCA.")

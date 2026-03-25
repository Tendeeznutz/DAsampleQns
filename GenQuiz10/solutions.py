"""
CSC3105 GenQuiz10 - Full Pipeline + Multi-Classifier Showdown
Complete Solution
Dataset: sampletestdata1.csv (999 rows, balanced binary classification)
"""

# ============================================================
# IMPORTS
# ============================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.base import clone

# ============================================================
# QUESTION 1: Exploratory Data Analysis (15 marks)
# ============================================================
print("=" * 60)
print("QUESTION 1: Exploratory Data Analysis")
print("=" * 60)

# (a) Load dataset and descriptive statistics
df = pd.read_csv(r"C:\Users\urnot\CSC3105\SampleQuiz\sampletestdata1.csv")
print("\nDataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nDescriptive Statistics:")
print(df.describe())
print("\nObservation: Feature 3 is a constant feature (always = 2), so it has zero variance and carries no information.")

# (b) Histograms per feature colored by class
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
features = ["Feature 1", "Feature 2", "Feature 3"]
for i, feat in enumerate(features):
    for label in sorted(df["Class Label"].unique()):
        subset = df[df["Class Label"] == label]
        axes[i].hist(subset[feat], bins=20, alpha=0.6, label=f"Class {label}")
    axes[i].set_title(f"Distribution of {feat}")
    axes[i].set_xlabel(feat)
    axes[i].set_ylabel("Frequency")
    axes[i].legend()
plt.suptitle("Q1(b): Histograms per Feature by Class", fontsize=14)
plt.tight_layout()
plt.show()

# (c) Correlation matrix heatmap (matplotlib only)
corr_matrix = df[features].corr()
print("\nCorrelation Matrix:")
print(corr_matrix)

fig, ax = plt.subplots(figsize=(6, 5))
cax = ax.matshow(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1)
fig.colorbar(cax)
ax.set_xticks(range(len(corr_matrix.columns)))
ax.set_yticks(range(len(corr_matrix.columns)))
ax.set_xticklabels(corr_matrix.columns, rotation=45, ha="left")
ax.set_yticklabels(corr_matrix.columns)
# Annotate cells with correlation values
for i in range(len(corr_matrix)):
    for j in range(len(corr_matrix)):
        val = corr_matrix.iloc[i, j]
        ax.text(j, i, f"{val:.2f}" if not np.isnan(val) else "NaN",
                ha="center", va="center", fontsize=10)
plt.title("Q1(c): Correlation Matrix Heatmap", pad=40)
plt.tight_layout()
plt.show()

print("Comment: Feature 3 has NaN correlations due to zero variance (constant value).")

# (d) Class balance bar chart
class_counts = df["Class Label"].value_counts().sort_index()
print("\nClass Distribution:")
print(class_counts)

plt.figure(figsize=(6, 4))
bars = plt.bar(class_counts.index.astype(str), class_counts.values,
               color=["steelblue", "coral"], edgecolor="black")
for bar, count in zip(bars, class_counts.values):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
             str(count), ha="center", va="bottom", fontsize=12)
plt.xlabel("Class Label")
plt.ylabel("Count")
plt.title("Q1(d): Class Distribution")
plt.tight_layout()
plt.show()

print("Comment: The dataset is balanced (roughly equal samples per class).")

# ============================================================
# QUESTION 2: Preprocessing Pipeline with PCA (20 marks)
# ============================================================
print("\n" + "=" * 60)
print("QUESTION 2: Preprocessing Pipeline with PCA")
print("=" * 60)

# (a) Separate features and target
X = df[["Feature 1", "Feature 2", "Feature 3"]].values
y = df["Class Label"].values
print(f"\n(a) Original feature matrix shape: {X.shape}")

# (b) Create sklearn Pipeline: StandardScaler -> PCA (>=65% variance)
# Using n_components as a float between 0 and 1 tells PCA to retain that fraction of variance
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=0.65))  # Retain at least 65% variance
])

X_pca = pipeline.fit_transform(X)
print(f"(b) Shape before PCA (after scaling): {X.shape}")
print(f"    Shape after pipeline (scaling + PCA): {X_pca.shape}")

# (c) Explained variance
pca_model = pipeline.named_steps["pca"]
print(f"\n(c) Number of components retained: {pca_model.n_components_}")
print(f"Explained variance ratio per component: {pca_model.explained_variance_ratio_}")
cumulative_var = np.cumsum(pca_model.explained_variance_ratio_)
print(f"Cumulative explained variance: {cumulative_var}")
total_var = sum(pca_model.explained_variance_ratio_)
print(f"Total variance retained: {total_var:.4f} (>= 0.65 threshold: {total_var >= 0.65})")

# (d) Explained variance bar + cumulative line plot
# Fit a full PCA to show all components for the plot
pipe_full = Pipeline([("scaler", StandardScaler()), ("pca", PCA(n_components=3))])
pipe_full.fit(X)
explained_all = pipe_full.named_steps["pca"].explained_variance_ratio_
cumulative_all = np.cumsum(explained_all)
components = np.arange(1, len(explained_all) + 1)

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(components, explained_all, alpha=0.7, color="steelblue", label="Individual Variance")
ax.plot(components, cumulative_all, "ro-", label="Cumulative Variance")
ax.axhline(y=0.65, color="green", linestyle="--", linewidth=1.5, label="65% Threshold")
ax.set_xlabel("Principal Component")
ax.set_ylabel("Explained Variance Ratio")
ax.set_title("Q2(d): Explained Variance by Principal Component")
ax.set_xticks(components)
ax.set_xticklabels([f"PC{i}" for i in components])
ax.legend()
plt.tight_layout()
plt.show()

# ============================================================
# QUESTION 3: Multi-Classifier Training and Comparison (25 marks)
# ============================================================
print("\n" + "=" * 60)
print("QUESTION 3: Multi-Classifier Training and Comparison")
print("=" * 60)

# Split PCA data into train/test (70/30, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.3, random_state=42
)
print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Testing set size:  {X_test.shape[0]}")

# (a) KNN: test K=1 to 15
print("\n--- (a) K-Nearest Neighbors ---")
k_range = range(1, 16)
knn_accuracies = []
for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    acc = accuracy_score(y_test, knn.predict(X_test))
    knn_accuracies.append(acc)
    print(f"  K={k:2d}: Accuracy = {acc:.4f}")

best_k = list(k_range)[np.argmax(knn_accuracies)]
best_knn_acc = max(knn_accuracies)
print(f"\nBest K = {best_k}, Accuracy = {best_knn_acc:.4f}")

plt.figure(figsize=(8, 5))
plt.plot(list(k_range), knn_accuracies, "bo-")
plt.xlabel("K (Number of Neighbors)")
plt.ylabel("Test Accuracy")
plt.title("Q3(a): KNN - Accuracy vs K")
plt.xticks(list(k_range))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# (b) Decision Tree: test depth=1 to 10
print("\n--- (b) Decision Tree ---")
depth_range = range(1, 11)
dt_accuracies = []
for d in depth_range:
    dt = DecisionTreeClassifier(max_depth=d, random_state=42)
    dt.fit(X_train, y_train)
    acc = accuracy_score(y_test, dt.predict(X_test))
    dt_accuracies.append(acc)
    print(f"  Depth={d:2d}: Accuracy = {acc:.4f}")

best_depth = list(depth_range)[np.argmax(dt_accuracies)]
best_dt_acc = max(dt_accuracies)
print(f"\nBest Depth = {best_depth}, Accuracy = {best_dt_acc:.4f}")

plt.figure(figsize=(8, 5))
plt.plot(list(depth_range), dt_accuracies, "ro-")
plt.xlabel("Max Depth")
plt.ylabel("Test Accuracy")
plt.title("Q3(b): Decision Tree - Accuracy vs Max Depth")
plt.xticks(list(depth_range))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# (c) SVM with RBF kernel
print("\n--- (c) Support Vector Machine (RBF) ---")
svm_model = SVC(kernel="rbf", random_state=42)
svm_model.fit(X_train, y_train)
svm_acc = accuracy_score(y_test, svm_model.predict(X_test))
print(f"SVM (RBF) Test Accuracy: {svm_acc:.4f}")

# (d) Logistic Regression
print("\n--- (d) Logistic Regression ---")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train, y_train)
lr_acc = accuracy_score(y_test, lr_model.predict(X_test))
print(f"Logistic Regression Test Accuracy: {lr_acc:.4f}")

# (e) Grouped bar chart comparing best accuracies
print("\n--- (e) Accuracy Comparison ---")
classifiers = ["KNN", "Decision Tree", "SVM (RBF)", "Logistic Reg."]
accuracies = [best_knn_acc, best_dt_acc, svm_acc, lr_acc]

plt.figure(figsize=(8, 5))
colors = ["steelblue", "coral", "seagreen", "mediumpurple"]
bars = plt.bar(classifiers, accuracies, color=colors, edgecolor="black")
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
             f"{acc:.4f}", ha="center", va="bottom", fontsize=11)
plt.ylabel("Test Accuracy")
plt.title("Q3(e): Classifier Accuracy Comparison (Best Models)")
plt.ylim(0, 1.1)
plt.tight_layout()
plt.show()

# ============================================================
# QUESTION 4: Hyperparameter Tuning with GridSearchCV (25 marks)
# ============================================================
print("\n" + "=" * 60)
print("QUESTION 4: Hyperparameter Tuning with GridSearchCV")
print("=" * 60)

# (a) KNN GridSearchCV
print("\n--- (a) KNN GridSearchCV ---")
knn_param_grid = {
    "n_neighbors": [1, 3, 5, 7, 9, 11],
    "weights": ["uniform", "distance"]
}
knn_grid = GridSearchCV(
    KNeighborsClassifier(),
    knn_param_grid,
    cv=5,
    scoring="accuracy",
    return_train_score=True
)
knn_grid.fit(X_train, y_train)

print(f"Best Parameters: {knn_grid.best_params_}")
print(f"Best CV Score:   {knn_grid.best_score_:.4f}")

knn_results = pd.DataFrame(knn_grid.cv_results_)
print("\nKNN GridSearchCV Results:")
print(knn_results[["param_n_neighbors", "param_weights", "mean_test_score", "rank_test_score"]]
      .sort_values("rank_test_score").to_string(index=False))

# (b) Decision Tree GridSearchCV
print("\n--- (b) Decision Tree GridSearchCV ---")
dt_param_grid = {
    "max_depth": [1, 3, 5, 7, 9],
    "criterion": ["gini", "entropy"]
}
dt_grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    dt_param_grid,
    cv=5,
    scoring="accuracy",
    return_train_score=True
)
dt_grid.fit(X_train, y_train)

print(f"Best Parameters: {dt_grid.best_params_}")
print(f"Best CV Score:   {dt_grid.best_score_:.4f}")

dt_results = pd.DataFrame(dt_grid.cv_results_)
print("\nDecision Tree GridSearchCV Results:")
print(dt_results[["param_max_depth", "param_criterion", "mean_test_score", "rank_test_score"]]
      .sort_values("rank_test_score").to_string(index=False))

# ============================================================
# QUESTION 5: Summary and Visualization (15 marks)
# ============================================================
print("\n" + "=" * 60)
print("QUESTION 5: Summary and Visualization")
print("=" * 60)

# (a) Summary table with all metrics
# Use best models from GridSearchCV for KNN and Decision Tree
best_knn_model = knn_grid.best_estimator_
best_dt_model = dt_grid.best_estimator_

# Dictionary of final models
models = {
    "KNN (GridSearch)": best_knn_model,
    "Decision Tree (GridSearch)": best_dt_model,
    "SVM (RBF)": svm_model,
    "Logistic Regression": lr_model
}

results = []
for name, model in models.items():
    y_pred = model.predict(X_test)
    results.append({
        "Classifier": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, average="binary"), 4),
        "Recall": round(recall_score(y_test, y_pred, average="binary"), 4),
        "F1-Score": round(f1_score(y_test, y_pred, average="binary"), 4)
    })

summary_df = pd.DataFrame(results)
summary_df = summary_df.sort_values("Accuracy", ascending=False).reset_index(drop=True)
summary_df.index += 1  # Rank starting from 1
summary_df.index.name = "Rank"
print("\n(a) Summary Table (ranked by accuracy):")
print(summary_df.to_string())

# (b) Decision boundaries for top 2 classifiers
top_2_names = summary_df["Classifier"].iloc[:2].tolist()
top_2_models_list = [(name, models[name]) for name in top_2_names]

# Use first 2 principal components for decision boundary visualization
X_train_2d = X_train[:, :2]
X_test_2d = X_test[:, :2]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for idx, (name, model) in enumerate(top_2_models_list):
    # Clone and retrain on 2D data for visualization
    model_2d = clone(model)
    model_2d.fit(X_train_2d, y_train)

    ax = axes[idx]

    # Create mesh grid for decision boundary
    x_min, x_max = X_test_2d[:, 0].min() - 1, X_test_2d[:, 0].max() + 1
    y_min, y_max = X_test_2d[:, 1].min() - 1, X_test_2d[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.05),
                         np.arange(y_min, y_max, 0.05))

    # CRITICAL: Use np.c_[...] NOT np.c_(...)
    Z = model_2d.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    ax.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
    ax.scatter(X_test_2d[y_test == 0, 0], X_test_2d[y_test == 0, 1],
               c="blue", label="Class 0", edgecolors="k", s=30, alpha=0.7)
    ax.scatter(X_test_2d[y_test == 1, 0], X_test_2d[y_test == 1, 1],
               c="red", label="Class 1", edgecolors="k", s=30, alpha=0.7)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"Decision Boundary: {name}")
    ax.legend()

plt.suptitle("Q5(b): Decision Boundaries - Top 2 Classifiers", fontsize=14)
plt.tight_layout()
plt.show()

# (c) Conclusion
print("\n(c) Conclusion:")
print(f"  - Best classifier: {summary_df.iloc[0]['Classifier']} "
      f"with accuracy {summary_df.iloc[0]['Accuracy']:.4f}")
print(f"  - PCA reduced dimensionality from {X.shape[1]} features to "
      f"{X_pca.shape[1]} principal component(s), effectively removing the "
      f"constant Feature 3 which had zero variance.")
print(f"  - Hyperparameter tuning via GridSearchCV identified optimal parameters:")
print(f"    KNN best params: {knn_grid.best_params_}")
print(f"    Decision Tree best params: {dt_grid.best_params_}")
print(f"  - The tuned models may show improved generalization compared to defaults.")
print(f"  - The dataset's balanced nature ensures fair comparison across all metrics.")

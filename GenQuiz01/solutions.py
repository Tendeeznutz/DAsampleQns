"""
CSC3105 Data Analytics — GenQuiz01 Solutions
PCA Fundamentals + KNN + Decision Tree
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# ============================================================
# Question 1: Data Loading and Exploration
# ============================================================

df = pd.read_csv(r"C:\Users\urnot\CSC3105\SampleQuiz\sampletestdata1.csv")

# A. Display first 10 rows
print("=== First 10 Rows ===")
print(df.head(10))

# B. Shape, dtypes, descriptive stats
print(f"\nShape: {df.shape}")
print(f"\nData Types:\n{df.dtypes}")
print(f"\nDescriptive Statistics:\n{df.describe()}")

# C. Missing values
print(f"\nMissing Values:\n{df.isnull().sum()}")

# D. Class distribution
print(f"\nClass Distribution:\n{df['Class Label'].value_counts()}")

# ============================================================
# Question 2: Data Visualization
# ============================================================

X = df.iloc[:, :-1].values  # Features
y = df.iloc[:, -1].values   # Labels

# A. Scatter plot Feature 1 vs Feature 2
plt.figure(figsize=(8, 6))
scatter = plt.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr', alpha=0.6, edgecolors='k', s=30)
plt.colorbar(scatter, label='Class Label')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title('Scatter Plot: Feature 1 vs Feature 2 (Colored by Class)')
plt.tight_layout()
plt.show()

# B. Histograms per feature
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
feature_names = ['Feature 1', 'Feature 2', 'Feature 3']
for i, ax in enumerate(axes):
    ax.hist(X[y == 0, i], bins=20, alpha=0.6, label='Class 0', color='blue')
    ax.hist(X[y == 1, i], bins=20, alpha=0.6, label='Class 1', color='red')
    ax.set_xlabel(feature_names[i])
    ax.set_ylabel('Frequency')
    ax.set_title(f'Histogram of {feature_names[i]}')
    ax.legend()
plt.tight_layout()
plt.show()

# C. Comment
print("Comment: Feature 1 and Feature 2 show overlapping distributions between classes.")
print("Feature 3 is constant (value=2) for all samples — provides no discriminative power.")
print("Classes are partially separable using Feature 1 and Feature 2 together.")

# ============================================================
# Question 3: PCA — Eigen Decomposition
# ============================================================

# A. Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# B. Covariance matrix
cov_matrix = np.cov(X_scaled.T)
print("\n=== Covariance Matrix ===")
print(cov_matrix)

# C. Eigen decomposition
eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

# Sort by descending eigenvalue
sorted_idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[sorted_idx]
eigenvectors = eigenvectors[:, sorted_idx]

print(f"\nEigenvalues: {eigenvalues}")
print(f"Eigenvectors:\n{eigenvectors}")

# D. Variance ratio plot
variance_ratio = eigenvalues / np.sum(eigenvalues)
cumulative_variance = np.cumsum(variance_ratio)

print(f"\nExplained Variance Ratio: {variance_ratio}")
print(f"Cumulative Variance: {cumulative_variance}")

fig, ax1 = plt.subplots(figsize=(8, 5))
x_pos = np.arange(1, len(variance_ratio) + 1)
ax1.bar(x_pos, variance_ratio, alpha=0.7, color='steelblue', label='Individual Variance')
ax1.plot(x_pos, cumulative_variance, 'ro-', label='Cumulative Variance')
ax1.axhline(y=0.65, color='green', linestyle='--', label='65% Threshold')
ax1.set_xlabel('Principal Component')
ax1.set_ylabel('Variance Ratio')
ax1.set_title('PCA — Explained Variance Ratio')
ax1.set_xticks(x_pos)
ax1.legend()
plt.tight_layout()
plt.show()

# E. Determine number of PCs (>=65%)
n_components = np.argmax(cumulative_variance >= 0.65) + 1
print(f"\nNumber of PCs to retain (≥65% variance): {n_components}")
print(f"Variance explained by {n_components} PC(s): {cumulative_variance[n_components-1]*100:.2f}%")

# F. Transform data
W = eigenvectors[:, :n_components]
X_pca = X_scaled @ W

print(f"Original shape: {X_scaled.shape}")
print(f"Reduced shape: {X_pca.shape}")

# G. Plot PCA-reduced vs original
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# PCA-reduced data in eigenspace
if n_components >= 2:
    axes[0].scatter(X_pca[y == 0, 0], X_pca[y == 0, 1], c='blue', alpha=0.5, label='Class 0', s=20)
    axes[0].scatter(X_pca[y == 1, 0], X_pca[y == 1, 1], c='red', alpha=0.5, label='Class 1', s=20)
    axes[0].set_xlabel('PC1')
    axes[0].set_ylabel('PC2')
else:
    axes[0].scatter(X_pca[y == 0, 0], np.zeros(np.sum(y == 0)), c='blue', alpha=0.5, label='Class 0', s=20)
    axes[0].scatter(X_pca[y == 1, 0], np.zeros(np.sum(y == 1)), c='red', alpha=0.5, label='Class 1', s=20)
    axes[0].set_xlabel('PC1')
    axes[0].set_ylabel('')
axes[0].set_title('PCA-Reduced Data (Eigenspace)')
axes[0].legend()

# Original data (same number of features as PCs chosen)
axes[1].scatter(X[y == 0, 0], X[y == 0, 1], c='blue', alpha=0.5, label='Class 0', s=20)
axes[1].scatter(X[y == 1, 0], X[y == 1, 1], c='red', alpha=0.5, label='Class 1', s=20)
axes[1].set_xlabel('Feature 1')
axes[1].set_ylabel('Feature 2')
axes[1].set_title('Original Data (Feature 1 vs Feature 2)')
axes[1].legend()

plt.tight_layout()
plt.show()

# ============================================================
# Question 4: KNN Classifier
# ============================================================

# A. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.3, random_state=42
)

# B-C. Train KNN for K=1 to 20
k_range = range(1, 21)
train_acc_knn = []
test_acc_knn = []

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    train_acc_knn.append(accuracy_score(y_train, knn.predict(X_train)))
    test_acc_knn.append(accuracy_score(y_test, knn.predict(X_test)))

# D. Plot K vs Accuracy
plt.figure(figsize=(10, 5))
plt.plot(k_range, train_acc_knn, 'bo-', label='Training Accuracy')
plt.plot(k_range, test_acc_knn, 'ro-', label='Testing Accuracy')
plt.xlabel('Number of Neighbors (K)')
plt.ylabel('Accuracy')
plt.title('KNN: K vs Accuracy')
plt.xticks(list(k_range))
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# E. Best K
best_k = k_range[np.argmax(test_acc_knn)]
print(f"\nBest K: {best_k}")
print(f"Best KNN Test Accuracy: {max(test_acc_knn)*100:.2f}%")

# F. Decision boundary for best KNN
knn_best = KNeighborsClassifier(n_neighbors=best_k)
knn_best.fit(X_train, y_train)

# Create mesh grid
x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
if n_components >= 2:
    y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
else:
    y_min, y_max = -2, 2
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                     np.linspace(y_min, y_max, 200))

if n_components >= 2:
    Z = knn_best.predict(np.c_[xx.ravel(), yy.ravel()])
else:
    Z = knn_best.predict(xx.ravel().reshape(-1, 1))
Z = Z.reshape(xx.shape)

plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, Z, alpha=0.4, cmap='bwr')
plt.scatter(X_test[:, 0], X_test[:, 1] if n_components >= 2 else np.zeros(len(X_test)),
            c=y_test, cmap='bwr', edgecolors='k', s=40)
plt.xlabel('PC1')
plt.ylabel('PC2' if n_components >= 2 else '')
plt.title(f'KNN Decision Boundary (K={best_k})')
plt.tight_layout()
plt.show()

# ============================================================
# Question 5: Decision Tree Classifier + Comparison
# ============================================================

# A-B. Train Decision Tree for max_depth=1 to 15
depth_range = range(1, 16)
train_acc_dt = []
test_acc_dt = []

for depth in depth_range:
    dt = DecisionTreeClassifier(max_depth=depth, random_state=42)
    dt.fit(X_train, y_train)
    train_acc_dt.append(accuracy_score(y_train, dt.predict(X_train)))
    test_acc_dt.append(accuracy_score(y_test, dt.predict(X_test)))

# C. Plot max_depth vs Accuracy
plt.figure(figsize=(10, 5))
plt.plot(depth_range, train_acc_dt, 'bo-', label='Training Accuracy')
plt.plot(depth_range, test_acc_dt, 'ro-', label='Testing Accuracy')
plt.xlabel('Max Depth')
plt.ylabel('Accuracy')
plt.title('Decision Tree: Max Depth vs Accuracy')
plt.xticks(list(depth_range))
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# D. Best depth
best_depth = list(depth_range)[np.argmax(test_acc_dt)]
print(f"\nBest Max Depth: {best_depth}")
print(f"Best DT Test Accuracy: {max(test_acc_dt)*100:.2f}%")

# E. Decision boundary for best Decision Tree
dt_best = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
dt_best.fit(X_train, y_train)

if n_components >= 2:
    Z_dt = dt_best.predict(np.c_[xx.ravel(), yy.ravel()])
else:
    Z_dt = dt_best.predict(xx.ravel().reshape(-1, 1))
Z_dt = Z_dt.reshape(xx.shape)

plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, Z_dt, alpha=0.4, cmap='bwr')
plt.scatter(X_test[:, 0], X_test[:, 1] if n_components >= 2 else np.zeros(len(X_test)),
            c=y_test, cmap='bwr', edgecolors='k', s=40)
plt.xlabel('PC1')
plt.ylabel('PC2' if n_components >= 2 else '')
plt.title(f'Decision Tree Decision Boundary (Max Depth={best_depth})')
plt.tight_layout()
plt.show()

# F. Conclusion
print("\n=== CONCLUSION ===")
print(f"KNN (K={best_k}): Test Accuracy = {max(test_acc_knn)*100:.2f}%")
print(f"Decision Tree (depth={best_depth}): Test Accuracy = {max(test_acc_dt)*100:.2f}%")
if max(test_acc_knn) > max(test_acc_dt):
    print("KNN outperforms Decision Tree on this dataset.")
elif max(test_acc_knn) < max(test_acc_dt):
    print("Decision Tree outperforms KNN on this dataset.")
else:
    print("Both classifiers achieve similar accuracy.")
print("KNN produces smoother boundaries; Decision Tree produces axis-aligned rectangular boundaries.")

"""
CSC3105 Data Analytics — GenQuiz03 Solutions
Theme: PCA + Logistic Regression + Naive Bayes
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, accuracy_score, roc_curve, auc

# ============================================================
# Question 1: Data Exploration
# ============================================================

# (a) Load dataset
df = pd.read_csv(r"C:\Users\urnot\CSC3105\SampleQuiz\sampletestdata1.csv")
print("First 5 rows:")
print(df.head())
print(f"\nShape: {df.shape}")
print(f"\nClass distribution:\n{df['Class Label'].value_counts()}")

# (b) Box plots per feature grouped by class
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
features = ['Feature 1', 'Feature 2', 'Feature 3']

for i, feat in enumerate(features):
    df.boxplot(column=feat, by='Class Label', ax=axes[i])
    axes[i].set_title(f'{feat} by Class Label')
    axes[i].set_xlabel('Class Label')
    axes[i].set_ylabel(feat)

plt.suptitle('Box Plots of Features Grouped by Class Label', fontsize=14)
plt.tight_layout()
plt.savefig('q1_boxplots.png', dpi=150, bbox_inches='tight')
plt.show()

# (c) Discussion:
# - Feature 2 shows clear separation between classes (different medians/ranges).
# - Feature 1 may also show some separation.
# - Feature 3 is constant (value=2) and has zero variance, so it has no discriminative power.

# ============================================================
# Question 2: Standardization and PCA
# ============================================================

# (a) Standardize features
X = df[features].values
y = df['Class Label'].values

print("\n--- Before Standardization ---")
print(f"Mean: {X.mean(axis=0)}")
print(f"Std:  {X.std(axis=0)}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n--- After Standardization ---")
print(f"Mean: {np.round(X_scaled.mean(axis=0), 4)}")
print(f"Std:  {np.round(X_scaled.std(axis=0), 4)}")

# (b) PCA on original vs standardized data
pca_orig = PCA()
pca_orig.fit(X)
print("\n--- PCA on Original (Unstandardized) Data ---")
print(f"Eigenvalues (explained variance): {pca_orig.explained_variance_}")
print(f"Explained variance ratio: {pca_orig.explained_variance_ratio_}")

pca_scaled = PCA()
pca_scaled.fit(X_scaled)
print("\n--- PCA on Standardized Data ---")
print(f"Eigenvalues (explained variance): {pca_scaled.explained_variance_}")
print(f"Explained variance ratio: {pca_scaled.explained_variance_ratio_}")

print("\nComparison: Without standardization, features with larger scales (Feature 2)")
print("dominate the principal components. Feature 3 (constant) contributes zero variance.")
print("Standardization ensures each feature contributes equally based on its relative variance.")

# (c) Select components for >= 75% variance
cumulative_var = np.cumsum(pca_scaled.explained_variance_ratio_)
print(f"\nCumulative explained variance ratio: {cumulative_var}")

n_components = np.argmax(cumulative_var >= 0.75) + 1
print(f"Number of components for >= 75% variance: {n_components}")

pca_final = PCA(n_components=n_components)
X_pca = pca_final.fit_transform(X_scaled)
print(f"Reduced dataset shape: {X_pca.shape}")

# ============================================================
# Question 3: Logistic Regression on PCA Data
# ============================================================

# (a) Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.3, random_state=42
)
print(f"\nTraining set: {X_train.shape}, Test set: {X_test.shape}")

# (b) Test different C values
C_values = [0.001, 0.01, 0.1, 1, 10, 100]
accuracies = []

for C in C_values:
    lr = LogisticRegression(C=C, random_state=42, max_iter=1000)
    lr.fit(X_train, y_train)
    acc = accuracy_score(y_test, lr.predict(X_test))
    accuracies.append(acc)
    print(f"C = {C:>6} -> Test Accuracy: {acc:.4f}")

plt.figure(figsize=(8, 5))
plt.plot(C_values, accuracies, 'bo-', linewidth=2, markersize=8)
plt.xscale('log')
plt.xlabel('C (Regularization Parameter)', fontsize=12)
plt.ylabel('Test Accuracy', fontsize=12)
plt.title('Logistic Regression: C vs Test Accuracy', fontsize=14)
plt.grid(True, alpha=0.3)
plt.savefig('q3_c_vs_accuracy.png', dpi=150, bbox_inches='tight')
plt.show()

# (c) Best C and decision boundary
best_idx = np.argmax(accuracies)
best_C = C_values[best_idx]
print(f"\nBest C: {best_C} with accuracy: {accuracies[best_idx]:.4f}")

best_lr = LogisticRegression(C=best_C, random_state=42, max_iter=1000)
best_lr.fit(X_train, y_train)
y_pred_lr = best_lr.predict(X_test)
print("\nLogistic Regression Classification Report:")
print(classification_report(y_test, y_pred_lr))


def plot_decision_boundary(model, X, y, title, filename):
    """Plot decision boundary for 2D data, or first 2 components if available."""
    if X.shape[1] >= 2:
        x_data = X[:, :2]
    else:
        # If only 1 component, create a dummy second axis
        x_data = np.c_[X[:, 0], np.zeros(X.shape[0])]

    x_min, x_max = x_data[:, 0].min() - 0.5, x_data[:, 0].max() + 0.5
    y_min, y_max = x_data[:, 1].min() - 0.5, x_data[:, 1].max() + 0.5

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300)
    )

    if X.shape[1] >= 2:
        grid_input = np.c_[xx.ravel(), yy.ravel()]
    else:
        grid_input = xx.ravel().reshape(-1, 1)

    Z = model.predict(grid_input)
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
    plt.scatter(x_data[y == 0, 0], x_data[y == 0, 1],
                c='blue', label='Class 0', edgecolors='k', alpha=0.6)
    plt.scatter(x_data[y == 1, 0], x_data[y == 1, 1],
                c='red', label='Class 1', edgecolors='k', alpha=0.6)
    plt.xlabel('PC1', fontsize=12)
    plt.ylabel('PC2', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.show()


plot_decision_boundary(best_lr, X_test, y_test,
                       f'Logistic Regression Decision Boundary (C={best_C})',
                       'q3_lr_decision_boundary.png')

# ============================================================
# Question 4: Gaussian Naive Bayes
# ============================================================

# (a) Train and evaluate GNB
gnb = GaussianNB()
gnb.fit(X_train, y_train)
y_pred_gnb = gnb.predict(X_test)
gnb_acc = accuracy_score(y_test, y_pred_gnb)

print(f"\nGaussian Naive Bayes Test Accuracy: {gnb_acc:.4f}")
print("\nGaussian Naive Bayes Classification Report:")
print(classification_report(y_test, y_pred_gnb))

# (b) Decision boundary
plot_decision_boundary(gnb, X_test, y_test,
                       'Gaussian Naive Bayes Decision Boundary',
                       'q4_gnb_decision_boundary.png')

# (c) Comparison discussion
print("\n--- Comparison ---")
print(f"Logistic Regression (C={best_C}) Accuracy: {accuracies[best_idx]:.4f}")
print(f"Gaussian Naive Bayes Accuracy: {gnb_acc:.4f}")
print("LR produces a linear decision boundary.")
print("GNB produces a quadratic (curved) boundary based on Gaussian class-conditional densities.")
print("Differences arise because LR is discriminative (models P(y|X) directly),")
print("while GNB is generative (models P(X|y) assuming feature independence).")

# ============================================================
# Question 5: ROC Curve Comparison
# ============================================================

# (a) Predicted probabilities
y_prob_lr = best_lr.predict_proba(X_test)[:, 1]
y_prob_gnb = gnb.predict_proba(X_test)[:, 1]

fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
fpr_gnb, tpr_gnb, _ = roc_curve(y_test, y_prob_gnb)

auc_lr = auc(fpr_lr, tpr_lr)
auc_gnb = auc(fpr_gnb, tpr_gnb)

print(f"\nLogistic Regression AUC: {auc_lr:.4f}")
print(f"Gaussian Naive Bayes AUC: {auc_gnb:.4f}")

# (b) Plot both ROC curves on same figure
plt.figure(figsize=(8, 6))
plt.plot(fpr_lr, tpr_lr, 'b-', linewidth=2,
         label=f'Logistic Regression (AUC = {auc_lr:.4f})')
plt.plot(fpr_gnb, tpr_gnb, 'r-', linewidth=2,
         label=f'Gaussian Naive Bayes (AUC = {auc_gnb:.4f})')
plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curve Comparison: Logistic Regression vs Gaussian Naive Bayes', fontsize=14)
plt.legend(loc='lower right', fontsize=11)
plt.grid(True, alpha=0.3)
plt.savefig('q5_roc_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

# (c) Conclusion
print("\n--- Conclusion ---")
if auc_lr > auc_gnb:
    print(f"Logistic Regression (AUC={auc_lr:.4f}) outperforms "
          f"Gaussian Naive Bayes (AUC={auc_gnb:.4f}).")
    print("The LR ROC curve is closer to the top-left corner, indicating better")
    print("discrimination between classes at various thresholds.")
elif auc_gnb > auc_lr:
    print(f"Gaussian Naive Bayes (AUC={auc_gnb:.4f}) outperforms "
          f"Logistic Regression (AUC={auc_lr:.4f}).")
    print("The GNB ROC curve is closer to the top-left corner, indicating better")
    print("discrimination between classes at various thresholds.")
else:
    print(f"Both classifiers have equal AUC ({auc_lr:.4f}).")
    print("Performance is comparable across all classification thresholds.")

print("\nPractical considerations:")
print("- LR is preferred when interpretability of coefficients is important.")
print("- GNB is faster to train and works well when feature independence holds.")
print("- Both models benefit from standardization and dimensionality reduction via PCA.")

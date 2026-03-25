# CSC3105 Data Analytics — Practice Quiz Bank

**50 Questions across 10 Quizzes** | Based on `sampletestdata1.csv`

Each quiz contains 5 questions (100 marks, 2 hours) with complete Python solutions.

---

| Quiz | Theme | Classifiers | Key Concepts |
|------|-------|-------------|--------------|
| [GenQuiz01](GenQuiz01/) | PCA Fundamentals | KNN + Decision Tree | Eigen decomposition, K vs accuracy, depth vs accuracy, decision boundaries |
| [GenQuiz02](GenQuiz02/) | PCA + Advanced ML | SVM (Linear) + Random Forest | Correlation heatmap, C tuning, n_estimators tuning, confusion matrices |
| [GenQuiz03](GenQuiz03/) | Scaling + PCA | Logistic Regression + Naive Bayes | Box plots, 75% variance threshold, ROC curves, AUC comparison |
| [GenQuiz04](GenQuiz04/) | Feature Analysis | KNN (Euclidean vs Manhattan) + Gradient Boosting | Pairplot, 80% variance, distance metrics, learning rate tuning |
| [GenQuiz05](GenQuiz05/) | Scaling Impact | SVM (RBF) + SVM (Polynomial) | Scaled vs unscaled PCA, gamma tuning, degree tuning, kernel comparison |
| [GenQuiz06](GenQuiz06/) | Correlation + Ensemble | Decision Tree (Gini vs Entropy) + AdaBoost | PCA biplot, criterion comparison, feature importance |
| [GenQuiz07](GenQuiz07/) | Normalization + Neural Nets | KNN (Cross-validated) + MLP | MinMaxScaler, CV with error bars, hidden layer tuning, learning curves |
| [GenQuiz08](GenQuiz08/) | Preprocessing + Evaluation | Random Forest (tuned) | IQR outlier detection, PCA loadings, confusion matrix heatmap, k-fold CV |
| [GenQuiz09](GenQuiz09/) | PCA Reconstruction | KNN (Weighted) + Logistic Reg (L1/L2) | Reconstruction error, uniform vs distance voting, regularization comparison |
| [GenQuiz10](GenQuiz10/) | Full Pipeline | KNN + DT + SVM + LR (4-way) | sklearn Pipeline, GridSearchCV, multi-classifier showdown |

---

## Topic Coverage Across All 50 Questions

### PCA & Dimensionality Reduction (10 questions)
- Eigen decomposition, variance ratio, scree plots
- Variance thresholds: 65%, 70%, 75%, 80%, 90%
- PCA biplots, loadings analysis, reconstruction error
- Scaled vs unscaled PCA comparison

### Classification Algorithms (15 questions)
- KNN: K tuning, distance metrics, weighted voting, cross-validation
- Decision Tree: depth tuning, Gini vs Entropy
- SVM: linear/RBF/polynomial kernels, C/gamma/degree tuning
- Random Forest: n_estimators/max_depth tuning
- Logistic Regression: L1/L2 regularization, C tuning
- Naive Bayes: Gaussian NB
- Gradient Boosting: learning rate tuning
- MLP Neural Network: architecture tuning
- AdaBoost: n_estimators tuning

### Data Preprocessing (10 questions)
- StandardScaler, MinMaxScaler
- Missing value checks, outlier detection (IQR)
- Correlation analysis, feature importance

### Model Evaluation (10 questions)
- Accuracy plots, decision boundaries
- Confusion matrices, classification reports
- ROC curves, AUC
- Cross-validation (k-fold, stratified)
- Learning curves
- GridSearchCV

### Data Visualization (5 questions)
- Scatter plots, histograms, box plots
- Pairplots, heatmaps, bar charts

---

## How to Use

1. Open the `questions.md` file in any quiz folder for the question paper
2. Attempt the questions in a Jupyter notebook using `sampletestdata1.csv`
3. Check your work against `solutions.py`

**Dataset location:** `C:\Users\urnot\CSC3105\SampleQuiz\sampletestdata1.csv`

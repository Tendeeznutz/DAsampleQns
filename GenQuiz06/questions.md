# CSC3105 Data Analytics - GenQuiz06

**Total Marks: 100 | Duration: 2 Hours**

**Dataset:** `sampletestdata1.csv` — 999 rows, 4 columns (Feature 1, Feature 2, Feature 3, Class Label). Binary classification with balanced classes. Feature 3 is a constant column (value = 2).

Use `random_state=42` wherever applicable. Use a 70/30 train-test split.

---

## Question 1 — Correlation Heatmap (15 marks)

Using the three feature columns (Feature 1, Feature 2, Feature 3), compute the Pearson correlation matrix and visualize it as a heatmap with annotated correlation coefficients.

**(a)** Compute the correlation matrix for Feature 1, Feature 2, and Feature 3. Display it as a heatmap using `seaborn.heatmap` with annotations (`annot=True`), a suitable colormap (e.g., `coolwarm`), and values formatted to 2 decimal places. **(10 marks)**

**(b)** From the heatmap, identify:
- Which pair of features is the **most correlated**?
- Which pair of features is the **least correlated**?
- What happens to the correlation values involving Feature 3 (the constant column)? Explain why. **(5 marks)**

---

## Question 2 — PCA Biplot (20 marks)

Perform Principal Component Analysis (PCA) on the dataset after standardization and produce a biplot.

**(a)** Standardize the three features using `StandardScaler`. Then apply PCA with `n_components=2`. Report the explained variance ratio for each principal component and verify that the total explained variance is at least 65%. **(5 marks)**

**(b)** Create a **biplot** that:
- Plots all data points in the PC1 vs PC2 space, colored by their Class Label.
- Overlays eigenvector arrows (feature loadings) showing each original feature's contribution to the principal components.
- Labels each arrow with the corresponding feature name.

Use an appropriate scale factor so the arrows are clearly visible. **(15 marks)**

---

## Question 3 — Decision Tree: Gini vs Entropy (20 marks)

Train Decision Tree classifiers and compare the Gini and Entropy split criteria across different tree depths.

**(a)** For `max_depth` values from 1 to 10, train a `DecisionTreeClassifier` using `criterion='gini'` and another using `criterion='entropy'`. Record the **test accuracy** for each depth and criterion. Use a 70/30 train-test split with `random_state=42`. **(10 marks)**

**(b)** Plot both accuracy curves on the **same graph** (x-axis: max_depth, y-axis: test accuracy) with a legend distinguishing Gini from Entropy. **(5 marks)**

**(c)** From the plot, discuss:
- At which depth(s) do Gini and Entropy produce similar or different accuracies?
- What is the optimal `max_depth` for each criterion?
- Is there a noticeable difference between the two criteria for this dataset? **(5 marks)**

---

## Question 4 — AdaBoost Classifier (25 marks)

Use `AdaBoostClassifier` (with a default `DecisionTreeClassifier` base estimator) to classify the dataset.

**(a)** Train AdaBoost classifiers with `n_estimators` set to each of: **10, 25, 50, 75, 100, 150, 200**. Record the test accuracy for each. Use `random_state=42` and a 70/30 train-test split. **(8 marks)**

**(b)** Plot a line graph of `n_estimators` vs test accuracy. Identify the best `n_estimators` value. **(7 marks)**

**(c)** Using the best `n_estimators` from part (b), plot the **decision boundary** of the AdaBoost classifier using Feature 1 and Feature 2. Overlay the test data points colored by their true class labels. Use a mesh grid with `np.c_[...]` syntax for generating prediction inputs. **(10 marks)**

---

## Question 5 — Feature Importance Comparison (20 marks)

Compare feature importances derived from a Decision Tree and an AdaBoost classifier.

**(a)** Train a `DecisionTreeClassifier` (use the best `max_depth` from Q3) and an `AdaBoostClassifier` (use the best `n_estimators` from Q4) on the training data. Extract feature importances from both models. **(5 marks)**

**(b)** Create a **side-by-side bar chart** (two subplots) showing the feature importances from each model. Label the x-axis with feature names and the y-axis with importance values. **(10 marks)**

**(c)** Compare the feature importances from both models:
- Which feature is the most important in each model?
- Does the constant feature (Feature 3) receive any importance? Why or why not?
- What conclusions can you draw about the dataset from these importances? **(5 marks)**

---

**END OF PAPER**

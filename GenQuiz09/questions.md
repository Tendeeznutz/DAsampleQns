# CSC3105 Data Analytics — GenQuiz09

**Total Marks: 100 | Duration: 2 Hours**

**Theme: PCA Reconstruction, KNN Weighted Voting, Logistic Regression Regularization**

**Dataset:** `sampletestdata1.csv` — 999 rows, 4 columns (Feature 1, Feature 2, Feature 3, Class Label). Feature 3 is a constant column (value = 2). Class Label is binary (balanced ~500/500).

---

## Question 1 — PCA Component Analysis (15 marks)

Load the dataset and standardize Features 1-3 using `StandardScaler`. Apply PCA with `n_components` set to 1, 2, and 3 separately.

For each setting:

(a) Print the shape of the transformed data. **(3 marks)**

(b) Print the explained variance ratio for each principal component. **(6 marks)**

(c) Print the cumulative explained variance. **(3 marks)**

(d) Briefly explain why one of the principal components captures zero (or near-zero) variance. What does this tell you about the original feature space? **(3 marks)**

---

## Question 2 — PCA Reconstruction Error (20 marks)

Using the standardized data from Question 1, perform PCA reconstruction for `n_components` = 1, 2, and 3.

(a) For each value of `n_components`, apply PCA `fit_transform` to obtain the reduced data, then use `inverse_transform` to reconstruct the data back to the original 3-dimensional standardized space. **(6 marks)**

(b) Compute the Mean Squared Error (MSE) between the original standardized data and the reconstructed data for each `n_components` value. Print all three MSE values. **(8 marks)**

(c) Plot a bar chart with `n_components` (1, 2, 3) on the x-axis and Reconstruction MSE on the y-axis. Title the chart appropriately and label axes. **(6 marks)**

---

## Question 3 — KNN Weighted vs Uniform Voting (20 marks)

Using Features 1 and 2 only (drop Feature 3), split the data into 70% train / 30% test with `random_state=42` and stratified on Class Label.

(a) For K = 1 to 15, train a KNN classifier with `weights='uniform'` and record the test accuracy for each K. **(5 marks)**

(b) Repeat (a) with `weights='distance'`. **(5 marks)**

(c) Plot both accuracy curves on the same graph (K on x-axis, accuracy on y-axis) with a legend distinguishing uniform vs distance weighting. Title and label appropriately. **(5 marks)**

(d) State the best K and accuracy for each weighting scheme. Comment on which approach performs better and why distance weighting might help (or not) for this dataset. **(5 marks)**

---

## Question 4 — Logistic Regression: L1 vs L2 Regularization (25 marks)

Using Features 1 and 2 only, with the same 70/30 train-test split from Question 3.

(a) For regularization strengths C in {0.01, 0.1, 1, 10, 100}, train a Logistic Regression with `penalty='l1'` and `solver='saga'` (`max_iter=5000`, `random_state=42`). Record the test accuracy for each C. **(5 marks)**

(b) Repeat (a) with `penalty='l2'` (you may use `solver='saga'` or `solver='lbfgs'`). Record the test accuracy for each C. **(5 marks)**

(c) Plot C vs accuracy for both L1 and L2 on the same graph (use a log scale on the x-axis). Include a legend, title, and axis labels. **(5 marks)**

(d) For the best C value of L1 and the best C value of L2, plot the decision boundary of each model on the test data (two separate plots or side-by-side subplots). **(7 marks)**

(e) Print the coefficients for the best L1 and best L2 models. Comment on any differences in coefficient magnitudes and what this implies about feature selection behavior of L1 vs L2. **(3 marks)**

---

## Question 5 — Stratified Cross-Validation Comparison (20 marks)

Compare the best KNN model (best K and best weighting from Q3) against the best Logistic Regression model (best penalty and best C from Q4) using Stratified 5-Fold Cross-Validation on the full dataset (Features 1 and 2 only).

(a) Use `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and `cross_val_score` to obtain fold accuracies for both models. Print all fold accuracies and the mean +/- std for each. **(8 marks)**

(b) Plot a box plot comparing the fold accuracies of the two models side by side. Title and label appropriately. **(6 marks)**

(c) Based on the cross-validation results, which model would you recommend for this dataset? Justify your answer considering accuracy, variance across folds, and model interpretability. **(6 marks)**

---

**End of Paper**

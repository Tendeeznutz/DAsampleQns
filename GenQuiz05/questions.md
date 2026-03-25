# CSC3105 Data Analytics — GenQuiz05

**Total Marks: 100 | Duration: 2 Hours**

**Dataset:** `sampletestdata1.csv`
- 999 rows, 4 columns: `Feature 1`, `Feature 2`, `Feature 3` (constant = 2), `Class Label` (binary: 0 or 1, balanced ~500/500)

Use `random_state=42` wherever applicable.

---

## Question 1 — Feature Scaling Analysis (15 marks)

Load the dataset and examine the effect of feature scaling using `StandardScaler`.

**(a)** Load the dataset. Display the descriptive statistics (`mean`, `std`, `min`, `max`) of `Feature 1`, `Feature 2`, and `Feature 3` **before** scaling. Comment on the differences in scale across features. **(5 marks)**

**(b)** Apply `StandardScaler` to all three features. Display the same descriptive statistics **after** scaling. Verify that the scaled features have approximately zero mean and unit variance. **(5 marks)**

**(c)** Create side-by-side histograms (or box plots) comparing the distributions of each feature before and after scaling. Briefly explain why scaling is important for algorithms like PCA and SVM. **(5 marks)**

---

## Question 2 — Principal Component Analysis (PCA) (20 marks)

Perform PCA on the **scaled** data to reduce dimensionality.

**(a)** Fit PCA with all 3 components on the scaled features. Report the eigenvalues and the explained variance ratio for each principal component. **(5 marks)**

**(b)** Determine the minimum number of principal components needed to retain at least **65%** of the total variance. Justify your choice. **(5 marks)**

**(c)** Transform the scaled data using the chosen number of principal components. Display the first 5 rows of the transformed data. **(5 marks)**

**(d)** Repeat PCA on the **unscaled** (raw) data with all 3 components. Compare the explained variance ratios with the scaled version. Discuss why scaling matters for PCA. **(5 marks)**

---

## Question 3 — SVM with RBF Kernel (20 marks)

Using the PCA-transformed data (from Q2), train SVM classifiers with an **RBF** kernel.

**(a)** Split the PCA-transformed data into 70% training and 30% test sets (`random_state=42`). Report the number of samples in each set. **(3 marks)**

**(b)** Train SVM models with `kernel='rbf'` for the following gamma values: `[0.001, 0.01, 0.1, 1, 10]`. For each gamma, report the training accuracy and test accuracy. **(7 marks)**

**(c)** Plot a line graph of **gamma vs accuracy** (both training and test accuracy on the same plot). Identify the best gamma value based on test accuracy. **(5 marks)**

**(d)** Using the best gamma value, plot the **decision boundary** on the test set (use the first two principal components as axes if applicable). **(5 marks)**

---

## Question 4 — SVM with Polynomial Kernel (25 marks)

Using the same PCA-transformed data and train/test split from Q3:

**(a)** Train SVM models with `kernel='poly'` for polynomial degrees `[1, 2, 3, 4, 5, 6]`. For each degree, report the training accuracy and test accuracy. **(8 marks)**

**(b)** Plot a line graph of **degree vs accuracy** (both training and test accuracy on the same plot). Identify the best degree value based on test accuracy. **(7 marks)**

**(c)** Using the best degree, plot the **decision boundary** on the test set. **(5 marks)**

**(d)** Discuss whether increasing the polynomial degree always improves performance. What risks are associated with very high degrees? **(5 marks)**

---

## Question 5 — Model Comparison: RBF vs Polynomial SVM (20 marks)

Compare the best RBF model (from Q3) and the best Polynomial model (from Q4).

**(a)** Create **side-by-side decision boundary plots** for both models on the test set. Use the same colour scheme and axis limits for fair comparison. **(8 marks)**

**(b)** Construct a comparison table with the following metrics for both models: training accuracy, test accuracy, number of support vectors, and the key hyperparameter used (gamma or degree). **(7 marks)**

**(c)** Based on your results, which kernel would you recommend for this dataset? Justify your answer considering accuracy, generalization, and decision boundary complexity. **(5 marks)**

---

**End of Paper**

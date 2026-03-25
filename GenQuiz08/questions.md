# CSC3105 Data Analytics — GenQuiz08

## Preprocessing + PCA + Random Forest + Detailed Evaluation

**Total Marks: 100**
**Duration: 2 Hours**

**Dataset:** `sampletestdata1.csv`
- 999 rows, 4 columns: `Feature 1`, `Feature 2`, `Feature 3` (constant = 2), `Class Label` (binary: 0 or 1, balanced ~500/500)

---

### Question 1 — Outlier Detection using IQR Method (15 marks)

For each feature (`Feature 1`, `Feature 2`, `Feature 3`), perform outlier detection using the **Interquartile Range (IQR)** method:

1. **(5 marks)** Compute Q1, Q3, and IQR for each feature. Define outliers as values below `Q1 - 1.5 * IQR` or above `Q3 + 1.5 * IQR`. Report the number of outliers detected per feature in a summary table.

2. **(5 marks)** Create **box plots** for all three features side by side to visually identify any outliers.

3. **(5 marks)** Discuss the results. Which features contain outliers? What does the box plot for `Feature 3` (constant) look like, and why? Should constant features be removed before further analysis?

---

### Question 2 — PCA Loadings Analysis (20 marks)

Standardize the features using `StandardScaler`, then apply **Principal Component Analysis (PCA)** retaining components that explain at least **65% of the total variance**.

1. **(5 marks)** Report the number of principal components retained and the explained variance ratio for each component.

2. **(10 marks)** Create a **PCA loadings table** showing each original feature's contribution (loading/weight) to each principal component. Format this as a table with features as rows and PCs as columns.

3. **(5 marks)** Interpret the loadings table: which original features dominate each principal component? What does a near-zero loading for `Feature 3` across all components indicate?

---

### Question 3 — Random Forest with Hyperparameter Tuning (20 marks)

Using the PCA-transformed data from Question 2:

1. **(5 marks)** Split the data into **70% training / 30% test** sets using `random_state=42`.

2. **(10 marks)** Train a **Random Forest classifier** (`n_estimators=100`, `random_state=42`) for each value of `max_depth` from **1 to 10**. Record the test accuracy for each depth.

3. **(5 marks)** Plot a line graph of **max_depth vs. test accuracy**. Identify the optimal `max_depth` value that achieves the highest accuracy.

---

### Question 4 — Detailed Evaluation of Best Random Forest (25 marks)

Using the best `max_depth` found in Question 3, train the final Random Forest model and evaluate it on the test set:

1. **(8 marks)** Generate a **confusion matrix** and display it as a **heatmap** with annotations. Label the axes appropriately (Predicted vs Actual).

2. **(9 marks)** Report **precision, recall, and F1-score** for each class (0 and 1). Present these in a clear table or use sklearn's `classification_report`.

3. **(8 marks)** Discuss the model's performance. Is it balanced across both classes? Are there signs of overfitting or underfitting based on the depth tuning results from Question 3?

---

### Question 5 — K-Fold Cross-Validation Comparison (20 marks)

Using the PCA-transformed data and the best Random Forest model configuration from Question 3:

1. **(8 marks)** Perform **5-fold** and **10-fold** cross-validation using `cross_val_score`. Report the mean accuracy and standard deviation for each.

2. **(7 marks)** Create a **box plot** comparing the distribution of fold accuracies for k=5 and k=10 side by side.

3. **(5 marks)** Compare and discuss: How do the results differ between k=5 and k=10? Which provides a more stable estimate of model performance, and why?

---

*End of Paper*

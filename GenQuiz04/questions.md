# CSC3105 Data Analytics - GenQuiz04

**Total Marks: 100 | Duration: 2 Hours**

**Dataset:** `sampletestdata1.csv`
- 999 rows, 4 columns: `Feature 1`, `Feature 2`, `Feature 3` (constant = 2), `Class Label` (binary: 0 or 1, balanced ~500/500)

---

## Question 1 — Pairwise Scatter Plot Matrix (15 marks)

Using the dataset provided:

(a) Load the dataset and display the first 5 rows together with the shape of the dataframe. **(3 marks)**

(b) Generate a pairwise scatter plot matrix (pair plot) for `Feature 1`, `Feature 2`, and `Feature 3`, colored by `Class Label`. **(7 marks)**

(c) Based on the scatter plot matrix, answer the following: **(5 marks)**
   - Which pair of features shows the clearest separation between classes?
   - Does `Feature 3` contribute any discriminative information? Explain why or why not.
   - Comment on whether `Feature 3` should be retained or removed for classification tasks.

---

## Question 2 — Principal Component Analysis (PCA) (20 marks)

Using appropriate preprocessing:

(a) Standardize the features (`Feature 1`, `Feature 2`, `Feature 3`) using `StandardScaler` and apply PCA with all 3 components. Print the explained variance ratio for each component. **(6 marks)**

(b) Determine the minimum number of principal components required to retain at least 80% of the total variance. Print the cumulative explained variance and the number of components selected. **(6 marks)**

(c) Generate a scree plot showing the explained variance ratio per component as a bar chart, with cumulative explained variance overlaid as a line plot. Annotate each cumulative point with its percentage value. Draw a horizontal dashed line at the 80% threshold. **(8 marks)**

---

## Question 3 — KNN with Different Distance Metrics (20 marks)

Using a 70/30 train-test split (`random_state=42`) and standardized features (use only `Feature 1` and `Feature 2`):

(a) Train K-Nearest Neighbors classifiers for K = 1 to 15 using **Euclidean** distance. Record the test accuracy for each K. **(6 marks)**

(b) Repeat part (a) using **Manhattan** distance. Record the test accuracy for each K. **(6 marks)**

(c) Plot both sets of accuracies on the same graph (K on x-axis, accuracy on y-axis), with different colors and a legend indicating the distance metric. Mark the best K for each metric on the plot. **(5 marks)**

(d) State the best K and its accuracy for each distance metric. Which metric performs better on this dataset? **(3 marks)**

---

## Question 4 — Gradient Boosting Classifier (25 marks)

Using a 70/30 train-test split (`random_state=42`) and standardized features (use only `Feature 1` and `Feature 2`):

(a) Train `GradientBoostingClassifier` models with `n_estimators=100` and `random_state=42` for each of the following learning rates: `[0.01, 0.05, 0.1, 0.5, 1.0]`. Record the test accuracy for each. **(7 marks)**

(b) Plot learning rate (x-axis) vs test accuracy (y-axis). Use a log scale for the x-axis. Annotate the best learning rate and its accuracy on the plot. **(6 marks)**

(c) Using the best learning rate found in part (b), plot the decision boundary of the Gradient Boosting classifier on the test set. Overlay the test data points colored by their true class labels. **(8 marks)**

(d) Comment on the effect of learning rate on model performance. What happens when the learning rate is too small or too large? **(4 marks)**

---

## Question 5 — Model Comparison and Conclusion (20 marks)

Using the best KNN model (from Question 3) and the best Gradient Boosting model (from Question 4):

(a) Generate the classification report (precision, recall, F1-score, support) for both models on the test set. Display both reports side by side or sequentially with clear labels. **(8 marks)**

(b) Create a grouped bar chart comparing precision, recall, and F1-score for both classes (0 and 1) between the two models. **(7 marks)**

(c) Based on the classification reports and your analysis throughout this quiz, write a short conclusion addressing: **(5 marks)**
   - Which model performs better overall and why?
   - Were there any features that were not useful? How did you determine this?
   - What preprocessing step was most important for these models?

---

**End of Paper**

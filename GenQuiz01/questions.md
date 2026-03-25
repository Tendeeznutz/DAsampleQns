# CSC3105 Data Analytics — GenQuiz01

## PCA Fundamentals + KNN + Decision Tree

**Total: 100 marks | Duration: 2 hours**

Dataset: `sampletestdata1.csv`

---

### Question 1: Data Loading and Exploration (15 marks)

Load the dataset `sampletestdata1.csv` and perform the following:

A. Display the first 10 rows of the dataset.
B. Display the shape, data types, and descriptive statistics (mean, std, min, max, quartiles).
C. Check for missing values and report.
D. Display the class distribution (count per class label).

---

### Question 2: Data Visualization (15 marks)

Perform the following visualizations:

A. Scatter plot of Feature 1 vs Feature 2, colored by Class Label.
B. Histogram of each feature (Feature 1, Feature 2, Feature 3) with class-based coloring.
C. Comment on the separability of classes based on visual inspection.

---

### Question 3: PCA — Eigen Decomposition and Dimension Reduction (25 marks)

Perform PCA on the feature data (excluding class labels):

A. Standardize the features using `StandardScaler`.
B. Compute the covariance matrix of the standardized data.
C. Perform eigen decomposition: compute eigenvalues and eigenvectors.
D. Plot the explained variance ratio (bar chart) and cumulative variance (line chart).
E. Determine the number of principal components to retain such that **≥65%** of total variance is explained.
F. Transform the data using the chosen number of PCs.
G. Plot the PCA-reduced data in eigenspace and compare with the original data (using the same number of features).

---

### Question 4: K-Nearest Neighbour (KNN) Classifier (25 marks)

Using the PCA-reduced data:

A. Split data into 70% training and 30% testing sets (random_state=42).
B. Train KNN classifiers for K = 1 to 20.
C. Record training accuracy and testing accuracy for each K.
D. Plot K vs Accuracy (both train and test on the same graph).
E. Identify the best K value and report the corresponding test accuracy.
F. Plot the decision boundary for the best KNN model with test data points overlaid.

---

### Question 5: Decision Tree Classifier + Comparison (20 marks)

Using the PCA-reduced data with the same train/test split:

A. Train Decision Tree classifiers for max_depth = 1 to 15.
B. Record training and testing accuracy for each depth.
C. Plot max_depth vs Accuracy (both train and test).
D. Identify the best max_depth and report the test accuracy.
E. Plot the decision boundary for the best Decision Tree model.
F. **Conclude**: Compare KNN and Decision Tree based on accuracy and decision boundary visualizations. Which classifier performs better and why?

---

*END OF QUIZ*

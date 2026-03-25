# CSC3105 GenQuiz10 - Full Pipeline + Multi-Classifier Showdown

**Total Marks: 100 | Duration: 2 Hours**

**Dataset:** `sampletestdata1.csv` - 999 rows, 4 columns (Feature 1, Feature 2, Feature 3 [constant=2], Class Label; balanced binary classification)

---

## Question 1: Exploratory Data Analysis (15 marks)

Perform a complete EDA on the dataset:

**(a)** [3 marks] Load the dataset and display descriptive statistics (mean, std, min, max, quartiles) for all features. Comment on any notable observations (e.g., constant features).

**(b)** [4 marks] Plot histograms for each feature, colored/separated by class label. Use appropriate bin sizes and include legends. Arrange plots in a single row.

**(c)** [4 marks] Compute and display the correlation matrix as a heatmap with annotated values. Comment on relationships between features.

**(d)** [4 marks] Plot a bar chart showing the class distribution (count of each class label). Comment on whether the dataset is balanced or imbalanced.

---

## Question 2: Preprocessing Pipeline with PCA (20 marks)

Build an sklearn Pipeline that standardizes the data and applies dimensionality reduction:

**(a)** [4 marks] Separate the dataset into features (X) and target (y). Print the original shape of X.

**(b)** [8 marks] Create an sklearn `Pipeline` with the following steps:
   - Step 1: `StandardScaler` for feature standardization
   - Step 2: `PCA` that retains at least 65% of the total variance

   Fit the pipeline on X and transform the data. Print the shape of the transformed data.

**(c)** [4 marks] Print the explained variance ratio for each principal component and the cumulative explained variance. Verify that the retained variance meets the 65% threshold.

**(d)** [4 marks] Plot a bar chart of explained variance per component alongside a line plot of cumulative explained variance. Mark the 65% threshold with a horizontal dashed line.

---

## Question 3: Multi-Classifier Training and Comparison (25 marks)

Split the PCA-transformed data into training (70%) and testing (30%) sets with `random_state=42`. Train four classifiers and compare their performance:

**(a)** [7 marks] **K-Nearest Neighbors (KNN):** Train KNN classifiers with K values from 1 to 15. Plot a line graph of test accuracy vs. K. Report the best K and its accuracy.

**(b)** [6 marks] **Decision Tree:** Train Decision Tree classifiers with max_depth from 1 to 10. Plot a line graph of test accuracy vs. max_depth. Report the best depth and its accuracy.

**(c)** [4 marks] **Support Vector Machine (SVM):** Train an SVM with RBF kernel using default parameters. Report the test accuracy.

**(d)** [4 marks] **Logistic Regression:** Train a Logistic Regression model using default parameters. Report the test accuracy.

**(e)** [4 marks] Create a grouped bar chart comparing the best test accuracy of all four classifiers side by side. Label each bar with its accuracy value.

---

## Question 4: Hyperparameter Tuning with GridSearchCV (25 marks)

Use `GridSearchCV` with 5-fold cross-validation to fine-tune two classifiers:

**(a)** [12 marks] **KNN GridSearchCV:**
   - Parameter grid: `n_neighbors`: [1, 3, 5, 7, 9, 11], `weights`: ['uniform', 'distance']
   - Print the best parameters and best cross-validation score
   - Print the full results table showing mean test scores for all parameter combinations

**(b)** [13 marks] **Decision Tree GridSearchCV:**
   - Parameter grid: `max_depth`: [1, 3, 5, 7, 9], `criterion`: ['gini', 'entropy']
   - Print the best parameters and best cross-validation score
   - Print the full results table showing mean test scores for all parameter combinations

---

## Question 5: Summary and Visualization (15 marks)

**(a)** [6 marks] Create a summary table (printed as a DataFrame) listing all classifiers with their Accuracy, Precision, Recall, and F1-Score on the test set. Use the best models from GridSearchCV for KNN and Decision Tree. Rank the classifiers from best to worst by accuracy.

**(b)** [5 marks] Plot decision boundaries for the top 2 classifiers side by side (use the first two principal components). Use colored regions and overlay test data points.

**(c)** [4 marks] Write a brief conclusion (as print statements or comments) summarizing:
   - Which classifier performed best and why
   - The effect of PCA on dimensionality
   - Whether hyperparameter tuning improved results

---

*End of Quiz*

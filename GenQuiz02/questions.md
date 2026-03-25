# CSC3105 Data Analytics - GenQuiz02

**Total Marks: 100 | Duration: 2 Hours**

**Dataset:** `sampletestdata1.csv` (999 rows, 4 columns: Feature 1, Feature 2, Feature 3, Class Label)

---

## Question 1: Data Exploration (15 marks)

a) Load the dataset `sampletestdata1.csv` using pandas. Display the first 5 rows, the shape of the dataset, and the data types of each column. **(3 marks)**

b) Check for missing values in the dataset and display the count of missing values per column. **(3 marks)**

c) Check for constant features (features with zero variance) in the dataset. Identify and report any such features. **(4 marks)**

d) Compute the correlation matrix of the numeric features and display it as a heatmap using matplotlib/seaborn. Annotate the heatmap with correlation values. Comment on any notable correlations observed. **(5 marks)**

---

## Question 2: Principal Component Analysis (20 marks)

a) Standardize the feature columns (Feature 1, Feature 2, Feature 3) using `StandardScaler`. Explain why standardization is necessary before applying PCA. **(4 marks)**

b) Remove any constant features identified in Question 1 before performing PCA. Apply PCA on the standardized features (without the constant feature). Report the explained variance ratio for each principal component. **(6 marks)**

c) Determine the minimum number of principal components required to capture at least 70% of the total variance. Print the number of components selected and the cumulative variance they explain. **(5 marks)**

d) Plot a scree plot showing both the individual explained variance ratio and the cumulative explained variance ratio for each principal component. Include a horizontal dashed line at the 70% threshold. Label axes and add a legend. **(5 marks)**

---

## Question 3: Support Vector Machine Classification (20 marks)

a) Using the PCA-transformed data (with the number of components determined in Q2), split the dataset into 70% training and 30% test sets using `random_state=42`. Report the number of samples in the training and test sets. **(4 marks)**

b) Train SVM classifiers with a **linear kernel** using the following values of the regularization parameter C: `[0.01, 0.1, 1, 10, 100]`. For each value of C, record both the training accuracy and test accuracy. Use `random_state=42` where applicable. **(8 marks)**

c) Plot a line graph of C values (on a log scale x-axis) versus accuracy, showing both training accuracy and test accuracy on the same plot. Label axes, add a legend, and include a title. **(4 marks)**

d) Identify the best C value based on test accuracy. Print the best C value along with its corresponding training and test accuracy. **(4 marks)**

---

## Question 4: Random Forest Classification (25 marks)

a) Using the same PCA-transformed training and test sets from Q3, train Random Forest classifiers with the following values of `n_estimators`: `[10, 25, 50, 100, 150, 200]`. For each value, record both the training accuracy and test accuracy. Use `random_state=42`. **(8 marks)**

b) Plot a line graph of `n_estimators` versus accuracy, showing both training accuracy and test accuracy on the same plot. Label axes, add a legend, and include a title. **(4 marks)**

c) Identify the best `n_estimators` value based on test accuracy. Print the best value along with its corresponding training and test accuracy. **(3 marks)**

d) Using the best Random Forest model, plot the **decision boundary** on the first two principal components. Overlay the test data points on the decision boundary plot, coloring them by their true class labels. Use `np.meshgrid` with `np.linspace` to create the grid. Label axes, add a legend, and include a title. **(10 marks)**

---

## Question 5: Model Comparison (20 marks)

a) Using the best SVM model (from Q3) and the best Random Forest model (from Q4), generate predictions on the test set. Display the **confusion matrices** for both models side by side using `matplotlib` subplots. Label the axes of each confusion matrix with class names. **(8 marks)**

b) Compute and print the **classification report** (precision, recall, F1-score) for both models. Also compute and print the overall test accuracy for each model. **(6 marks)**

c) Compare the two models based on accuracy, precision, recall, and F1-score. Write a brief conclusion (printed as output) stating which model performs better on this dataset and why. **(6 marks)**

---

**End of Paper**

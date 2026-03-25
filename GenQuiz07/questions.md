# CSC3105 Data Analytics — GenQuiz07

**Total Marks: 100 | Duration: 2 Hours**

**Dataset:** `sampletestdata1.csv` — 999 rows, 4 columns (Feature 1, Feature 2, Feature 3, Class Label). Binary classification with balanced classes (~500/500). Feature 3 is constant (value = 2).

---

## Question 1 — Data Normalization (15 marks)

Using the dataset provided:

**(a)** Load the dataset and separate features (Feature 1, Feature 2, Feature 3) from the target (Class Label). Display the first 5 rows of the features and report the shape of the dataset. **(3 marks)**

**(b)** Display the descriptive statistics (mean, std, min, max) of the features **before** normalization. **(3 marks)**

**(c)** Apply `MinMaxScaler` to normalize all features to the range [0, 1]. Display the descriptive statistics **after** normalization. **(5 marks)**

**(d)** Verify that each feature's minimum is 0 and maximum is 1 after scaling. Print a confirmation statement for each feature. Comment on what happens to Feature 3 (constant feature) after normalization. **(4 marks)**

---

## Question 2 — Principal Component Analysis (20 marks)

Using the normalized features from Question 1:

**(a)** Standardize the normalized features using `StandardScaler` before applying PCA. Explain why standardization is performed before PCA, even after MinMax normalization. **(4 marks)**

**(b)** Apply PCA on the standardized data, retaining all components. Report the explained variance ratio for each principal component. **(4 marks)**

**(c)** Plot the **cumulative explained variance** against the number of components. On the same plot, draw horizontal dashed lines at 65%, 75%, and 90% variance thresholds. Annotate each threshold line with its percentage value. Label axes and add a title. **(8 marks)**

**(d)** Based on the cumulative variance plot, determine the minimum number of principal components needed to explain at least **65%** of the variance. Transform the data using this number of components and report the shape of the transformed dataset. **(4 marks)**

---

## Question 3 — K-Nearest Neighbors on PCA Data (20 marks)

Using the PCA-transformed data from Question 2:

**(a)** Split the PCA-transformed data into training (70%) and testing (30%) sets using `random_state=42`. Report the number of samples in each set. **(4 marks)**

**(b)** For K values from 1 to 15, perform **5-fold cross-validation** on the training set using `KNeighborsClassifier`. Record the mean and standard deviation of the cross-validation accuracy for each K. **(8 marks)**

**(c)** Plot **K vs. mean cross-validation accuracy** with standard deviation error bars. Label axes, add a title, and highlight the optimal K value. **(5 marks)**

**(d)** Using the optimal K, train the final KNN model on the full training set and evaluate on the test set. Report the test accuracy. **(3 marks)**

---

## Question 4 — MLP Neural Network (25 marks)

Using the PCA-transformed data and the same 70/30 train-test split from Question 3:

**(a)** Train `MLPClassifier` models with the following `hidden_layer_sizes` configurations, using `random_state=42` and `max_iter=1000` for all models: **(10 marks)**

| Architecture | hidden_layer_sizes |
|---|---|
| Single layer, 10 neurons | (10,) |
| Single layer, 50 neurons | (50,) |
| Single layer, 100 neurons | (100,) |
| Two layers, 50 and 25 neurons | (50, 25) |
| Two layers, 100 and 50 neurons | (100, 50) |

Report the test accuracy for each architecture.

**(b)** Create a **bar chart** comparing the test accuracy of all five architectures. Label each bar with the architecture name. Add axes labels and a title. **(7 marks)**

**(c)** Identify the best-performing architecture. Using the best MLP model, plot the **decision boundary** on the PCA-transformed test data (use the first two principal components if more than 2 PCs are retained). Overlay the test data points colored by their true class labels. **(8 marks)**

---

## Question 5 — Learning Curve Comparison (20 marks)

Using the PCA-transformed data from Question 2:

**(a)** Using sklearn's `learning_curve` function, compute the learning curves for both KNN (with optimal K from Q3) and MLP (with best architecture from Q4). Use 5-fold cross-validation, `random_state=42`, and at least 5 different training set sizes (e.g., `np.linspace(0.2, 1.0, 5)`). **(8 marks)**

**(b)** On a **single plot**, display the mean training and validation accuracy curves for both KNN and MLP (4 curves total). Include shaded regions for standard deviation. Use different colors/line styles for each model. Add a legend, axes labels, and a title. **(8 marks)**

**(c)** Based on the learning curves, discuss which model (KNN or MLP) generalizes better to unseen data. Consider the gap between training and validation curves, and the trend as training size increases. **(4 marks)**

---

**End of Paper**

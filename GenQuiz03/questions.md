# CSC3105 Data Analytics — GenQuiz03

**Total Marks: 100 | Duration: 2 Hours**

**Dataset:** `sampletestdata1.csv` — 999 rows, 4 columns (Feature 1, Feature 2, Feature 3, Class Label). Binary classification with balanced classes (~500 per class). Feature 3 is a constant value of 2.

---

## Question 1 — Data Exploration (15 marks)

(a) Load the dataset and display the first 5 rows. Report the shape of the dataset and the number of samples per class label. **(3 marks)**

(b) For each of the three features (Feature 1, Feature 2, Feature 3), produce side-by-side box plots grouped by Class Label. You should have one figure with three subplots. **(7 marks)**

(c) Based on the box plots, discuss the following: **(5 marks)**
   - Which feature(s) show a clear separation between the two classes?
   - Which feature(s) appear to have no discriminative power? Explain why.
   - Comment on the spread (variance) of each feature across the two classes.

---

## Question 2 — Standardization and PCA (20 marks)

(a) Extract the feature matrix **X** (Feature 1, Feature 2, Feature 3) and the target vector **y** (Class Label). Standardize the features using `StandardScaler`. Print the mean and standard deviation of each feature before and after standardization. **(5 marks)**

(b) Apply PCA to the **original (unstandardized)** features and print the eigenvalues (explained variance). Then apply PCA to the **standardized** features and print the eigenvalues. Compare the two sets of eigenvalues and explain why standardization matters for PCA. **(8 marks)**

(c) Using the PCA on standardized data, determine the minimum number of principal components required to retain at least **75% of the total variance**. Print the explained variance ratio for each component and the cumulative variance. Transform the standardized data using only the selected components. Report the shape of the reduced dataset. **(7 marks)**

---

## Question 3 — Logistic Regression on PCA-Reduced Data (20 marks)

(a) Using the PCA-reduced data from Question 2(c), split the data into 70% training and 30% test sets (`random_state=42`). **(3 marks)**

(b) Train Logistic Regression models with the following regularization parameter values: `C = [0.001, 0.01, 0.1, 1, 10, 100]`. For each value of C, record the test accuracy. Plot a line graph of **C vs. Test Accuracy** (use a log scale for the x-axis). **(9 marks)**

(c) Identify the best value of C. Using the best model, print the classification report and plot the **decision boundary** on the test set. **(8 marks)**

---

## Question 4 — Gaussian Naive Bayes (20 marks)

(a) Using the same PCA-reduced training and test sets from Question 3(a), train a **Gaussian Naive Bayes** classifier. Print the test accuracy and the full classification report. **(8 marks)**

(b) Plot the **decision boundary** of the Gaussian Naive Bayes classifier on the test set. Use the same plotting style as Question 3(c) for visual consistency. **(7 marks)**

(c) Compare the Gaussian Naive Bayes results with the best Logistic Regression model from Question 3. Discuss any differences in accuracy and decision boundary shape. Why might one model perform differently from the other on this dataset? **(5 marks)**

---

## Question 5 — ROC Curve Comparison and Conclusion (25 marks)

(a) For both the best Logistic Regression model (from Q3) and the Gaussian Naive Bayes model (from Q4), compute the predicted probabilities on the test set. Use these to compute the **ROC curve** (False Positive Rate vs. True Positive Rate) for each classifier. **(8 marks)**

(b) Plot both ROC curves on the **same figure**. Include a diagonal reference line (random classifier baseline). Label each curve with the classifier name and its **AUC (Area Under the Curve)** value in the legend. **(10 marks)**

(c) Based on the AUC values and the ROC curves, conclude which classifier performs better on this dataset. Justify your answer by discussing: **(7 marks)**
   - The AUC values of both models
   - The shape of the ROC curves (how close to the top-left corner)
   - Any practical considerations for choosing one model over the other

---

**END OF PAPER**

# Landsat (Satimage) — DA5401 A7: Multi-Class Model Selection using ROC and Precision-Recall Curves

**Author:** Akshay Ambekar
**Roll No:** DA25S007

---

## 1. Project Overview

This project loads the UCI *Statlog (Landsat Satellite)* dataset (`sat.trn`, `sat.tst`) to train several classifiers and compare them using multi-class **ROC** and **Precision–Recall (PR)** analyses (One-vs-Rest averaging).

The primary goal is to perform model selection that accounts for model behavior across various decision thresholds, rather than relying solely on accuracy.

---

## 2. Dataset

* **Source:** UCI Statlog (Landsat Satellite) Dataset
* **Training Data:** `sat.trn` (4435 samples, 37 columns)
* **Test Data:** `sat.tst` (2000 samples, 37 columns)
* **Structure:** 36 numerical features (pixel intensity values) and 1 target label.
* **Classes:** The target label is multi-class (1, 2, 3, 4, 5, 7). Class 6 is confirmed to be absent from the data.

---

## 3. Notebook Pipeline

The notebook is divided into several parts:

### Part A: Data Preparation and Baseline

1.  **Load Data:** A helper function reads the `sat.trn` and `sat.tst` whitespace-delimited files into pandas DataFrames.
2.  **Data Validation:**
    * Assigns feature names (`f01`...`f36`) and a `label` column.
    * Performs sanity checks to ensure 37 columns are present.
    * Checks for and confirms the absence of class 6.
    * Verifies there are no missing (NaN) values.
3.  **Exploratory Data Analysis (EDA):**
    * Visualizes the class distribution to check for imbalance.
    * Plots histograms for the central pixel features (`f17`–`f20`).
    * Analyzes feature distribution by class using boxplots.
    * Checks for high correlation between the central pixel features and their neighbors.

### Part B: Model Training and Evaluation

*(As described in the notebook's goal and methodology)*

1.  **Models Trained:** The following classifiers are trained on the dataset:
    * K-Nearest Neighbors (KNN)
    * Decision Tree
    * Dummy Classifier (Baseline)
    * Logistic Regression
    * Gaussian Naive Bayes (GaussianNB)
    * Support Vector Classifier (SVC)
    * (Optional: RandomForest, XGBoost)
2.  **Model Comparison:**
    * The models are compared using multi-class (One-vs-Rest) **ROC curves** and **Precision-Recall (PR) curves**.
    * The analysis focuses on AUC-ROC and Average Precision scores to select the best-performing model across different decision thresholds.

---

## 4. Key Libraries Used

* **Data Handling:** `pandas`, `numpy`, `pathlib`
* **Machine Learning:** `scikit-learn`
    * **Models:** `DummyClassifier`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `LogisticRegression`, `GaussianNB`, `SVC`, `RandomForestClassifier`
    * **Metrics:** `label_binarize`, `roc_curve`, `auc`, `precision_recall_curve`, `average_precision_score`
* **(Optional Models):** `xgboost`
* **Plotting:** `matplotlib`, `seaborn`

---

## 5. How to Run

1.  Ensure the required Python libraries (listed above) are installed.
2.  Place the data files `sat.trn` and `sat.tst` in the same directory as the Jupyter Notebook.
3.  Execute the cells in the notebook sequentially.
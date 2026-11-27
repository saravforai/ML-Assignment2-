# M.Tech – Machine Learning Assignment 2
## Classification Models and Performance Evaluation

**Student Name:** Saravana Kumar NE  
**BITS ID:** 2026CT05118  
**Date:** 26-Nov-2026  

---

## 1. Problem Statement

The objective of this assignment is to implement and evaluate five machine learning classification algorithms using a publicly available classification dataset.

The UCI Adult Income dataset is used to predict whether an individual's annual income is greater than $50,000 or less than or equal to $50,000 based on demographic and employment-related features.

The five classification algorithms are evaluated using six performance metrics: Accuracy, AUC, Precision, Recall, F1 Score and Matthews Correlation Coefficient (MCC).

## 2. Dataset Description

Why This Dataset Was Selected

The UCI Adult Income dataset was selected because it is a publicly available classification dataset that satisfies the assignment requirements of having at least 12 features and 1,000 instances.

It contains 14 independent features, 32,561 original records and a binary target variable. It includes both numerical and categorical features, making it suitable for demonstrating data preprocessing techniques such as missing value handling, categorical encoding and feature scaling.

The dataset also contains missing values and an imbalanced target distribution, providing an opportunity to examine and address these issues during the machine learning workflow.



**Dataset Name:** Adult Income Dataset  
**Source:** UCI Machine Learning Repository  
**Dataset URL:** https://archive.ics.uci.edu/dataset/2/adult  
**Problem Type:** Binary Classification  
**Target Variable:** income  

The dataset contains demographic and employment-related information.

| Description | Details |
|---|---|
| Original records | 32,561 |
| Records after duplicate removal | 32,537 |
| Independent features | 14 |
| Total columns | 15 |
| Numerical features | 6 |
| Categorical features | 8 |
| Target classes | <=50K and >50K |

The target variable has two classes:

- `<=50K`: Annual income is less than or equal to $50,000.
- `>50K`: Annual income is greater than $50,000.

### Class Distribution

| Income Class | Records | Percentage |
|---|---:|---:|
| <=50K | 24,698 | 75.91% |
| >50K | 7,839 | 24.09% |

The dataset exhibits class imbalance, with approximately 75.91% of records belonging to the <=50K class and 24.09% belonging to the >50K class.

### Missing Values

Missing values were identified in three features:

| Feature | Missing Values |
|---|---:|
| workclass | 1,836 |
| occupation | 1,843 |
| native_country | 583 |
| **Total** | **4,262** |

Twenty-four duplicate records were identified and removed.

## 3. GitHub Repository Link

**GitHub Repository:**

https://github.com/saravforai/ML-Assignment2-

The repository contains the classification notebook, saved machine learning models, test dataset and Python dependency requirements.

## 4. Data Preprocessing

The following preprocessing operations were performed:

1. Missing values were identified and converted from `?` to NaN during dataset loading.
2. Duplicate records were identified and removed.
3. Numerical and categorical features were identified separately.
4. Numerical missing values were handled using median imputation.
5. Categorical missing values were handled using most-frequent-value imputation.
6. Numerical features were scaled using StandardScaler.
7. Categorical features were encoded using One-Hot Encoding.
8. The dataset was divided into 80% training data and 20% testing data.
9. Stratified sampling was used to maintain class distribution.
10. Random seed 42 was used for reproducibility.
11. Preprocessing transformations were fitted only on training data through Scikit-learn pipelines.

### Train-Test Split

| Dataset | Records |
|---|---:|
| Training Set | 26,029 |
| Testing Set | 6,508 |
| Total | 32,537 |

## 5. Machine Learning Models Used

The following five classification algorithms were implemented using the same dataset and train-test split:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors (KNN)
4. Gaussian Naive Bayes
5. Random Forest Classifier (Ensemble)

### Model Configurations

| Model | Configuration |
|---|---|
| Logistic Regression | max_iter=1000, random_state=42 |
| Decision Tree | random_state=42 |
| KNN | n_neighbors=5 |
| Gaussian Naive Bayes | Default configuration |
| Random Forest | n_estimators=100, random_state=42 |

## 6. Model Performance Comparison

All five models were evaluated using the same testing dataset.

The positive class was considered as `>50K`.

### Evaluation Metrics

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8569 | 0.9099 | 0.7437 | 0.6199 | 0.6762 | 0.5893 |
| Decision Tree | 0.8207 | 0.7539 | 0.6286 | 0.6250 | 0.6268 | 0.5088 |
| KNN | 0.8380 | 0.8653 | 0.6782 | 0.6237 | 0.6498 | 0.5455 |
| Gaussian Naive Bayes | 0.5361 | 0.7492 | 0.3369 | 0.9560 | 0.4983 | 0.3300 |
| Random Forest | 0.8605 | 0.9083 | 0.7444 | 0.6409 | 0.6888 | 0.6023 |

## 7. Graphical Representation

The performance of all five classification models was compared using six evaluation metrics.

The following graphs are generated in the Jupyter Notebook:

1. Model Comparison – Accuracy
2. Model Comparison – AUC
3. Model Comparison – Precision
4. Model Comparison – Recall
5. Model Comparison – F1 Score
6. Model Comparison – MCC

These graphs provide a visual comparison of the classification performance of all five models.

## 8. Observations on Model Performance

### Logistic Regression

Achieved an accuracy of 85.69% and the highest AUC of 0.9099, indicating strong classification performance.

### Decision Tree

Achieved an accuracy of 82.07%. Its performance was comparatively lower than Logistic Regression and Random Forest.

### K-Nearest Neighbors (KNN)

Achieved an accuracy of 83.80% and an AUC of 0.8653, demonstrating reasonable classification performance.

### Gaussian Naive Bayes

Achieved the highest recall of 95.60%, but its precision was only 33.69%, indicating a high number of false positive predictions.

### Random Forest

Achieved the highest accuracy of 86.05%, precision of 74.44%, recall of 64.09%, F1 Score of 0.6888 and MCC of 0.6023. It provided the best overall balance among the evaluated models.

## 9. Overall Winning Model

Based on the evaluation results, **Random Forest** is selected as the overall winning model.

It achieved the highest accuracy (86.05%), precision (74.44%), recall (64.09%), F1 Score (0.6888) and Matthews Correlation Coefficient (0.6023) among the five models.

Although Logistic Regression achieved a slightly higher AUC of 0.9099 compared to Random Forest's 0.9083, Random Forest demonstrated better overall classification performance across the other five metrics.

## 10. Project Structure

The project repository is organised as follows:

```text
ML-Assignment2-/
│
├── README.md
├── requirements.txt
├── test_data.csv
│
└── model/
    ├── classification_models.ipynb
    ├── logistic_regression.joblib
    ├── decision_tree.joblib
    ├── knn.joblib
    ├── gaussian_naive_bayes.joblib
    └── random_forest.joblib
```

## 11. Execution Instructions

### Prerequisites

- Python 3.12.7
- Jupyter Notebook
- Required Python packages listed in `requirements.txt`

### Installation

Clone the repository:

```bash
git clone https://github.com/saravforai/ML-Assignment2-.git
```

Navigate to the project directory:

```bash
cd ML-Assignment2-
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Open Jupyter Notebook:

```bash
jupyter notebook
```

Open `model/classification_models.ipynb` and execute the notebook cells sequentially.

### Dataset Source

UCI Machine Learning Repository – Adult Dataset:

https://archive.ics.uci.edu/dataset/2/adult

The original dataset was used for training and testing after the required preprocessing operations.

## 12. Conclusion

This assignment implemented five machine learning classification algorithms on the UCI Adult Income dataset.

The models were evaluated using six performance metrics. Random Forest achieved the best overall performance across five of the six metrics, while Logistic Regression achieved the highest AUC.

The experiment demonstrates the application of data preprocessing, classification algorithms and performance evaluation techniques to a real-world binary classification problem.

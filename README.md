# Machine Learning Assignment 2
## Multiclass Classification: Implementation and Comparative Analysis of Machine Learning Models Using the Dry Bean Dataset

**Student Name:** Pawan Kumar Choudhary  
**Student ID:** 2026CT05126  
**Problem Type:** Multi-Class Classification

---

# 1. Project Overview

This project implements and compares five machine learning classification algorithms using the Dry Bean Dataset from the UCI Machine Learning Repository.

### Models Evaluated
- Logistic Regression
- Decision Tree
- K-Nearest Neighbors (KNN)
- Gaussian Naive Bayes
- Random Forest

### Workflow
- Dataset Exploration
- Exploratory Data Analysis (EDA)
- Missing Value Handling
- Duplicate Removal
- Feature Scaling
- Model Training and Evaluation
- ROC-AUC and Confusion Matrix Analysis
- Feature Importance Analysis

---

# 2. Dataset Information

| Attribute | Value |
|------------|---------|
| Dataset | Dry Bean Dataset |
| Source | UCI Machine Learning Repository |
| Records | 13,611 |
| Features | 16 |
| Classes | 7 |
| Target | Class |

Dataset URL:
https://archive.ics.uci.edu/dataset/602/dry+bean+dataset

### Target Classes
BARBUNYA, BOMBAY, CALI, DERMASON, HOROZ, SEKER, SIRA

---

# 3. Technologies and Libraries Used

- Python 3.9+
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Rich
- Jupyter Notebook

---

# 4. Project Structure

```text
Machine-Learning-Multiclass-Classification-Assignment-2/
│
├── README.md
├── requirements.txt
├── test_data.csv
├── Machine_Learning_Assignment_2_2026CT05126.ipynb
└── outputs/
    ├── class_distribution.png
    ├── correlation_heatmap.png
    ├── confusion_matrices/
    ├── roc_curves/
    ├── model_comparison/
    └── feature_importance.png  
```

---

# 5. Installation

```bash
pip install pandas numpy matplotlib seaborn scikit-learn rich jupyter
```
## Run Notebook

```bash
jupyter notebook
```

Open:

```text
Machine_Learning_Assignment_2_2026CT05126.ipynb
```

## Dataset Location

```python
df = pd.read_csv('test_data.csv')
```

---

# 6. Exploratory Data Analysis (EDA)

## Dataset Examination

```python
df.shape
df.dtypes
df.info()
df.describe()
```

### Objectives

- Understand dataset dimensions.
- Check data types.
- Detect missing values.
- Review feature statistics.

## Class Distribution

```python
sns.countplot(y='Class', data=df, order=df['Class'].value_counts().index)
```

## Feature Distribution

```python
df.hist(figsize=(15,12))
```

## Correlation Heatmap

```python
sns.heatmap(df.drop('Class', axis=1).corr(), cmap='coolwarm')
```

---

# 7. Data Preprocessing

## Missing Value Treatment

```python
imputer = SimpleImputer(strategy='median')
```

## Duplicate Removal

```python
df.drop_duplicates(inplace=True)
```

## Label Encoding

```python
encoder = LabelEncoder()
df['Class'] = encoder.fit_transform(df['Class'])
```

## Feature and Target Separation

```python
X = df.drop('Class', axis=1)
y = df['Class']
```

## Train-Test Split (80:20)

```python
train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
```

## Feature Scaling

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

---

# 8. Machine Learning Models

## Logistic Regression

```python
LogisticRegression(max_iter=5000)
```

## Decision Tree

```python
DecisionTreeClassifier(random_state=42)
```

## K-Nearest Neighbors

```python
KNeighborsClassifier(n_neighbors=5)
```

## Gaussian Naive Bayes

```python
GaussianNB()
```

## Random Forest

```python
RandomForestClassifier(
    n_estimators=300,
    random_state=42
)
```

---

# 9. Model Evaluation

## Metrics Used
- Accuracy: Used for overall correctness
- AUC: Used for classification discrimination ability
- Precision: Used for positive prediction quality
- Recall: Used for detection rate
- F1 Score: Used for Precision-Recall balance
- MCC: Used for overall classification quality

Weighted averaging was applied for Precision, Recall, F1, and ROC-AUC calculations.

---

# 10. Visualizations

## Confusion Matrices

Used to identify:
- Correct classifications
- Misclassifications
- Class-wise performance

## ROC-AUC Curves

Implemented using the One-vs-Rest (OvR) strategy.

## Model Comparison Charts

Compared all models using:
- Accuracy
- AUC
- Precision
- Recall
- F1 Score
- Matthews Correlation Coefficient (MCC)

---

# 11. Random Forest Feature Importance

```python
rf.feature_importances_
```

The fifteen most important features were ranked and visualized.

Purpose:

- Identify influential predictors.
- Interpret model behavior.
- Analyze feature contribution.

---

# 12. Comparative Analysis and Results

Logistic Regression: Strong baseline model
Decision Tree: Easy to understand, may overfit
KNN: Neighbor-based classifier
Gaussian NB: Fast probabilistic method
Random Forest: Best overall performance

## Best Performing Model

### Random Forest

Results:

- Approximately 92% Accuracy
- Highest Recall
- Highest F1 Score
- Highest MCC
- Captures complex feature interactions effectively

---

# 13. Conclusion

This project successfully implemented a complete machine learning workflow on the Dry Bean Dataset.

The workflow included:
- EDA
- Missing value treatment
- Duplicate removal
- Feature scaling
- Five classification algorithms
- Model comparison
- Feature importance analysis

Among all models, Random Forest delivered the best overall predictive performance and was selected as the preferred classifier.

---


# 14. Future Improvements

1. Hyperparameter Tuning
2. Cross Validation
3. Feature Selection
4. XGBoost and Gradient Boosting
5. Detailed Class-wise Analysis
6. Permutation Importance
7. Model Deployment

---

## 15. References

- https://archive.ics.uci.edu/dataset/602/dry+bean+dataset
- https://scikit-learn.org/stable/
- https://pandas.pydata.org/docs/
- https://matplotlib.org/stable/
- https://seaborn.pydata.org/

---

Submitted by: Pawan Kumar Choudhary


# Diabetes Risk Prediction & Explainable Healthcare Analytics

A machine learning project that analyzes public health indicators to identify patterns associated with diabetes status using Python, scikit-learn, XGBoost, and SHAP.

## Live Demo

Explore the interactive dashboard here:

[Launch Diabetes Risk Prediction Dashboard](https://diabetes-risk-prediction-9o8xv8tsyavnbdbhswersx.streamlit.app/)

## Project Overview

This project uses the CDC's 2015 Behavioral Risk Factor Surveillance System (BRFSS) health indicators dataset to explore factors associated with diabetes and build machine learning classification models.

The goal was to compare multiple algorithms, evaluate their predictive performance, and use explainable AI techniques to better understand which features influence model predictions.

This is an exploratory data science project and is not intended for clinical diagnosis.

## Dataset

- **Source:** CDC BRFSS 2015 Diabetes Health Indicators dataset
- **Original observations:** 253,680
- **Observations after duplicate removal:** 229,474
- **Features:** 21 health-related indicators
- **Target:** Diabetes_binary (0 = No diabetes, 1 = Diabetes)

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Jupyter Notebook

## Project Workflow

1. Data loading and cleaning
2. Exploratory data analysis (EDA)
3. Missing value and duplicate checks
4. Feature and target separation
5. Stratified train-test split
6. Machine learning model development
7. Model evaluation and comparison
8. Feature importance analysis
9. SHAP explainability
10. Classification threshold analysis

## Machine Learning Models

Four classification algorithms were developed and compared:

- Logistic Regression
- Balanced Logistic Regression
- Random Forest
- XGBoost

## Model Performance

| Model | Accuracy | Diabetes Precision | Diabetes Recall | Diabetes F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 85.1% | 54% | 15% | 24% |
| Balanced Logistic Regression | 71.4% | 32% | 76% | 45% |
| Random Forest | 81.1% | 39% | 43% | 41% |
| XGBoost | 70.5% | 32% | 79% | 45% |

XGBoost achieved the highest ROC-AUC (0.819) and PR-AUC (0.446) among the tested models.

## Explainable AI

SHAP (SHapley Additive exPlanations) was used to interpret Random Forest predictions.

Feature importance analysis identified several influential variables, including:

- BMI
- Age
- Income
- General health
- Physical health
- High blood pressure

These features represent predictive associations, not proof of causation.

## Key Findings

- BMI and age were among the most influential predictive features.
- High blood pressure was associated with a higher proportion of diabetes-positive responses.
- Class imbalance affected model performance.
- Adjusting classification thresholds changed the balance between precision and recall.
- XGBoost performed best on ROC-AUC and PR-AUC among the tested models.

## Repository Structure

```text
diabetes-risk-prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── 01_data_exploration.ipynb
│
├── models/
│   ├── logistic_regression_model.pkl
│   ├── balanced_logistic_regression_model.pkl
│   └── xgboost_diabetes_model.pkl
│
├── visuals/
│   └── model_comparison.csv
│
└── README.md
```

## Future Improvements

- Hyperparameter tuning
- Validation-based classification threshold optimization
- Additional fairness and subgroup analysis
- Improved model interpretability
- Interactive Streamlit dashboard
- Additional model evaluation and visualization

## Disclaimer

This project is for educational and research purposes only. The models identify patterns in survey data and should not be used for medical diagnosis or treatment decisions.

## Author

**Aman Runwal**

Data Science Student at Arizona State University

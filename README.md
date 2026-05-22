# Churn Prediction System

A machine learning pipeline to predict customer churn using the Telco Customer Churn dataset. The project covers the full data science workflow — from EDA to model comparison and evaluation.

---

## Business Problem

Customer churn is costly. Acquiring a new customer is significantly more expensive than Keeping an existing one. This project builds a model that identifies customers at high risk of churning, enabling the business to take proactive retention action.

---

## Key Business Insights (from EDA)

- **Higher monthly charges → more likely to churn**: Churned customers pay significantly higher monthly fees on average
- **Shorter tenure → more likely to churn**: New customers are far more likely to leave than long-term ones
- **Month-to-month contracts → highest churn rate**: Customers with no long-term commitment leave at a much higher rate than 1 or 2-year contract holders
- **Class imbalance**: Only 27% of customers churned — I Tried to solve this using SMOTE

---

## Dataset

- **Source**: [Telco Customer Churn – Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size**: 7,043 customers, 21 features
- **Target**: `Churn` (Yes/No)

---

## Workflow

### 1. Exploratory Data Analysis
- Identified hidden missing values in `TotalCharges` (stored as whitespace strings)
- Analyzed churn distribution and class imbalance
- Visualized relationships between churn and key features (monthly charges, tenure, contract type)

### 2. Data Preprocessing
- Converted `TotalCharges` to numeric and dropped 11 null rows (0.15% of data)
- Dropped `customerID` (non-predictive identifier)
- Label encoded binary columns (Yes/No, Male/Female)
- One-hot encoded multi-category columns (Contract, InternetService, PaymentMethod, etc.)
- Applied `StandardScaler` to numeric features
- Used **SMOTE** to handle class imbalance (balanced training set from 73/27 to 50/50)

### 3. Model Comparison

| Model                 | Accuracy | Recall (Churn) | F1 (Churn) | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression       | 79% | 0.52 | 0.56 | 0.70 |
| Decision Tree             | 72% | 0.49 | 0.48 | 0.65 |
| Random Forest             | 78% | 0.47 | 0.53 | 0.68 |
| **Random Forest + SMOTE** | **77%** | **0.59** | **0.57** | **0.71** |

> **Metric priority**: Recall for churners (class 1) was prioritized over accuracy — missing a churner is more costly than a false alarm.

---

## Best Model: Random Forest + SMOTE

- **Recall (churn)**: 0.59 — catches 59% of all actual churners
- **ROC-AUC**: 0.71

---

## Top Predictive Features

1. **TotalCharges** — lifetime spend is the strongest signal
2. **MonthlyCharges** — high bills correlate with churn risk
3. **Tenure** — newer customers are significantly more likely to leave


---

## My Recommendation

> Target new customers who pay high monthly bills, especially those on month-to-month contracts. Offering them a discount or a long-term deal early on could stop them from leaving.

---


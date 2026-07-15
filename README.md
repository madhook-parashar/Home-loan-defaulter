# Home-loan-defaulter
# 🏦 Home Loan Default Prediction

An end-to-end machine learning pipeline to predict home loan defaulters
using real-world banking data from Home Credit Group.

## 📌 Problem Statement
Banks lose significant money when borrowers default on loans.
This project predicts which applicants are likely to default (TARGET=1)
so lenders can make smarter, data-driven credit decisions.

## 📂 Dataset
- Source: Home Credit Default Risk (7 relational CSV files)
- Size: ~500k loan applications with 100+ features
- Tables: application_train, bureau, bureau_balance,
  previous_application, POS_CASH_balance,
  credit_card_balance, installments_payments

## 🛠️ Technologies Used
| Tool | Purpose |
|------|---------|
| Python | Core language |
| Pandas & NumPy | Data manipulation |
| Scikit-learn | ML models & preprocessing |
| XGBoost & LightGBM | Gradient boosting models |
| Matplotlib & Seaborn | Visualizations |
| Jupyter Notebook | Development environment |

## 🔧 Approach

### 1. Data Engineering
- Loaded 7 relational tables and aggregated auxiliary tables
  per customer using grouped statistics (mean, max, sum, count)
- Engineered 15+ domain-specific features:
  - Credit-to-Income Ratio
  - Annuity-to-Income Ratio
  - Bureau Debt Ratio
  - Previous Application Approval Rate
  - Installment Late Payment Count

### 2. Memory Optimization
- Downcasted float64 → float32 (saved ~60% RAM)
- Used usecols to load only required columns
- Applied explicit garbage collection after each step
- Handled dtype mismatches across joined tables

### 3. Preprocessing
- Dropped columns with >60% missing values
- Median imputation for remaining nulls
- RobustScaler for outlier-resistant scaling
- One-hot encoding for categorical features

### 4. Handling Class Imbalance
- Dataset was severely imbalanced (91% non-default vs 9% default)
- Used class_weight='balanced' on sklearn models
- Used scale_pos_weight=11 on XGBoost
- Avoided SMOTE due to memory constraints on large dataset

### 5. Models Trained & Compared
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- LightGBM ✅ Best Model

## 📊 Results
| Model | ROC-AUC | F1 (Defaulters) |
|-------|---------|-----------------|
| LightGBM | Highest | Highest |
| XGBoost | 2nd | 2nd |
| Random Forest | 3rd | 3rd |
| Logistic Regression | 4th | 4th |
| Decision Tree | 5th | 5th |

> ROC-AUC and F1 on minority class were used as primary metrics
> since accuracy is misleading on imbalanced data.

## 💡 Key Learnings
- Real-world data engineering is as challenging as modelling
- Memory management is critical when working with large datasets
- Class imbalance must be handled at the algorithm level,
  not just the data level
- Feature engineering from relational tables adds more value
  than hyperparameter tuning

## 📁 Project Structure

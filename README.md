# 🤖 Task 2: Predictive Modeling Using Machine Learning
### Internship Task #2 — Data Science

---

## 📁 Project Structure
```
DS-Internship-Task-2/
├── predictive_modeling.py   # Full ML pipeline script
├── churn_dataset.csv        # Generated dataset (1000 customers)
├── ml_dashboard.png         # 12-panel results dashboard
└── README.md                # This file
```

---

## 🎯 Objective
Build a machine learning model to **predict customer churn** (whether a customer will leave a service) based on behavioral and demographic features.

---

## 🛠️ Tools & Libraries
| Library | Purpose |
|---|---|
| **Pandas / NumPy** | Data handling |
| **Scikit-learn** | ML models, preprocessing, evaluation |
| **Matplotlib / Seaborn** | Visualization |

---

## 📊 Dataset
- **1000 customers**, 8 features, 1 target (Churn: Yes/No)
- **Churn Rate: ~21.8%** (realistic imbalanced dataset)

| Feature | Description |
|---|---|
| Age | Customer age (18–69) |
| Tenure_Months | How long they've been a customer |
| Monthly_Fee | Monthly bill amount ($20–$120) |
| Num_Products | Number of products subscribed |
| Support_Calls | Number of support tickets raised |
| Satisfaction_Score | Rating 1–5 |
| Has_Contract | 1 = has contract, 0 = month-to-month |
| Internet_GB | Monthly data usage (GB) |

---

## 🔄 ML Pipeline

### 1. Preprocessing
- Train/Test split: **80% / 20%** with stratification
- Feature scaling with `StandardScaler` (for Logistic Regression)

### 2. Models Trained
| Model | Key Hyperparameters |
|---|---|
| Logistic Regression | max_iter=1000 |
| Decision Tree | max_depth=6 |
| Random Forest | n_estimators=100, max_depth=8 |

### 3. Evaluation Metrics
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC Score
- 5-Fold Cross-Validation
- Confusion Matrix

---

## 📈 Results

| Model | Accuracy | ROC-AUC | CV Accuracy |
|---|---|---|---|
| Logistic Regression | 77.5% | 0.696 | 80.0% ± 1.4% |
| Decision Tree | 74.0% | 0.571 | 75.3% ± 1.7% |
| **Random Forest** | **77.0%** | **0.707** | **78.4% ± 1.3%** |

🏆 **Best Model: Random Forest** (highest ROC-AUC = 0.707)

### Top Predictive Features (Random Forest)
1. Satisfaction Score
2. Monthly Fee
3. Support Calls
4. Tenure Months
5. Has Contract

### Key Insights
- Customers with **satisfaction ≤ 2** churn at 3x the average rate
- **Month-to-month** customers (no contract) churn significantly more
- **New customers (0–12 months)** have the highest churn risk
- Higher support call frequency = stronger churn signal

---

## ▶️ How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python predictive_modeling.py
```

Outputs: `ml_dashboard.png` and `churn_dataset.csv`

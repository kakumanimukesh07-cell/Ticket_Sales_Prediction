# 🎟️ Ticket Sales Prediction

---

## 📌 Project Overview

Binary classification task to predict whether a ticket sale will be **successful (1)** or **unsuccessful (0)**.

| Property | Value |
|---|---|
| Total Records | 87,999 |
| Predictor Variables | 90 (numerical) |
| Response Variable | Binary (0 = unsuccessful, 1 = successful) |
| Held-out Test Records | 22,000 |
---

## 📁 Repository Structure

```
ticket-sales-prediction/
│
├── Ticket_Sales_Prediction.ipynb   ← Main notebook (all deliverables)
│
├── data/                           ← Place your CSV files here (not tracked by git)
│   ├── Ticket_Sales_Project.csv
│   └── Ticket_Sales_Testing_Data.csv
│
├── models/                         ← Saved preprocessing objects & model artifacts
│   ├── winsorization_bounds.pkl
│   └── standard_scaler.pkl
│
├── outputs/                        ← Generated plots and prediction CSV
│   ├── response_distribution.png
│   ├── feature_histograms.png
│   ├── correlation_heatmap.png
│   ├── model_comparison.png
│   └── Team10_Predictions.csv
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/ticket-sales-prediction.git
cd ticket-sales-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add the data files
Place your CSV files inside the `data/` folder:
```
data/Ticket_Sales_Project.csv
data/Ticket_Sales_Testing_Data.csv
```

### 4. Run the notebook
```bash
jupyter notebook Ticket_Sales_Prediction.ipynb
```
Run all cells top-to-bottom (**Kernel → Restart & Run All**).

---

## 🔬 Methodology

### Preprocessing Pipeline
| Step | Technique | Reason |
|---|---|---|
| Outlier handling | Winsorization (1st/99th percentile) | Caps extremes without data loss |
| Feature scaling | StandardScaler | Ensures equal feature weight during training |
| Class imbalance | None (minimal imbalance) | SMOTE evaluated but not needed |

### Models Evaluated

| Model | Test Accuracy | ROC-AUC | Macro F1 |
|---|---|---|---|
| Logistic Regression | 0.7339 | 0.80 | 0.73 |
| Random Forest | 0.7229 | 0.80 | 0.72 |
| XGBoost | 0.7420 | 0.82 | 0.74 |
| **MLP** ✅ | **0.7541** | **0.83** | **0.75** |

### ✅ Selected Model: MLP (Multi-Layer Perceptron)
- Highest test accuracy (0.7541) across all deliverables
- Smallest train/test accuracy gap (0.015) — best generalisation
- Architecture: two hidden layers (64 → 32 neurons) with early stopping

---

## 📊 Key Findings

- **Class balance:** ~54% unsuccessful (0) vs ~46% successful (1) — mild imbalance, no SMOTE needed
- **Correlated features:** X20–X22 (0.87), X18–X23 (0.86), X16–X23 (0.86), and X16–X18 (0.82) showed high correlation — candidates for PCA in future work
- **Skewed features:** X16, X21, X22 are right-skewed; Winsorization improved model stability
- **Best preprocessing:** Conservative Winsorization (1st/99th) without Yeo-Johnson transformation generalised better than aggressive preprocessing

---

## 📦 Requirements

See `requirements.txt`. Core dependencies:
- Python 3.8+
- scikit-learn, xgboost, imbalanced-learn
- pandas, numpy, matplotlib, seaborn, joblib

---


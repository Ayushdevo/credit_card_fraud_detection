# 💳 Credit Card Fraud Detection

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)

**An end-to-end ML pipeline to detect fraudulent credit card transactions using classical ML and deep learning — built for portfolio demonstration.**

[📊 Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) · [📁 Project Structure](#-project-structure) · [🚀 Getting Started](#-getting-started)

</div>

---

## 📌 Problem Statement

Credit card fraud causes **billions of dollars in losses annually**. The challenge is extreme **class imbalance** — fraudulent transactions make up only **0.17%** of all transactions — making standard accuracy metrics misleading.

This project:
- Handles severe class imbalance using **SMOTE** on training rows only
- Trains and compares **4 models**: Logistic Regression, Random Forest, XGBoost, Neural Network
- Evaluates with **fraud-appropriate metrics**: AUC-ROC, Precision-Recall, F1-Score
- Tunes the **decision threshold** on validation F1 before reporting its precision and recall on the test set

---

## 📊 Dataset

| Property | Detail |
|---|---|
| Source | [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| Transactions | 284,807 |
| Fraud Cases | 492 (0.17%) |
| Features | V1–V28 (PCA-transformed), `Amount`, `Time` |
| Target | `Class` (0 = Legitimate, 1 = Fraud) |

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.10+ |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| ML Models | Scikit-learn, XGBoost |
| Deep Learning | TensorFlow / Keras |
| Imbalance Handling | imbalanced-learn (SMOTE) |
| Environment | Kaggle Notebooks (GPU) |

---

## Evaluation protocol

Open [the corrected notebook](credit_card_fraud_detection.ipynb). It uses stratified 60% training, 20% validation and 20% test splits. The scaler and SMOTE are fitted on training data only. Validation drives early stopping and the XGBoost threshold sweep; the test set is never used for either.

The extensionless `credit-card-fraud-detection` file is the historical exploratory run. Its preprocessing and threshold sweep are not directly comparable to this holdout design. Run the corrected notebook to generate fresh metrics; no new numeric results are claimed here.

## Run on Kaggle or locally

On Kaggle, add the public `creditcardfraud` dataset and import `credit_card_fraud_detection.ipynb`. If more than one matching CSV is attached, set `FRAUD_DATA_PATH` to the chosen path. Locally, put `creditcard.csv` next to the notebook or set that environment variable before starting Jupyter.

```sh
python -m pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn xgboost tensorflow joblib jupyter
jupyter notebook credit_card_fraud_detection.ipynb
```

The comparison table reports test metrics at a fixed 0.5 threshold. The threshold section reports validation F1 and then test precision and recall at the chosen threshold. This stratified benchmark is a portfolio experiment, not production validation or a chronological backtest.

### Optional alert-budget evaluation

For an offline experiment using **validation** probabilities, call
`alert_budget_threshold(y_val, validation_scores, max_alert_rate=0.05)`
from `alert_budget.py`. The function considers complete score ties, maximizes empirical
recall within the specified alert-rate limit and returns the counts, threshold and
precision/recall; `None` means no alerts. Apply any selected threshold unchanged to
held-out test scores using `evaluate_alert_threshold(y_test, test_scores, result["threshold"])`
(where `result` is the validation-budget report). Test alert rates may exceed the
validation budget; the function does not reselect the threshold. The example budget is illustrative,
not a recommendation for real transaction decisions.

## 🚧 Future Improvements

- [ ] SHAP values for model explainability
- [ ] Optuna for automated hyperparameter tuning  
- [ ] Stacking ensemble (XGBoost + Neural Network)
- [ ] Real-time scoring API with FastAPI
- [ ] Concept drift detection for production

---

## 🙏 Acknowledgements

- Dataset by [Machine Learning Group – ULB](https://mlg.ulb.ac.be/) via Kaggle

---

<div align="center">Made with ❤️ for portfolio purposes · Give it a ⭐ if useful!</div>

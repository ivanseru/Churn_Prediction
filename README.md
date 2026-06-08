# Telco Customer Churn Prediction

End-to-end machine learning pipeline to predict customer churn on the IBM Telco dataset.

## Improvements over baseline

| Area | Baseline | This Repo |
|---|---|---|
| Feature engineering | Gender cross-features | Service bundles, tenure segments, spend patterns, risk indicators |
| Class imbalance | SMOTE only | SMOTE-Tomek (combined) — applied to training fold only |
| Hyperparameter tuning | Fixed defaults | Optuna Bayesian optimisation (60 trials per model) |
| Models | XGB, LGBM, RF, DT | XGB, LGBM, **CatBoost**, RF |
| Ensembles | Stacking only | Soft-voting **+** Stacking (LR meta-learner, CV out-of-fold) |
| Evaluation metric | Accuracy | ROC-AUC, PR-AUC, F1, calibration |
| Explainability | None | SHAP global + local (waterfall) |

## Project structure

```
Churn_Prediction/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── src/
│   ├── feature_engineering.py   # load, engineer, encode, scale
│   ├── models.py                # Optuna tuning + ensemble builders
│   ├── evaluate.py              # metrics, plots, SHAP
│   └── train.py                 # end-to-end training script
├── notebooks/
│   └── Churn_Prediction_Improved.ipynb
├── models/                      # saved .joblib files (created on run)
└── requirements.txt
```

## Quick start

```bash
pip install -r requirements.txt
python src/train.py
```

Or open `notebooks/Churn_Prediction_Improved.ipynb` for the interactive walkthrough.

## Dataset

IBM Telco Customer Churn — 7,043 customers, 20 features, ~26% churn rate.  
Source: [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

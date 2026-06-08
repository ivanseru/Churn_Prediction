"""
Main training script — runs full pipeline:
  1. Feature engineering
  2. SMOTE-Tomek resampling
  3. Optuna hyperparameter tuning for XGB / LGBM / CatBoost / RF
  4. Soft-voting and stacking ensembles
  5. Evaluation with ROC-AUC, PR-AUC, F1, confusion matrix, SHAP
  6. Model persistence
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from feature_engineering import prepare_dataset
from models import (
    resample,
    tune_xgb, tune_lgbm, tune_catboost, tune_rf,
    build_voting_ensemble, build_stacking_ensemble,
    save_model,
)
from evaluate import full_report, plot_roc_pr, plot_confusion_matrix, shap_analysis, compare_models

DATA_PATH = Path(__file__).parent.parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODELS_DIR = Path(__file__).parent.parent / "models"
N_TRIALS_BOOST = 60
N_TRIALS_RF = 40
N_TRIALS_CAT = 40
TEST_SIZE = 0.2
SEED = 42


def main():
    print("── Loading & engineering features ──────────────────────")
    X, y, scaler = prepare_dataset(str(DATA_PATH))
    print(f"Dataset shape: {X.shape}, Churn rate: {y.mean():.2%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )

    print("\n── Resampling with SMOTE-Tomek ──────────────────────────")
    X_res, y_res = resample(X_train, y_train)
    print(f"After resampling: {X_res.shape}, Churn rate: {y_res.mean():.2%}")

    print("\n── Tuning XGBoost ───────────────────────────────────────")
    xgb, xgb_cv = tune_xgb(X_res, y_res, n_trials=N_TRIALS_BOOST)
    xgb.fit(X_res, y_res)
    print(f"Best XGB CV AUC: {xgb_cv:.4f}")

    print("\n── Tuning LightGBM ──────────────────────────────────────")
    lgbm, lgbm_cv = tune_lgbm(X_res, y_res, n_trials=N_TRIALS_BOOST)
    lgbm.fit(X_res, y_res)
    print(f"Best LGBM CV AUC: {lgbm_cv:.4f}")

    print("\n── Tuning CatBoost ──────────────────────────────────────")
    cat, cat_cv = tune_catboost(X_res, y_res, n_trials=N_TRIALS_CAT)
    cat.fit(X_res, y_res)
    print(f"Best CatBoost CV AUC: {cat_cv:.4f}")

    print("\n── Tuning Random Forest ─────────────────────────────────")
    rf, rf_cv = tune_rf(X_res, y_res, n_trials=N_TRIALS_RF)
    rf.fit(X_res, y_res)
    print(f"Best RF CV AUC: {rf_cv:.4f}")

    print("\n── Building ensembles ───────────────────────────────────")
    voting = build_voting_ensemble(xgb, lgbm, cat, rf)
    voting.fit(X_res, y_res)

    stacking = build_stacking_ensemble(xgb, lgbm, cat, rf)
    stacking.fit(X_res, y_res)

    print("\n── Evaluation on held-out test set ──────────────────────")
    results = []
    models = {
        "XGBoost": xgb,
        "LightGBM": lgbm,
        "CatBoost": cat,
        "RandomForest": rf,
        "VotingEnsemble": voting,
        "StackingEnsemble": stacking,
    }
    for name, model in models.items():
        results.append(full_report(model, X_test, y_test, name))

    fig_roc, _ = compare_models(results)
    fig_roc.savefig(MODELS_DIR / "model_comparison.png", dpi=150, bbox_inches="tight")

    fig_rp = plot_roc_pr(models, X_test, y_test)
    fig_rp.savefig(MODELS_DIR / "roc_pr_curves.png", dpi=150, bbox_inches="tight")

    for name, model in [("XGBoost", xgb), ("LightGBM", lgbm), ("CatBoost", cat)]:
        shap_analysis(model, X_res, X_test, model_name=name)

    print("\n── Saving models ────────────────────────────────────────")
    for name, model in models.items():
        save_model(model, name, directory=str(MODELS_DIR))

    print("\nDone.")


if __name__ == "__main__":
    main()

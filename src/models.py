import numpy as np
import optuna
import joblib
from pathlib import Path

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.combine import SMOTETomek
from imblearn.pipeline import Pipeline as ImbPipeline

optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def resample(X_train, y_train):
    smt = SMOTETomek(random_state=SEED)
    return smt.fit_resample(X_train, y_train)


def _cv_auc(estimator, X, y):
    scores = cross_val_score(estimator, X, y, cv=CV, scoring="roc_auc", n_jobs=-1)
    return scores.mean()


# ── XGBoost ────────────────────────────────────────────────────────────────────

def tune_xgb(X, y, n_trials=60):
    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 200, 1000),
            max_depth=trial.suggest_int("max_depth", 3, 8),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 10),
            gamma=trial.suggest_float("gamma", 0, 0.5),
            reg_alpha=trial.suggest_float("reg_alpha", 0, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 0.5, 2.0),
            scale_pos_weight=trial.suggest_float("scale_pos_weight", 1.0, 3.0),
            eval_metric="auc",
            use_label_encoder=False,
            random_state=SEED,
            n_jobs=-1,
        )
        model = XGBClassifier(**params)
        return _cv_auc(model, X, y)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    best = XGBClassifier(
        **study.best_params,
        eval_metric="auc",
        use_label_encoder=False,
        random_state=SEED,
        n_jobs=-1,
    )
    return best, study.best_value


# ── LightGBM ───────────────────────────────────────────────────────────────────

def tune_lgbm(X, y, n_trials=60):
    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 200, 1000),
            max_depth=trial.suggest_int("max_depth", 3, 8),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            num_leaves=trial.suggest_int("num_leaves", 20, 150),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 50),
            reg_alpha=trial.suggest_float("reg_alpha", 0, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 0.5, 2.0),
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
        )
        model = LGBMClassifier(**params)
        return _cv_auc(model, X, y)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    best = LGBMClassifier(
        **study.best_params,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    return best, study.best_value


# ── CatBoost ───────────────────────────────────────────────────────────────────

def tune_catboost(X, y, n_trials=40):
    def objective(trial):
        params = dict(
            iterations=trial.suggest_int("iterations", 300, 1000),
            depth=trial.suggest_int("depth", 3, 8),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1, 10),
            border_count=trial.suggest_int("border_count", 32, 255),
            bagging_temperature=trial.suggest_float("bagging_temperature", 0, 1),
            auto_class_weights="Balanced",
            eval_metric="AUC",
            random_seed=SEED,
            verbose=False,
        )
        model = CatBoostClassifier(**params)
        return _cv_auc(model, X, y)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    best = CatBoostClassifier(
        **study.best_params,
        auto_class_weights="Balanced",
        eval_metric="AUC",
        random_seed=SEED,
        verbose=False,
    )
    return best, study.best_value


# ── Random Forest ──────────────────────────────────────────────────────────────

def tune_rf(X, y, n_trials=40):
    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 600),
            max_depth=trial.suggest_int("max_depth", 3, 12),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
            max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        )
        model = RandomForestClassifier(**params)
        return _cv_auc(model, X, y)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    best = RandomForestClassifier(
        **study.best_params,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    return best, study.best_value


# ── Ensemble builders ──────────────────────────────────────────────────────────

def build_voting_ensemble(xgb, lgbm, catboost, rf):
    return VotingClassifier(
        estimators=[
            ("xgb", xgb),
            ("lgbm", lgbm),
            ("catboost", catboost),
            ("rf", rf),
        ],
        voting="soft",
        n_jobs=-1,
    )


def build_stacking_ensemble(xgb, lgbm, catboost, rf):
    meta = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)
    return StackingClassifier(
        estimators=[
            ("xgb", xgb),
            ("lgbm", lgbm),
            ("catboost", catboost),
            ("rf", rf),
        ],
        final_estimator=meta,
        cv=CV,
        passthrough=False,
        n_jobs=-1,
    )


# ── Persist ────────────────────────────────────────────────────────────────────

def save_model(model, name: str, directory: str = "models"):
    Path(directory).mkdir(parents=True, exist_ok=True)
    path = Path(directory) / f"{name}.joblib"
    joblib.dump(model, path)
    print(f"Saved {name} → {path}")
    return path

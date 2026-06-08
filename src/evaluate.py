import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import shap
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_curve,
    ConfusionMatrixDisplay,
)
from sklearn.calibration import calibration_curve

PALETTE = {"0": "#4C9BE8", "1": "#E8694C"}


def full_report(model, X_test, y_test, model_name: str = "Model"):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred)

    print(f"\n{'='*55}")
    print(f"  {model_name}")
    print(f"{'='*55}")
    print(f"  ROC-AUC        : {auc:.4f}")
    print(f"  Avg Precision  : {ap:.4f}")
    print(f"  F1 Score       : {f1:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Stayed', 'Churned'])}")

    return {"model": model_name, "ROC-AUC": auc, "Avg-Precision": ap, "F1": f1}


def plot_roc_pr(models_dict: dict, X_test, y_test, figsize=(14, 5)):
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    for name, model in models_dict.items():
        y_prob = model.predict_proba(X_test)[:, 1]

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", lw=2)

        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        axes[1].plot(rec, prec, label=f"{name} (AP={ap:.3f})", lw=2)

    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set(title="ROC Curve", xlabel="False Positive Rate", ylabel="True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8)

    axes[1].axhline(y=y_test.mean(), color="k", linestyle="--", lw=1, label="Baseline")
    axes[1].set(title="Precision-Recall Curve", xlabel="Recall", ylabel="Precision")
    axes[1].legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    return fig


def plot_confusion_matrix(model, X_test, y_test, model_name: str = "Model"):
    cm = confusion_matrix(y_test, model.predict(X_test))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Stayed", "Churned"])
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    return fig


def plot_feature_importance(model, feature_names, top_n=20, model_name="Model"):
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        print(f"{model_name}: no feature_importances_ attribute")
        return None

    fi = (
        pd.Series(importances, index=feature_names)
        .sort_values(ascending=False)
        .head(top_n)
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    fi.sort_values().plot.barh(ax=ax, color="#4C9BE8", edgecolor="white")
    ax.set_title(f"Top {top_n} Feature Importances — {model_name}")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    return fig


def shap_analysis(model, X_train, X_test, model_name="Model", max_display=20):
    print(f"\nComputing SHAP values for {model_name}...")
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)

        if isinstance(shap_values, list):
            sv = shap_values[1]
        else:
            sv = shap_values

        print(f"  Summary plot:")
        shap.summary_plot(sv, X_test, max_display=max_display, show=False)
        plt.title(f"SHAP Summary — {model_name}")
        plt.tight_layout()
        plt.show()

        print(f"  Bar plot:")
        shap.summary_plot(sv, X_test, plot_type="bar", max_display=max_display, show=False)
        plt.title(f"SHAP Feature Importance — {model_name}")
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"  SHAP failed for {model_name}: {e}")


def compare_models(results: list):
    df = pd.DataFrame(results).set_index("model").sort_values("ROC-AUC", ascending=False)
    print("\n" + "="*55)
    print("  Model Comparison")
    print("="*55)
    print(df.to_string())

    fig, ax = plt.subplots(figsize=(10, 4))
    df[["ROC-AUC", "Avg-Precision", "F1"]].plot.bar(ax=ax, colormap="tab10", edgecolor="white")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Model Performance Comparison")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    ax.legend(loc="lower right")
    plt.tight_layout()
    return fig, df

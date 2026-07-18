import os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    matthews_corrcoef, average_precision_score, f1_score,
    accuracy_score, precision_score, recall_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix
)
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings("ignore")

os.makedirs("results", exist_ok=True)
os.makedirs("results/plots", exist_ok=True)
LOG_PATH = "results/baseline_log.txt"
open(LOG_PATH, "w").close()

def log(msg):
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(msg + "\n")
    print(msg)

log("=" * 70)
log("Baseline 实验日志")
log("=" * 70)

# ==================== 评估函数 ====================
def evaluate(y_true, y_pred, y_prob):
    return {
        "MCC":      matthews_corrcoef(y_true, y_pred),
        "AUPRC":    average_precision_score(y_true, y_prob),
        "AUROC":    roc_auc_score(y_true, y_prob),
        "F1":       f1_score(y_true, y_pred),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision":precision_score(y_true, y_pred, zero_division=0),
        "Recall":   recall_score(y_true, y_pred, zero_division=0),
    }

def get_XY(fold, feature_name):
    train_df = pd.read_csv(f"data/splits/fold{fold}_train.csv")
    val_df   = pd.read_csv(f"data/splits/fold{fold}_val.csv")
    feat_df  = pd.read_csv(f"features/{feature_name}.csv").set_index("id")
    X_train  = feat_df.loc[train_df["id"].values].drop(columns=["label"]).values.astype(np.float32)
    y_train  = train_df["label"].values
    X_val    = feat_df.loc[val_df["id"].values].drop(columns=["label"]).values.astype(np.float32)
    y_val    = val_df["label"].values
    scaler   = StandardScaler()
    X_train  = scaler.fit_transform(X_train)
    X_val    = scaler.transform(X_val)
    return X_train, y_train, X_val, y_val

# ==================== 可视化函数 ====================
def plot_roc_pr(all_folds_data, model_name, feature_name):
    """画ROC曲线和PR曲线，每条线是一折"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"{model_name} + {feature_name}", fontsize=14, fontweight="bold")

    colors = ["#e74c3c","#3498db","#2ecc71","#f39c12","#9b59b6"]

    # ---- ROC曲线 ----
    ax = axes[0]
    mean_auroc_list = []
    for i, (y_true, y_prob) in enumerate(all_folds_data):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auroc = roc_auc_score(y_true, y_prob)
        mean_auroc_list.append(auroc)
        ax.plot(fpr, tpr, color=colors[i], alpha=0.7, label=f"Fold {i} (AUC={auroc:.3f})")
    ax.plot([0,1],[0,1],"k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve (mean AUC={np.mean(mean_auroc_list):.3f})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ---- PR曲线 ----
    ax = axes[1]
    mean_auprc_list = []
    for i, (y_true, y_prob) in enumerate(all_folds_data):
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        auprc = average_precision_score(y_true, y_prob)
        mean_auprc_list.append(auprc)
        ax.plot(rec, prec, color=colors[i], alpha=0.7, label=f"Fold {i} (AP={auprc:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"PR Curve (mean AP={np.mean(mean_auprc_list):.3f})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ---- 混淆矩阵（最后一折）----
    ax = axes[2]
    y_true, y_prob = all_folds_data[-1]
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["Pred NEG","Pred POS"])
    ax.set_yticklabels(["True NEG","True POS"])
    for r in range(2):
        for c in range(2):
            ax.text(c, r, str(cm[r,c]), ha="center", va="center",
                    fontsize=16, color="white" if cm[r,c] > cm.max()/2 else "black")
    ax.set_title("Confusion Matrix (Fold 4)")
    plt.colorbar(im, ax=ax)

    plt.tight_layout()
    save_path = f"results/plots/{model_name}_{feature_name}.png"
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    log(f"  📊 图表保存至 {save_path}")


def plot_mlp_training_curve(epoch_metrics_per_fold, model_name, feature_name):
    """画MLP每个epoch的训练曲线"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"{model_name} + {feature_name} Training Curve", fontsize=14, fontweight="bold")

    colors  = ["#e74c3c","#3498db","#2ecc71","#f39c12","#9b59b6"]
    metrics = ["MCC", "AUROC", "F1"]

    for ax_idx, metric in enumerate(metrics):
        ax = axes[ax_idx]
        for fold_idx, epoch_data in enumerate(epoch_metrics_per_fold):
            vals = [ep[metric] for ep in epoch_data]
            ax.plot(range(1, len(vals)+1), vals,
                    color=colors[fold_idx], marker="o", markersize=3,
                    label=f"Fold {fold_idx}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric)
        ax.set_title(metric)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    save_path = f"results/plots/{model_name}_{feature_name}_curve.png"
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    log(f"  📊 训练曲线保存至 {save_path}")


# ==================== 普通模型（RF/SVM/XGBoost）====================
def run_cv_static(model_name, model_fn, feature_name):
    log(f"\n{'─'*60}")
    log(f"模型: {model_name}  特征: {feature_name}")
    log(f"{'─'*60}")

    all_metrics   = {k: [] for k in ["MCC","AUPRC","AUROC","F1","Accuracy","Precision","Recall"]}
    all_folds_data = []

    for fold in range(5):
        X_train, y_train, X_val, y_val = get_XY(fold, feature_name)
        model   = model_fn()
        model.fit(X_train, y_train)
        y_pred  = model.predict(X_val)
        y_prob  = model.predict_proba(X_val)[:, 1]
        metrics = evaluate(y_val, y_pred, y_prob)
        all_folds_data.append((y_val, y_prob))

        for k, v in metrics.items():
            all_metrics[k].append(v)

        log(f"  Fold {fold}: " + "  ".join([f"{k}={v:.4f}" for k,v in metrics.items()]))

    log(f"  {'─'*40}")
    summary = {k: f"{np.mean(v):.4f}±{np.std(v):.4f}" for k, v in all_metrics.items()}
    log("  平均: " + "  ".join([f"{k}={v}" for k,v in summary.items()]))

    plot_roc_pr(all_folds_data, model_name, feature_name)

    return {"Model": model_name, "Feature": feature_name,
            **summary, "MCC_mean": np.mean(all_metrics["MCC"])}


# ==================== MLP（有epochs）====================
def run_cv_mlp(feature_name, epochs=20):
    model_name = "MLP"
    log(f"\n{'─'*60}")
    log(f"模型: {model_name}  特征: {feature_name}  epochs={epochs}")
    log(f"{'─'*60}")

    all_metrics        = {k: [] for k in ["MCC","AUPRC","AUROC","F1","Accuracy","Precision","Recall"]}
    all_folds_data     = []
    epoch_metrics_per_fold = []

    for fold in range(5):
        X_train, y_train, X_val, y_val = get_XY(fold, feature_name)
        log(f"\n  [Fold {fold}]")

        model = MLPClassifier(
            hidden_layer_sizes=(256, 128),
            activation="relu", max_iter=1,
            warm_start=True, random_state=42,
            learning_rate_init=1e-3,
        )

        epoch_data  = []
        best_mcc    = -1
        best_epoch  = 0
        best_y_prob = None

        for ep in range(1, epochs + 1):
            model.fit(X_train, y_train)
            y_pred  = model.predict(X_val)
            y_prob  = model.predict_proba(X_val)[:, 1]
            metrics = evaluate(y_val, y_pred, y_prob)
            epoch_data.append(metrics)
            log(f"    Epoch {ep:02d}: " + "  ".join([f"{k}={v:.4f}" for k,v in metrics.items()]))

            if metrics["MCC"] > best_mcc:
                best_mcc    = metrics["MCC"]
                best_epoch  = ep
                best_y_prob = y_prob.copy()

        log(f"  → Fold {fold} 最佳Epoch: {best_epoch}（MCC={best_mcc:.4f}）")
        epoch_metrics_per_fold.append(epoch_data)
        all_folds_data.append((y_val, best_y_prob))

        best_metrics = epoch_data[best_epoch - 1]
        for k, v in best_metrics.items():
            all_metrics[k].append(v)

    log(f"\n  {'─'*40}")
    summary = {k: f"{np.mean(v):.4f}±{np.std(v):.4f}" for k, v in all_metrics.items()}
    log("  5折平均: " + "  ".join([f"{k}={v}" for k,v in summary.items()]))

    plot_roc_pr(all_folds_data, model_name, feature_name)
    plot_mlp_training_curve(epoch_metrics_per_fold, model_name, feature_name)

    return {"Model": model_name, "Feature": feature_name,
            **summary, "MCC_mean": np.mean(all_metrics["MCC"])}


# ==================== 运行 ====================
static_models = {
    "RF": lambda: RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
    "SVM": lambda: SVC(
        kernel="rbf", class_weight="balanced", probability=True, random_state=42),
    "XGBoost": lambda: XGBClassifier(
        n_estimators=200, scale_pos_weight=3,
        random_state=42, n_jobs=-1, eval_metric="logloss", verbosity=0),
}

features    = ["AAC", "DPC", "PAAC", "CTDC", "Physicochemical", "ALL_traditional", "ESM2", "ESM2_ALL"]
all_results = []

for feat_name in features:
    for model_name, model_fn in static_models.items():
        result = run_cv_static(model_name, model_fn, feat_name)
        all_results.append(result)

for feat_name in features:
    result = run_cv_mlp(feat_name, epochs=20)
    all_results.append(result)

# ==================== 汇总 ====================
results_df = pd.DataFrame(all_results).sort_values("MCC_mean", ascending=False).drop(columns=["MCC_mean"])
results_df.to_csv("results/baseline_results.csv", index=False)

log("\n" + "="*70)
log("最终汇总（按MCC排序）")
log("="*70)
log(results_df.to_string(index=False))
log("\n✅ 日志: results/baseline_log.txt")
log("✅ 表格: results/baseline_results.csv")
log("✅ 图表: results/plots/")
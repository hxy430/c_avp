import os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    matthews_corrcoef, average_precision_score,
    f1_score, accuracy_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
    precision_recall_curve, confusion_matrix
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

os.makedirs("results", exist_ok=True)
os.makedirs("results/plots", exist_ok=True)
os.makedirs("models/checkpoints", exist_ok=True)
LOG_PATH = "results/cavp_log.txt"
open(LOG_PATH, "w").close()

def log(msg):
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(msg + "\n")
    print(msg)

# ==================== 数据增强 ====================
AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")

def augment_sequence(seq, mask_ratio=0.05):
    seq = list(seq)
    n_mask = max(1, int(len(seq) * mask_ratio))
    positions = np.random.choice(len(seq), n_mask, replace=False)
    for p in positions:
        seq[p] = np.random.choice(AMINO_ACIDS)
    return "".join(seq)

# ==================== 模型定义 ====================
class MLPEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, proj_dim=128, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


class MLPClassifier(nn.Module):
    def __init__(self, input_dim=128, hidden_dim=64, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class CAVP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder    = MLPEncoder(input_dim, hidden_dim=512, proj_dim=128)
        self.classifier = MLPClassifier(input_dim=128, hidden_dim=64)

    def forward(self, x, x_aug=None):
        z      = self.encoder(x)
        z_aug  = self.encoder(x_aug) if x_aug is not None else None
        prob   = self.classifier(z)
        return z, z_aug, prob

# ==================== SupCon Loss ====================
class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z, z_aug, labels):
        B      = z.shape[0]
        all_z  = torch.cat([z, z_aug], dim=0)
        labels = torch.cat([labels, labels], dim=0)
        sim    = torch.mm(all_z, all_z.T) / self.temperature
        mask_self = ~torch.eye(2*B, dtype=torch.bool, device=z.device)
        label_eq  = labels.unsqueeze(0) == labels.unsqueeze(1)
        pos_mask  = label_eq & mask_self
        exp_sim   = torch.exp(sim) * mask_self
        log_prob  = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)
        loss = -(log_prob * pos_mask).sum(dim=1) / pos_mask.sum(dim=1).clamp(min=1)
        return loss.mean()

# ==================== 数据加载 ====================
def get_XY(fold, feature_name="ESM2"):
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
    return X_train, y_train, X_val, y_val, scaler

def get_sequences(fold):
    train_df = pd.read_csv(f"data/splits/fold{fold}_train.csv")
    val_df   = pd.read_csv(f"data/splits/fold{fold}_val.csv")
    return train_df["sequence"].tolist(), val_df["sequence"].tolist()

# ==================== 可视化 ====================
def plot_results(all_folds_data, epoch_metrics_per_fold, feature_name):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"C-AVP + {feature_name}", fontsize=14, fontweight="bold")
    colors = ["#e74c3c","#3498db","#2ecc71","#f39c12","#9b59b6"]

    # ROC曲线
    ax = axes[0][0]
    for i, (y_true, y_prob) in enumerate(all_folds_data):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auroc = roc_auc_score(y_true, y_prob)
        ax.plot(fpr, tpr, color=colors[i], alpha=0.7, label=f"Fold {i} ({auroc:.3f})")
    ax.plot([0,1],[0,1],"k--", alpha=0.4)
    ax.set_title("ROC Curve"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # PR曲线
    ax = axes[0][1]
    for i, (y_true, y_prob) in enumerate(all_folds_data):
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        ax.plot(rec, prec, color=colors[i], alpha=0.7, label=f"Fold {i} ({ap:.3f})")
    ax.set_title("PR Curve"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # 混淆矩阵
    ax = axes[0][2]
    y_true, y_prob = all_folds_data[-1]
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["Pred NEG","Pred POS"])
    ax.set_yticklabels(["True NEG","True POS"])
    for r in range(2):
        for c in range(2):
            ax.text(c, r, str(cm[r,c]), ha="center", va="center", fontsize=16,
                    color="white" if cm[r,c] > cm.max()/2 else "black")
    ax.set_title("Confusion Matrix (Fold 4)")
    plt.colorbar(im, ax=ax)

    # 训练曲线
    for ax_idx, metric in enumerate(["MCC", "AUROC", "F1"]):
        ax = axes[1][ax_idx]
        for fold_idx, epoch_data in enumerate(epoch_metrics_per_fold):
            vals = [ep[metric] for ep in epoch_data]
            ax.plot(range(1, len(vals)+1), vals, color=colors[fold_idx],
                    marker="o", markersize=3, label=f"Fold {fold_idx}")
        ax.set_xlabel("Epoch"); ax.set_ylabel(metric)
        ax.set_title(f"{metric} per Epoch")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    path = f"results/plots/CAVP_{feature_name}.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    log(f"  📊 图表保存至 {path}")

# ==================== 训练 ====================
def train_cavp(feature_name="ESM2", epochs=50, lr=1e-3, batch_size=64,
               alpha=0.5, temperature=0.07):

    log(f"\n{'='*65}")
    log(f"C-AVP 模型  特征={feature_name}  epochs={epochs}")
    log(f"{'='*65}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"使用设备: {device}")

    all_metrics        = {k: [] for k in ["MCC","AUPRC","AUROC","F1","Accuracy","Precision","Recall"]}
    all_folds_data     = []
    epoch_metrics_per_fold = []

    for fold in range(5):
        X_train, y_train, X_val, y_val, scaler = get_XY(fold, feature_name)
        train_seqs, _ = get_sequences(fold)
        input_dim     = X_train.shape[1]

        log(f"\n  [Fold {fold}]  训练={len(X_train)}  验证={len(X_val)}  特征维度={input_dim}")

        model     = CAVP(input_dim).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        supcon    = SupConLoss(temperature=temperature)
        pos_weight = torch.tensor([3.0]).to(device)

        epoch_data  = []
        best_mcc    = -1
        best_epoch  = 0
        best_y_prob = None

        for ep in range(1, epochs + 1):
            # ---- 训练 ----
            model.train()
            idx = np.random.permutation(len(X_train))

            for start in range(0, len(idx), batch_size):
                batch_idx = idx[start:start+batch_size]
                x_b       = torch.tensor(X_train[batch_idx]).to(device)
                y_b       = torch.tensor(y_train[batch_idx], dtype=torch.float32).to(device)

                # 生成增强序列的特征（用序列增强后重新算传统特征，或直接加噪声）
                noise     = torch.randn_like(x_b) * 0.01
                x_aug_b   = x_b + noise

                z, z_aug, prob = model(x_b, x_aug_b)

                loss_con = supcon(z, z_aug, y_b.long())
                loss_cls = F.binary_cross_entropy(
                    prob, y_b,
                    weight=torch.where(y_b==1, pos_weight, torch.ones_like(y_b))
                )
                loss = alpha * loss_con + (1 - alpha) * loss_cls

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            scheduler.step()

            # ---- 验证 ----
            model.eval()
            with torch.no_grad():
                x_val_t   = torch.tensor(X_val).to(device)
                _, _, prob = model(x_val_t)
                y_prob     = prob.cpu().numpy()

            y_pred  = (y_prob >= 0.5).astype(int)
            metrics = {
                "MCC":       matthews_corrcoef(y_val, y_pred),
                "AUPRC":     average_precision_score(y_val, y_prob),
                "AUROC":     roc_auc_score(y_val, y_prob),
                "F1":        f1_score(y_val, y_pred),
                "Accuracy":  accuracy_score(y_val, y_pred),
                "Precision": precision_score(y_val, y_pred, zero_division=0),
                "Recall":    recall_score(y_val, y_pred, zero_division=0),
            }
            epoch_data.append(metrics)
            log(f"    Epoch {ep:02d}: " + "  ".join([f"{k}={v:.4f}" for k,v in metrics.items()]))

            if metrics["MCC"] > best_mcc:
                best_mcc    = metrics["MCC"]
                best_epoch  = ep
                best_y_prob = y_prob.copy()
                torch.save(model.state_dict(), f"models/checkpoints/cavp_fold{fold}.pt")

        log(f"  → Fold {fold} 最佳Epoch: {best_epoch}（MCC={best_mcc:.4f}）")
        epoch_metrics_per_fold.append(epoch_data)
        all_folds_data.append((y_val, best_y_prob))

        best_metrics = epoch_data[best_epoch - 1]
        for k, v in best_metrics.items():
            all_metrics[k].append(v)

    # ---- 汇总 ----
    log(f"\n{'─'*65}")
    summary = {k: f"{np.mean(v):.4f}±{np.std(v):.4f}" for k, v in all_metrics.items()}
    log("C-AVP 5折平均: " + "  ".join([f"{k}={v}" for k,v in summary.items()]))

    plot_results(all_folds_data, epoch_metrics_per_fold, feature_name)
    return summary

# ==================== 运行 ====================
log("=" * 65)
log("C-AVP 完整模型训练")
log("=" * 65)

results = []
for feat in ["ESM2", "ESM2_ALL"]:
    summary = train_cavp(
        feature_name=feat,
        epochs=50,
        lr=1e-3,
        batch_size=64,
        alpha=0.5,
        temperature=0.07
    )
    results.append({"Model": "C-AVP", "Feature": feat, **summary})

results_df = pd.DataFrame(results)
results_df.to_csv("results/cavp_results.csv", index=False)
log("\n✅ C-AVP结果保存至 results/cavp_results.csv")
log("✅ 图表保存至 results/plots/")
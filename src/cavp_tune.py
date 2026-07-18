import os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    matthews_corrcoef, average_precision_score, f1_score,
    accuracy_score, precision_score, recall_score, roc_auc_score
)
import itertools
import warnings
warnings.filterwarnings("ignore")

os.makedirs("results", exist_ok=True)
os.makedirs("models/checkpoints", exist_ok=True)
LOG_PATH = "results/cavp_tune_log.txt"
open(LOG_PATH, "w").close()

def log(msg):
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(msg + "\n")
    print(msg)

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
        z     = self.encoder(x)
        z_aug = self.encoder(x_aug) if x_aug is not None else None
        prob  = self.classifier(z)
        return z, z_aug, prob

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

# ==================== 单次训练 ====================
def train_one_config(feature_name, epochs, lr, alpha, temperature, batch_size, config_id):
    device     = "cuda" if torch.cuda.is_available() else "cpu"
    fold_mccs  = []

    for fold in range(5):
        X_train, y_train, X_val, y_val = get_XY(fold, feature_name)
        input_dim = X_train.shape[1]

        model     = CAVP(input_dim).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        supcon    = SupConLoss(temperature=temperature)
        pos_weight = torch.tensor([3.0]).to(device)

        best_mcc = -1

        for ep in range(1, epochs + 1):
            # 训练
            model.train()
            idx = np.random.permutation(len(X_train))
            for start in range(0, len(idx), batch_size):
                b_idx   = idx[start:start+batch_size]
                x_b     = torch.tensor(X_train[b_idx]).to(device)
                y_b     = torch.tensor(y_train[b_idx], dtype=torch.float32).to(device)
                x_aug_b = x_b + torch.randn_like(x_b) * 0.01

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

            # 验证
            model.eval()
            with torch.no_grad():
                _, _, prob = model(torch.tensor(X_val).to(device))
                y_prob = prob.cpu().numpy()
            y_pred   = (y_prob >= 0.5).astype(int)
            mcc      = matthews_corrcoef(y_val, y_pred)
            best_mcc = max(best_mcc, mcc)

        fold_mccs.append(best_mcc)

    mean_mcc = float(np.mean(fold_mccs))
    std_mcc  = float(np.std(fold_mccs))
    return mean_mcc, std_mcc, fold_mccs

# ==================== 超参数搜索 ====================
search_space = {
    "epochs":      [50, 100],
    "lr":          [1e-3, 5e-4],
    "alpha":       [0.3, 0.5, 0.7],
    "temperature": [0.07, 0.1],
    "batch_size":  [32, 64],
}

feature_name = "ESM2_ALL"
keys         = list(search_space.keys())
combos       = list(itertools.product(*search_space.values()))
total        = len(combos)

log("=" * 65)
log(f"C-AVP 超参数搜索  特征={feature_name}  共{total}种组合")
log("=" * 65)

all_results = []
best_mcc    = -1
best_config = None

for i, combo in enumerate(combos):
    config = dict(zip(keys, combo))
    log(f"\n[{i+1}/{total}] {config}")

    mean_mcc, std_mcc, fold_mccs = train_one_config(
        feature_name = feature_name,
        **config,
        config_id    = i
    )

    fold_str = "  ".join([f"F{j}={v:.4f}" for j, v in enumerate(fold_mccs)])
    log(f"  折结果: {fold_str}")
    log(f"  平均MCC: {mean_mcc:.4f} ± {std_mcc:.4f}")

    all_results.append({
        "config_id":  i+1,
        "MCC_mean":   round(mean_mcc, 4),
        "MCC_std":    round(std_mcc, 4),
        **config
    })

    if mean_mcc > best_mcc:
        best_mcc    = mean_mcc
        best_config = config
        log(f"  ⭐ 新最佳！MCC={best_mcc:.4f}")

    # 每跑5个保存一次中间结果
    if (i+1) % 5 == 0:
        pd.DataFrame(all_results).sort_values("MCC_mean", ascending=False)\
          .to_csv("results/cavp_tune_results.csv", index=False)

# ==================== 保存最终结果 ====================
results_df = pd.DataFrame(all_results).sort_values("MCC_mean", ascending=False)
results_df.to_csv("results/cavp_tune_results.csv", index=False)

log(f"\n{'='*65}")
log(f"搜索完成！")
log(f"最佳配置: {best_config}")
log(f"最佳MCC:  {best_mcc:.4f}")
log(f"✅ 结果保存至 results/cavp_tune_results.csv")
log(f"✅ 日志保存至 results/cavp_tune_log.txt")
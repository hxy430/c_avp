import os

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from sklearn.model_selection import StratifiedKFold

df = pd.read_csv("data/processed/dataset_nr.csv")
print(f"总数据：{len(df)}条，正={(df.label == 1).sum()}，负={(df.label == 0).sum()}")

os.makedirs("data/splits", exist_ok=True)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for fold, (train_idx, val_idx) in enumerate(skf.split(df, df["label"])):
    train_df = df.iloc[train_idx]
    val_df = df.iloc[val_idx]

    train_df.to_csv(f"data/splits/fold{fold}_train.csv", index=False)
    val_df.to_csv(f"data/splits/fold{fold}_val.csv", index=False)

    print(
        f"Fold {fold}: 训练={len(train_df)}条（正{(train_df.label == 1).sum()}/负{(train_df.label == 0).sum()}）| 验证={len(val_df)}条（正{(val_df.label == 1).sum()}/负{(val_df.label == 0).sum()}）")

print("\n✅ 5折划分完成，保存至 data/splits/")
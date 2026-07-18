import os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from itertools import combinations

def sequence_identity(s1, s2):
    """计算两条序列的相似度（对齐后相同位置/较短序列长度）"""
    min_len = min(len(s1), len(s2))
    matches = sum(a == b for a, b in zip(s1[:min_len], s2[:min_len]))
    return matches / min_len

def cdhit_filter(df, threshold=0.7):
    """贪心聚类，保留每簇的代表序列"""
    seqs     = df["sequence"].tolist()
    keep_idx = []
    dropped  = set()

    for i, s1 in enumerate(seqs):
        if i in dropped:
            continue
        keep_idx.append(i)
        for j in range(i+1, len(seqs)):
            if j in dropped:
                continue
            if sequence_identity(s1, seqs[j]) >= threshold:
                dropped.add(j)

    result = df.iloc[keep_idx].reset_index(drop=True)
    print(f"去冗余前：{len(df)}条 → 去冗余后：{len(result)}条（阈值={threshold}）")
    return result

# ---- 读取清洗后数据 ----
pos_df = pd.read_csv("data/processed/positive_clean.csv")
neg_df = pd.read_csv("data/processed/negative_clean.csv")

# ---- 去冗余 ----
print("正样本去冗余...")
pos_nr = cdhit_filter(pos_df, threshold=0.7)

print("负样本去冗余...")
neg_nr = cdhit_filter(neg_df, threshold=0.7)

# ---- 负样本下采样到1:3 ----
target_neg = len(pos_nr) * 3
if len(neg_nr) > target_neg:
    neg_nr = neg_nr.sample(n=target_neg, random_state=42)
    print(f"负样本下采样至：{target_neg}条（1:3比例）")

# ---- 合并保存 ----
df_final = pd.concat([pos_nr, neg_nr], ignore_index=True).sample(frac=1, random_state=42)
df_final.to_csv("data/processed/dataset_nr.csv", index=False)
print(f"\n最终数据集：正={( df_final.label==1).sum()}，负={(df_final.label==0).sum()}")
print(f"总计：{len(df_final)}条")
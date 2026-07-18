import os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Bio import SeqIO
import pandas as pd

STANDARD = set("ACDEFGHIKLMNPQRSTVWY")

def clean_fasta(filepath, label, output_csv):
    records = list(SeqIO.parse(filepath, "fasta"))
    cleaned = []
    removed = []

    seen_seqs = set()
    for r in records:
        seq = str(r.seq).upper()
        # 过滤条件
        if seq in seen_seqs:
            removed.append((r.id, seq, "重复"))
            continue
        if not set(seq).issubset(STANDARD):
            removed.append((r.id, seq, "非标准/模糊字符"))
            continue
        if len(seq) < 5:
            removed.append((r.id, seq, "过短"))
            continue
        seen_seqs.add(seq)
        cleaned.append({"id": r.id, "sequence": seq, "label": label})

    df = pd.DataFrame(cleaned)
    df.to_csv(output_csv, index=False)
    print(f"{'正样本' if label==1 else '负样本'}：原{len(records)}条 → 清洗后{len(df)}条，删除{len(removed)}条")
    return df

pos_df = clean_fasta("data/raw/positive.fasta", 1, "data/processed/positive_clean.csv")
neg_df = clean_fasta("data/raw/negative.fasta", 0, "data/processed/negative_clean.csv")

# 检查正负样本交叉
pos_seqs = set(pos_df["sequence"])
neg_seqs = set(neg_df["sequence"])
overlap  = pos_seqs & neg_seqs
print(f"\n正负样本交叉：{len(overlap)} 条")
if overlap:
    neg_df = neg_df[~neg_df["sequence"].isin(overlap)]
    print(f"已从负样本删除交叉序列，剩余：{len(neg_df)} 条")

# 合并保存
df = pd.concat([pos_df, neg_df], ignore_index=True).sample(frac=1, random_state=42)
df.to_csv("data/processed/dataset.csv", index=False)
print(f"\n最终数据集：正={( df.label==1).sum()}，负={(df.label==0).sum()}")
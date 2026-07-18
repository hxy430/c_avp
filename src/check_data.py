from Bio import SeqIO
import pandas as pd
from collections import Counter
import os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def check_fasta(filepath, label_name):
    print(f"\n{'=' * 50}")
    print(f"检查：{label_name}（{filepath}）")
    print('=' * 50)

    records = list(SeqIO.parse(filepath, "fasta"))

    # ---- 基本数量 ----
    print(f"\n【基本信息】")
    print(f"总条数：{len(records)}")

    ids = [r.id for r in records]
    seqs = [str(r.seq).upper() for r in records]

    # ---- 1. ID重复 ----
    dup_ids = [id for id, cnt in Counter(ids).items() if cnt > 1]
    print(f"\n【ID重复】{len(dup_ids)} 个")
    if dup_ids:
        for d in dup_ids[:5]:
            print(f"  - {d}")

    # ---- 2. 序列完全重复 ----
    dup_seqs = [s for s, cnt in Counter(seqs).items() if cnt > 1]
    print(f"\n【序列完全重复】{len(dup_seqs)} 条")
    if dup_seqs:
        for s in dup_seqs[:3]:
            print(f"  - {s[:30]}...")

    # ---- 3. 序列长度分布 ----
    lengths = [len(s) for s in seqs]
    print(f"\n【序列长度】")
    print(f"  最短：{min(lengths)}")
    print(f"  最长：{max(lengths)}")
    print(f"  平均：{sum(lengths) / len(lengths):.1f}")
    print(f"  长度<5：  {sum(1 for l in lengths if l < 5)} 条（过短，建议删除）")
    print(f"  长度>50： {sum(1 for l in lengths if l > 50)} 条（可能不是短肽）")
    print(f"  长度5-50：{sum(1 for l in lengths if 5 <= l <= 50)} 条（正常范围）")

    # ---- 4. 非标准氨基酸 ----
    standard = set("ACDEFGHIKLMNPQRSTVWY")
    bad_seqs = []
    for sid, seq in zip(ids, seqs):
        non_std = set(seq) - standard
        if non_std:
            bad_seqs.append((sid, seq[:20], non_std))

    print(f"\n【含非标准氨基酸】{len(bad_seqs)} 条")
    if bad_seqs:
        for sid, seq, chars in bad_seqs[:5]:
            print(f"  - {sid} | {seq} | 异常字符：{chars}")

    # ---- 5. 含X/B/Z等模糊氨基酸 ----
    ambiguous = set("XBZUO")
    amb_seqs = [(sid, seq[:20]) for sid, seq in zip(ids, seqs)
                if set(seq) & ambiguous]
    print(f"\n【含模糊字符(X/B/Z等)】{len(amb_seqs)} 条（建议删除）")
    if amb_seqs:
        for sid, seq in amb_seqs[:5]:
            print(f"  - {sid} | {seq}")

    # ---- 6. 全大写检查 ----
    lower_seqs = [sid for sid, seq in zip(ids, seqs)
                  if seq != str(SeqIO.index(filepath, 'fasta')[sid].seq).upper()]
    # 简化版：检查原始是否有小写
    lower_count = sum(1 for r in records if str(r.seq) != str(r.seq).upper())
    print(f"\n【含小写字母】{lower_count} 条（会自动转大写，无需担心）")

    # ---- 7. 空序列 ----
    empty = [sid for sid, seq in zip(ids, seqs) if len(seq) == 0]
    print(f"\n【空序列】{len(empty)} 条")

    # ---- 汇总问题 ----
    print(f"\n【问题汇总】")
    total_problems = len(dup_seqs) + len(bad_seqs) + len(amb_seqs) + len(empty)
    problematic_short = sum(1 for l in lengths if l < 5)
    print(
        f"  需要删除：序列重复{len(dup_seqs)} + 非标准氨基酸{len(bad_seqs)} + 模糊字符{len(amb_seqs)} + 过短{problematic_short} + 空序列{len(empty)}")
    print(f"  预计清洗后剩余：约 {len(records) - total_problems - problematic_short} 条")

    return {
        "total": len(records),
        "dup_seqs": len(dup_seqs),
        "bad_chars": len(bad_seqs),
        "ambiguous": len(amb_seqs),
        "too_short": problematic_short,
        "empty": len(empty)
    }


# ---- 运行检查 ----
pos_stats = check_fasta("data/raw/positive.fasta", "正样本 (AVP)")
neg_stats = check_fasta("data/raw/negative.fasta", "负样本 (non-AVP)")

# ---- 正负样本之间有没有交叉 ----
print(f"\n{'=' * 50}")
print("检查：正负样本是否有交叉序列")
print('=' * 50)
pos_seqs = set(str(r.seq).upper() for r in SeqIO.parse("data/raw/positive.fasta", "fasta"))
neg_seqs = set(str(r.seq).upper() for r in SeqIO.parse("data/raw/negative.fasta", "fasta"))
overlap = pos_seqs & neg_seqs
print(f"交叉序列数量：{len(overlap)} 条")
if overlap:
    print("⚠️  有交叉！这些序列必须从负样本中删除")
    for s in list(overlap)[:3]:
        print(f"  - {s[:30]}")
else:
    print("✅  无交叉，正常")
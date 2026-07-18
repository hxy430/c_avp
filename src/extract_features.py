import os

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from itertools import product

os.makedirs("features", exist_ok=True)
df = pd.read_csv("data/processed/dataset_nr.csv")
sequences = df["sequence"].tolist()
labels = df["label"].tolist()
ids = df["id"].tolist()

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")


# ==================== AAC（20维）====================
def get_AAC(seq):
    length = len(seq)
    return [seq.count(aa) / length for aa in AMINO_ACIDS]


# ==================== DPC（400维）====================
def get_DPC(seq):
    length = len(seq) - 1
    dipeptides = [a + b for a, b in product(AMINO_ACIDS, repeat=2)]
    if length <= 0:
        return [0.0] * 400
    return [seq.count(dp) / length for dp in dipeptides]


# ==================== PAAC（26维）====================
def get_PAAC(seq, lamda=5, weight=0.05):
    hydro = {'A': 0.62, 'R': -2.53, 'N': -0.78, 'D': -0.90, 'C': 0.29,
             'Q': -0.85, 'E': -0.74, 'G': 0.48, 'H': -0.40, 'I': 1.38,
             'L': 1.06, 'K': -1.50, 'M': 0.64, 'F': 1.19, 'P': 0.12,
             'S': -0.18, 'T': -0.05, 'W': 0.81, 'Y': 0.26, 'V': 1.08}
    aac = get_AAC(seq)
    n = len(seq)
    tau = []
    for lag in range(1, min(lamda, n - 1) + 1):
        val = np.mean([(hydro.get(seq[i], 0) - hydro.get(seq[i + lag], 0)) ** 2
                       for i in range(n - lag)])
        tau.append(val)
    denom = 1 + weight * sum(tau)
    paac = [v / denom for v in aac] + [weight * t / denom for t in tau]
    # 补齐到26维
    while len(paac) < 26:
        paac.append(0.0)
    return paac[:26]


# ==================== CTDC（39维）====================
def get_CTDC(seq):
    properties = {
        "hydrophobicity": {"group1": "RKEDQN", "group2": "GASTPHY", "group3": "CLVIMFW"},
        "normalized_vdwv": {"group1": "GASTPD", "group2": "NVEQIL", "group3": "MHKFRYW"},
        "polarity": {"group1": "LIFWCMVY", "group2": "PATGS", "group3": "HQRKNED"},
        "polarizability": {"group1": "GASDT", "group2": "CPNVEQIL", "group3": "KMHFRYW"},
        "charge": {"group1": "KR", "group2": "ANCQGHILMFPSTWYV", "group3": "DE"},
        "secondary_str": {"group1": "EALMQKRH", "group2": "VIYCWFT", "group3": "GNPSD"},
        "solvent_acc": {"group1": "ALFCGIVW", "group2": "RKQEND", "group3": "MPSTHY"},
        "normalized_freq": {"group1": "AGILMFPWV", "group2": "CSTYH", "group3": "RKEDQN"},
        "net_charge": {"group1": "KR", "group2": "ACNQGHILMFPSTWYV", "group3": "DE"},
    }
    n = len(seq)
    ctd = []
    for prop, groups in properties.items():
        for g in ["group1", "group2", "group3"]:
            residues = groups[g]
            ctd.append(sum(1 for aa in seq if aa in residues) / n)
    return ctd  # 9 properties × 3 groups = 27维
    # 补到39维（加转变特征）
    # 这里简化版用27维，足够用了


# ==================== 理化特征（4维）====================
boman_scale = {
    'A': 0.17, 'R': -1.03, 'N': -0.42, 'D': -1.05, 'C': 0.24,
    'Q': -0.58, 'E': -1.34, 'G': 0.01, 'H': 0.17, 'I': 0.31,
    'L': 0.56, 'K': -1.10, 'M': 0.23, 'F': 1.13, 'P': 0.45,
    'S': -0.13, 'T': -0.18, 'W': 1.85, 'Y': 0.94, 'V': 0.07
}


def get_physicochemical(seq):
    pa = ProteinAnalysis(seq)
    gravy = pa.gravy()
    charge = pa.charge_at_pH(7.0)
    mw = pa.molecular_weight()
    boman = float(np.mean([boman_scale.get(aa, 0) for aa in seq]))
    return [gravy, charge, boman, mw]


# ==================== 批量提取并保存 ====================
def extract_and_save(feat_func, feat_name):
    print(f"提取 {feat_name}...")
    rows = []
    for sid, seq, label in zip(ids, sequences, labels):
        feat = feat_func(seq)
        rows.append([sid, label] + feat)

    n_dim = len(rows[0]) - 2
    cols = ["id", "label"] + [f"{feat_name}_{i}" for i in range(n_dim)]
    feat_df = pd.DataFrame(rows, columns=cols)
    feat_df.to_csv(f"features/{feat_name}.csv", index=False)
    print(f"  ✅ {feat_name}: {n_dim}维 → features/{feat_name}.csv")
    return feat_df


aac_df = extract_and_save(get_AAC, "AAC")
dpc_df = extract_and_save(get_DPC, "DPC")
paac_df = extract_and_save(get_PAAC, "PAAC")
ctdc_df = extract_and_save(get_CTDC, "CTDC")
phys_df = extract_and_save(get_physicochemical, "Physicochemical")

# ==================== 拼接全部传统特征 ====================
print("\n拼接所有传统特征...")
parts = []
for feat_name in ["AAC", "DPC", "PAAC", "CTDC", "Physicochemical"]:
    d = pd.read_csv(f"features/{feat_name}.csv")
    parts.append(d.drop(columns=["id", "label"]).values)

combined = np.hstack(parts)
total_dim = combined.shape[1]
combined_df = pd.DataFrame(combined, columns=[f"feat_{i}" for i in range(total_dim)])
combined_df.insert(0, "id", ids)
combined_df.insert(1, "label", labels)
combined_df.to_csv("features/ALL_traditional.csv", index=False)
print(f"✅ 全部传统特征拼接完成：{total_dim}维 → features/ALL_traditional.csv")
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HF_CACHE_DIR = Path(os.environ.get("HF_HOME", PROJECT_ROOT / "hf_cache"))
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import torch
from transformers import EsmModel, EsmTokenizer
# ==================== 加载模型 ====================
print("加载 ESM-2 模型（首次运行需下载约1.3GB）...")
MODEL_NAME = "facebook/esm2_t33_650M_UR50D"
tokenizer  = EsmTokenizer.from_pretrained(MODEL_NAME)
model = EsmModel.from_pretrained(MODEL_NAME)
device     = "cuda" if torch.cuda.is_available() else "cpu"
model      = model.to(device)
model.eval()
for p in model.parameters():
    p.requires_grad = False   # 冻结参数，节省显存
torch.cuda.empty_cache()
print(f"✅ 模型加载完成，使用设备: {device}")
print(f"   显存占用: {torch.cuda.memory_allocated()/1e9:.2f} GB")
print(f"   显存剩余: {(torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated())/1e9:.2f} GB")
# ==================== Mean Pooling ====================
class AttentionPooling(torch.nn.Module):
    def __init__(self, hidden_dim=1280):
        super().__init__()
        self.attn = torch.nn.Linear(hidden_dim, 1)

    def forward(self, token_embs, attention_mask):
        scores = self.attn(token_embs).squeeze(-1)
        scores = scores.masked_fill(attention_mask == 0, -1e9)
        weights = torch.softmax(scores, dim=-1)
        pooled  = (weights.unsqueeze(-1) * token_embs).sum(dim=1)
        return pooled

attn_pool = AttentionPooling(hidden_dim=1280).to(device)

# ==================== 提取 ====================
df        = pd.read_csv("data/processed/dataset_nr.csv")
sequences = df["sequence"].tolist()
labels    = df["label"].tolist()
ids       = df["id"].tolist()

BATCH_SIZE = 4
all_embeddings = []

print(f"\n开始提取 ESM-2 Embedding，共 {len(sequences)} 条序列...")

for i in range(0, len(sequences), BATCH_SIZE):
    batch_seqs = sequences[i:i+BATCH_SIZE]
    inputs = tokenizer(
        batch_seqs,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    # token-level: (B, L, 1280)，去掉[CLS]和[EOS]
    token_embs = outputs.last_hidden_state[:, 1:-1, :]
    mask       = inputs["attention_mask"][:, 1:-1]

    # Attention Pooling → (B, 1280)
    pooled = attn_pool(token_embs, mask)
    all_embeddings.append(pooled.detach().cpu().numpy())

    if (i // BATCH_SIZE + 1) % 5 == 0 or i + BATCH_SIZE >= len(sequences):
        print(f"  进度: {min(i+BATCH_SIZE, len(sequences))}/{len(sequences)}")

# ==================== 保存 ====================
all_embeddings = np.vstack(all_embeddings)   # (N, 1280)
print(f"\n提取完成，shape: {all_embeddings.shape}")

# 保存为CSV
emb_df = pd.DataFrame(all_embeddings, columns=[f"esm2_{i}" for i in range(1280)])
emb_df.insert(0, "id",    ids)
emb_df.insert(1, "label", labels)
emb_df.to_csv("features/ESM2.csv", index=False)
print("✅ ESM-2特征保存至 features/ESM2.csv")

# 同时保存拼接版本（ESM2 + 全传统特征）
trad_df  = pd.read_csv("features/ALL_traditional.csv")
trad_arr = trad_df.drop(columns=["id","label"]).values
combined = np.hstack([all_embeddings, trad_arr])   # (N, 1280+477)

comb_df  = pd.DataFrame(combined, columns=[f"feat_{i}" for i in range(combined.shape[1])])
comb_df.insert(0, "id",    ids)
comb_df.insert(1, "label", labels)
comb_df.to_csv("features/ESM2_ALL.csv", index=False)
print(f"✅ ESM2+传统特征拼接保存至 features/ESM2_ALL.csv（{combined.shape[1]}维）")

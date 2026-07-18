import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
HF_CACHE_DIR = Path(os.environ.get("HF_HOME", PROJECT_ROOT / "hf_cache"))
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))

import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from itertools import product
import plotly.graph_objects as go
import plotly.express as px
import warnings
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════
# 页面配置
# ══════════════════════════════════════════
st.set_page_config(
    page_title="C-AVP 抗病毒肽预测平台",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ══════════════════════════════════════════
# 全局样式
# ══════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.main { background: #f0f4f8; }

/* 渐变顶部Banner */
.banner {
    background: linear-gradient(135deg, #1F4E79 0%, #2E75B6 50%, #5B9BD5 100%);
    border-radius: 16px; padding: 36px 40px; margin-bottom: 24px;
    color: white; box-shadow: 0 8px 32px rgba(31,78,121,0.3);
}
.banner h1 { font-size: 2.2rem; font-weight: 700; margin: 0 0 6px; letter-spacing:-0.5px; }
.banner p  { font-size: 1.05rem; opacity: 0.85; margin: 0; }
.banner .badge {
    display: inline-block; background: rgba(255,255,255,0.2);
    border: 1px solid rgba(255,255,255,0.4);
    border-radius: 20px; padding: 4px 14px; font-size: 0.82rem;
    margin: 12px 6px 0 0;
}

/* 卡片 */
.card {
    background: white; border-radius: 12px;
    padding: 20px 24px; margin: 8px 0;
    box-shadow: 0 2px 12px rgba(0,0,0,0.07);
    border: 1px solid #e8f0fb;
}
.card-blue   { background: linear-gradient(135deg,#EBF3FB,#DEEAF1); border:1px solid #BDD7EE; border-radius:12px; padding:20px 24px; margin:8px 0; }
.card-green  { background: linear-gradient(135deg,#F0FAF4,#E2EFDA); border:1px solid #A9D18E; border-radius:12px; padding:20px 24px; margin:8px 0; }
.card-yellow { background: linear-gradient(135deg,#FFFDF0,#FFF2CC); border:1px solid #FFD966; border-radius:12px; padding:20px 24px; margin:8px 0; }
.card-red    { background: linear-gradient(135deg,#FFF5F5,#FCE4D6); border:1px solid #F4B8B8; border-radius:12px; padding:20px 24px; margin:8px 0; }

/* 标签 */
.tag-avp    { background:linear-gradient(135deg,#27AE60,#1E8449); color:white;
              padding:6px 20px; border-radius:24px; font-weight:700;
              font-size:1.1rem; box-shadow:0 3px 10px rgba(39,174,96,0.35); }
.tag-nonavp { background:linear-gradient(135deg,#E74C3C,#C0392B); color:white;
              padding:6px 20px; border-radius:24px; font-weight:700;
              font-size:1.1rem; box-shadow:0 3px 10px rgba(231,76,60,0.35); }

/* 节标题 */
.section-hd {
    font-size:1.15rem; font-weight:700; color:#1F4E79;
    border-left:4px solid #2E75B6; padding-left:12px;
    margin: 24px 0 12px;
}

/* 指标卡片 */
.metric-card {
    background:white; border-radius:12px; padding:16px 20px;
    text-align:center; border:1px solid #e8f0fb;
    box-shadow:0 2px 8px rgba(0,0,0,0.06);
}
.metric-card .val { font-size:1.6rem; font-weight:700; color:#1F4E79; }
.metric-card .lbl { font-size:0.8rem; color:#888; margin-top:2px; }

/* 步骤框 */
.step-box {
    background:white; border-radius:10px; padding:16px 20px;
    border-left:4px solid #2E75B6;
    box-shadow:0 2px 8px rgba(0,0,0,0.06); margin:8px 0;
}
.step-num {
    background:#2E75B6; color:white; width:28px; height:28px;
    border-radius:50%; display:inline-flex; align-items:center;
    justify-content:center; font-weight:700; margin-right:10px;
    font-size:0.9rem;
}

/* 侧边栏 */
/* 侧边栏 */
section[data-testid="stSidebar"] {
    display: flex !important;
    visibility: visible !important;
    min-width: 260px !important;
    transform: none !important;
    background: #1F4E79 !important;
}
[data-testid="stSidebar"] * { color: white !important; }
[data-testid="stSidebar"] .stRadio label { color: white !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.2) !important; }
[data-testid="collapsedControl"] { display: none !important; }
/* 隐藏默认header */
#MainMenu, header, footer { visibility: hidden; }

/* 按钮 */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #1F4E79, #2E75B6) !important;
    border: none !important; border-radius: 10px !important;
    font-weight: 600 !important; letter-spacing: 0.3px !important;
    box-shadow: 0 4px 15px rgba(31,78,121,0.3) !important;
    transition: all 0.2s !important;
}

/* 进度条颜色 */
.stProgress > div > div { background: linear-gradient(90deg,#1F4E79,#5B9BD5) !important; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════
# 模型定义
# ══════════════════════════════════════════
class MLPEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, proj_dim=128, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.BatchNorm1d(hidden_dim),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, proj_dim), nn.BatchNorm1d(proj_dim),
        )
    def forward(self, x): return F.normalize(self.net(x), dim=-1)

class MLPClassifier(nn.Module):
    def __init__(self, input_dim=128, hidden_dim=64, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1), nn.Sigmoid()
        )
    def forward(self, x): return self.net(x).squeeze(-1)

class CAVP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder    = MLPEncoder(input_dim)
        self.classifier = MLPClassifier()
    def forward(self, x):
        return self.classifier(self.encoder(x))

# ══════════════════════════════════════════
# 特征提取
# ══════════════════════════════════════════
AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")
BOMAN = {'A':0.17,'R':-1.03,'N':-0.42,'D':-1.05,'C':0.24,'Q':-0.58,
         'E':-1.34,'G':0.01,'H':0.17,'I':0.31,'L':0.56,'K':-1.10,
         'M':0.23,'F':1.13,'P':0.45,'S':-0.13,'T':-0.18,'W':1.85,'Y':0.94,'V':0.07}

def get_AAC(seq):
    n = len(seq)
    return [seq.count(aa)/n for aa in AMINO_ACIDS]

def get_DPC(seq):
    n = len(seq)-1
    dps = [a+b for a,b in product(AMINO_ACIDS, repeat=2)]
    return [seq.count(dp)/n if n>0 else 0.0 for dp in dps]

def get_PAAC(seq, lamda=5, weight=0.05):
    hydro = {'A':0.62,'R':-2.53,'N':-0.78,'D':-0.90,'C':0.29,'Q':-0.85,
             'E':-0.74,'G':0.48,'H':-0.40,'I':1.38,'L':1.06,'K':-1.50,
             'M':0.64,'F':1.19,'P':0.12,'S':-0.18,'T':-0.05,'W':0.81,'Y':0.26,'V':1.08}
    aac = get_AAC(seq); n = len(seq); tau = []
    for lag in range(1, min(lamda,n-1)+1):
        tau.append(np.mean([(hydro.get(seq[i],0)-hydro.get(seq[i+lag],0))**2
                            for i in range(n-lag)]))
    denom = 1+weight*sum(tau)
    paac  = [v/denom for v in aac]+[weight*t/denom for t in tau]
    while len(paac)<26: paac.append(0.0)
    return paac[:26]

def get_CTDC(seq):
    props = {
        "hydrophobicity":  {"g1":"RKEDQN","g2":"GASTPHY","g3":"CLVIMFW"},
        "normalized_vdwv": {"g1":"GASTPD","g2":"NVEQIL","g3":"MHKFRYW"},
        "polarity":        {"g1":"LIFWCMVY","g2":"PATGS","g3":"HQRKNED"},
        "polarizability":  {"g1":"GASDT","g2":"CPNVEQIL","g3":"KMHFRYW"},
        "charge":          {"g1":"KR","g2":"ANCQGHILMFPSTWYV","g3":"DE"},
        "secondary_str":   {"g1":"EALMQKRH","g2":"VIYCWFT","g3":"GNPSD"},
        "solvent_acc":     {"g1":"ALFCGIVW","g2":"RKQEND","g3":"MPSTHY"},
        "normalized_freq": {"g1":"AGILMFPWV","g2":"CSTYH","g3":"RKEDQN"},
        "net_charge":      {"g1":"KR","g2":"ACNQGHILMFPSTWYV","g3":"DE"},
    }
    n = len(seq)
    return [sum(1 for aa in seq if aa in groups[g])/n
            for _,groups in props.items() for g in ["g1","g2","g3"]]

def get_physicochemical(seq):
    pa = ProteinAnalysis(seq)
    return [pa.gravy(), pa.charge_at_pH(7.0),
            float(np.mean([BOMAN.get(aa,0) for aa in seq])),
            pa.molecular_weight()]

def extract_traditional(seq):
    return np.array(get_AAC(seq)+get_DPC(seq)+get_PAAC(seq)+
                    get_CTDC(seq)+get_physicochemical(seq), dtype=np.float32)

def get_phys_detail(seq):
    try:
        pa   = ProteinAnalysis(seq)
        aac  = {aa: round(seq.count(aa)/len(seq)*100, 1) for aa in AMINO_ACIDS}
        top5 = sorted(aac.items(), key=lambda x:-x[1])[:5]
        return {
            "序列长度":    len(seq),
            "净电荷(pH7)": round(pa.charge_at_pH(7.0), 2),
            "疏水性GRAVY": round(pa.gravy(), 3),
            "分子量(Da)":  round(pa.molecular_weight(), 1),
            "Boman Index": round(float(np.mean([BOMAN.get(aa,0) for aa in seq])), 3),
            "等电点(pI)":  round(pa.isoelectric_point(), 2),
            "芳香族残基%": round(pa.aromaticity()*100, 1),
        }, aac, top5
    except:
        return {}, {}, []

# ══════════════════════════════════════════
# ESM-2 加载
# ══════════════════════════════════════════
@st.cache_resource
def load_esm2():
    import glob as _glob
    for lf in _glob.glob(str(HF_CACHE_DIR / "**" / "*.lock"), recursive=True):
        try: os.remove(lf)
        except: pass
    from transformers import EsmModel, EsmTokenizer
    MODEL = "facebook/esm2_t33_650M_UR50D"
    tok   = EsmTokenizer.from_pretrained(MODEL)
    mdl   = EsmModel.from_pretrained(MODEL)
    dev   = "cuda" if torch.cuda.is_available() else "cpu"
    mdl   = mdl.to(dev).eval()
    for p in mdl.parameters(): p.requires_grad = False
    return tok, mdl, dev

def extract_esm2(seq, tok, mdl, dev):
    inp = tok([seq], return_tensors="pt", padding=True,
               truncation=True, max_length=512).to(dev)
    with torch.no_grad():
        out = mdl(**inp)
    t    = out.last_hidden_state[:,1:-1,:]
    mask = inp["attention_mask"][:,1:-1].unsqueeze(-1).float()
    return ((t*mask).sum(1)/mask.sum(1).clamp(min=1)).squeeze(0).cpu().numpy()

# ══════════════════════════════════════════
# CAVP 模型加载
# ══════════════════════════════════════════
@st.cache_resource
def load_models():
    feat_df   = pd.read_csv("features/ESM2_ALL.csv")
    input_dim = feat_df.shape[1]-2
    models, scalers = [], []
    for fold in range(5):
        tr = pd.read_csv(f"data/splits/fold{fold}_train.csv")
        Xt = feat_df.set_index("id").loc[tr["id"].values]\
                    .drop(columns=["label"]).values.astype(np.float32)
        sc = StandardScaler(); sc.fit(Xt); scalers.append(sc)
        m  = CAVP(input_dim)
        m.load_state_dict(torch.load(
            f"models/checkpoints/cavp_fold{fold}.pt", map_location="cpu"))
        m.eval(); models.append(m)
    return models, scalers, feat_df, input_dim

# ══════════════════════════════════════════
# 解析 & 验证 & 预测
# ══════════════════════════════════════════
STANDARD = set("ACDEFGHIKLMNPQRSTVWY")

def parse_fasta(text):
    seqs, cid, cseq = [], "", ""
    for line in text.strip().splitlines():
        line = line.strip()
        if not line: continue
        if line.startswith(">"):
            if cseq: seqs.append((cid, cseq.upper()))
            cid=line[1:].split()[0]; cseq=""
        else:
            cseq += line
    if cseq: seqs.append((cid or f"SEQ_{len(seqs)+1}", cseq.upper()))
    if not seqs:
        for i,ln in enumerate(text.strip().splitlines()):
            if ln.strip():
                seqs.append((f"SEQ_{i+1}", ln.strip().upper()))
    return seqs

def validate(seq):
    if len(seq)<5:  return "序列长度过短（≥5 aa）"
    if len(seq)>50: return "序列长度过长（≤50 aa）"
    bad = set(seq)-STANDARD
    if bad: return f"含非标准氨基酸：{bad}"
    return None

def predict_one(seq, models, scalers, feat_df, tok=None, mdl=None, dev=None):
    seq = seq.upper().strip()
    # 查缓存
    if "sequence" in feat_df.columns:
        hit = feat_df[feat_df["sequence"]==seq]
    else:
        hit = pd.DataFrame()

    if not hit.empty:
        x   = hit.drop(columns=["id","label","sequence"],
                        errors="ignore").values.astype(np.float32)[0]
        src = "缓存"
    else:
        if tok is None:
            return None, "新序列需要在侧边栏开启 ESM-2"
        esm  = extract_esm2(seq, tok, mdl, dev)
        trad = extract_traditional(seq)
        x    = np.concatenate([esm, trad]).astype(np.float32)
        src  = "实时"

    probs = []
    for m,sc in zip(models,scalers):
        xs = sc.transform(x.reshape(1,-1)).astype(np.float32)
        with torch.no_grad():
            probs.append(float(m(torch.tensor(xs)).item()))

    avg  = float(np.mean(probs))
    dist = abs(avg-0.5)
    conf = ("极高" if dist>=0.4 else "高" if dist>=0.3
            else "中" if dist>=0.2 else "低" if dist>=0.1 else "极低")
    phys, aac, top5 = get_phys_detail(seq)
    return {
        "id": "", "sequence": seq,
        "probability": round(avg,4),
        "label":       "AVP" if avg>=0.5 else "Non-AVP",
        "confidence":  conf,
        "fold_probs":  [round(p,4) for p in probs],
        "physicochemical": phys,
        "aac": aac, "top5": top5, "source": src
    }, None

def run_batch(text, models, scalers, feat_df, tok, mdl, dev):
    seqs    = parse_fasta(text)
    results, errors = [], []
    bar = st.progress(0, text="预测中...")
    for i,(sid,seq) in enumerate(seqs):
        err = validate(seq)
        if err:
            errors.append(f"{sid}：{err}")
        else:
            r,msg = predict_one(seq,models,scalers,feat_df,tok,mdl,dev)
            if r: r["id"]=sid; results.append(r)
            else: errors.append(f"{sid}：{msg}")
        bar.progress((i+1)/len(seqs), text=f"预测中... {i+1}/{len(seqs)}")
    bar.empty()
    return results, errors

def make_csv(results):
    rows = []
    for r in results:
        row = {
            "ID": r["id"], "Sequence": r["sequence"],
            "AVP_Probability": r["probability"],
            "Predicted_Label": r["label"],
            "Confidence": r["confidence"],
            "Fold0": r["fold_probs"][0], "Fold1": r["fold_probs"][1],
            "Fold2": r["fold_probs"][2], "Fold3": r["fold_probs"][3],
            "Fold4": r["fold_probs"][4],
        }
        row.update(r.get("physicochemical",{}))
        rows.append(row)
    return pd.DataFrame(rows).to_csv(index=False, encoding="utf-8-sig")

# ══════════════════════════════════════════
# 侧边栏
# ══════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🧬 C-AVP")
    st.markdown("Contrastive Antiviral  \nPeptide Predictor")
    st.divider()
    page = st.radio("", ["🔬 预测首页","📊 功能介绍","📖 使用说明","🤖 关于模型"],
                    label_visibility="collapsed")
    st.divider()
    use_esm = st.toggle("⚡ 启用 ESM-2（预测新序列）", value=False)
    if use_esm:
        st.caption("首次启用约需30秒")
    st.divider()
    st.markdown("**模型信息**")
    st.caption("最优 MCC：**0.9871**")
    st.caption("特征维度：1757 维")
    st.caption("训练集：820 条序列")
    st.caption("验证：5折分层交叉验证")

# 加载模型
try:
    models, scalers, feat_df, input_dim = load_models()
except Exception as e:
    st.error(f"模型加载失败：{e}"); st.stop()

tok = mdl = dev = None
if use_esm:
    with st.spinner("加载 ESM-2 中，请稍候..."):
        try:
            tok, mdl, dev = load_esm2()
            st.sidebar.success("ESM-2 加载成功 ✅")
        except Exception as e:
            st.sidebar.error(f"ESM-2 加载失败：{e}")

# ══════════════════════════════════════════
# 页面 1：预测首页
# ══════════════════════════════════════════
if page == "🔬 预测首页":
    st.markdown("""
    <div class="banner">
        <h1>🧬 C-AVP 抗病毒肽预测平台</h1>
        <p>基于 ESM-2 预训练特征 · 监督对比学习 · 五折集成推理</p>
        <span class="badge">MCC 0.9871</span>
        <span class="badge">1757 维融合特征</span>
        <span class="badge">五折集成预测</span>
    </div>
    """, unsafe_allow_html=True)

    # 输入区域
    col_in, col_ex = st.columns([3, 1])
    with col_in:
        # 文件上传
        uploaded = st.file_uploader(
            "📂 上传 FASTA 文件（可选）",
            type=["fasta","fa","txt"],
            key="fasta_file"
        )
        file_content = ""
        if uploaded is not None:
            file_content = uploaded.read().decode("utf-8", errors="ignore")

        # 文本输入框
        example_val = st.session_state.get("_ex_seq", "")
        init_val    = file_content if file_content else example_val
        input_text  = st.text_area(
            "✏️ 或直接输入序列（单条 / 多条 / FASTA 格式）",
            value=init_val,
            placeholder=">AVP_001\nFLGALFKALSHLL\n>AVP_002\nRRWWRRWSAR\n\n也可直接每行一条序列",
            height=150
        )
        # 合并：文件优先，无文件则用手动输入
        final_input = file_content if file_content else input_text
        predict_btn = st.button("🔬 开始预测", type="primary",
                                use_container_width=True)

    with col_ex:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**⚡ 快速示例**")
        examples = {
            "AVP 示例 1": "FLGALFKALSHLL",
            "AVP 示例 2": "KWKLFKKIPKFLHLAKKF",
            "AVP 示例 3": "RRWWRRWSARR",
        }
        for name, seq in examples.items():
            if st.button(name, key=f"btn_{name}", use_container_width=True):
                st.session_state["_ex_seq"] = seq
                st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    # 预测
    if predict_btn:
        if not final_input.strip():
            st.warning("⚠️ 请输入序列或上传文件")
        else:
            results, errors = run_batch(
                final_input, models, scalers, feat_df, tok, mdl, dev)
            for e in errors:
                st.warning(f"⚠️ {e}")
            if not results:
                st.error("❌ 没有可预测的有效序列")
            else:
                st.session_state["last_results"] = results

    # 展示结果
    results = st.session_state.get("last_results", [])
    if results:
        # ── 单序列 ──
        if len(results)==1:
            r = results[0]
            st.divider()
            label_html = ('<span class="tag-avp">✅ AVP</span>'
                          if r["label"]=="AVP" else
                          '<span class="tag-nonavp">❌ Non-AVP</span>')
            st.markdown(f'<div class="section-hd">预测结果 &nbsp;&nbsp;{label_html}</div>',
                        unsafe_allow_html=True)

            # 核心指标
            c1,c2,c3,c4 = st.columns(4)
            for col, val, lbl in [
                (c1, f"{r['probability']:.4f}", "AVP 概率"),
                (c2, r["confidence"],            "置信等级"),
                (c3, f"{len(r['sequence'])} aa", "序列长度"),
                (c4, r["source"],                "特征来源"),
            ]:
                col.markdown(f"""
                <div class="metric-card">
                    <div class="val">{val}</div>
                    <div class="lbl">{lbl}</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("")
            col_g, col_b = st.columns(2)
            with col_g:
                fig = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=r["probability"],
                    delta={"reference":0.5,"valueformat":".4f",
                           "increasing":{"color":"#27AE60"},
                           "decreasing":{"color":"#E74C3C"}},
                    title={"text":"AVP 概率","font":{"size":16}},
                    number={"font":{"size":36}},
                    gauge={"axis":{"range":[0,1],"tickfont":{"size":12}},
                           "bar":{"color":"#27AE60" if r["label"]=="AVP" else "#E74C3C",
                                  "thickness":0.25},
                           "bgcolor":"white",
                           "steps":[{"range":[0,0.5],"color":"#FDEDEC"},
                                    {"range":[0.5,1],"color":"#EAFAF1"}],
                           "threshold":{"line":{"color":"#1F4E79","width":4},
                                        "value":0.5}}
                ))
                fig.update_layout(height=280, paper_bgcolor="rgba(0,0,0,0)",
                                  plot_bgcolor="rgba(0,0,0,0)",
                                  margin=dict(t=40,b=10,l=20,r=20))
                st.plotly_chart(fig, use_container_width=True)

            with col_b:
                fold_df = pd.DataFrame({
                    "Fold": [f"Fold {i}" for i in range(5)],
                    "概率": r["fold_probs"],
                    "颜色": ["AVP" if p>=0.5 else "Non-AVP" for p in r["fold_probs"]]
                })
                fig2 = px.bar(fold_df, x="Fold", y="概率",
                              color="颜色",
                              color_discrete_map={"AVP":"#27AE60","Non-AVP":"#E74C3C"},
                              title="五折模型概率分布", range_y=[0,1])
                fig2.add_hline(y=0.5, line_dash="dash", line_color="#1F4E79",
                               annotation_text="阈值 0.5",
                               annotation_font_color="#1F4E79")
                fig2.update_layout(height=280, showlegend=False,
                                   paper_bgcolor="rgba(0,0,0,0)",
                                   plot_bgcolor="rgba(0,0,0,0)",
                                   margin=dict(t=40,b=10,l=20,r=20))
                st.plotly_chart(fig2, use_container_width=True)

            # 理化特征卡片
            st.markdown('<div class="section-hd">🔬 理化特征分析</div>',
                        unsafe_allow_html=True)
            phys = r["physicochemical"]
            icons = {"序列长度":"📏","净电荷(pH7)":"⚡","疏水性GRAVY":"💧",
                     "分子量(Da)":"⚖️","Boman Index":"🔗",
                     "等电点(pI)":"🧪","芳香族残基%":"🔬"}
            cols = st.columns(4)
            for idx,(k,v) in enumerate(phys.items()):
                with cols[idx%4]:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div style="font-size:1.5rem">{icons.get(k,'')}</div>
                        <div class="val" style="font-size:1.3rem">{v}</div>
                        <div class="lbl">{k}</div>
                    </div>""", unsafe_allow_html=True)

            # 氨基酸组成
            st.markdown('<div class="section-hd">🧪 氨基酸组成分析</div>',
                        unsafe_allow_html=True)
            col_aa, col_top = st.columns(2)
            with col_aa:
                aac_df = pd.DataFrame(
                    list(r["aac"].items()), columns=["氨基酸","比例(%)"]
                ).sort_values("比例(%)", ascending=False)
                fig3 = px.bar(aac_df, x="氨基酸", y="比例(%)",
                              color="比例(%)",
                              color_continuous_scale="Blues",
                              title="全部氨基酸组成（%）")
                fig3.update_layout(height=300, showlegend=False,
                                   paper_bgcolor="rgba(0,0,0,0)",
                                   plot_bgcolor="rgba(0,0,0,0)",
                                   margin=dict(t=40,b=10,l=10,r=10))
                st.plotly_chart(fig3, use_container_width=True)

            with col_top:
                top_df = pd.DataFrame(r["top5"], columns=["氨基酸","比例(%)"])
                fig4 = px.pie(top_df, values="比例(%)", names="氨基酸",
                              title="Top 5 氨基酸",
                              color_discrete_sequence=[
                                  "#1F4E79","#2E75B6","#5B9BD5",
                                  "#9DC3E6","#BDD7EE"])
                fig4.update_traces(textposition="inside",
                                   textinfo="percent+label")
                fig4.update_layout(height=300,
                                   paper_bgcolor="rgba(0,0,0,0)",
                                   margin=dict(t=40,b=10,l=10,r=10))
                st.plotly_chart(fig4, use_container_width=True)

            # CSV导出
            st.divider()
            st.download_button(
                "📥 导出预测结果 CSV",
                make_csv(results),
                f"cavp_{r['sequence'][:10]}.csv",
                "text/csv",
                use_container_width=True
            )

        # ── 批量 ──
        else:
            st.divider()
            avp_n    = sum(1 for r in results if r["label"]=="AVP")
            nonavp_n = len(results)-avp_n
            avg_prob = round(np.mean([r["probability"] for r in results]),4)

            st.markdown('<div class="section-hd">📊 批量预测结果</div>',
                        unsafe_allow_html=True)

            c1,c2,c3,c4 = st.columns(4)
            for col,val,lbl in [
                (c1, len(results),        "总序列数"),
                (c2, f"✅ {avp_n}",        "AVP"),
                (c3, f"❌ {nonavp_n}",     "Non-AVP"),
                (c4, avg_prob,            "平均概率"),
            ]:
                col.markdown(f"""
                <div class="metric-card">
                    <div class="val">{val}</div>
                    <div class="lbl">{lbl}</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("")
            col_pie, col_hist = st.columns(2)
            with col_pie:
                fig_p = go.Figure(go.Pie(
                    labels=["AVP","Non-AVP"],
                    values=[avp_n, nonavp_n],
                    marker_colors=["#27AE60","#E74C3C"],
                    hole=0.45,
                    textinfo="percent+label",
                    textfont_size=14
                ))
                fig_p.update_layout(title="AVP / Non-AVP 占比",
                                    height=320,
                                    paper_bgcolor="rgba(0,0,0,0)",
                                    margin=dict(t=50,b=10))
                st.plotly_chart(fig_p, use_container_width=True)

            with col_hist:
                fig_h = px.histogram(
                    x=[r["probability"] for r in results], nbins=20,
                    title="AVP 概率分布",
                    labels={"x":"AVP概率","y":"序列数量"},
                    color_discrete_sequence=["#2E75B6"])
                fig_h.add_vline(x=0.5, line_dash="dash",
                                line_color="#E74C3C",
                                annotation_text="阈值 0.5")
                fig_h.update_layout(height=320,
                                    paper_bgcolor="rgba(0,0,0,0)",
                                    plot_bgcolor="rgba(0,0,0,0)",
                                    margin=dict(t=50,b=10))
                st.plotly_chart(fig_h, use_container_width=True)

            # 散点图
            fig_sc = px.scatter(
                x=[len(r["sequence"]) for r in results],
                y=[r["probability"] for r in results],
                color=[r["label"] for r in results],
                color_discrete_map={"AVP":"#27AE60","Non-AVP":"#E74C3C"},
                labels={"x":"序列长度 (aa)","y":"AVP 概率","color":"标签"},
                title="序列长度 vs AVP 概率",
                hover_data={"序列": [r["sequence"] for r in results]}
            )
            fig_sc.add_hline(y=0.5, line_dash="dash", line_color="gray",
                             annotation_text="阈值 0.5")
            fig_sc.update_layout(height=340,
                                 paper_bgcolor="rgba(0,0,0,0)",
                                 plot_bgcolor="rgba(0,0,0,0)",
                                 margin=dict(t=50,b=10))
            st.plotly_chart(fig_sc, use_container_width=True)

            # 结果表格
            st.markdown('<div class="section-hd">📋 详细结果表</div>',
                        unsafe_allow_html=True)
            tbl = pd.DataFrame([{
                "ID":       r["id"],
                "序列":     r["sequence"],
                "长度(aa)": len(r["sequence"]),
                "AVP概率":  r["probability"],
                "预测标签": r["label"],
                "置信等级": r["confidence"],
                "净电荷":   r["physicochemical"].get("净电荷(pH7)","—"),
                "疏水性":   r["physicochemical"].get("疏水性GRAVY","—"),
                "分子量":   r["physicochemical"].get("分子量(Da)","—"),
            } for r in results])
            st.dataframe(tbl, use_container_width=True, hide_index=True)

            # CSV导出
            st.download_button(
                "📥 导出全部预测结果 CSV",
                make_csv(results),
                "cavp_batch_predictions.csv",
                "text/csv",
                use_container_width=True
            )

# ══════════════════════════════════════════
# 页面 2：功能介绍
# ══════════════════════════════════════════
elif page == "📊 功能介绍":
    st.markdown("""
    <div class="banner">
        <h1>📊 平台功能介绍</h1>
        <p>C-AVP 提供从序列输入到结果可视化的完整预测流程</p>
    </div>""", unsafe_allow_html=True)

    c1,c2,c3 = st.columns(3)
    features = [
        ("🧬","单序列深度分析",
         "输入单条肽序列，获得AVP概率仪表盘、五折概率分布、理化特征卡片、氨基酸组成图表等全方位分析。"),
        ("📋","批量序列预测",
         "支持多条序列或FASTA文件批量输入，自动汇总统计，提供饼图、分布图、散点图等可视化，支持CSV导出。"),
        ("⚡","双模式特征提取",
         "训练集序列毫秒级缓存查询，新序列实时调用ESM-2模型提取1280维深层语义特征+477维传统理化特征。"),
    ]
    for col,(icon,title,desc) in zip([c1,c2,c3],features):
        with col:
            st.markdown(f"""
            <div class="card" style="text-align:center;min-height:180px">
                <div style="font-size:2.5rem">{icon}</div>
                <h4 style="color:#1F4E79;margin:8px 0">{title}</h4>
                <p style="color:#666;font-size:0.9rem">{desc}</p>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-hd">📈 模型性能对比</div>', unsafe_allow_html=True)
    perf = pd.DataFrame({
        "模型":      ["C-AVP（本平台）","MLP+ESM2（基线）","XGBoost+传统特征"],
        "MCC":       [0.9871, 0.9743, 0.9220],
        "AUPRC":     [0.9951, 0.9946, 0.9671],
        "AUROC":     [0.9971, 0.9966, 0.9943],
        "F1":        [0.9902, 0.9806, 0.9432],
    })
    fig_bar = px.bar(perf.melt(id_vars="模型",var_name="指标",value_name="值"),
                     x="指标", y="值", color="模型",
                     barmode="group",
                     color_discrete_sequence=["#1F4E79","#5B9BD5","#BDD7EE"],
                     range_y=[0.88,1.02],
                     title="C-AVP vs 基线模型性能对比（5折交叉验证）")
    fig_bar.update_layout(height=380, paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_bar, use_container_width=True)

# ══════════════════════════════════════════
# 页面 3：使用说明
# ══════════════════════════════════════════
elif page == "📖 使用说明":
    st.markdown("""
    <div class="banner">
        <h1>📖 使用说明</h1>
        <p>快速上手 C-AVP 平台，三步完成抗病毒肽预测</p>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-hd">🚀 快速开始</div>', unsafe_allow_html=True)
    steps = [
        ("输入序列","在预测首页的文本框中输入肽序列，支持直接粘贴或上传FASTA文件"),
        ("点击预测","点击'开始预测'按钮，系统自动提取特征并进行五折集成推理"),
        ("查看结果","获得AVP概率、置信等级、理化特征卡片、氨基酸组成图表等分析结果"),
    ]
    for i,(title,desc) in enumerate(steps,1):
        st.markdown(f"""
        <div class="step-box">
            <span class="step-num">{i}</span>
            <strong style="color:#1F4E79">{title}</strong>
            <span style="color:#555;margin-left:8px">{desc}</span>
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-hd">📝 输入格式</div>', unsafe_allow_html=True)
    c1,c2 = st.columns(2)
    with c1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**格式一：直接输入**")
        st.code("FLGALFKALSHLL\nRRWWRRWSAR\nKWKLFKKIPKF", language="text")
        st.markdown("每行一条序列，自动编号 SEQ_1、SEQ_2...")
        st.markdown('</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**格式二：FASTA 格式**")
        st.code(">AVP_001\nFLGALFKALSHLL\n>AVP_002\nRRWWRRWSAR", language="text")
        st.markdown("`>` 开头为序列ID，下一行为序列内容")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-hd">⚠️ 输入规范</div>', unsafe_allow_html=True)
    rules = [
        ("✅","仅支持标准20种氨基酸：A C D E F G H I K L M N P Q R S T V W Y"),
        ("✅","序列长度：5 ~ 50 个氨基酸"),
        ("✅","大小写不敏感，系统自动转大写"),
        ("❌","不支持模糊字符（X B Z U O）"),
        ("❌","不支持含空格或特殊字符的序列"),
    ]
    for icon,text in rules:
        st.markdown(f"""
        <div class="{'card-green' if icon=='✅' else 'card-red'}"
             style="padding:10px 16px;margin:4px 0">
            {icon} {text}
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-hd">🎯 结果字段说明</div>', unsafe_allow_html=True)
    result_df = pd.DataFrame({
        "字段":    ["AVP 概率","预测标签","置信等级","五折概率","理化特征"],
        "说明":    ["模型预测该序列为 AVP 的概率（0~1，越高越可能是 AVP）",
                    "概率 ≥ 0.5 → AVP，概率 < 0.5 → Non-AVP",
                    "概率距离阈值 0.5 的程度：极高 / 高 / 中 / 低 / 极低",
                    "5个 fold 模型各自的预测概率，集成均值为最终结果",
                    "净电荷、疏水性、分子量、Boman Index 等生物物理特征"],
    })
    st.dataframe(result_df, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════
# 页面 4：关于模型
# ══════════════════════════════════════════
elif page == "🤖 关于模型":
    st.markdown("""
    <div class="banner">
        <h1>🤖 关于 C-AVP 模型</h1>
        <p>Contrastive Antiviral Peptide Predictor · 机器学习课程大作业</p>
        <span class="badge">ESM-2 650M</span>
        <span class="badge">SupCon Loss</span>
        <span class="badge">五折集成</span>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-hd">🏗️ 模型架构</div>', unsafe_allow_html=True)
    arch_df = pd.DataFrame({
        "层次":   ["输入层","Path A（语义路）","Path B（理化路）",
                   "特征融合","MLP Encoder","MLP 分类头","输出"],
        "内容":   ["原始序列 Si + 增强序列 Si'",
                   "Frozen ESM-2 650M → 均值池化 → 1280 维",
                   "AAC+DPC+PAAC+CTDC+理化特征 → 477 维",
                   "拼接：1280 + 477 = 1757 维",
                   "Linear(512)→BN→ReLU→Dropout→Linear(128)→BN→L2归一化",
                   "Linear(64)→ReLU→Dropout→Linear(1)→Sigmoid",
                   "AVP 概率 ∈ [0, 1]"],
        "参数量": ["—","6.5亿（冻结）","—","—","~96.5万","~8,400","—"],
    })
    st.dataframe(arch_df, use_container_width=True, hide_index=True)

    st.markdown('<div class="section-hd">⚙️ 训练配置</div>', unsafe_allow_html=True)
    c1,c2,c3 = st.columns(3)
    configs = [
        ("📦 数据集",
         ["正样本（AVP）：205条","负样本（Non-AVP）：615条",
          "正负比例：1:3","去冗余阈值：70%"]),
        ("🎯 最优超参数",
         ["epochs = 100","learning rate = 0.001",
          "alpha（损失权重）= 0.3","temperature = 0.1","batch_size = 32"]),
        ("🔬 训练策略",
         ["SupCon 监督对比学习","约67万个样本对训练信号",
          "5折分层交叉验证","48组超参数网格搜索"]),
    ]
    for col,(title,items) in zip([c1,c2,c3],configs):
        with col:
            st.markdown(f'<div class="card-blue"><strong>{title}</strong><br>', unsafe_allow_html=True)
            for item in items:
                st.markdown(f"• {item}")
            st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-hd">📈 最终性能（5折分层交叉验证均值）</div>',
                unsafe_allow_html=True)
    metrics = {"MCC":0.9871,"AUPRC":0.9951,"AUROC":0.9971,
               "F1":0.9902,"Accuracy":0.9927}
    cols = st.columns(5)
    colors = ["#1F4E79","#2E75B6","#5B9BD5","#70AD47","#A9D18E"]
    for col,(k,v),c in zip(cols, metrics.items(), colors):
        with col:
            st.markdown(f"""
            <div class="metric-card" style="border-top:4px solid {c}">
                <div class="val" style="color:{c}">{v}</div>
                <div class="lbl">{k}</div>
            </div>""", unsafe_allow_html=True)

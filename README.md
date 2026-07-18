# C-AVP 抗病毒肽预测平台

C-AVP 是一个基于 Streamlit 的抗病毒肽（Antiviral Peptide，AVP）预测与可视化平台。平台融合 ESM-2 蛋白质语言模型特征与传统序列特征，并使用五折模型集成输出预测概率。

## 主要功能

- 支持直接粘贴单条、多条肽序列或 FASTA 格式文本
- 支持上传 FASTA 文件并进行批量预测
- 输出 AVP 概率、预测标签、置信等级和五折预测结果
- 展示分子量、净电荷、疏水性、等电点和氨基酸组成等信息
- 提供批量结果统计图表并支持导出 CSV
- 对训练集外的新序列可选用 ESM-2 在线提取特征

## 模型与特征

平台使用 `facebook/esm2_t33_650M_UR50D` 提取 1280 维 ESM-2 特征，并与 477 维传统特征融合：

- AAC：氨基酸组成
- DPC：二肽组成
- PAAC：伪氨基酸组成
- CTDC：组成描述符
- 理化性质特征

融合后的 1757 维特征输入 C-AVP 模型。仓库中的 `models/checkpoints/` 保存五折模型权重。

## 环境要求

- Python 3.9 或更高版本
- 推荐使用独立虚拟环境
- 如果启用 ESM-2，新模型首次加载需要稳定的网络连接
- 使用 CUDA 可加速新序列的特征提取，但不是运行平台的必要条件

## 安装

克隆仓库并进入项目目录：

```bash
git clone https://github.com/<your-username>/C-AVP.git
cd C-AVP
```

创建并激活虚拟环境：

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS / Linux：

```bash
source .venv/bin/activate
```

安装依赖：

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 启动平台

在项目根目录运行：

```bash
streamlit run app.py
```

浏览器通常会自动打开 `http://localhost:8501`。

## 输入要求

- 序列长度为 5–50 个氨基酸
- 仅支持 20 种标准氨基酸字符：`ACDEFGHIKLMNPQRSTVWY`
- 支持纯序列、多行序列和标准 FASTA 格式

示例：

```text
>example_1
FLGALFKVASKLVPAAICSISKKC
```

## ESM-2 缓存

ESM-2 模型首次使用时会从 Hugging Face 下载，所需空间约 2.6 GB。默认缓存到项目根目录下的 `hf_cache/`，该目录不会提交到 Git。

如需指定其他缓存位置，可在启动前设置 `HF_HOME`：

```powershell
$env:HF_HOME = "D:\model-cache\huggingface"
streamlit run app.py
```

## 项目结构

```text
.
├── app.py                    # Streamlit 预测平台
├── requirements.txt         # Python 依赖
├── data/
│   ├── raw/                  # 原始 FASTA 数据
│   ├── processed/            # 清洗后的数据
│   └── splits/               # 五折训练/验证划分
├── features/                 # 已提取的特征文件
├── models/checkpoints/       # 五折模型权重
├── results/                  # 实验结果与图表
├── src/                      # 数据处理、特征提取和训练脚本
└── 框架图/                   # 项目流程图
```

## 仓库内容说明

为了保留课程大作业的完整实验过程，本仓库包含：

- Streamlit 预测平台及全部 Python 源码
- 原始数据、清洗后的数据和五折数据划分
- 已提取的传统特征与 ESM-2 特征
- 五折 C-AVP 模型权重
- 基线实验、调参和最终模型的结果、日志与图表
- 项目说明文档和流程框架图

以下内容不会上传到 GitHub：

- `hf_cache/`：Hugging Face 的 ESM-2 本地缓存，约 2.6 GB；启用 ESM-2 时会自动下载
- `.venv/`、`venv/`、`env/`：本地 Python 虚拟环境，可通过 `requirements.txt` 重新创建
- `__pycache__/`、`*.pyc`：Python 自动生成的缓存文件
- `.idea/`、`.vscode/`：仅与个人编辑器有关的配置
- `.env`、`.streamlit/secrets.toml`：可能包含本地配置或敏感信息
- 操作系统生成的临时文件，例如 `.DS_Store` 和 `Thumbs.db`

因此，克隆本仓库后只需重新安装 Python 依赖；如果需要预测训练集之外的新序列，还需在首次运行时下载 ESM-2 模型。

> 数据说明：原始序列来源包括 APD6、UniProt 数据库及相关文献。公开或再分发数据时，请遵守相应数据库和原始文献的许可与引用要求。

## 训练流程

如需从原始数据重新训练，可按下面的顺序执行相关脚本：

1. `src/check_data.py`：检查原始数据质量
2. `src/clean_data.py`：清洗并标准化序列
3. `src/cdhit_filter.py`：进行序列去冗余
4. `src/make_splits.py`：生成五折数据划分
5. `src/extract_features.py`：提取传统序列特征
6. `src/extract_esm2.py`：提取 ESM-2 特征
7. `src/baseline.py`：训练和评估基线模型
8. `src/cavp_tune.py`：搜索 C-AVP 超参数
9. `src/cavp_model.py`：训练并评估最终模型

重新运行训练脚本可能覆盖 `results/` 中的日志、结果文件或 `models/checkpoints/` 中的模型权重，请提前备份重要结果。

## 在线部署说明

部署到 Streamlit Community Cloud 时，入口文件选择 `app.py`。需要注意，ESM-2 650M 模型体积和运行内存需求较高，免费云环境可能出现下载超时、内存不足或启动较慢等问题。训练集中已经存在的序列可直接使用仓库内的预提取特征；预测全新序列时才需要加载 ESM-2。

## 免责声明

本项目用于课程学习和科研实验。预测结果仅供参考，不应直接用于临床诊断、治疗决策或药物开发结论。

## 项目成员

24 本智能 1 班第 3 组：何欣雨、魏思颖、李青青。

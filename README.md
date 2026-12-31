# Name That LLM —— 可运行基线方案

Kaggle 竞赛主页：<https://www.kaggle.com/competitions/name-that-llm/overview>

## 1. 赛题理解

- **任务**：给定一段 40~250 词的英文段落，判断它由 18 个前沿大模型中的哪一个生成，属于 18 类文本归属（authorship attribution）问题。
- **数据**：`train.csv` 共 2,699 条，来自 150 个 prompt × 18 个模型（多数组合 18 条，`claude-fable-5` 少 1 条）。
- **关键难点**：测试集的 prompt 与训练集**完全不同**，模型不能靠记忆"某个 prompt 的固定回答"，只能学习跨主题的写作风格指纹。
- **评测指标**：Balanced Accuracy（18 类召回率的宏平均，`sklearn.metrics.balanced_accuracy_score`）。每类权重相同，因此不能只优化总体准确率。
- **提交**：Code Competition，隐藏测试集约 4,000 条；本地 `test.csv` 只有 3 条样例，用于保证代码可跑通。提交文件为 `submission.parquet`，列 `id, model`。
- **18 个模型（6 个实验室）**：
  - OpenAI：`gpt-5.5`、`gpt-5.6-luna`、`gpt-5.6-sol`、`gpt-5.6-terra`、`gpt-6-astra`
  - Google：`gemini-3.1-pro-preview`、`gemini-3.6-flash`、`gemini-3.7-flash`、`gemini-3.8-flash`
  - Anthropic：`claude-opus-4-6`、`claude-opus-4-8`、`claude-opus-5`、`claude-sonnet-5`、`claude-fable-5`
  - 阿里：`qwen3.8-max`
  - 智谱：`glm-5.3`、`glm-5.3-flash`
  - 月之暗面：`kimi-k3`

## 2. 方法

### 2.1 特征

三路特征拼接（`FeatureUnion`）：

| 特征 | 配置 | 作用 |
|---|---|---|
| 词级 TF-IDF | 1~2 元语法，`min_df=2`，`sublinear_tf` | 用词偏好、常见搭配、话语标记 |
| 字符级 TF-IDF | `char_wb` 2~5 元语法，`min_df=3` | 标点、大小写、缩写、空格与排版习惯 |
| 人工风格特征 | 约 30 维，标准化 | 句长均值/方差、句长分布、类符形符比、停用词比例、逗号/分号/破折号/引号/省略号频率、Markdown 残留等 |

风格特征权重设为 0.5，避免低维稠密特征压过高维稀疏特征。

### 2.2 分类器

`LinearSVC(C=1.0, class_weight="balanced")`：

- 文本 TF-IDF 维度高、样本量小（2,699），线性 SVM 训练快、泛化稳；
- `class_weight="balanced"` 与 Balanced Accuracy 指标一致，防止多数类主导；
- 不需要概率输出，直接取 `decision_function` 的最大值作为预测。

### 2.3 验证策略

使用 `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`，**以 `prompt_id` 为分组**：

- 同一 prompt 的 18 个回答只会出现在训练侧或验证侧之一；
- 验证集 prompt 对模型完全不可见，与真实测试场景一致；
- 若用普通 KFold，同一 prompt 的其他模型回答会泄漏主题信息，分数会被严重高估（同一 prompt 的 18 段文字共享大量内容词），不能作为模型选择依据。

### 2.4 流程

```
读取数据 -> 分组交叉验证评估 -> 输出各类召回率/混淆矩阵
        -> 全量训练 -> 预测 test.csv -> 按 sample_submission 顺序写 parquet
```

## 3. 运行

环境：`D:\miniconda3\envs\Mechine-Learing-Lessons`（Python 3.12，scikit-learn 1.9.1，pandas 3.1，pyarrow 26）。

```powershell
# 主方案：5 折 CV + 全量训练 + 生成提交（推荐）
D:\miniconda3\envs\Mechine-Learing-Lessons\python.exe src\improved.py --cv

# 主方案：跳过 CV，直接生成提交
D:\miniconda3\envs\Mechine-Learing-Lessons\python.exe src\improved.py

# baseline（对照）
D:\miniconda3\envs\Mechine-Learing-Lessons\python.exe src\baseline.py

# 指定数据目录 / 输出目录
D:\miniconda3\envs\Mechine-Learing-Lessons\python.exe src\improved.py --data-dir data --output-dir outputs
```

Kaggle 数据路径会自动识别 `/kaggle/input/name-that-llm` 和 `/kaggle/input/competitions/name-that-llm`。

### 在 Kaggle Notebook 中提交

1. 新建 Notebook，挂载竞赛数据（Input → Add Data → Competitions → Name That LLM）。
2. 把 `src/improved.py` **整个文件**粘贴到一个代码单元格。`improved.py` 是自包含的，不需要再粘贴 baseline.py；它已做 Notebook 兼容：
   - 没有 `__file__` 时自动用 `Path.cwd()` 作为项目根目录；
   - 自动识别 `ipykernel`，不把 kernel 的 `-f kernel.json` 参数交给 argparse；
   - 运行结束后除写 `outputs/improved_submission.parquet`，还会额外写 `/kaggle/working/submission.parquet`。
3. 直接运行该单元格，等待 5 折 CV + 全量训练结束；确认输出目录出现 `submission.parquet`。
4. 点击右上角 **Save Version** → 选择 **Save & Run All (Commit)**，让 Notebook 从干净环境完整跑一遍。
5. 提交版本运行完成后，在 Notebook 页面点 **Submit to Competition**，选择该版本。交互式会话的输出不能直接提交，必须用 Commit 版本。
6. 隐藏测试集约 4,000 条，prompt 与训练集不同；提交后可在 Submission History 查看公榜分数。

> 如果只想快速验证提交链路，可把最后一行改成 `main(["--no-cv"])`，跳过 5 折 CV，约 1 分钟出结果。
>
> 常见报错：
> - `NameError: name '__file__' is not defined`：Notebook 单元格没有 `__file__`，用当前版本即可。
> - `argparse: unrecognized arguments: -f ...`：kernel 启动参数被当成脚本参数，用当前版本即可。

## 4. 当前结果

5 折按 prompt 分组交叉验证：

| 指标 | 数值 |
|---|---|
| OOF Balanced Accuracy | **0.3586** |
| 各折分数 | 0.3445 / 0.3519 / 0.3870 / 0.3278 / 0.3815 |
| 折均值 ± 标准差 | 0.3585 ± 0.0225 |

各类召回率差异较大：`gemini-3.1-pro-preview` 0.767、`gpt-6-astra` 0.633、`claude-opus-5` 0.620；
而 `gpt-5.6-sol`、`claude-fable-5` 只有 0.087，`glm-5.3-flash` 0.167。
低分模型主要是同实验室的"兄弟模型"（如 GPT-5.6 的 luna/sol/terra），风格高度相似，是后续优化的重点。

### 特征消融（同一 5 折分组验证）

| 特征组合 | OOF Balanced Accuracy |
|---|---|
| 词 TF-IDF + 字符 TF-IDF + 风格（本方案） | **0.3586** |
| 词 TF-IDF + 字符 TF-IDF | 0.3030 |
| 字符 TF-IDF only | 0.2934 |
| 词 TF-IDF only | 0.2697 |
| 风格特征 only | 0.2700 |
| 扩展版 200+ 维风格特征（过拟合，未采用） | 0.3119 |

结论：三类特征互补；风格特征单独用只有 0.27，但去掉后整体掉 0.056，是跨 prompt 泛化的关键。
盲目堆更多风格特征反而过拟合。

### 分类器对比

| 分类器 | OOF Balanced Accuracy |
|---|---|
| LinearSVC C=1（本方案） | 0.3586 |
| LinearSVC C=4 | 0.3623 |
| LogisticRegression | 0.3237 |
| ComplementNB | 0.2371 |
| LinearSVC + ComplementNB 概率平均 | 0.3648 |

调参带来的提升在 ±0.006 以内，接近折间波动，因此基线保留最简单、稳定的 `C=1`。

输出文件：

- `outputs/submission.parquet` / `outputs/submission.csv`：提交文件；
- `outputs/cv_summary.json`：CV 汇总；
- `outputs/per_class_recall.csv`：各类召回率；
- `outputs/confusion_matrix.csv`：18×18 混淆矩阵。

## 5. 改进版：测试时 prompt 聚类 + 组内相对风格

这是目前的主推方案：[improved.py](<C:/Users/91044/Desktop/study/WhichLLM/src/improved.py>)。

核心想法：测试 prompt 虽然没见过，但同一 prompt 的约 18 条回答共享主题。只要把它们聚成组，就可以减去组内均值，得到"相对于同题其他模型"的风格特征，从而削弱主题、突出模型差异。

方法：

1. 词/字符 TF-IDF 保留完整维度；
2. 30 维风格特征标准化后拆成两份：绝对风格、组内相对风格（减组均值）；
3. 训练集用真实 `prompt_id` 中心化；测试集用内容词 TF-IDF + SVD + KMeans 聚类，再用聚类均值中心化；
4. 拼接 `[词TF-IDF, 字符TF-IDF, 绝对风格×0.5, 相对风格×0.5]`，接 `LinearSVC`。

聚类质量（5 折验证集，k = 样本数 / 18 × 1.167 ≈ 35）：

- 簇纯度 **0.973**（k=30 时；k=35 时 0.994）；
- 同一 prompt 的样本对落在同一簇的比例 **0.981**；
- 隐藏测试集约 4,000 条，按每题 18 个模型、1.167 倍过聚类估计约 259 个簇；本地 3 条样例样本太少，自动跳过聚类。

结果：

| 方案 | OOF Balanced Accuracy |
|---|---|
| baseline（绝对风格） | 0.3586 |
| Oracle：真实 prompt 中心化 | **0.4037** |
| 测试时 KMeans 聚类中心化 | 0.4015 |
| 测试时 Agglomerative 聚类 | **0.4037** |
| `improved.py`（绝对+相对风格，KMeans k=35/30） | **0.4052** |
| baseline + improved 概率集成 | 0.3971（变差，不采用） |
| rank 风格 / 中心化 SVD 块 | 0.394–0.401（无增益，不采用） |

另外试过：baseline + improved 概率集成 0.3971、Sinkhorn 类别均衡 0.4037、组内 rank 风格 0.4012，都没有超过 0.4052，因此最终只保留 `improved.py` 这一套。

`improved.py` 各折：0.4001 / 0.3981 / 0.4444 / 0.3593 / 0.4241，**5 折全部高于 baseline**。

聚类组数 k 的敏感性（验证折，n≈540）：

| k | 对应每题回答数 | 簇纯度 | OOF |
|---|---|---|---|
| 22 | 24.5 | 0.733 | 0.3819 |
| 26 | 20.8 | 0.866 | 0.3930 |
| 30 | 18.0 | 0.973 | 0.4000 |
| 35 | 15.4 | 0.994 | 0.4052 |
| 40 | 13.5 | 0.997 | 0.3971 |

结论：**宁可略微过聚类，也不要欠聚类**。欠聚类会把不同 prompt 混进同一组，中心化反而引入噪声；`improved.py` 用 `k = n / 18 × 1.167`（验证折上约 k=35），比精确估计稍大，纯度更高、更稳。正式 CV 按这个固定规则报告 **0.4052**。

运行：

```powershell
# 5 折 CV + 全量训练 + 生成提交
D:\miniconda3\envs\Mechine-Learing-Lessons\python.exe src\improved.py --cv

# 跳过 CV，直接生成提交
D:\miniconda3\envs\Mechine-Learing-Lessons\python.exe src\improved.py
```

`improved.py` 是自包含文件（内含 `StyleFeatures` 与数据路径探测），可以整段粘贴到 Kaggle 单元格；提交时会写 `/kaggle/working/submission.parquet`。

## 6. 混淆分析（为什么某些模型难分）

用 `src/analyze_confusions.py` 计算了模型质心的余弦相似度：

| 模型对 | 词 TF-IDF | 字符 TF-IDF |
|---|---|---|
| gpt-5.6-luna / gpt-5.6-sol | 0.794 | 0.952 |
| gpt-5.6-sol / gpt-5.6-terra | 0.792 | 0.952 |
| gemini-3.7-flash / gemini-3.8-flash | 0.796 | 0.952 |
| gpt-5.5 / kimi-k3 | 0.772 | 0.938 |
| glm-5.3 / glm-5.3-flash | 0.786 | 0.945 |

字符级相似度普遍在 0.94–0.95，说明这些模型在标点、句法、排版层面高度同质。

专项分类实验（仍是按 prompt 分组，`src/analyze_clusters.py`）：

| 子集 | 类别数 | OOF Balanced Acc |
|---|---|---|
| GPT-5.6 luna/sol/terra | 3 | 0.444 |
| GPT 全部 5 个 | 5 | 0.420 |
| GPT 5 个 + Kimi + Qwen | 7 | 0.410 |
| Claude 5 个 + GLM 2 个 | 7 | 0.374 |
| Gemini 4 个 | 4 | 0.502 |
| Kimi / Qwen / GPT-5.5 | 3 | 0.651 |
| Gemini 3 个 flash | 3 | 0.447 |
| GLM 5.3 / 5.3-flash | 2 | 0.520 |

结论：

- Kimi/Qwen/GPT 在 18 类全局模型里互相混淆，但单独做 3 类专家能到 0.651，说明它们并非不可分，只是全局线性模型容量被 18 类摊薄。
- GPT-5.6 三兄弟即使单独做 3 类也只有 0.444，字符相似度 0.95，接近同分布，属于"真难"。
- 硬分层（先 6 个 lab 再分模型）不可行：lab 准确率只有 0.550，Kimi/Qwen 大量被误判成 OpenAI；soft 分层 0.352，hard 分层 0.343，都低于全局 0.3586。
- 按混淆簇做专家并 soft 融合，alpha=0.2 时 0.3641（+0.0055），有增益但不大；硬重排反而降到 0.3500。
- 两两二分类看起来不错（GPT-5.6 三兄弟 0.603~0.643，GPT 5 个模型 0.60~0.84），但 OVO 组合后 5 类只有 0.411（投票）/0.416（Bradley-Terry），低于 5 类全局 0.420。pairwise 更适合做误差分析，不能直接替代多分类。
- 手工语义特征（情绪词表、比喻标记、感官/社交/能动性词表）加入后为 0.3548（weight 0.3）和 0.3537（weight 0.6），低于基线，说明低维手工语义标签容易过拟合。

## 7. 后续改进方向

1. **测试时 prompt 聚类归一化（已实现）**：`improved.py` 用内容词聚类 + 组内中心化，把 0.3586 提升到 **0.4052**；这是当前主方案。
2. **混淆簇专家 + soft 融合**：不要按实验室硬分层（实测 lab 只有 0.55）；按 GPT/Kimi/Qwen、Claude/GLM、Gemini 等混淆簇训练专家，再用 alpha 融合（实测 alpha=0.2 时 0.3641）。
3. **模型集成**：LinearSVC + ComplementNB 概率平均（实测 0.3648），或加入不同特征子空间的 SVC。
4. **prompt 不变特征筛选**：只保留在多个 prompt 上都稳定指向同一模型的 n-gram，去掉主题词。
5. **语义表征**：用 DeBERTa / sentence-transformers 提取句向量，再接线性分类头（需要 GPU 或下载预训练权重）；这比手工情绪/比喻标签更靠谱，是下一步提升上限的主要方向。
6. **校准**：Balanced Accuracy 下可用 Sinkhorn / 类别先验修正、每类 bias 调整，避免某些类被系统性压低。

## 8. 文件结构

```
WhichLLM/
├── data/                      # 解压后的 train.csv / test.csv / sample_submission.parquet
├── src/
│   ├── improved.py            # 主方案：完整 TF-IDF + prompt 聚类中心化风格
│   ├── baseline.py            # 基线：绝对风格 + 分组 CV + 提交
│   ├── style_features.py      # 扩展版风格特征（实验用，最终未采用）
│   ├── experiment.py          # 特征消融
│   ├── experiment2.py         # 扩展风格特征 / 功能词块实验
│   ├── experiment3.py         # 分类器调参与集成实验
│   ├── analyze_confusions.py  # 混淆对、质心相似度、区分词分析
│   ├── analyze_clusters.py    # 易混模型簇的专项分类
│   ├── experiment_hier.py     # 分层分类实验
│   ├── experiment_mixture.py  # 混淆簇专家 + 全局模型融合
│   ├── experiment_semantic.py # 情绪/比喻/性格等语义特征实验
│   ├── experiment_center.py   # Oracle 组内中心化上界
│   ├── experiment_center2.py  # 完整 TF-IDF + 相对风格
│   ├── experiment_center3.py  # rank 风格 / 中心化 SVD 增量
│   ├── experiment_cluster_center.py # 测试时聚类模拟
│   ├── experiment_k_sensitivity.py  # 聚类组数 k 敏感性
│   ├── experiment_ensemble.py # baseline + improved 集成
│   ├── experiment_pairwise.py # GPT 两两二分类
│   ├── experiment_ovo.py      # GPT OVO 组合
│   ├── experiment_sinkhorn.py # Sinkhorn 类别均衡校准
│   ├── embed_deberta.py       # 冻结 DeBERTa embedding 抽取
│   ├── eval_embeddings.py     # embedding CV 评估
│   ├── experiment_embed_combine.py # embedding + improved 特征拼接
│   ├── experiment_allocation.py    # 篇幅/覆盖度分配特征
│   ├── analyze_allocation.py       # 分配特征描述统计
│   ├── experiment_phrases.py       # 2~4 元词组挖掘 v1
│   ├── experiment_phrases2.py      # 3~5 元词组 + share/lift v2
│   ├── experiment_skipgrams.py     # skip-gram 非相邻词对 v3
│   ├── mine_templates.py           # 排他句首/句尾模板挖掘
│   ├── experiment_templates.py     # 排他模板特征 CV
│   ├── finetune_deberta_kaggle.py  # DeBERTa GPU 微调 / 提交
│   ├── final_ensemble.py           # 最终方案：sparse + 多 DeBERTa log 融合
│   ├── experiment_blend.py         # sparse + 单 embedding 概率融合
│   ├── experiment_blend_multi2.py  # 多 embedding LDA/LR 融合权重搜索
│   ├── eval_lda.py                 # 单个 embedding 的 LDA 评估
│   └── eval_lda_multi.py           # 拼接 embedding 的 LDA 评估
├── outputs/                   # 运行产物
├── requirements.txt
└── README.md
```

> 注：本仓库的 `test.csv` 只有 3 条公开样例，因此本地生成的 `submission.parquet` 只有 3 行；提交到 Kaggle 后，同一份代码会在隐藏测试集（约 4,000 条）上重新运行。

## 9. Kaggle 工作区文件结构

工作区: /kaggle/working

```text
working/
──────────────────────────────────────────────────
目录: 0  文件: 0  总计: 0.0B  错误: 0
```

工作区: /kaggle/input

```text
input/
└─ competitions/
   └─ name-that-llm/
      ├─ sample_submission.parquet  (899.0B)
      ├─ test.csv  (2.2KB)
      └─ train.csv  (2.0MB)
```

注意：本竞赛需要一个名为 `submission.parquet` 的提交文件。请选择一个能产生预期输出的 Notebook 版本。
This Competition requires a submission file named submission.parquet. Please select a Notebook Version that produces the expected output.

对应处理：当前 `improved.py` 会同时写 `outputs/improved_submission.parquet` 和 `/kaggle/working/submission.parquet`；提交时必须用 **Save & Run All (Commit)** 后成功跑完的版本，交互式会话不算。

## 10. DeBERTa / embedding 实测

本地装了 CPU 版 `torch 2.15`、`transformers 5.23`、`sentencepiece`（装在 `pylibs/`，已加入 `.gitignore`）；模型从 ModelScope 下载到 `models/deberta-v3-xsmall`（HuggingFace 直连被 TLS 阻断）。

### 10.1 冻结 embedding（不推荐单独用）

`DeBERTa-v3-xsmall`，mean pooling，`max_length=128`，L2 归一化，LogisticRegression，5 折按 prompt 分组：

| 特征 | OOF |
|---|---|
| embedding only | 0.2845 |
| embedding + Oracle prompt 中心化 | 0.3593 |
| embedding + 测试时聚类中心化 | 0.3504 |
| embedding 拼到 improved 特征（权重 0.3/0.6） | 0.3034–0.3723（下降） |

结论：xsmall 冻结向量不足以超过 `improved.py` 的 **0.4052**；DeBERTa 的价值需要微调才能发挥。拼接反而降分，说明它的语义方向和手工特征冗余/冲突。

### 10.2 微调脚本（Kaggle GPU）

脚本：[finetune_deberta_kaggle.py](<C:/Users/91044/Desktop/study/WhichLLM/src/finetune_deberta_kaggle.py>)

- `AutoModelForSequenceClassification`，18 类，class-weighted CrossEntropy；
- 按 `prompt_id` 分组 5 折 CV，输出 OOF Balanced Accuracy 和混淆矩阵；
- 支持 `--cv-only`、`--model-name`、`--smoke-test`；
- 本地用 xsmall 做了 smoke test（32 条、1 epoch、3 行提交），训练/预测/写文件链路已通过。

Kaggle 用法：

```bash
# 1) 联网时直接用 HF 模型
!python finetune_deberta_kaggle.py --cv --model-name microsoft/deberta-v3-base

# 2) 离线提交：先把模型文件作为 Kaggle Dataset 挂载，再指向本地目录
!python finetune_deberta_kaggle.py --cv --cv-only --model-name /kaggle/input/deberta-v3-base
!python finetune_deberta_kaggle.py --model-name /kaggle/input/deberta-v3-base
```

建议参数：`--max-length 256 --batch-size 8 --lr 2e-5 --epochs 3 --fp16`；显存不足时把 `--grad-accum` 调到 2–4。代码竞赛提交时模型必须离线可用，建议挂 Dataset 而不是依赖联网下载。

本地没有 GPU，微调的 CV 分数未实测；预期微调 base 会明显高于 TF-IDF 的 0.4052，但需要在 Kaggle 上跑 `--cv` 确认后再作为主方案。

### 10.3 相关文件

- `src/embed_deberta.py`：冻结 embedding 抽取（支持本地目录 / HF 名称 / CUDA）；
- `src/eval_embeddings.py`：embedding 的 CV 评估；
- `src/experiment_embed_combine.py`：embedding 与 improved 特征拼接；
- `src/finetune_deberta_kaggle.py`：GPU 微调与提交脚本。

### 10.4 方案 A：词组 / 搭配 / 模板挖掘（负结果）
按“模型口头禅”假设做了三版特征，均在训练折内选词、验证折不参与，按 prompt 分组 CV：

| 版本 | 做法 | 选出的特征 | OOF |
|---|---|---|---|
| v1 | 2~4 元词组，`max_pres - mean_pres` 选词，二值 | ~100 | 0.3908（权重 0.3）/ 0.3586（0.6） |
| v2 | 3~5 元词组，加 share/lift + 停用词过滤，TF-IDF | ~711 | 0.4037（0.2）/ 0.3986（0.4） |
| v3 | skip-gram（间隔 2~4 词的非相邻词对） | 600 | 0.4015（0.2）/ 0.3908（0.4） |

对照：当前 `improved.py` 为 **0.4052**。

结论：

- “口头禅”信号确实存在（log-odds 能看到 `not merely`、`rather than`、`seems to` 等），但**简单的词组 presence/TF-IDF 特征没有增量**；
- 现有 word TF-IDF 1~2 元语法已经覆盖了大部分相邻搭配；非相邻 skip-gram 又太稀疏、噪声大；
- 选出的高频词组里仍混有 `of the`、`it is` 这类通用结构，说明“跨 prompt 稳定”不等于“有区分度”；
- 这条路在当前特征体系下不建议继续加特征；同样的想法更适合用**序列似然/生成式打分**或**微调序列模型**来实现。

### 10.5 排他句式挖掘（修正版，仍是负结果）

针对“模型独有句式”重新做了一版：把每句转成功能词骨架（内容词替换为 `_`，保留功能词和标点），再抽句首/句尾 4-token 模板；只保留“某模型在 >=3 个 prompt 出现、其他模型 <=1 个 prompt 出现”的排他模板。

能挖到的例子：

| 模型 | 排他模板 | 该模型 prompt 数 / 次高模型 |
|---|---|---|
| gemini-3.1-pro-preview | `it is a _` | 7 / 2 |
| gemini-3.1-pro-preview | `it was a _` | 5 / 1 |
| gemini-3.6-flash | `as _ _ _` | 10 / 5 |
| gemini-3.6-flash | `_ within the _` | 10 / 5 |
| gemini-3.8-flash | `_ of _ _` | 8 / 3 |
| gpt-6-astra | `the _ _ is` | 10 / 6 |
| gpt-5.6-luna | `the _ is therefore` | 4 / 1 |
| claude-opus-5 | `nothing in the _` | 3 / 0 |
| kimi-k3 | `a _ is a` | 3 / 0 |

结论：

- **完整句子骨架太稀疏**：150 个 prompt 里最多只有 2 个模板能复现 >=2 次，无法当特征；
- 句首/句尾模板能挖到排他模式，但每个只覆盖 3~10 个 prompt，信号太稀；
- 接入后 OOF：0.4048（openers）/ 0.4052（openers+closers）/ 0.4052（all），相对 0.4052 **没有增益**；
- 这说明模型风格是**大量小模式组成的分布**，不是一两个“招牌句式”；TF-IDF 已经在聚合这些模式，手工挑模板反而丢信息。

### 10.6 关于“用全部数据”

确认：`train.csv` 共 **2,699 条**，18 个模型（17 个 150 条 + `claude-fable-5` 149 条），150 个 prompt；`improved.py` 的 5 折 OOF 使用了全部 2,699 条，没有下采样。本地 `test.csv` 只有 3 条公开样例，是测试集样例，不参与训练；隐藏测试集约 4,000 条。

## 11. GPU 最终方案：DeBERTa-large 冻结 + 多模型融合（0.5957）

这是目前最强方案：[final_ensemble.py](<C:/Users/91044/Desktop/study/WhichLLM/src/final_ensemble.py>)。

### 11.1 做法

1. 用冻结的 DeBERTa 抽句向量（mean pooling，`max_length=384`）：
   - `deberta-v3-base` L384 mean / last4
   - `deberta-v3-small` L384 mean
   - `deberta-v3-large` L384 mean（fp16，batch 4）
2. 每个 embedding 做标准化，并拼接“组内中心化 embedding”（减同 prompt/同簇均值）；
3. 每个 embedding 接两个分类器：LDA（`solver=lsqr, shrinkage=auto`）和 LogisticRegression（C=0.1）；
4. sparse 侧沿用 `improved.py` 的 TF-IDF + 相对风格 + LinearSVC；
5. 所有组件做 log 融合：`p ∝ ∏ p_i^{w_i}`，权重在 OOF 上坐标上升；
6. 测试集用 5 折模型的概率平均。

### 11.2 结果

| 模型/组件 | OOF |
|---|---|
| baseline | 0.3586 |
| improved（TF-IDF + 聚类风格） | 0.4052 |
| base L384 mean + LDA | 0.4953 |
| base L384 last4 + LDA | 0.4983 |
| large L384 mean + LDA | 0.5224 |
| large L384 last4 + LDA | 0.5305 |
| **最终 log 融合** | **0.5957** |

最终权重（OOF 坐标上升）：

- sparse 0.556
- large-mean LDA 0.102 / LR 0.149
- base-mean LR 0.048、base-last4 LDA 0.048 / LR 0.048、small LR 0.048
- 其余组件权重为 0

### 11.3 为什么有效（原理）

- **冻结 large 比 base 强**：large 的语义表示更好，冻结 LDA 就有 0.5224；微调在 2699 条/18 类上反而过拟合（8 epoch 训练集 0.53、验证 0.328）。
- **组内中心化是关键**：测试 prompt 不同，绝对语义会被主题主导；减去同 prompt 均值后，embedding 更像“同题下的相对风格”。
- **LDA 比 LR 适合这里**：2699 样本、768~1024 维、18 类，LDA 的收缩协方差估计（shrinkage）比独立 LR 更稳，实测 0.4953 vs 0.4716。
- **sparse + embedding 误差互补**：sparse 抓字符/标点/局部风格，embedding 抓整体语义/句式；log 融合相当于按置信度加权，比线性概率平均高（0.5957 vs 0.5560）。
- **5 折模型平均**：测试集用 5 个折模型概率平均，降低单模型方差。

### 11.4 复现命令

```powershell
# 1) 抽 embedding（GPU；base/small/large 各一次）
python src/embed_deberta.py --model-dir models/deberta-v3-base --max-length 384 --batch-size 32 --device cuda --pooling mean --tag deberta_base_L384_mean
python src/embed_deberta.py --model-dir models/deberta-v3-base --max-length 384 --batch-size 16 --device cuda --pooling last4 --tag deberta_base_L384_last4
python src/embed_deberta.py --model-dir models/deberta-v3-small --max-length 384 --batch-size 24 --device cuda --pooling mean --tag deberta_small_L384_mean
python src/embed_deberta.py --model-dir models/deberta-v3-large --max-length 384 --batch-size 4 --device cuda --dtype float16 --pooling mean --tag deberta_large_L384_mean

# 2) 训练 5 折融合 + 生成提交
python src/final_ensemble.py
```

本地 GPU：RTX 5070 Laptop 8.5GB，CUDA 12.8；large 用 fp16、batch 4。Kaggle 上把 data/test.csv 换成隐藏测试集，先抽 test embedding，再跑 `final_ensemble.py`。

### 11.5 还差什么

- 公开强方案约 0.65，当前 0.5957 还有 ~0.05 空间；
- 下一步：对比学习微调 / LoRA、更好的 prompt 聚类、更多 backbone（如 bge/e5）、Sinkhorn 校准；
- 手工词组/句式特征已验证无增益，不再投入。

### 11.6 本轮自主迭代记录（2026-12-06）

复跑主方案和新增特征实验：

| 实验 | OOF Balanced Accuracy | 结论 |
|---|---:|---|
| `improved.py`（稀疏主方案） | **0.4052** | 基线复核通过，5折分数为 0.4001 / 0.3981 / 0.4444 / 0.3593 / 0.4241 |
| 篇幅分配特征（权重 0.3） | 0.3961 | 负结果，不采用 |
| 篇幅分配特征（权重 0.6） | 0.3928 | 负结果，不采用 |
| DeBERTa-base-L256 原始 embedding + 中心化 embedding（权重 0.3） | 0.4223 | 低成本增量，中心化 embedding 有效 |
| DeBERTa-base-L256 原始 embedding 拼接（权重 0.3） | 0.3745 | 负结果，不采用 |
| 多组件 log 融合（最终方案复核） | **0.5957** | 当前最好方案，复核通过 |

中心化 embedding 权重的局部搜索已进一步完成：

| 中心化 embedding 权重 | sparse+cE OOF |
|---:|---:|
| 0.020 | 0.4812 |
| 0.035 | 0.5041 |
| 0.0425 | 0.5049 |
| **0.045** | **0.5060** |
| 0.0475 | 0.5041 |
| 0.050 | 0.5001 |
| 0.100 | 0.4775 |

完整实验记录见 `outputs/iteration_log.json`。下一轮优先验证 base/small/large 的同类中心化权重，并比较 LDA/LR 混合权重；篇幅特征、模板特征、非中心化 embedding 拼接不再继续。


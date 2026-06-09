# Codex 执行提示词：贝叶斯假设检验、改进贝叶斯模型与专题报告生成

你现在位于一个音频人声/无人声二分类项目的仓库根目录。请基于当前仓库的真实结构、真实代码、真实数据和真实结果文件完成任务。不要凭空编造实验结果，不要写死指标，不要为了“看起来变好”而伪造数据。

## 0. 项目背景与已有结构

这是一个基于传统机器学习的 MP3 音频二分类项目，任务是判断音频片段是否包含人声。已有分类器包括：

- SVM
- BP 神经网络
- 高斯朴素贝叶斯 GaussianNB

项目特征流大致为：

```text
MP3 → librosa 加载 → 提取音频特征 → 时间轴统计聚合 → 1000 维固定长度向量
→ StandardScaler → PCA(0.95) → 分类器
```

已有音频特征包括：

- MFCC
- Δ MFCC
- ΔΔ MFCC
- Log-Mel Spectrogram
- Spectral Centroid
- Spectral Rolloff
- Spectral Bandwidth
- Spectral Contrast
- Zero Crossing Rate
- RMS Energy

每类特征沿时间轴计算：

- mean
- std
- min
- max
- median

请先读取并理解以下文件，如果文件不存在，给出 warning，不要直接崩溃：

```text
README.md
CLAUDE.md
TODO.md
audio_features.py
model_factory.py
evaluation_utils.py
train_compare_classifiers.py
evaluate_model.py
predict_voice.py
requirements.txt
models/
results/
training/
testing/
```

当前仓库约定可能包含：

```text
audio_features.py
  ├── extract_features()
  ├── load_dataset()
  └── compute_statistics()

model_factory.py
  └── create_model("svm" / "bp" / "bayes")

evaluation_utils.py
  ├── evaluate_classifier()
  ├── print_evaluation_results()
  └── save_predictions_csv()

training/{voices,un-voices}/*.mp3
testing/{voices,un-voices}/*.mp3
models/voice_{svm,bp,bayes}_pipeline.joblib
results/model_comparison.csv
results/test_predictions_{svm,bp,bayes}.csv
reports/
reports/figures/
```

必须以实际仓库为准，不要假设所有文件一定存在。

---

## 1. 总目标

我现在希望围绕“朴素贝叶斯表现不佳是否源于条件独立假设不合理”做一个专题实验。请完成以下内容：

1. 计算 PCA 降维前、PCA 降维后、PCA whitening 后，每个类别内部协方差矩阵的非对角占比，用来量化朴素贝叶斯条件独立假设是否合理。
2. 实现两类改进贝叶斯方法。
3. 比较以下模型性能差距：

   - GaussianNB
   - 改进贝叶斯方法 1：LDA / Shrinkage LDA，即共享完整协方差高斯贝叶斯判别模型
   - 改进贝叶斯方法 2：Regularized QDA，即每类完整协方差高斯贝叶斯判别模型
   - Logistic Regression
   - 当前目录下的results/文件夹是已有 SVM / BP / 贝叶斯 的结果，也一起纳入总对比；但本专题重点放在贝叶斯及其改进上。

4. 最后生成一份单独的专题报告，专门讨论：

   - 贝叶斯算法假设的合理性判定
   - 两种改进贝叶斯思路
   - 改进效果评估
   - 和 GaussianNB、LDA/QDA、Logistic Regression、已有 SVM/BP 的差距
   - 大量图表
   - 中文报告正文
   - 图表必须处理 matplotlib 中文黑框/乱码问题

---

## 2. 强制原则

### 2.1 不许编造结果

所有实验结果必须来自真实运行、真实 CSV/JSON、真实模型预测或真实音频特征计算。

如果缺少数据或结果文件：

- 给出 `[WARN]`
- 尽可能继续完成可完成部分
- 在报告“实验限制”中说明缺失文件影响了什么分析

如果完全没有训练集、测试集和结果文件，输出：

```text
[ERROR] No usable data or result files found.
Please run: python train_compare_classifiers.py
```

然后停止，不要生成假报告。

### 2.2 不要数据泄漏

必须严格区分训练集和测试集：

- `StandardScaler` 只能 fit 在训练集上。
- PCA 只能 fit 在训练集上。
- 模型只能 fit 在训练集上。
- 如果要调参或调阈值，只能在训练集内部做 Stratified K-Fold 或 train/validation split，不能用测试集调阈值。
- 测试集只用于最终评估。

### 2.3 不要破坏现有核心逻辑

- 不要重写 `audio_features.py` 的核心特征提取逻辑。
- 优先复用 `extract_features()`、`load_dataset()`、`evaluate_classifier()` 等已有函数。
- 不要删除已有模型、已有结果文件。
- 新增脚本、工具函数和报告生成逻辑时，要向后兼容。

---

## 3. 需要新增或修改的文件

请尽量按下面方式组织，如果仓库已有相似脚本，可以在保持兼容的前提下整合：

```text
bayes_assumption_analysis.py
train_bayes_improvements.py
generate_bayes_assumption_report.py
bayes_analysis_utils.py              # 可选，如果函数很多
```

也可以修改：

```text
model_factory.py
evaluation_utils.py
README.md
CLAUDE.md
requirements.txt
```

但修改要克制，不要破坏已有入口。

最终至少应能运行：

```bash
python train_bayes_improvements.py
python generate_bayes_assumption_report.py
```

如果你把训练和报告整合到一个脚本，也要保证命令清晰，例如：

```bash
python train_bayes_improvements.py --run-all
```

---

## 4. 协方差非对角占比分析

### 4.1 分析对象

请对以下三种特征空间分别分析：

1. `raw_standardized`

   ```text
   原始 1000 维特征经过 StandardScaler 后
   ```

2. `pca`

   ```text
   StandardScaler → PCA(n_components=0.95, whiten=False)
   ```

3. `pca_whiten`

   ```text
   StandardScaler → PCA(n_components=0.95, whiten=True)
   ```

注意：PCA 和 scaler 都只能在训练集上 fit。协方差假设分析优先基于训练集；测试集可以作为补充分析，但不能用于模型选择。

### 4.2 每个类别内单独计算

朴素贝叶斯假设是类别条件独立：

```text
P(x1, x2, ..., xd | y) = Π P(xj | y)
```

所以必须分别在每个类别内计算，不要只把所有类别样本混在一起。

类别通常为：

```text
voices
un-voices
```

如果实际标签不同，请自动识别。

### 4.3 必须计算的指标

对每个 `space` 和每个 `class_label` 计算：

```python
cov = np.cov(X_cls, rowvar=False)

diag = np.diag(np.diag(cov))
offdiag = cov - diag

offdiag_abs_ratio = np.sum(np.abs(offdiag)) / (np.sum(np.abs(np.diag(cov))) + eps)

offdiag_fro_ratio = np.linalg.norm(offdiag, ord="fro") / (np.linalg.norm(cov, ord="fro") + eps)
```

同时计算相关矩阵指标：

```python
corr = np.corrcoef(X_cls, rowvar=False)
upper = corr[np.triu_indices_from(corr, k=1)]

mean_abs_corr = np.nanmean(np.abs(upper))
median_abs_corr = np.nanmedian(np.abs(upper))
max_abs_corr = np.nanmax(np.abs(upper))
high_corr_pair_ratio_03 = np.mean(np.abs(upper) > 0.3)
high_corr_pair_ratio_05 = np.mean(np.abs(upper) > 0.5)
```

再补充：

```text
n_samples
n_features
pca_n_components
pca_explained_variance_sum
condition_number_safe
```

如果维度过高导致相关矩阵或协方差矩阵绘图不可读：

- 指标照常计算
- 热力图只画前 30～50 维，或按方差/相关性选择 top-k 特征
- 报告中说明热力图是抽样/截取维度展示

### 4.4 输出结果文件

保存：

```text
results/bayes_assumption_metrics.csv
results/bayes_assumption_metrics.json
```

字段至少包括：

```text
space
class_label
n_samples
n_features
offdiag_abs_ratio
offdiag_fro_ratio
mean_abs_corr
median_abs_corr
max_abs_corr
high_corr_pair_ratio_03
high_corr_pair_ratio_05
pca_n_components
pca_explained_variance_sum
condition_number_safe
```

### 4.5 假设合理性判定

请在报告中给出“启发式”判定，而不是绝对数学结论。建议规则：

```text
如果类别内 mean_abs_corr 明显大于 0.1～0.2，
或者 high_corr_pair_ratio_03 较高，
或者 offdiag_fro_ratio / offdiag_abs_ratio 明显不接近 0，
则说明朴素贝叶斯的条件独立假设较弱。

如果 PCA 后全局协方差接近对角，但类别内协方差仍存在较明显非对角元素，
说明 PCA 不能保证类别条件独立。

如果 PCA whitening 后整体相关性下降，但 GaussianNB 仍不如 LDA/QDA，
说明问题可能不只是线性相关，还包括高斯假设、类别边界表达能力、样本分布偏离等。
```

不要说“证明特征不独立”，要写成“证据表明条件独立假设不够合理”。

---

## 5. 两类改进贝叶斯方法

请实现下面两类方法，并和 GaussianNB 比较。

### 5.1 改进方法一：LDA / Shrinkage LDA

解释为：

```text
高斯朴素贝叶斯假设每个类别的协方差矩阵是对角阵；
LDA 放宽该假设，允许特征之间相关，但假设所有类别共享同一个完整协方差矩阵。
```

实现建议：

```python
Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=..., random_state=42)),
    ("classifier", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
])
```

也可以对比：

```python
LinearDiscriminantAnalysis(solver="svd")
LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
```

优先选择验证集或交叉验证 F1-score 更好的配置。

### 5.2 改进方法二：Regularized QDA

解释为：

```text
QDA 进一步放宽 LDA 的共享协方差假设，允许每个类别拥有自己的完整协方差矩阵；
这相当于从 GaussianNB 的“每类对角协方差”扩展到“每类完整协方差”。
```

实现建议：

```python
Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=..., random_state=42)),
    ("classifier", QuadraticDiscriminantAnalysis(reg_param=...))
])
```

调参建议：

```python
pca__n_components: [0.90, 0.95, 0.99]
classifier__reg_param: [0.0, 0.01, 0.05, 0.1, 0.2, 0.5]
```

如果样本数较少或 QDA 出现奇异矩阵警告：

- 增大 `reg_param`
- 降低 PCA 保留方差比例
- 限制 PCA 后维度不超过 `min_class_samples - 2`
- 在报告中说明 QDA 对样本量和协方差估计更敏感

### 5.3 baseline 与对照模型

请至少包含：

```text
GaussianNB
LDA / Shrinkage LDA
Regularized QDA
Logistic Regression
```

如果已有结果可用，也纳入：

```text
SVM
BP Neural Network
```

Logistic Regression 建议：

```python
Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=0.95, random_state=42)),
    ("classifier", LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=42
    ))
])
```

---

## 6. 训练与评估要求

### 6.1 数据加载

优先复用当前项目的：

```python
from audio_features import load_dataset
```

如果已有 `load_dataset()` 可以分别加载训练集和测试集，则使用它。否则写兼容函数，但不要复制粘贴大量特征提取逻辑。

加载路径：

```text
training/
testing/
```

支持：

```text
training/voices
training/un-voices
testing/voices
testing/un-voices
```

### 6.2 评价指标

必须计算：

```text
accuracy
precision
recall
f1
roc_auc
confusion_matrix
tn
fp
fn
tp
false_positive_rate
false_negative_rate
specificity
balanced_accuracy
train_time_sec
predict_time_sec
model_size_kb
```

正类定义优先为 `voices`。如果实际标签不同，自动识别最接近 “voice” 的标签；不能识别时，在报告中说明，并按排序后的第二个类别作为正类。

### 6.3 输出文件

保存：

```text
results/bayes_model_comparison.csv
results/bayes_model_comparison.json
results/test_predictions_gaussian_nb.csv
results/test_predictions_lda.csv
results/test_predictions_qda.csv
results/test_predictions_logreg.csv
```

如果纳入已有 SVM / BP，也可以复制或整合到：

```text
results/bayes_extended_model_comparison.csv
```

逐文件预测 CSV 字段至少包括：

```text
filename
file_path
true_label
predicted_label
correct
prob_un_voice
prob_voice
confidence
model
```

如果模型没有 `predict_proba`，尝试使用 `decision_function` 并说明；但本任务中的 GaussianNB/LDA/QDA/LogReg 通常都有概率输出。

### 6.4 模型保存

保存新增模型：

```text
models/voice_gaussian_nb_retrained_pipeline.joblib
models/voice_lda_pipeline.joblib
models/voice_qda_pipeline.joblib
models/voice_logreg_pipeline.joblib
models/model_info_gaussian_nb_retrained.json
models/model_info_lda.json
models/model_info_qda.json
models/model_info_logreg.json
```

JSON 元信息包括：

```text
model_name
pipeline_steps
train_samples
test_samples
classes
positive_class
random_state
pca_n_components
pca_explained_variance_sum
metrics
created_at
```

---

## 7. 可视化图表要求

生成大量图片，保存到：

```text
reports/figures/
```

所有图片必须是 `.png`，建议 `dpi=300`。

### 7.1 matplotlib 中文字体处理，必须做

请实现：

```python
def configure_matplotlib_fonts():
    """
    Configure matplotlib font settings.

    If a Chinese font is available, use it for Chinese labels.
    If no Chinese font is available, return False and use English labels
    in all generated figures to avoid tofu boxes or garbled text.
    """
```

要求：

1. 使用 `matplotlib.font_manager` 检查可用字体。
2. 优先尝试：

   ```text
   SimHei
   Microsoft YaHei
   PingFang SC
   Heiti SC
   Songti SC
   Noto Sans CJK SC
   Source Han Sans SC
   WenQuanYi Micro Hei
   Arial Unicode MS
   ```

3. 如果找到中文字体：

   ```python
   plt.rcParams["font.sans-serif"] = [font_name]
   plt.rcParams["axes.unicode_minus"] = False
   ```

4. 如果找不到中文字体：

   - 图表标题、坐标轴、图例、注释全部使用英文
   - 报告正文仍用中文
   - 控制台输出：

   ```text
   [WARN] No Chinese font found for matplotlib. Figures will use English labels to avoid garbled text.
   ```

5. 不允许生成中文乱码、黑框、方框图。

建议实现：

```python
USE_CHINESE_FIG_LABELS = configure_matplotlib_fonts()

def label_text(cn: str, en: str) -> str:
    return cn if USE_CHINESE_FIG_LABELS else en
```

### 7.2 假设检验相关图

至少生成：

```text
reports/figures/bayes_offdiag_ratio_by_space.png
reports/figures/bayes_mean_abs_corr_by_space.png
reports/figures/bayes_high_corr_pair_ratio.png
reports/figures/bayes_assumption_verdict.png
reports/figures/correlation_heatmap_raw_voices.png
reports/figures/correlation_heatmap_raw_un_voices.png
reports/figures/correlation_heatmap_pca_voices.png
reports/figures/correlation_heatmap_pca_un_voices.png
reports/figures/correlation_heatmap_pca_whiten_voices.png
reports/figures/correlation_heatmap_pca_whiten_un_voices.png
reports/figures/pca_dimension_reduction_bayes.png
reports/figures/pca_explained_variance_curve_bayes.png
```

说明：

- 热力图维度太高时只画 top-k 或前 k 个特征。
- 热力图需要清楚标注 class 和 feature space。
- 对比图按类别分组，展示 raw_standardized / pca / pca_whiten 的变化。

### 7.3 模型性能图

至少生成：

```text
reports/figures/bayes_model_accuracy_comparison.png
reports/figures/bayes_model_metrics_grouped_bar.png
reports/figures/bayes_model_roc_auc_comparison.png
reports/figures/bayes_model_radar_chart.png
reports/figures/bayes_fp_fn_comparison.png
reports/figures/bayes_error_count_comparison.png
reports/figures/bayes_confusion_matrix_gaussian_nb.png
reports/figures/bayes_confusion_matrix_lda.png
reports/figures/bayes_confusion_matrix_qda.png
reports/figures/bayes_confusion_matrix_logreg.png
reports/figures/bayes_confusion_matrix_gaussian_nb_normalized.png
reports/figures/bayes_confusion_matrix_lda_normalized.png
reports/figures/bayes_confusion_matrix_qda_normalized.png
reports/figures/bayes_confusion_matrix_logreg_normalized.png
reports/figures/bayes_roc_curves.png
reports/figures/bayes_precision_recall_curves.png
reports/figures/bayes_probability_distribution.png
reports/figures/bayes_confidence_boxplot.png
reports/figures/bayes_model_agreement_heatmap.png
reports/figures/bayes_common_errors.png
reports/figures/bayes_model_time_comparison.png
reports/figures/bayes_model_size_comparison.png
```

如果缺少某图所需字段，跳过该图并在报告中说明，不要崩溃。

### 7.4 图表风格

- 普通柱状图：`figsize=(8, 5)`
- 热力图：`figsize=(6, 5)` 或更大
- 雷达图：`figsize=(7, 7)`
- 每张图 `plt.tight_layout()`
- 保存后 `plt.close()`
- 柱状图标注数值
- 混淆矩阵显示数量
- 归一化混淆矩阵显示百分比
- 不要生成空白图
- 不要把所有图做成同一种类型；至少包含柱状图、分组柱状图、堆叠柱状图、热力图、雷达图、箱线图、概率分布图。

---

## 8. 专题报告要求

新增报告：

```text
reports/bayes_assumption_and_improvement_report.md
reports/bayes_assumption_and_improvement_report.html
```

如果能无痛生成 PDF，也可以额外生成：

```text
reports/bayes_assumption_and_improvement_report.pdf
```

PDF 不是必须项，不要因为 PDF 失败导致任务失败。

### 8.1 报告标题

```text
贝叶斯分类假设合理性分析与改进方法评估报告
```

### 8.2 报告结构

报告至少包含以下章节：

```text
摘要
1. 研究背景与问题提出
2. 项目数据与特征工程概述
3. 朴素贝叶斯的条件独立假设
4. PCA 前后的类别内协方差分析
5. 假设合理性判定
6. 改进方法一：共享完整协方差的 LDA / Shrinkage LDA
7. 改进方法二：类别完整协方差的 Regularized QDA
8. 对照模型：GaussianNB 与 Logistic Regression
9. 实验设置与评估指标
10. 实验结果与图表展示
11. 错误样本与 FP/FN 分析
12. 改进效果评估
13. 实验限制
14. 结论与后续优化方向
```

### 8.3 报告必须插入的公式

用 Markdown / LaTeX 写出：

```latex
P(x_1,x_2,\dots,x_d \mid y)=\prod_{j=1}^{d}P(x_j\mid y)
```

```latex
R_{\mathrm{offdiag}} =
\frac{\sum_{i\ne j}|\Sigma_{ij}|}{\sum_i|\Sigma_{ii}|+\epsilon}
```

```latex
R_{\mathrm{fro}} =
\frac{\|\Sigma-\mathrm{diag}(\Sigma)\|_F}{\|\Sigma\|_F+\epsilon}
```

并解释：

- GaussianNB 近似等价于每类协方差矩阵为对角阵
- LDA 使用共享完整协方差
- QDA 使用每类完整协方差
- Logistic Regression 不依赖特征条件独立假设

### 8.4 报告中的代码片段

报告中必须放入简短代码或伪代码，代码块不要超过 40 行，优先 10～25 行。

至少包含：

1. 类别内协方差非对角占比计算代码
2. 类别内相关性统计代码
3. LDA/QDA 改进模型 pipeline 代码
4. 评估指标计算代码

示例代码方向：

```python
def offdiag_ratio(X_cls, eps=1e-12):
    cov = np.cov(X_cls, rowvar=False)
    diag = np.diag(np.diag(cov))
    offdiag = cov - diag
    return np.sum(np.abs(offdiag)) / (np.sum(np.abs(np.diag(cov))) + eps)
```

```python
models = {
    "GaussianNB": GaussianNB(),
    "LDA": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    "QDA": QuadraticDiscriminantAnalysis(reg_param=0.1),
    "LogisticRegression": LogisticRegression(max_iter=5000, class_weight="balanced"),
}
```

### 8.5 报告必须包含的表格

至少包含：

1. 协方差非对角占比结果表

```markdown
| 特征空间 | 类别 | 特征维度 | 非对角绝对占比 | Frobenius 非对角占比 | 平均绝对相关系数 | 高相关对比例 |
|---|---:|---:|---:|---:|---:|---:|
```

2. 模型性能对比表

```markdown
| 模型 | Accuracy | Precision | Recall | F1 | ROC-AUC | FP | FN | 训练耗时 | 预测耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
```

3. 错误样本示例表

```markdown
| 文件名 | 真实标签 | GaussianNB | LDA | QDA | LogisticRegression | 错误模型 |
|---|---|---|---|---|---|---|
```

### 8.6 报告分析逻辑

请自动从真实结果中得出结论：

- 哪个模型 Accuracy 最高
- 哪个模型 F1 最高
- 哪个模型 Recall 最高
- 哪个模型 Precision 最高
- 哪个模型 ROC-AUC 最高
- GaussianNB 是否 FP 偏多
- GaussianNB 是否 FN 偏多
- LDA 是否相对 GaussianNB 改善
- QDA 是否相对 GaussianNB 改善
- Logistic Regression 是否优于贝叶斯系模型
- PCA / whitening 是否降低类别内相关性
- 朴素贝叶斯假设是否合理

如果改进不明显或没有改善，必须如实写，不要硬说有效。可以解释原因：

- 样本量太小导致 QDA 协方差估计不稳
- PCA 已经消除了大部分线性相关，NB 的问题可能来自非高斯分布
- 特征统计量之间仍有非线性依赖
- train/test 分布差异
- 预测阈值或类别不平衡影响

### 8.7 报告中的“良好改进效果”

请通过合理的、无数据泄漏的调参来争取改进效果，例如：

- LDA 使用 `solver="lsqr", shrinkage="auto"`
- QDA 网格搜索 `reg_param`
- PCA 保留方差比例在 `[0.90, 0.95, 0.99]` 中交叉验证选择
- Logistic Regression 使用 `class_weight="balanced"`
- 使用 StratifiedKFold 选择超参数

但是：

- 不能使用测试集调参
- 不能重复试到测试集变好为止
- 不能篡改测试集结果
- 不能写死结论

如果真实结果显示 LDA/QDA 有明显提升，报告中突出提升幅度；如果没有，报告中如实分析为什么没有。

---

## 9. HTML 报告

生成 Markdown 后，尝试生成 HTML：

优先使用：

```python
import markdown
```

如果没有安装 markdown 包：

- 控制台提示：

```text
[WARN] Python package markdown is not installed. HTML report skipped.
```

- 不要中断
- 至少保证 Markdown 生成成功

HTML 图片路径要能正常打开，保持相对路径：

```text
figures/xxx.png
```

---

## 10. README.md 和 CLAUDE.md 更新

### 10.1 README.md

追加一节，不要破坏原有内容：

```markdown
## 贝叶斯假设分析与改进实验

运行：

```bash
python train_bayes_improvements.py
python generate_bayes_assumption_report.py
```

生成结果：

- `results/bayes_assumption_metrics.csv`
- `results/bayes_model_comparison.csv`
- `reports/bayes_assumption_and_improvement_report.md`
- `reports/bayes_assumption_and_improvement_report.html`
- `reports/figures/`
```

```

### 10.2 CLAUDE.md

追加说明：

- 新增 `bayes_assumption_analysis.py`
- 新增 `train_bayes_improvements.py`
- 新增 `generate_bayes_assumption_report.py`
- 新增 `results/bayes_assumption_metrics.*`
- 新增 `results/bayes_model_comparison.*`
- 新增专题报告输出目录
- 绘图时必须检测中文字体，如果没有中文字体，图表自动使用英文标签，避免黑框/乱码

---

## 11. 函数结构建议

请尽量把代码拆成清晰函数，不要写成一个巨大 main。

建议结构：

```python
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = 42
POSITIVE_LABEL_CANDIDATES = ["voices", "voice", "vocal", "人声", "有人声"]

def ensure_dirs():
    ...

def configure_matplotlib_fonts():
    ...

def label_text(cn, en):
    ...

def load_train_test_features():
    ...

def infer_positive_label(labels):
    ...

def build_feature_spaces(X_train, X_test):
    ...

def compute_covariance_dependency_metrics(X, y, space_name, pca_info=None):
    ...

def safe_covariance_matrix(X):
    ...

def compute_offdiag_metrics(cov):
    ...

def compute_correlation_metrics(X):
    ...

def save_assumption_metrics(metrics_df):
    ...

def build_baseline_and_improved_models():
    ...

def tune_models_with_cv(models, X_train, y_train):
    ...

def evaluate_model(model, X_test, y_test, positive_label):
    ...

def save_prediction_csv(model, model_name, X_test, y_test, file_paths):
    ...

def save_model_and_info(model, model_name, metrics, metadata):
    ...

def plot_assumption_metrics(metrics_df):
    ...

def plot_correlation_heatmaps(feature_spaces, y_train):
    ...

def plot_model_performance(comparison_df, predictions):
    ...

def generate_code_snippets():
    ...

def generate_markdown_report(...):
    ...

def generate_html_report(markdown_path):
    ...

def update_readme():
    ...

def update_claude_md():
    ...

def main():
    ensure_dirs()
    use_chinese = configure_matplotlib_fonts()
    X_train, y_train, train_paths, X_test, y_test, test_paths = load_train_test_features()
    ...
```

---

## 12. 字段兼容要求

如果读取已有预测 CSV，请兼容这些字段名：

文件路径字段：

```text
filename
file_path
path
```

真实标签字段：

```text
true_label
label
y_true
```

预测标签字段：

```text
predicted_label
pred_label
prediction
y_pred
```

正确性字段：

```text
correct
is_correct
```

概率字段：

```text
prob_voice
prob_un_voice
voice_probability
un_voice_probability
```

如果缺少 `correct` 字段，通过 `true_label == predicted_label` 自动计算。

如果缺少概率字段，跳过概率分布图和置信度箱线图，并在报告中说明。

---

## 13. 运行检查


训练耗时可能较长，你可以给出命令，让用户来执行。

需要运行的指令：

```bash
python -m py_compile bayes_assumption_analysis.py
python -m py_compile train_bayes_improvements.py
python -m py_compile generate_bayes_assumption_report.py
python train_bayes_improvements.py
python generate_bayes_assumption_report.py
```

---

## 14. 最终回复格式

完成后请在终端或最终回复中总结：

```text
新增文件：
- bayes_assumption_analysis.py
- train_bayes_improvements.py
- generate_bayes_assumption_report.py
- ...

修改文件：
- model_factory.py
- README.md
- CLAUDE.md
- ...

生成结果：
- results/bayes_assumption_metrics.csv
- results/bayes_model_comparison.csv
- reports/bayes_assumption_and_improvement_report.md
- reports/bayes_assumption_and_improvement_report.html
- reports/figures/*.png

图表生成情况：
- 已生成：...
- 跳过：...，原因：缺少字段/缺少概率/缺少模型文件

中文字体检测：
- 检测到：xxx
或
- 未检测到中文字体，图表已自动切换为英文标签

主要结论：
- 朴素贝叶斯条件独立假设是否合理
- LDA 相对 GaussianNB 是否提升
- QDA 相对 GaussianNB 是否提升
- Logistic Regression / SVM / BP 与贝叶斯模型的差异
- 下一步建议
```

---

## 15. 重要提醒

这份任务的核心不是“硬把贝叶斯调好看”，而是严谨回答：

```text
GaussianNB 表现不好，是否和类别条件独立假设不合理有关？
如果放宽对角协方差假设，LDA/QDA 是否能改善？
如果仍不能改善，原因是什么？
```

请用真实指标、真实图表和清晰报告回答这个问题。

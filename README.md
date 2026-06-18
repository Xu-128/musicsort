# Voice / No-Voice Audio Classifier

基于传统机器学习（MFCC + 频谱特征 + PCA）的音频二分类程序，用于判断 MP3 文件是否包含人声。支持三种分类方法：SVM、BP 神经网络、高斯朴素贝叶斯。

本项目的数据集来自 musdb18 的 MP4 文件，剥离了有人声的通道作为人声训练。

## 目录结构

```
.
├── audio_features.py              # 共享模块：特征提取 + 数据集加载
├── model_factory.py               # 模型工厂：统一创建 SVM/BP/Bayes pipeline
├── evaluation_utils.py            # 共享模块：评估函数 + 结果保存
├── bayes_analysis_utils.py         # 共享模块：贝叶斯专题评估与模型构建
├── train_all_models.py            # ★ 全模型训练脚本（当前标准，7 模型）
├── evaluate_all_models.py         # ★ 全模型评估脚本（当前标准，7 模型）
├── train_compare_classifiers.py   # 旧：三模型对比实验（保留兼容）
├── train_voice_classifier.py      # 旧：单独 SVM 训练（保留兼容）
├── predict_voice.py               # 单文件预测脚本（支持 --model 参数）
├── evaluate_model.py              # 旧：独立评估脚本（保留兼容）
├── script.py                      # 数据准备：musdb18 MP4 → training/testing MP3
├── requirements.txt               # Python 依赖
├── README.md                      # 本文件
├── training/
│   ├── voices/                    # 训练集：有人声 MP3
│   └── un-voices/                 # 训练集：无人声 MP3
├── testing/
│   ├── voices/                    # 测试集：有人声 MP3
│   └── un-voices/                 # 测试集：无人声 MP3
├── models/
│   ├── voice_svm_pipeline.joblib
│   ├── voice_bp_pipeline.joblib
│   ├── voice_bayes_pipeline.joblib
│   ├── voice_gaussian_nb_retrained_pipeline.joblib
│   ├── voice_lda_pipeline.joblib
│   ├── voice_qda_pipeline.joblib
│   ├── voice_logreg_pipeline.joblib
│   └── model_info_*.json
└── results/
    ├── train_model_comparison.{csv,json}
    ├── test_model_comparison.{csv,json}
    ├── test_predictions_{model}.csv
    ├── test_predictions_all_models.csv
    ├── model_comparison.{csv,json}
    └── bayes_*.{csv,json}
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 训练

### 全模型训练（当前标准，7 模型）

```bash
python train_all_models.py
```

训练 SVM、BP、GaussianNB、GaussianNB(retrained)、Shrinkage LDA、Regularized QDA、Logistic Regression 共七个模型，保存到 `models/`，输出训练汇总到 `results/train_model_comparison.csv`。

训练完成后用 `evaluate_all_models.py` 在测试集上评估。

### 三模型对比实验（旧，保留兼容）

```bash
python train_compare_classifiers.py
```

训练前请确保 `training/voices/` 和 `training/un-voices/` 目录中已放入 MP3 文件。

脚本会：
1. 加载 training 和 testing 数据并提取特征
2. 依次训练 SVM、BP 神经网络、高斯朴素贝叶斯三个模型
3. 在同一个测试集上评估所有模型，打印准确率、精确率、召回率、F1、ROC-AUC、混淆矩阵
4. 保存所有模型到 `models/`，预测结果 CSV 到 `results/`
5. 输出统一对比汇总表

### 仅训练 SVM（旧用法保持兼容）

```bash
python train_voice_classifier.py
```

## 单文件预测

```bash
# 默认使用 SVM
python predict_voice.py testing/voices/example.mp3

# 指定模型
python predict_voice.py testing/voices/example.mp3 --model svm
python predict_voice.py testing/voices/example.mp3 --model bp
python predict_voice.py testing/voices/example.mp3 --model bayes
```

输出示例：

```
Model: SVM
Extracting features from: testing/voices/example.mp3

Prediction: voices (human voice)
  Probability (un-voice): 0.1234
  Probability (voice):    0.8766
```

## 独立评估

### 全模型评估（当前标准）

```bash
python evaluate_all_models.py
```

加载 `models/` 下所有已训练模型，在统一测试集上评估，输出 `results/test_model_comparison.csv` 和 `results/test_predictions_all_models.csv`。

### 单模型评估（旧，保留兼容）（已训练的模型）

```bash
# 评估单个模型
python evaluate_model.py --model svm
python evaluate_model.py --model bp
python evaluate_model.py --model bayes

# 评估所有模型并对比
python evaluate_model.py --model all
```

## 提取的特征

对每个音频提取以下特征，全部在时间轴上计算 mean / std / min / max / median，拼接为固定长度 1000 维向量：

| 特征 | 维度 | 统计数量 | 小计 |
|------|------|----------|------|
| MFCC | 20 | ×5 | 100 |
| Δ MFCC | 20 | ×5 | 100 |
| ΔΔ MFCC | 20 | ×5 | 100 |
| Log-Mel Spectrogram | 128 | ×5 | 640 |
| Spectral Centroid | 1 | ×5 | 5 |
| Spectral Rolloff | 1 | ×5 | 5 |
| Spectral Bandwidth | 1 | ×5 | 5 |
| Spectral Contrast | 7 | ×5 | 35 |
| Zero Crossing Rate | 1 | ×5 | 5 |
| RMS Energy | 1 | ×5 | 5 |
| **总计** | | | **1000** |

## 三种方法对比说明

三种模型使用完全相同的特征、训练集、测试集和评价指标，结果可比较。

### SVM

```
StandardScaler → PCA (保留 95% 方差) → SVC (RBF kernel, C=10, class_weight="balanced")
```

适合中小样本、高维特征，分类边界非线性能力强，通常稳定性较好。

### BP 神经网络

```
StandardScaler → PCA (保留 95% 方差) → MLPClassifier (128→64, ReLU, Adam, early_stopping)
```

使用 scikit-learn 的 `MLPClassifier`，基于反向传播算法训练。可以学习复杂非线性关系，但对样本数量、超参数和过拟合更敏感。

### 高斯朴素贝叶斯

```
StandardScaler → PCA (保留 95% 方差) → GaussianNB
```

基于训练集估计每一类的先验概率和各特征的高斯分布参数，再根据贝叶斯公式计算后验概率进行分类。训练速度快、可解释性较强，但特征独立性假设较强，复杂音频特征下可能精度较低。

### 评估指标

三者比较以同一 testing 数据集上的 accuracy、precision、recall、f1-score、ROC-AUC、混淆矩阵和耗时为准。对比结果保存在 `results/model_comparison.csv` 和 `results/model_comparison.json`。

## 常见问题

### MP3 读取失败怎么办？
损坏或格式不兼容的 MP3 文件会被自动跳过，并在控制台打印 `[WARN]` 信息，不会导致程序崩溃。

### 样本数量太少怎么办？
SVM 在小样本场景下表现尚可，但 PCA 的方差估计和分类评估指标会不稳定。建议每类至少 50-100 个样本。样本过少时在 README 和模型输出中留意 confidence 值。

### 类别不平衡怎么办？
`class_weight="balanced"` 会自动根据各类样本数量调整 SVM 的惩罚权重，缓解不平衡问题。

### 为什么用 StandardScaler + PCA？
- **StandardScaler**：音频特征量纲差异大（如频谱质心 vs MFCC），标准化后 PCA 才能正常工作
- **PCA**：1000 维特征高度冗余（相邻 Mel 频带、相邻 MFCC 系数强相关），PCA 降维去噪、减少过拟合
## 实验报告生成

```bash
python generate_experiment_report.py
```

生成结果：

- `reports/experiment_report.md` — Markdown 格式实验报告
- `reports/experiment_report.html` — HTML 格式实验报告（需 `markdown` 包）
- `reports/figures/` — 所有图表（PNG，300 DPI）

注意：如果系统没有中文字体，图表会自动切换为英文标签以避免中文显示为黑框或乱码。报告正文仍为中文。

## 贝叶斯假设分析与改进实验

运行：

```bash
python train_bayes_improvements.py
python generate_bayes_assumption_report.py
```

生成结果：

- `results/bayes_assumption_metrics.csv`
- `results/bayes_assumption_metrics.json`
- `results/bayes_model_comparison.csv`
- `results/bayes_model_comparison.json`
- `results/bayes_extended_model_comparison.csv`
- `reports/bayes_assumption_and_improvement_report.md`
- `reports/bayes_assumption_and_improvement_report.html`
- `reports/figures/`

说明：该专题报告独立于 `reports/experiment_report.*`。绘图时会检测中文字体；如果没有可用中文字体，图表自动切换为英文标签以避免黑框或乱码。


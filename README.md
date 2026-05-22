# Voice / No-Voice Audio Classifier

基于传统机器学习（MFCC + 频谱特征 + PCA + SVM）的音频二分类程序，用于判断 MP3 文件是否包含人声。

本项目的数据集来自 musdb18 的 MP4 文件，剥离了有人声的通道作为人声训练。

## 目录结构

```
.
├── audio_features.py          # 共享模块：特征提取 + 数据集加载
├── train_voice_classifier.py  # 训练脚本
├── predict_voice.py           # 单文件预测脚本
├── requirements.txt           # Python 依赖
├── README.md                  # 本文件
├── training/
│   ├── voices/                # 训练集：有人声 MP3
│   └── un-voices/             # 训练集：无人声 MP3
├── testing/
│   ├── voices/                # 测试集：有人声 MP3
│   └── un-voices/             # 测试集：无人声 MP3
├── models/
│   ├── voice_svm_pipeline.joblib  # 训练好的 pipeline
│   └── model_info.json           # 模型元信息
└── results/
    └── test_predictions.csv      # 测试集逐文件预测结果
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 训练和评估

```bash
python train_voice_classifier.py
```

训练前请确保 `training/voices/` 和 `training/un-voices/` 目录中已放入 MP3 文件。

脚本会：
1. 加载 training 和 testing 数据并提取特征
2. 训练 StandardScaler + PCA + SVM pipeline
3. 在测试集上评估，打印准确率、分类报告、混淆矩阵
4. 保存模型到 `models/`，预测结果 CSV 到 `results/`

## 单文件预测

```bash
python predict_voice.py testing/voices/example.mp3
```

输出示例：
```
Extracting features from: testing/voices/example.mp3

Prediction: voices (human voice)
  Probability (un-voice): 0.1234
  Probability (voice):    0.8766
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

## 流水线

```
StandardScaler → PCA (保留 95% 方差) → SVM (RBF kernel, C=10)
```

- `StandardScaler` 将特征标准化到零均值单位方差
- `PCA(n_components=0.95)` 自动选择保留 95% 方差所需的主成分数量
- `SVC(kernel="rbf", class_weight="balanced")` 处理类别不平衡

## 常见问题

### MP3 读取失败怎么办？
损坏或格式不兼容的 MP3 文件会被自动跳过，并在控制台打印 `[WARN]` 信息，不会导致程序崩溃。

### 样本数量太少怎么办？
SVM 在小样本场景下表现尚可，但 PCA 的方差估计和分类评估指标会不稳定。建议每类至少 50-100 个样本。样本过少时在 README 和模型输出中留意 confidence 值。

### 类别不平衡怎么办？
`class_weight="balanced"` 会自动根据各类样本数量调整 SVM 的惩罚权重，缓解不平衡问题。

### 为什么用 StandardScaler + PCA + SVM？
- **StandardScaler**：音频特征量纲差异大（如频谱质心 vs MFCC），标准化后 PCA 和 SVM 才能正常工作
- **PCA**：1000 维特征高度冗余（相邻 Mel 频带、相邻 MFCC 系数强相关），PCA 降维去噪、减少过拟合
- **SVM (RBF)**：在高维特征空间中寻找最优分类超平面，适合中小规模音频分类任务

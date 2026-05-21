你是一个专业的 Python 机器学习工程师。请帮我在当前项目目录中实现一个完整的音频二分类程序，用于判断 MP3 文件是否“有人声”。

我的当前目录结构如下：

.
├── training
│   ├── voices
│   │   ├── xxx.mp3
│   │   └── ...
│   └── un-voices
│       ├── xxx.mp3
│       └── ...
└── testing
    ├── voices
    │   ├── xxx.mp3
    │   └── ...
    └── un-voices
        ├── xxx.mp3
        └── ...

其中：
- training/voices 表示训练集中的“有人声”音频，标签为 1
- training/un-voices 表示训练集中的“无人声”音频，标签为 0
- testing/voices 表示测试集中的“有人声”音频，标签为 1
- testing/un-voices 表示测试集中的“无人声”音频，标签为 0
- 所有音频文件都是 MP3 格式

请实现一个 Python 项目，用 training 目录训练模型，用 testing 目录测试模型。

核心任务如下：

1. 遍历 training 和 testing 目录中的 MP3 文件
2. 对每个 MP3 文件提取以下音频特征：
   - MFCC
   - ΔMFCC
   - ΔΔMFCC
   - Log-Mel Spectrogram 统计特征
   - Spectral Centroid
   - Spectral Rolloff
   - Spectral Bandwidth
   - Spectral Contrast
   - Zero Crossing Rate
   - RMS Energy
3. 对每个音频文件生成一个固定长度的一维特征向量
4. 使用 training 数据训练：
   - StandardScaler
   - PCA
   - SVM 分类器
5. 使用 testing 数据评估分类效果
6. 输出准确率、分类报告、混淆矩阵
7. 保存训练好的模型文件，方便后续直接加载使用

请尽量写成清晰、可维护、可直接运行的 Python 代码。

具体实现要求：

一、依赖库

请使用以下 Python 库：

- os
- pathlib
- numpy
- pandas
- librosa
- sklearn
- joblib
- tqdm
- warnings

如果需要，请生成 requirements.txt，至少包含：

librosa
numpy
pandas
scikit-learn
joblib
tqdm
soundfile
audioread

二、音频加载要求

使用 librosa.load 加载 MP3 文件。

建议参数：

- sr=22050
- mono=True
- duration=None

需要注意：
- 有些 MP3 文件可能损坏或无法读取
- 如果某个文件读取失败，不要让整个程序崩溃
- 应该打印 warning，并跳过该文件
- 如果某个音频太短，也需要能处理，或者跳过并给出提示

三、特征提取要求

请实现一个函数：

extract_features(file_path: str) -> np.ndarray

该函数接收一个 MP3 文件路径，返回一个固定长度的一维 numpy 特征向量。

特征包括：

1. MFCC

使用 librosa.feature.mfcc：

- n_mfcc=20
- sr=22050

提取：
- MFCC
- delta MFCC，使用 librosa.feature.delta(mfcc)
- delta-delta MFCC，使用 librosa.feature.delta(mfcc, order=2)

对每一维特征在时间轴上做统计，至少包括：

- mean
- std
- min
- max
- median

也就是说，对 MFCC、ΔMFCC、ΔΔMFCC 都分别做这些统计。

2. Log-Mel Spectrogram

使用 librosa.feature.melspectrogram：

- n_mels=128
- sr=22050
- power=2.0

然后使用 librosa.power_to_db 转成 log-mel。

对每个 Mel 频带在时间轴上做统计：

- mean
- std
- min
- max
- median

3. Spectral Centroid

使用 librosa.feature.spectral_centroid。

对时间轴做统计：

- mean
- std
- min
- max
- median

4. Spectral Rolloff

使用 librosa.feature.spectral_rolloff。

建议 roll_percent=0.85。

对时间轴做统计：

- mean
- std
- min
- max
- median

5. Spectral Bandwidth

使用 librosa.feature.spectral_bandwidth。

对时间轴做统计：

- mean
- std
- min
- max
- median

6. Spectral Contrast

使用 librosa.feature.spectral_contrast。

对每一维在时间轴上做统计：

- mean
- std
- min
- max
- median

注意 spectral_contrast 的维度可能是多维的，不要只取一个值，要对每一行分别统计后拼接。

7. Zero Crossing Rate

使用 librosa.feature.zero_crossing_rate。

对时间轴做统计：

- mean
- std
- min
- max
- median

8. RMS Energy

使用 librosa.feature.rms。

对时间轴做统计：

- mean
- std
- min
- max
- median

请写一个通用的辅助函数，例如：

compute_statistics(feature_matrix)

用于对二维特征矩阵按时间轴计算 mean、std、min、max、median，然后拼接成一维向量。

四、数据集加载要求

请实现函数：

load_dataset(base_dir: str) -> tuple[np.ndarray, np.ndarray, list[str]]

其中 base_dir 是 "training" 或 "testing"。

该函数需要读取：

- base_dir/voices/*.mp3，标签为 1
- base_dir/un-voices/*.mp3，标签为 0

返回：

- X: 特征矩阵，shape 为 [样本数, 特征维度]
- y: 标签数组
- paths: 每个样本对应的文件路径列表

要求：
- 使用 tqdm 显示处理进度
- 支持 .mp3 和 .MP3
- 跳过读取失败的文件
- 确保所有成功提取的特征维度一致
- 如果没有读取到任何有效样本，应抛出清晰的错误

五、模型训练要求

请使用 sklearn 实现 pipeline，包含：

- StandardScaler
- PCA
- SVC

建议使用：

StandardScaler()
PCA(n_components=0.95, random_state=42)
SVC(kernel="rbf", C=10, gamma="scale", probability=True, class_weight="balanced", random_state=42)

请注意：
- PCA 前必须标准化
- PCA 的 n_components=0.95 表示保留 95% 方差
- SVM 使用 RBF 核
- class_weight="balanced" 用于处理类别不均衡

六、测试和评估要求

训练完成后，用 testing 数据测试。

输出内容包括：

1. 训练集样本数量
2. 测试集样本数量
3. 原始特征维度
4. PCA 后特征维度
5. 测试集 accuracy
6. classification_report
7. confusion_matrix

classification_report 需要显示标签名称：

- 0: un-voices
- 1: voices

混淆矩阵也要清晰打印。

同时输出每个测试文件的预测结果，包含：

- 文件路径
- 真实标签
- 预测标签
- 如果可以，输出预测为 voices 的概率

请把测试结果保存到 CSV 文件，例如：

results/test_predictions.csv

CSV 字段包括：

- file_path
- true_label
- true_label_name
- predicted_label
- predicted_label_name
- probability_un_voice
- probability_voice
- correct

七、模型保存要求

训练完成后，请将完整 pipeline 保存为：

models/voice_svm_pipeline.joblib

同时保存一些元信息到：

models/model_info.json

model_info.json 至少包含：

- feature_dim
- pca_n_components
- train_samples
- test_samples
- labels
- accuracy
- feature_description
- created_at

八、项目文件结构要求

请生成或修改项目，使其包含以下文件：

.
├── train_voice_classifier.py
├── predict_voice.py
├── requirements.txt
├── README.md
├── models
│   └── voice_svm_pipeline.joblib
└── results
    └── test_predictions.csv

其中：

1. train_voice_classifier.py

主训练脚本。

运行方式：

python train_voice_classifier.py

功能：
- 加载 training 数据
- 加载 testing 数据
- 提取特征
- 训练 StandardScaler + PCA + SVM pipeline
- 测试模型
- 打印评估指标
- 保存模型
- 保存测试预测结果 CSV

2. predict_voice.py

单文件预测脚本。

运行方式：

python predict_voice.py path/to/audio.mp3

功能：
- 加载 models/voice_svm_pipeline.joblib
- 对指定 MP3 提取同样的特征
- 输出预测类别
- 输出预测概率

请确保 predict_voice.py 中使用的特征提取逻辑与 train_voice_classifier.py 完全一致。

为了避免重复代码，最好创建一个公共模块，例如：

audio_features.py

里面包含：

- compute_statistics
- extract_features
- load_dataset

如果你认为更合理，请生成如下结构：

.
├── audio_features.py
├── train_voice_classifier.py
├── predict_voice.py
├── requirements.txt
├── README.md
├── models
└── results

九、代码质量要求

请做到：

- 代码清晰，有必要的注释
- 函数职责明确
- 路径使用 pathlib.Path
- 自动创建 models 和 results 目录
- 对异常进行处理
- 不要硬编码绝对路径
- 默认从当前目录读取 training 和 testing
- 所有随机过程设置 random_state=42
- 兼容 Windows、macOS、Linux
- 打印信息要清楚，方便我知道程序正在做什么

十、README.md 要求

请生成 README.md，内容包括：

1. 项目说明
2. 目录结构说明
3. 安装依赖方法

例如：

pip install -r requirements.txt

4. 训练和测试方法

例如：

python train_voice_classifier.py

5. 单文件预测方法

例如：

python predict_voice.py testing/voices/example.mp3

6. 输出结果说明
7. 常见问题说明，例如：
   - MP3 读取失败怎么办
   - 样本数量太少怎么办
   - 类别不平衡怎么办
   - 为什么要使用 StandardScaler + PCA + SVM

十一、重要注意事项

请特别注意：

1. 特征提取必须返回固定长度向量，不能因为音频长短不同导致维度不同。
2. PCA 和 SVM 必须只在 training 数据上 fit，testing 数据只能 transform 和 predict，不能参与训练。
3. StandardScaler 也必须只在 training 数据上 fit。
4. predict_voice.py 预测时必须复用训练时保存的完整 pipeline。
5. 如果 testing 目录不存在或为空，要给出清晰错误提示。
6. 如果 training 目录中 voices 或 un-voices 某一类为空，要给出清晰错误提示。
7. 如果数据集很小，请在 README 中提醒 SVM 评估结果可能不稳定。
8. 请不要使用深度学习模型，只使用传统机器学习：MFCC / Log-Mel / 频谱特征 + PCA + SVM。

请直接实现代码文件，不要只给伪代码。完成后，请告诉我如何运行。

当前testing目录和training目录均为空，请先完成代码。
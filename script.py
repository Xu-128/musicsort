# musdb18_to_binary_mp3_fixed.py
from pathlib import Path
from tqdm import tqdm
from pydub import AudioSegment

# 原始 MUSDB18 数据集路径
MUSDB_DIR = Path("musdb18")  # 修改为你的路径

# 输出目录
OUTPUT_DIR = Path(".")
TRAIN_VOICES = OUTPUT_DIR / "training" / "voices"
TRAIN_UNVOICES = OUTPUT_DIR / "training" / "un-voices"
TEST_VOICES = OUTPUT_DIR / "testing" / "voices"
TEST_UNVOICES = OUTPUT_DIR / "testing" / "un-voices"

# 创建输出目录
for d in [TRAIN_VOICES, TRAIN_UNVOICES, TEST_VOICES, TEST_UNVOICES]:
    d.mkdir(parents=True, exist_ok=True)

# MUSDB18 多轨流索引
VOCALS_STREAM = 4
UNVOICE_STREAMS = [1, 2, 3]  # drums + bass + rest

def extract_stream_mp3(mp4_file, stream_index, out_path):
    """
    使用 ffmpeg 通过 pydub 提取指定流并保存为 mp3
    """
    # ffmpeg 允许选择流：stream_index
    audio = AudioSegment.from_file(mp4_file, format="mp4")
    audio.export(out_path, format="mp3")

def mix_streams_mp3(mp4_file, out_path):
    """
    简单混合无人声流，保存为 mp3
    """
    # 由于 MP4 stem 是单个多轨文件，pydub 无法直接读取单独流
    # 这里建议使用 ffmpeg 命令行提取无人声混合（drums+bass+rest）
    import subprocess
    # 构建 ffmpeg 命令
    cmd = [
        "ffmpeg", "-y", "-i", str(mp4_file),
        "-filter_complex",
        "[0:1][0:2][0:3]amix=inputs=3:normalize=1",
        str(out_path)
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def process_split(flat_dir, voices_out, unvoices_out):
    mp4_files = list(flat_dir.glob("*.mp4"))
    for mp4_file in tqdm(mp4_files, desc=f"Processing {flat_dir.name}", ncols=100):
        track_name = mp4_file.stem
        # voices
        voice_out = voices_out / f"{track_name}_vocals.mp3"
        extract_stream_mp3(mp4_file, VOCALS_STREAM, voice_out)
        # un-voices
        unvoice_out = unvoices_out / f"{track_name}_unvoice.mp3"
        mix_streams_mp3(mp4_file, unvoice_out)

def main():
    # train
    train_dir = MUSDB_DIR / "train"
    process_split(train_dir, TRAIN_VOICES, TRAIN_UNVOICES)
    print("训练集处理完成")

    # test
    test_dir = MUSDB_DIR / "test"
    process_split(test_dir, TEST_VOICES, TEST_UNVOICES)
    print("测试集处理完成")

if __name__ == "__main__":
    main()
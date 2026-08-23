"""下载 Karpathy 课程使用的 Tiny Shakespeare 字符级训练文本。"""

from pathlib import Path
from urllib.request import urlopen


DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "input.txt"


def main():
    """仅在本地数据缺失时下载，避免无意覆盖已有文件。"""

    if DATA_PATH.is_file():
        print(f"数据已存在，不重复下载：{DATA_PATH}")
        return

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("正在下载 Tiny Shakespeare 数据集...")

    with urlopen(DATA_URL, timeout=30) as response:
        data = response.read()

    if not data:
        raise RuntimeError("下载结果为空；请检查网络后重新运行。")

    # 先写临时文件，再原子替换，避免中断时留下半截数据。
    temporary_path = DATA_PATH.with_suffix(".txt.tmp")
    temporary_path.write_bytes(data)
    temporary_path.replace(DATA_PATH)

    print(f"下载完成：{DATA_PATH}（{len(data):,} bytes）")


if __name__ == "__main__":
    main()

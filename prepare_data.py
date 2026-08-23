"""准备 train.py 需要的 Tiny Shakespeare 字符级训练文本。

这个文件只负责下载数据，不会创建或训练模型。第一次运行项目时执行一次
``python prepare_data.py`` 即可；以后检测到 data/input.txt 后不会重复下载。
"""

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

    # urlopen 发出网络请求；response.read() 得到下载文件的原始 bytes。
    with urlopen(DATA_URL, timeout=30) as response:
        data = response.read()

    if not data:
        raise RuntimeError("下载结果为空；请检查网络后重新运行。")

    # 先写临时文件，再替换为正式文件，避免下载中断时留下半截 input.txt。
    temporary_path = DATA_PATH.with_suffix(".txt.tmp")
    temporary_path.write_bytes(data)
    temporary_path.replace(DATA_PATH)

    print(f"下载完成：{DATA_PATH}（{len(data):,} bytes）")


if __name__ == "__main__":
    main()

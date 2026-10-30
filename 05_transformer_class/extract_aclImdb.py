#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""解压 IMDb 数据集 aclImdb_v1.tar.gz（05_transformer_class 实验用）。

用法（在 05_transformer_class 目录下执行，命令行或 Notebook 里都可以）：

    python extract_aclImdb.py

    # 指定压缩包或解压位置
    python extract_aclImdb.py --archive D:/data/aclImdb_v1.tar.gz --dest .

解压结果：

    05_transformer_class/
    ├── aclImdb_v1.tar.gz          # 原始压缩包，保留不删
    └── aclImdb_v1/
        └── aclImdb/
            ├── train/pos  train/neg  train/unsup
            ├── test/pos   test/neg
            ├── imdb.vocab
            └── README

Notebook 中 CONFIG["data_root"] = "aclImdb_v1/aclImdb"，所以解压到本目录后即可直接运行。
解压出来的 aclImdb_v1/ 已在仓库 .gitignore 中忽略，不会被 git 提交。
"""

import argparse
import sys
import tarfile
import time
from pathlib import Path

# 实验用到的四个子集，正常各 12500 条
EXPECTED = {
    "train/pos": 12500,
    "train/neg": 12500,
    "test/pos": 12500,
    "test/neg": 12500,
}

PROGRESS_EVERY = 5000


def count_txt(folder: Path) -> int:
    """统计目录下的 .txt 文件数（不递归）。"""
    if not folder.is_dir():
        return 0
    return sum(1 for _ in folder.glob("*.txt"))


def check_extracted(data_root: Path, quiet: bool = False) -> bool:
    """检查解压结果是否完整，返回是否可以直接使用。"""
    counts = {name: count_txt(data_root / name) for name in EXPECTED}
    ok = all(counts[name] == EXPECTED[name] for name in EXPECTED)

    if not quiet:
        print("数据检查：")
        for name, expected in EXPECTED.items():
            got = counts[name]
            mark = "OK " if got == expected else "!! "
            print(f"  {mark}{name:<10} {got}/{expected} 条")
        vocab = data_root / "imdb.vocab"
        print(f"  {'OK ' if vocab.is_file() else '!! '}imdb.vocab      {'已找到' if vocab.is_file() else '缺失'}")
    return ok


def looks_extracted(dest: Path) -> bool:
    """已经解压过就跳过，避免每次重复解压十万个文件。"""
    data_root = dest / "aclImdb"
    return count_txt(data_root / "train" / "pos") > 0 and count_txt(data_root / "test" / "pos") > 0


def extract(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    # Python 3.12+ 支持 filter 参数，避免解压出危险路径；旧版本沿用默认行为
    kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}

    started = time.time()
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        total = len(members)
        print(f"开始解压：{archive.name}（{archive.stat().st_size / 1024 / 1024:.1f} MB，{total} 个文件）")
        print(f"目标目录：{dest}")

        done = 0
        for member in members:
            name = member.name.replace("\\", "/")
            if name.startswith("/") or ".." in Path(name).parts:
                print(f"  跳过可疑路径：{member.name}")
                continue
            tar.extract(member, path=str(dest), **kwargs)
            done += 1
            if done % PROGRESS_EVERY == 0 or done == total:
                percent = done * 100.0 / total if total else 100.0
                print(f"  进度 {done}/{total}（{percent:.0f}%），已用 {time.time() - started:.0f} 秒")

    print(f"解压完成，用时 {time.time() - started:.1f} 秒。")


def main() -> int:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="解压 IMDb 数据集 aclImdb_v1.tar.gz")
    parser.add_argument(
        "--archive",
        default=str(base / "aclImdb_v1.tar.gz"),
        help="压缩包路径，默认使用与本脚本同目录的 aclImdb_v1.tar.gz",
    )
    parser.add_argument(
        "--dest",
        default=str(base / "aclImdb_v1"),
        help="解压到的目录，默认 aclImdb_v1（其下会出现 aclImdb 子目录）",
    )
    parser.add_argument("--force", action="store_true", help="即使已经解压过也重新解压")
    args = parser.parse_args()

    archive = Path(args.archive).expanduser().resolve()
    dest = Path(args.dest).expanduser().resolve()

    if not archive.is_file():
        print(f"[错误] 找不到压缩包：{archive}")
        print("      请确认 aclImdb_v1.tar.gz 与本脚本放在同一目录，或用 --archive 指定路径。")
        return 1

    if looks_extracted(dest) and not args.force:
        print(f"检测到已解压过：{dest / 'aclImdb'}")
        print("如需重新解压，加参数 --force。")
        return 0 if check_extracted(dest / "aclImdb") else 2

    try:
        extract(archive, dest)
    except KeyboardInterrupt:
        print("\n已中断。可重新运行本脚本，或加 --force 重新解压。")
        return 130
    except (tarfile.TarError, OSError) as exc:
        print(f"[错误] 解压失败：{exc}")
        print("      若提示文件损坏，请重新获取 aclImdb_v1.tar.gz。")
        return 1

    ok = check_extracted(dest / "aclImdb")
    print()
    if ok:
        print("全部就绪，可以打开 DL26_Transformer_classification.ipynb 运行了。")
        return 0
    print("部分文件数量与预期不符，请检查压缩包是否完整（可用 --force 重新解压）。")
    return 2


if __name__ == "__main__":
    sys.exit(main())

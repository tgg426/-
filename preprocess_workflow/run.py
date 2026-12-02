# -*- coding: utf-8 -*-
"""
预处理工作流入口。

用法：
    python3.11 run.py 输入图.png
    python3.11 run.py 输入图.png --steps skeleton,burr,smooth
    python3.11 run.py --list

等价于：
    python3.11 -m preprocess 输入图.png
"""
import os
import sys

# 保证无论从哪个目录执行 run.py，都能导入同目录下的 preprocess 包
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocess.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())

# 满文/汉字手写 OCR 图像预处理工作流

> **输入一张图像 → 在终端选择要执行的预处理步骤 → 输出处理后的图像。**

## 目录结构

```
preprocess_workflow/
├── README.md            # 本文档
├── requirements.txt     # 依赖清单
├── run.py               # 顶层入口（推荐）
├── preprocess/          # 核心包
│   ├── __init__.py
│   ├── __main__.py      # 支持 python -m preprocess
│   ├── steps.py         # 10 个预处理步骤函数
│   └── cli.py           # 命令行 + 交互式多选
└── examples/
    └── 1.png            # 样例输入（满文字符，白底黑字）
```

## 环境与安装

- 建议 Python 3.11（本机可用解释器为 `python3.11`；`python3`(3.7/anaconda) 导入 numpy 会崩溃）。

```bash
cd preprocess_workflow
python3.11 -m pip install -r requirements.txt
```

## 快速开始

```bash
cd preprocess_workflow

# 交互式：运行后按提示选择步骤编号（多个用逗号/空格分隔，all 选全部）
python3.11 run.py examples/1.png

# 非交互式：用 --steps 指定步骤
python3.11 run.py examples/1.png --steps skeleton,burr,smooth

# 等价写法
python3.11 -m preprocess examples/1.png --steps skeleton,burr,smooth

# 列出全部步骤
python3.11 run.py --list
```

## 命令行参数

| 参数 | 说明 |
| --- | --- |
| `input` | 输入图像路径（必填，位置参数） |
| `-s, --steps` | 逗号分隔的步骤 id（或 `all`）。缺省进入交互选择 |
| `-o, --output` | 输出目录，默认 `./output` |
| `--list` | 打印所有步骤后退出 |
| `--no-normalize` | 关闭「白底黑字 → 黑底白字」自动归一化 |
| `--show` | 结束后用窗口预览最终结果 |

**输出文件**：每个中间步骤保存为 `<原名>__<序号>_<步骤id>.png`；最终结果保存为
`<原名>__final.png`；若含 `segment` 则输出到 `<原名>__segment/char_001.png …`。

## 可用步骤

| # | id | 名称 | 说明 | 原脚本 |
| --- | --- | --- | --- | --- |
| 1 | `binarize` | 二值化 (Otsu) | Otsu 自适应阈值 | — |
| 2 | `dilate` | 膨胀 (加粗) | 加粗前景笔画 | `xingtaixue.py` |
| 3 | `erode` | 腐蚀 (细化) | 细化前景笔画 | `fenge.py`/`gujia.py` |
| 4 | `bold` | 笔画加粗 | 膨胀 + 高斯平滑边缘 | `fushi.py` |
| 5 | `brush` | 毛笔效果 | 大核闭运算 + 高斯平滑 | `hwd.py` |
| 6 | `skeleton` | 骨架提取 | 闭运算后骨架化 | `skeleton.py`/`gujia.py` |
| 7 | `burr` | 去毛刺 | 8 连通删除短毛刺 | `test.py`/`mian.py` |
| 8 | `smooth` | 轮廓平滑 | 轮廓坐标高斯平滑后重绘 | `pinghua.py` |
| 9 | `invert` | 反色 | 白↔黑反转 | `change_color.py` |
| 10 | `segment` | 字符分割 | 垂直投影切分单字符（多输出） | `fenge.py` |

## 像素极性约定（重要）

- 读取输入时**自动归一化**：若图片整体偏白（白底黑字，如 `examples/1.png`），自动反转为
  **黑底白字**（前景笔画 = 白色 255，背景 = 黑色 0）。
- 步骤 1–8（二值化/膨胀/腐蚀/加粗/毛笔/骨架/去毛刺/平滑）都工作在 **黑底白字** 上。
- `invert`（反色）在两种极性间切换，把结果转回「白底黑字」通常放在最后。
- `segment`（字符分割）期望 **白底黑字** 输入（与 `fenge.py` 一致），
  故典型用法是 `…,invert,segment`。

## 典型流水线

```bash
# 满文/汉字骨架流水线：骨架 → 去毛刺 → 平滑
python3.11 run.py examples/1.png --steps skeleton,burr,smooth

# 笔画加粗 + 平滑
python3.11 run.py examples/1.png --steps bold,smooth

# 二值化 → 反色(白底黑字) → 字符分割
python3.11 run.py examples/1.png --steps binarize,invert,segment -o ./result
```

## 扩展与调参

- 新增步骤：在 `preprocess/steps.py` 里写一个 `img(np.uint8,HxW)->np.uint8` 的函数，
  再在文件底部 `STEPS` 列表中登记即可被 CLI 自动识别。
- 调整参数（如膨胀核大小、去毛刺阈值、平滑 sigma）：修改 `steps.py` 中对应函数的默认参数。

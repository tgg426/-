# -*- coding: utf-8 -*-
"""
命令行入口：输入一张图片，选择要执行的预处理步骤，输出结果。

用法示例：
    python3.11 -m preprocess 输入图.png
    python3.11 -m preprocess 输入图.png --steps binarize,dilate,skeleton
    python3.11 -m preprocess 输入图.png --steps all --output ./result
    python3.11 -m preprocess --list
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

from .steps import STEPS, _normalize, get_step

_IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def _read_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"错误：无法读取图像 {path}")
    return img


def _save(img: np.ndarray, path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    ok = cv2.imwrite(path, img)
    if not ok:
        raise SystemExit(f"错误：写入失败 {path}")
    return path


def _choose_steps_interactively() -> list:
    print("可用的预处理步骤（按推荐顺序排列）：")
    for i, s in enumerate(STEPS, 1):
        print(f"  {i:>2}. {s['id']:<9} {s['name']}")
        print(f"        {s['desc']}")
    print()
    print("输入要执行的步骤编号，多个用逗号/空格分隔；输入 all 选择全部；")
    print("推荐一条满文/汉字骨架流水线：6(骨架) 7(去毛刺) 8(平滑)")
    while True:
        raw = input("请选择步骤（例如 6,7,8 或 all）：").strip()
        if raw.lower() in ("all", "a"):
            return [s["id"] for s in STEPS]
        ids = [t for t in raw.replace(",", " ").split() if t]
        if not ids:
            print("未输入任何编号，请重试。")
            continue
        chosen = []
        ok = True
        for t in ids:
            if t.isdigit():
                n = int(t)
                if 1 <= n <= len(STEPS):
                    chosen.append(STEPS[n - 1]["id"])
                else:
                    print(f"  编号 {t} 超出范围 (1~{len(STEPS)})。")
                    ok = False
            elif get_step(t):
                chosen.append(t)
            else:
                print(f"  未知步骤或编号：{t}")
                ok = False
        if ok and chosen:
            return chosen
        print("  请重新输入。")


def _list_steps() -> None:
    print("可用预处理步骤：")
    for i, s in enumerate(STEPS, 1):
        print(f"  {i:>2}. {s['id']:<9} {s['name']}  —— {s['desc']}")


def run(input_path: str, step_ids: list, output_dir: str,
        normalize: bool = True, show: bool = False) -> dict:
    """执行流水线。返回 {step_id: 输出路径}。"""
    img = _read_image(input_path)
    stem = os.path.splitext(os.path.basename(input_path))[0]

    if normalize:
        img = _normalize(img)
        print("[预处理] 已归一化为黑底白字。")

    os.makedirs(output_dir, exist_ok=True)
    results = {}

    # segment 是多输出步骤，强制放到最后
    non_multi = [s for s in step_ids if s != "segment"]
    has_segment = "segment" in step_ids

    current = img
    idx = 0
    for step_id in non_multi:
        step = get_step(step_id)
        if step is None:
            continue
        idx += 1
        current = step["fn"](current)
        out_path = os.path.join(output_dir, f"{stem}__{idx:02d}_{step_id}.png")
        _save(current, out_path)
        results[step_id] = out_path
        print(f"[{idx}] {step['name']} -> {out_path}")

    if has_segment:
        step = get_step("segment")
        chars = step["fn"](current)
        subdir = os.path.join(output_dir, f"{stem}__segment")
        os.makedirs(subdir, exist_ok=True)
        paths = []
        for c, ch in enumerate(chars, 1):
            p = os.path.join(subdir, f"char_{c:03d}.png")
            _save(ch, p)
            paths.append(p)
        results["segment"] = paths
        print(f"[segment] 分割出 {len(chars)} 个字符 -> {subdir}")
    else:
        final_path = os.path.join(output_dir, f"{stem}__final.png")
        _save(current, final_path)
        results["final"] = final_path
        print(f"[完成] 最终结果 -> {final_path}")

    if show and not has_segment:
        cv2.imshow("result", current)
        print("按任意键关闭预览窗口...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="输入一张图像，按终端选项执行预处理步骤并输出结果。")
    parser.add_argument("input", nargs="?", help="输入图像路径")
    parser.add_argument("--steps", "-s",
                        help="要执行的步骤，逗号分隔（如 binarize,dilate,skeleton 或 all）")
    parser.add_argument("--output", "-o", default="output",
                        help="输出目录（默认 ./output）")
    parser.add_argument("--list", action="store_true", help="列出所有步骤后退出")
    parser.add_argument("--no-normalize", action="store_true",
                        help="不做白底黑字→黑底白字的自动归一化")
    parser.add_argument("--show", action="store_true", help="处理完成后用窗口预览结果")
    args = parser.parse_args(argv)

    if args.list:
        _list_steps()
        return 0

    if not args.input:
        parser.print_help()
        return 1

    if not os.path.isfile(args.input):
        print(f"错误：文件不存在 {args.input}")
        return 1

    if args.steps:
        if args.steps.strip().lower() in ("all", "a"):
            step_ids = [s["id"] for s in STEPS]
        else:
            step_ids = [t.strip() for t in args.steps.split(",") if t.strip()]
        unknown = [s for s in step_ids if get_step(s) is None]
        if unknown:
            print(f"错误：未知步骤 {unknown}。可用：--list")
            return 1
    else:
        step_ids = _choose_steps_interactively()

    run(args.input, step_ids, args.output,
        normalize=not args.no_normalize, show=args.show)
    return 0


if __name__ == "__main__":
    sys.exit(main())

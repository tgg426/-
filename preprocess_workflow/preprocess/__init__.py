# -*- coding: utf-8 -*-
"""满文/汉字手写 OCR 图像预处理工具包。"""
from .steps import STEPS, get_step
from .cli import run, main

__all__ = ["STEPS", "get_step", "run", "main"]

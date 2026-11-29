"""Simplified Chinese is generated from the Traditional Chinese (written Chinese) text, never edited by hand.

  python source/zh_cn.py     # looped-transformers-繁體中文.md -> looped-transformers-简体中文.md

to_cn(text) is also used by the chart scripts for their zh-CN labels.
Uses OpenCC (pip install opencc-python-reimplemented) with Taiwan -> Mainland phrase conversion, then FIXES below.
Inline code, URLs and file paths are left untouched; comments inside code blocks are converted.
"""
import os, re
from opencc import OpenCC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC, DST = "looped-transformers-繁體中文.md", "looped-transformers-简体中文.md"
_cc = OpenCC("tw2sp")
PRE = [("類比", "类比"), ("模擬", "模拟"), ("直線上升", "直线上升"), ("介面", "界面")]  # protect from wrong phrase matches
FIXES = [("缺省", "默认"), ("比特", "bit"), ("讯号", "信号"), ("甚么", "什么"), ("笔记型电脑", "笔记本电脑"),
         ("回报的", "报告的"), ("迫它", "逼它"), ("愈写愈长", "越写越长")]
KEEP = re.compile(r"`[^`\n]+`|\]\([^)\n]+\)|https?://[^\s)>\]]+", re.S)


def to_cn(text):
    for a, b in PRE:
        text = text.replace(a, b)
    out = _cc.convert(text)
    for a, b in FIXES:
        out = out.replace(a, b)
    return out


def convert_markdown(md):
    parts, last = [], 0
    for m in KEEP.finditer(md):
        parts.append(to_cn(md[last:m.start()]))
        parts.append(m.group(0))
        last = m.end()
    parts.append(to_cn(md[last:]))
    out = "".join(parts)
    return re.sub(r"\]\((mp4|img|gif)/zh/", r"](\1/zh-CN/", out)


def build():
    md = open(os.path.join(ROOT, SRC), encoding="utf-8").read()
    open(os.path.join(ROOT, DST), "w", encoding="utf-8").write(convert_markdown(md))
    print("wrote", DST)


if __name__ == "__main__":
    build()

"""Inkling varloop on Nvidia through vLLM: speed and pointer-task accuracy by pass count.
Usage: python make_gif_nvidia.py yue|en|zh|zh-CN OUT.gif   (reads result_inkling_{5090,l20,gb10}_vllm.json next to it)"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
LANG, OUT = sys.argv[1], sys.argv[2]
REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
for f in [REG, REG.replace("Regular", "Bold")]:
    fm.fontManager.addfont(f)
plt.rcParams["font.family"] = fm.FontProperties(fname=REG).get_name()
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
C5090, CL20, CGB10, GREY, INK, SOFT = "#E8590C", "#1971C2", "#2F9E44", "#868E96", "#212529", "#DEE2E6"
T = {
    "yue": dict(tps="每秒出幾多 token", acc="跟箭嘴題答啱 %（唔畀寫草稿）", x="中間 12 層行幾多轉",
                head="Inkling varloop 喺 Nvidia：行 {} 轉", sub="同一份 checkpoint，vLLM。三部機都係轉數越多越慢；weights 一直係 17.6 GiB。",
                guess="亂估大約 8%"),
    "en": dict(tps="tokens per second", acc="pointer-task accuracy % (no scratchpad)", x="passes through the 12 core layers",
               head="Inkling varloop on Nvidia: passes = {}", sub="Same checkpoint, vLLM. All three machines slow down with every pass; weights stay at 17.6 GiB.",
               guess="random guess ≈ 8%"),
    "zh": dict(tps="每秒輸出多少 token", acc="追箭頭題答對 %（不准寫草稿）", x="中間 12 層跑多少輪",
               head="Inkling varloop 在 Nvidia：跑 {} 輪", sub="同一份 checkpoint，vLLM。三台機器都是輪數越多越慢；權重一直是 17.6 GiB。",
               guess="隨機猜約 8%"),
}["zh" if LANG == "zh-CN" else LANG]
if LANG == "zh-CN":
    from zh_cn import to_cn
    T = {k: [to_cn(x) for x in v] if isinstance(v, list) else to_cn(v) for k, v in T.items()}
cards = [("RTX 5090", C5090, json.load(open(os.path.join(HERE, "result_inkling_5090_vllm.json")))["runs"]),
         ("L20", CL20, json.load(open(os.path.join(HERE, "result_inkling_l20_vllm.json")))["runs"]),
         ("GB10", CGB10, json.load(open(os.path.join(HERE, "result_inkling_gb10_vllm.json")))["runs"])]
P = [r["passes"] for r in cards[0][2]]
x = np.arange(len(P))
W = 0.27
frames, durs = [], []
for k in range(1, len(P) + 1):
    fig, axs = plt.subplots(1, 2, figsize=(9, 5), dpi=100, facecolor="white")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.70, bottom=0.14, wspace=0.16)
    for ax, key, fmt, title in ((axs[0], "gen_tps", "{:.0f}", T["tps"]), (axs[1], "acc_mean", "{:.0f}", T["acc"])):
        top = 0
        for i, (name, col, runs) in enumerate(cards):
            v = [r[key] * (100 if key == "acc_mean" else 1) for r in runs]
            top = max(top, max(v))
            off = (i - 1) * W
            ax.bar(x + off, v, color=SOFT, width=W * 0.94, zorder=1)
            ax.bar(x[:k] + off, v[:k], color=col, width=W * 0.94, zorder=2, label=name)
            for xx, y in zip(x[:k], v[:k]):
                ax.text(xx + off, y + max(v) * 0.02, fmt.format(y), ha="center", fontsize=8.5, color=INK)
        ax.set_ylim(0, top * 1.22)
        ax.set_xticks(x)
        ax.set_xticklabels(P)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(title, fontsize=11.5, color=INK, loc="left", pad=10)
        ax.set_xlabel(T["x"], fontsize=10.5, color=GREY)
        if key == "acc_mean":
            ax.axhline(8, color=INK, lw=1, ls=(0, (4, 3)), zorder=3)
            ax.text(1.0, 0.97, "- - -  " + T["guess"], ha="right", va="top", fontsize=9.5, color=GREY, transform=ax.transAxes)
        else:
            ax.legend(frameon=False, fontsize=10.5, loc="upper right")
    fig.text(0.05, 0.92, T["head"].format(P[k - 1]), fontsize=20, color=INK, weight="bold")
    fig.text(0.05, 0.855, T["sub"], fontsize=10.5, color=INK)
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frames.append(Image.frombuffer("RGBA", (w, h), fig.canvas.buffer_rgba()).convert("RGB").copy())
    plt.close(fig)
    durs.append(1100)
durs[-1] = 3500
pal = frames[-1].quantize(colors=64, method=Image.MEDIANCUT)
q = [f.quantize(palette=pal, dither=Image.NONE) for f in frames]
q[0].save(OUT, save_all=True, append_images=q[1:], duration=durs, loop=0, disposal=1)
frames[-1].save(OUT.replace(".gif", ".last.png"))
print(OUT)

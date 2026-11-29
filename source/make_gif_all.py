"""Inkling varloop on all four machines: speed and pointer-task accuracy by pass count.
RTX 5090, L20 and GB10 run vLLM; the M5 Ultra runs plain MLX. Same research checkpoint everywhere.
Usage: python make_gif_all.py en|zh|zh-CN OUT.gif   (reads result_inkling_{5090,l20,gb10}_vllm.json result_inkling_m5ultra_mlx.json and result_inkling_m5ultra_omlx_passes.json)"""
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
CMAC = "#7048E8"
T = {
    "en": dict(tps="tokens per second", acc="accuracy % (no scratchpad)", x="passes through the 12 core layers",
               head="Inkling on four machines: passes = {}", sub="Nvidia runs vLLM, the Mac runs plain MLX; same checkpoint. oMLX uses a 4-bit checkpoint trained for 3 passes only.",
               guess="random guess ≈ 8%", mac="M5 Ultra (MLX)", omlx="M5 Ultra, oMLX 0.8.4 (4-bit, trained for 3 passes)"),
    "zh": dict(tps="每秒輸出多少 token", acc="答對率 %（不准寫草稿）", x="中間 12 層跑多少輪",
               head="Inkling 在四台機器：跑 {} 輪", sub="Nvidia 用 vLLM，Mac 用純 MLX，同一份 checkpoint。oMLX 用另一份 4-bit checkpoint，訓練時固定 3 輪。",
               guess="隨機猜約 8%", mac="M5 Ultra（MLX）", omlx="M5 Ultra，oMLX 0.8.4（4-bit，訓練時固定 3 輪）"),
}["zh" if LANG == "zh-CN" else LANG]
if LANG == "zh-CN":
    from zh_cn import to_cn
    T = {k: [to_cn(x) for x in v] if isinstance(v, list) else to_cn(v) for k, v in T.items()}
cards = [("RTX 5090", C5090, json.load(open(os.path.join(HERE, "result_inkling_5090_vllm.json")))["runs"]),
         ("L20", CL20, json.load(open(os.path.join(HERE, "result_inkling_l20_vllm.json")))["runs"]),
         ("GB10", CGB10, json.load(open(os.path.join(HERE, "result_inkling_gb10_vllm.json")))["runs"]),
         (T["mac"], CMAC, json.load(open(os.path.join(HERE, "result_inkling_m5ultra_mlx.json")))["runs"])]
OMLX = json.load(open(os.path.join(HERE, "result_inkling_m5ultra_omlx_passes.json")))["runs"]
for _, _, runs in cards:
    for r in runs:
        r.setdefault("acc_mean", sum(r["acc"].values()) / len(r["acc"]))
P = [r["passes"] for r in cards[0][2]]
x = np.arange(len(P))
W = 0.15
frames, durs = [], []
for k in range(1, len(P) + 1):
    fig, axs = plt.subplots(1, 2, figsize=(10, 5), dpi=100, facecolor="white")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.70, bottom=0.14, wspace=0.16)
    for ax, key, fmt, title in ((axs[0], "gen_tps", "{:.0f}", T["tps"]), (axs[1], "acc_mean", "{:.0f}", T["acc"])):
        top = 0
        for i, (name, col, runs) in enumerate(cards):
            v = [r[key] * (100 if key == "acc_mean" else 1) for r in runs]
            top = max(top, max(v))
            off = (i - 2) * W
            ax.bar(x + off, v, color=SOFT, width=W * 0.94, zorder=1)
            ax.bar(x[:k] + off, v[:k], color=col, width=W * 0.94, zorder=2, label=name)
            for xx, y in zip(x[:k], v[:k]):
                ax.text(xx + off, y + top * 0.02, fmt.format(y), ha="center", fontsize=7.5, color=INK)
        ax.set_ylim(0, top * (1.45 if key == 'gen_tps' else 1.22))
        ax.set_xticks(x)
        ax.set_xticklabels(P)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(title, fontsize=11.5, color=INK, loc="left", pad=10)
        ax.set_xlabel(T["x"], fontsize=10.5, color=GREY)
        ov = [r[key] * (100 if key == "acc_mean" else 1) for r in OMLX]
        top = max(top, max(ov))
        off = 2 * W
        ax.bar(x + off, ov, color=SOFT, width=W * 0.94, zorder=1)
        ax.bar(x[:k] + off, ov[:k], color="#D0BFFF", edgecolor=CMAC, hatch="///", lw=0.8, width=W * 0.94, zorder=2, label=T["omlx"])
        for xx, y in zip(x[:k], ov[:k]):
            ax.text(xx + off, y + top * 0.02, fmt.format(y), ha="center", fontsize=7.5, color=INK)
        ax.set_ylim(0, top * (1.45 if key == 'gen_tps' else 1.22))
        if key == "acc_mean":
            ax.axhline(8, color=INK, lw=1, ls=(0, (4, 3)), zorder=3)
            ax.text(1.0, 0.97, "- - -  " + T["guess"], ha="right", va="top", fontsize=9.5, color=GREY, transform=ax.transAxes)
        else:
            ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    fig.text(0.05, 0.92, T["head"].format(P[k - 1]), fontsize=20, color=INK, weight="bold")
    fig.text(0.05, 0.855, T["sub"], fontsize=10, color=INK)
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

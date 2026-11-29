import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image
RES, OUT = sys.argv[1], sys.argv[2]
for f in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]:
    fm.fontManager.addfont(f)
plt.rcParams["font.family"] = fm.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").get_name()
plt.rcParams["axes.spines.top"] = False; plt.rcParams["axes.spines.right"] = False
LOOP, GREY, INK, SOFT = "#E8590C", "#868E96", "#212529", "#DEE2E6"
runs = json.load(open(RES))["runs"]
P = [r["passes"] for r in runs]
tps = [r["gen_tps"] for r in runs]; mem = [r["peak_gb"] for r in runs]
acc = [100 * np.mean(list(r["acc"].values())) for r in runs]
panels = [("每秒出幾多 token", tps, "{:.0f}", max(tps) * 1.2),
          ("記憶體 (GB)", mem, "{:.1f}", max(mem) * 1.2),
          ("跟箭嘴題答啱 %（唔畀寫草稿）", acc, "{:.0f}", max(acc) * 1.35)]
frames, durs = [], []
for k in range(1, len(P) + 1):
    fig, axs = plt.subplots(1, 3, figsize=(9, 5), dpi=100, facecolor="white")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.72, bottom=0.14, wspace=0.28)
    for ax, (title, v, fmt, top) in zip(axs, panels):
        ax.bar(P, v, color=SOFT, width=0.7, zorder=1)
        ax.bar(P[:k], v[:k], color=LOOP, width=0.7, zorder=2)
        for x, y in zip(P[:k], v[:k]):
            ax.text(x, y + top * 0.02, fmt.format(y), ha="center", fontsize=10, color=INK)
        ax.set_ylim(0, top); ax.set_xticks(P); ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(title, fontsize=11.5, color=INK, loc="left", pad=10)
        ax.set_xlabel("中間 12 層行幾多轉", fontsize=10.5, color=GREY)
    fig.text(0.06, 0.92, f"Inkling varloop：行 {P[k-1]} 轉", fontsize=20, color=LOOP, weight="bold")
    fig.text(0.06, 0.855, "同一份 20 GB checkpoint，M5 Ultra + MLX。轉數越多越慢，記憶體冇變。", fontsize=11, color=INK)
    fig.canvas.draw(); w, h = fig.canvas.get_width_height()
    frames.append(Image.frombuffer("RGBA", (w, h), fig.canvas.buffer_rgba()).convert("RGB").copy()); plt.close(fig)
    durs.append(1100)
durs[-1] = 3500
pal = frames[-1].quantize(colors=64, method=Image.MEDIANCUT)
q = [f.quantize(palette=pal, dither=Image.NONE) for f in frames]
q[0].save(OUT, save_all=True, append_images=q[1:], duration=durs, loop=0, disposal=1)
print(OUT, [round(a,1) for a in acc], tps, mem)

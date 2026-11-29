import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image
RES, OUT, HW = sys.argv[1], sys.argv[2], sys.argv[3]
for f in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]:
    fm.fontManager.addfont(f)
plt.rcParams["font.family"] = fm.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").get_name()
plt.rcParams["axes.spines.top"] = False; plt.rcParams["axes.spines.right"] = False
LOOP, GREY, INK, SOFT = "#E8590C", "#868E96", "#212529", "#F1F3F5"
r = json.load(open(RES)); acc = r["acc_by_passes"]; TH = r["train_hops"]
frames, durs = [], []
for p in ["1", "2", "3", "4"]:
    v = np.array(acc[p]) * 100; n = len(v)
    for k in list(range(1, n + 1)) + [n]:
        fig, ax = plt.subplots(figsize=(9, 5), dpi=100, facecolor="white")
        fig.subplots_adjust(left=0.09, right=0.97, top=0.80, bottom=0.15)
        ax.axvspan(0.5, TH + 0.5, color=SOFT, zorder=0)
        ax.text((TH + 1) / 2, 108, f"訓練見過（1 至 {TH} 步）", ha="center", fontsize=11, color=GREY)
        ax.text((TH + 1 + n) / 2 + 0.5, 108, "訓練冇見過", ha="center", fontsize=11, color=GREY)
        x = np.arange(1, n + 1)
        ax.bar(x[:k], v[:k], color=LOOP, width=0.72, zorder=2)
        for xi, vi in zip(x[:k], v[:k]):
            ax.text(xi, vi + 2, f"{vi:.0f}", ha="center", fontsize=9, color=INK)
        ax.set_xlim(0.4, n + 0.6); ax.set_ylim(0, 116); ax.set_xticks(x); ax.set_yticks([0, 50, 100])
        ax.set_xlabel("條 chain 有幾多步", fontsize=12); ax.set_ylabel("答啱 %", fontsize=12)
        fig.text(0.09, 0.93, f"中間嗰層行 {p} 轉", fontsize=20, color=LOOP, weight="bold")
        fig.text(0.09, 0.865, f"同一個 model、同一組 weights（{r['params']:,} 粒 parameters），{HW} 訓練 {r['train_seconds']} 秒", fontsize=11, color=INK)
        fig.canvas.draw(); w, h = fig.canvas.get_width_height()
        frames.append(Image.frombuffer("RGBA", (w, h), fig.canvas.buffer_rgba()).convert("RGB").copy()); plt.close(fig)
        durs.append(70)
    durs[-1] = 2200
pal = frames[-1].quantize(colors=64, method=Image.MEDIANCUT)
q = [f.quantize(palette=pal, dither=Image.NONE) for f in frames]
q[0].save(OUT, save_all=True, append_images=q[1:], duration=durs, loop=0, disposal=1)
frames[33].save(OUT.replace(".gif", "-check.png")); print(OUT, len(frames))

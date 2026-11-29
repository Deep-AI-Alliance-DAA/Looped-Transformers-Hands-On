"""Speed of Inkling at 3 passes on the M5 Ultra: plain mlx-lm vs oMLX 0.8.4 settings.
Usage: python make_gif_omlx.py result_inkling_m5ultra_mlx.json result_inkling_m5ultra_omlx.json out.gif yue|en|zh|zh-CN"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image
MLX, OMLX, OUT, LANG = sys.argv[1:5]
for f in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]:
    fm.fontManager.addfont(f)
plt.rcParams["font.family"] = fm.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").get_name()
for s in ("top", "right", "left"):
    plt.rcParams[f"axes.spines.{s}"] = False
LOOP, GREY, INK, SOFT = "#E8590C", "#868E96", "#212529", "#DEE2E6"
L = {
 "yue": dict(title="同樣行 3 轉，oMLX 0.8.4 快幾多", sub="Inkling 喺 M5 Ultra 每秒出幾多 token（寫 300 個 token；條 bar 越長越快）",
             rows=["純 MLX（mlx-lm PR，20 GB 原裝 checkpoint）", "oMLX 0.8.4：熄咗 MTP", "oMLX 0.8.4：預設（開 MTP，預先估後面幾個 token）", "oMLX 0.8.4：預設 + LoopCD"],
             note="兩邊用嘅 checkpoint 唔同（原裝 20 GB 對 4-bit 16 GB），每個設定只跑咗 3 次。"),
 "en": dict(title="Same 3 passes, how much faster is oMLX 0.8.4", sub="Inkling on the M5 Ultra, tokens per second (300 generated tokens; longer bar = faster)",
            rows=["Plain MLX (mlx-lm PR, 20 GB original checkpoint)", "oMLX 0.8.4: MTP drafting off", "oMLX 0.8.4: default (MTP drafting on)", "oMLX 0.8.4: default + LoopCD"],
            note="The two sides use different checkpoints (20 GB original vs 16 GB 4-bit); each setting was timed 3 times."),
 "zh": dict(title="同樣跑 3 輪，oMLX 0.8.4 快多少", sub="Inkling 在 M5 Ultra 每秒輸出多少 token（生成 300 個 token；長條越長越快）",
            rows=["純 MLX（mlx-lm PR，20 GB 原版 checkpoint）", "oMLX 0.8.4：關閉 MTP", "oMLX 0.8.4：預設（開啟 MTP，預先猜後面幾個 token）", "oMLX 0.8.4：預設 + LoopCD"],
            note="兩邊使用的 checkpoint 不同（原版 20 GB 對 4-bit 16 GB），每個設定只計時 3 次。"),
}["zh" if LANG == "zh-CN" else LANG]
if LANG == "zh-CN":
    from zh_cn import to_cn
    L = {k: [to_cn(x) for x in v] if isinstance(v, list) else to_cn(v) for k, v in L.items()}
mlx3 = next(r for r in json.load(open(MLX))["runs"] if r["passes"] == 3)["gen_tps"]
o = {r["label"]: r["gen_tps"] for r in json.load(open(OMLX))["runs"]}
vals = [mlx3, o["nospec"], o["passes3"], o["loopcd"]]
cols = [GREY, LOOP, LOOP, LOOP]
top = max(vals) * 1.18
frames, durs = [], []
for k in range(1, 5):
    fig, ax = plt.subplots(figsize=(9, 5), dpi=100, facecolor="white")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.74, bottom=0.13)
    ys = [3, 2, 1, 0]
    ax.barh(ys, [top] * 4, color="#F8F9FA", height=0.46, zorder=0)
    ax.barh(ys[:k], vals[:k], color=cols[:k], height=0.46, zorder=2)
    for i in range(4):
        ax.text(0, ys[i] + 0.31, L["rows"][i], fontsize=10.5, color=INK if i < k else SOFT, va="bottom")
    for i in range(k):
        ax.text(vals[i] + top * 0.012, ys[i], f"{vals[i]:.0f}", fontsize=13, color=INK, va="center", weight="bold")
        if i:
            ax.text(vals[i] + top * 0.07, ys[i], f"×{vals[i] / vals[0]:.1f}", fontsize=10.5, color=GREY, va="center")
    ax.set_xlim(0, top); ax.set_ylim(-0.5, 3.75); ax.set_yticks([]); ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    fig.text(0.06, 0.92, L["title"], fontsize=19, color=LOOP, weight="bold")
    fig.text(0.06, 0.855, L["sub"], fontsize=11, color=INK)
    fig.text(0.06, 0.05, L["note"], fontsize=9.5, color=GREY)
    fig.canvas.draw(); w, h = fig.canvas.get_width_height()
    frames.append(Image.frombuffer("RGBA", (w, h), fig.canvas.buffer_rgba()).convert("RGB").copy()); plt.close(fig)
    durs.append(1200)
durs[-1] = 4000
pal = frames[-1].quantize(colors=64, method=Image.MEDIANCUT)
q = [f.quantize(palette=pal, dither=Image.NONE) for f in frames]
q[0].save(OUT, save_all=True, append_images=q[1:], duration=durs, loop=0, disposal=1)
if len(sys.argv) > 5:
    frames[-1].save(sys.argv[5])
print(OUT, vals)

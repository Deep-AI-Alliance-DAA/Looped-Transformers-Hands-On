"""Static explainer images for the article.
Usage: python make_images.py yue|en|zh|zh-CN OUT_DIR
Image 4 uses the numbers in result_inkling_m5ultra_omlx.json / result_inkling_m5ultra_mlx.json."""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

LANG, OUT = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)
REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
fm.fontManager.addfont(REG)
fm.fontManager.addfont(BOLD)
plt.rcParams["font.family"] = fm.FontProperties(fname=REG).get_name()

LOOP, DEEP, GREY, INK, SOFT, GREEN = "#E8590C", "#1C7ED6", "#868E96", "#212529", "#F1F3F5", "#2F9E44"
LOOP_BG, DEEP_BG = "#FFF4E6", "#E7F5FF"
I = {"yue": 0, "en": 1, "zh": 2, "zh-CN": 2}[LANG]
if LANG == "zh-CN":
    from zh_cn import to_cn


def t(*s):
    return to_cn(s[I]) if LANG == "zh-CN" else s[I]


def canvas(title, sub=None):
    fig = plt.figure(figsize=(12, 6.75), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.text(0.6, 8.3, title, fontsize=22, fontweight="bold", color=INK, va="center")
    if sub:
        ax.text(0.6, 7.65, sub, fontsize=13, color=GREY, va="center")
    return fig, ax


def box(ax, x, y, w, h, fc, ec, text="", tc=INK, fs=14, lw=1.8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18", fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
                fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, a, b, c=INK, rad=0.0, lw=2.2, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=20, lw=lw, color=c,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, shrinkA=2, shrinkB=2))


def paper(ax, x, y, w, h, lines, c=GREY):
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=INK, lw=1.6))
    for k in range(lines):
        yy = y + h - 0.32 - k * 0.3
        ax.plot([x + 0.2, x + w - 0.2 - (0.5 if k % 3 == 2 else 0)], [yy, yy], color=c, lw=2)


def done(fig, name):
    p = os.path.join(OUT, name + ".png")
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    print(p)


def img1():
    fig, ax = canvas(t("個 loop 喺邊度兜？", "Where does the loop happen?", "迴圈在哪裡跑？"),
                     t("Agent 喺 model 外面兜；looped transformer 喺 model 入面兜",
                       "An agent loops outside the model; a looped transformer loops inside it",
                       "Agent 在 model 外面繞；looped transformer 在 model 裡面繞"))
    for x0, bg, ec, head in [(0.6, DEEP_BG, DEEP, "Agent"), (8.3, LOOP_BG, LOOP, "Looped transformer")]:
        box(ax, x0, 0.6, 7.1, 6.5, bg, ec, lw=1.5)
        ax.text(x0 + 0.35, 6.6, head, fontsize=18, fontweight="bold", color=ec, va="center")
    box(ax, 1.2, 3.1, 2.3, 1.8, "white", DEEP, "Model", fs=16, bold=True)
    paper(ax, 5.2, 1.9, 1.9, 4.2, 13)
    arrow(ax, (3.5, 4.6), (5.2, 5.2), DEEP, rad=-0.25)
    arrow(ax, (5.2, 2.8), (3.5, 3.4), DEEP, rad=-0.25)
    ax.text(4.3, 5.75, t("寫低", "write", "寫下"), ha="center", fontsize=14, color=DEEP)
    ax.text(4.3, 2.3, t("讀返", "read back", "讀回"), ha="center", fontsize=14, color=DEEP)
    ax.text(4.15, 1.15, t("每一步都要寫出嚟再讀返，張草稿紙越嚟越長",
                          "Every step is written out and read back; the scratch paper keeps growing",
                          "每一步都要寫出來再讀回，草稿紙越來越長"),
            ha="center", fontsize=12 if LANG != "en" else 10.5, color=INK)
    box(ax, 8.9, 2.6, 3.6, 2.8, "white", LOOP, lw=1.8)
    ax.text(10.7, 5.05, "Model", ha="center", fontsize=16, fontweight="bold", color=INK)
    import math
    th = [i * 0.03 for i in range(0, int(6 * math.pi / 0.03))]
    rr = [0.3 + 0.7 * a / (6 * math.pi) for a in th]
    xs = [10.7 + r * math.cos(math.pi / 2 - a) for r, a in zip(rr, th)]
    ys = [3.75 + 0.85 * r * math.sin(math.pi / 2 - a) for r, a in zip(rr, th)]
    ax.plot(xs, ys, color=LOOP, lw=2.6, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch((xs[-6], ys[-6]), (xs[-1], ys[-1]), arrowstyle="-|>", mutation_scale=22, lw=0,
                                 color=LOOP, shrinkA=0, shrinkB=0))
    ax.text(12.05, 2.85, "×3", fontsize=15, fontweight="bold", color=LOOP, ha="center")
    paper(ax, 13.4, 3.4, 1.5, 1.2, 2)
    arrow(ax, (12.5, 4.0), (13.4, 4.0), LOOP)
    ax.text(14.15, 4.85, t("答案", "answer", "答案"), ha="center", fontsize=14, color=LOOP)
    ax.text(11.85, 1.15, t("喺入面兜幾轉，淨係寫個答案",
                           "Goes round inside; only the answer is written",
                           "在裡面繞幾輪，只寫出答案"), ha="center", fontsize=12, color=INK)
    done(fig, "01-where-the-loop-lives")


def img2():
    fig, ax = canvas(t("加層 定 兜圈：畀錢嘅方法唔同", "More layers or more passes: what you pay with",
                       "加層還是多繞幾輪：付出的代價不同"),
                     t("示意圖：以 6 層 model 做基準，唔係實測數字",
                       "Schematic: relative to a 6-layer model, not measured numbers",
                       "示意圖：以 6 層 model 為基準，並非實測數字"))
    cols = [(t("6 層，行 1 次", "6 layers, run once", "6 層，跑 1 次"), 6, False, GREY, (1, 1, 1)),
            (t("加到 18 層", "Grow to 18 layers", "加到 18 層"), 18, False, DEEP, (3, 3, 3)),
            (t("6 層，行 3 轉", "6 layers, 3 passes", "6 層，跑 3 輪"), 6, True, LOOP, (1, 3, 3))]
    rows = [t("RAM（記憶）", "RAM (memory)", "RAM（記憶）"),
            t("推理步數", "Reasoning steps", "推理步數"),
            t("時間", "Time", "時間")]
    for k, (name, n, loop, c, vals) in enumerate(cols):
        x0 = 0.6 + k * 5.0
        box(ax, x0, 0.5, 4.7, 6.7, "white", c, lw=1.6)
        ax.text(x0 + 2.35, 6.75, name, ha="center", fontsize=16, fontweight="bold", color=c)
        bh = 0.14
        base = 3.45
        for j in range(n):
            ax.add_patch(Rectangle((x0 + 1.55, base + j * (bh + 0.03)), 1.6, bh, fc=c, ec="white", lw=0.5,
                                   alpha=0.85))
        if loop:
            top = base + n * (bh + 0.03)
            arrow(ax, (x0 + 3.2, top - 0.05), (x0 + 3.2, base + 0.05), LOOP, rad=-1.1, lw=2.4)
            ax.text(x0 + 4.0, base + 0.5, "×3", fontsize=15, fontweight="bold", color=LOOP, ha="center")
        for r, (lab, v) in enumerate(zip(rows, vals)):
            y = 2.6 - r * 0.8
            ax.text(x0 + 0.25, y + 0.38, lab, fontsize=11.5, color=INK, va="center")
            for u in range(3):
                ax.add_patch(Rectangle((x0 + 0.25 + u * 1.15, y - 0.05), 1.05, 0.26,
                                       fc=c if u < v else SOFT, ec="none"))
            ax.text(x0 + 3.85, y + 0.08, f"{v}×", fontsize=14, fontweight="bold", color=c, va="center")
    done(fig, "02-layers-vs-passes")


def img3():
    fig, ax = canvas(t("個 model 入面得三嚿嘢", "The model has only three parts", "Model 裡面只有三個部分"),
                     t("中間嗰嚿用同一組 weights 行多幾次", "The middle part runs several times with the same weights",
                       "中間那部分用同一組權重多跑幾次"))
    y, h = 3.3, 2.0
    ax.text(1.15, y + h / 2, t("輸入", "Input", "輸入"), ha="center", va="center", fontsize=15, color=INK)
    box(ax, 2.4, y, 3.0, h, DEEP_BG, DEEP, "Prelude\n" + t("行 1 次", "runs once", "跑 1 次"), fs=16)
    box(ax, 6.5, y, 3.0, h, LOOP_BG, LOOP, "Core\n" + t("重複行", "repeats", "重複跑"), fs=16, bold=True, lw=2.6)
    box(ax, 10.6, y, 3.0, h, DEEP_BG, DEEP, "Coda\n" + t("行 1 次", "runs once", "跑 1 次"), fs=16)
    ax.text(14.85, y + h / 2, t("答案", "Answer", "答案"), ha="center", va="center", fontsize=15, color=INK)
    for a, b in [(1.7, 2.4), (5.4, 6.5), (9.5, 10.6), (13.6, 14.3)]:
        arrow(ax, (a, y + h / 2), (b, y + h / 2))
    arrow(ax, (9.1, y + h), (6.9, y + h), LOOP, rad=1.0, lw=2.8)
    ax.text(8.0, 6.95, t("× 轉數（行嗰陣先決定）", "× passes (chosen at run time)", "× 輪數（執行時才決定）"),
            ha="center", fontsize=14, fontweight="bold", color=LOOP)
    arrow(ax, (3.9, y), (7.6, y), DEEP, rad=0.55, ls="--", lw=1.8)
    ax.text(5.75, 1.75, t("每轉都加返 Prelude 嘅輸出（x0），提返條題目",
                          "Prelude output (x0) is added back every pass, as a reminder of the question",
                          "每輪都加回 Prelude 的輸出（x0），提醒原本的題目"),
            ha="center", fontsize=12.5 if LANG != "en" else 11.5, color=DEEP)
    done(fig, "03-prelude-core-coda")


def img4():
    o = json.load(open(os.path.join(HERE, "result_inkling_m5ultra_omlx.json")))
    m = json.load(open(os.path.join(HERE, "result_inkling_m5ultra_mlx.json")))
    od = next(r for r in o["runs"] if r["label"] == "passes3")
    m3 = next(r for r in m["runs"] if r["passes"] == 3)
    ps = [r["passes"] for r in m["runs"]]
    fig, ax = canvas(t("喺 Mac 玩 Inkling：兩條路", "Inkling on a Mac: two routes", "在 Mac 上玩 Inkling：兩條路"),
                     t("M5 Ultra 實跑，各跑一次；兩邊 checkpoint 唔同，唔好當 benchmark",
                       "Measured on an M5 Ultra, one run each; the checkpoints differ, so this is not a benchmark",
                       "M5 Ultra 實測，各跑一次；兩邊 checkpoint 不同，不可當作 benchmark"))
    cards = [
        (0.6, GREEN, "#EBFBEE", t("路線一：oMLX 0.8.4", "Route 1: oMLX 0.8.4", "路線一：oMLX 0.8.4"),
         t("最易、最快", "easiest and fastest", "最簡單、最快"), od["gen_tps"], od["model_memory_gb"],
         t("預設 3 轉", "3 by default", "預設 3 輪"), "Inkling-2-Mini-oQ4e-mtp (4-bit)"),
        (8.3, LOOP, LOOP_BG, t("路線二：純 MLX", "Route 2: plain MLX", "路線二：純 MLX"),
         t("可以自己揀轉數", "you choose the pass count", "可以自選輪數"), m3["gen_tps"], m3["peak_gb"],
         t(f"{ps[0]} 至 {ps[-1]} 轉任揀", f"{ps[0]} to {ps[-1]}, your choice", f"{ps[0]} 至 {ps[-1]} 輪自選"),
         "TML-d24-varloop-research"),
    ]
    for x0, c, bg, head, tag, tps, mem, passes, ckpt in cards:
        box(ax, x0, 0.6, 7.1, 6.5, bg, c, lw=1.6)
        ax.text(x0 + 0.4, 6.55, head, fontsize=19, fontweight="bold", color=c, va="center")
        ax.text(x0 + 0.4, 5.95, tag, fontsize=13.5, color=INK, va="center")
        ax.text(x0 + 0.4, 4.55, f"{tps:.0f}", fontsize=58, fontweight="bold", color=c, va="center")
        ax.text(x0 + 3.3, 4.3, t("token / 秒\n（行 3 轉）", "tokens / s\n(at 3 passes)", "token / 秒\n（跑 3 輪）"),
                fontsize=14, color=INK, va="center", linespacing=1.4)
        for r, (lab, val) in enumerate([(t("記憶體", "Memory", "記憶體"), f"{mem:.1f} GB"),
                                        (t("轉數", "Passes", "輪數"), passes),
                                        ("Checkpoint", ckpt)]):
            y = 2.75 - r * 0.72
            ax.plot([x0 + 0.4, x0 + 6.7], [y + 0.36, y + 0.36], color=c, lw=0.8, alpha=0.4)
            ax.text(x0 + 0.4, y, lab, fontsize=12.5, color=GREY, va="center")
            ax.text(x0 + 6.7, y, val, fontsize=12.5, color=INK, va="center", ha="right", fontweight="bold")
    done(fig, "04-mac-two-routes")


img1(); img2(); img3(); img4()

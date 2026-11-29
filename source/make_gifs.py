import json, sys, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
from PIL import Image

DATA, OUT = sys.argv[1], sys.argv[2]
for f in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]:
    fm.fontManager.addfont(f)
plt.rcParams["font.family"] = fm.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").get_name()
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

LOOP, DEEP, GREY, INK, BG, SOFT = "#E8590C", "#1C7ED6", "#868E96", "#212529", "#FFFFFF", "#F1F3F5"
GREEN = "#2F9E44"

law = json.load(open(f"{DATA}/law.json"))
facts = json.load(open(f"{DATA}/facts.json"))
var = json.load(open(f"{DATA}/varloop.json"))


def grab(fig):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    return Image.frombuffer("RGBA", (w, h), fig.canvas.buffer_rgba()).convert("RGB").copy()


def save(frames, durs, name):
    pal = frames[-1].quantize(colors=96, method=Image.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.NONE) for f in frames]
    p = f"{OUT}/{name}.gif"
    q[0].save(p, save_all=True, append_images=q[1:], duration=durs, loop=0, disposal=1)
    print(p, len(frames))


def box(ax, x, y, w, h, fc, ec, text, tc=INK, fs=12, lw=1.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs)


def canvas(w=9, h=5):
    fig = plt.figure(figsize=(w, h), dpi=100, facecolor=BG)
    return fig


# 1. standard vs looped
def gif1():
    frames, durs = [], []
    seq_r = [0] + [1, 2, 3, 4] * 3 + [5]
    for step in range(0, len(seq_r) + 1):
        fig = canvas()
        ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
        ax.text(2.5, 5.55, "普通 Transformer", ha="center", fontsize=16, color=INK, weight="bold")
        ax.text(7.2, 5.55, "Looped Transformer", ha="center", fontsize=16, color=LOOP, weight="bold")
        ys = [0.95 + 0.68 * i for i in range(6)]
        nl = min(step, 6)
        for i, y in enumerate(ys):
            act = (step >= 1 and i == nl - 1 and step <= 6)
            done = i < nl
            box(ax, 1.4, y, 2.2, 0.52, DEEP if act else ("#D0EBFF" if done else SOFT), DEEP, f"Layer {i+1}", "white" if act else INK)
        ax.text(2.5, 0.45, f"儲存 6 層 weights · 行咗 {nl} 層" + ("  (完)" if step >= 6 else ""), ha="center", fontsize=12, color=INK)
        cur = seq_r[step - 1] if step >= 1 else -1
        npass = 0 if step < 2 else min(3, (step - 2) // 4 + 1)
        names = ["Prelude(行 1 次)", "Core 1", "Core 2", "Core 3", "Core 4", "Coda(行 1 次)"]
        for i, y in enumerate(ys):
            core = 1 <= i <= 4
            act = (i == cur)
            col = LOOP if core else GREY
            box(ax, 6.0, y, 2.4, 0.52, col if act else ("#FFE8CC" if core else SOFT), col, names[i], "white" if act else INK)
        ax.add_patch(FancyArrowPatch((8.5, ys[4] + 0.26), (8.5, ys[1] + 0.26), connectionstyle="arc3,rad=-0.45",
                                     arrowstyle="-|>", mutation_scale=18, lw=2.2, color=LOOP))
        ax.text(9.45, (ys[1] + ys[4]) / 2 + 0.55, "同一組\nweights\n再行過", ha="center", va="center", fontsize=10.5, color=LOOP)
        if npass:
            ax.text(9.45, (ys[1] + ys[4]) / 2 - 0.5, f"第 {npass} 轉", ha="center", va="center", fontsize=15, color=LOOP, weight="bold")
        ax.text(7.2, 0.45, f"儲存 6 層 weights · 行咗 {step} 層" + ("  (完)" if step == len(seq_r) else ""), ha="center", fontsize=12, color=INK)
        ax.plot([4.75, 4.75], [0.3, 5.8], color="#DEE2E6", lw=1)
        frames.append(grab(fig)); plt.close(fig)
        durs.append(450)
    durs[0] = 900; durs[-1] = 3000
    save(frames, durs, "01-standard-vs-looped")


# 2. pointer jumping
def gif2():
    frames, durs = [], []
    N = 17
    for r in range(0, 5):
        fig = canvas(9, 5)
        ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-1.2, 17.2); ax.set_ylim(0, 10); ax.axis("off")
        ax.text(8, 9.3, f"行完第 {r+1} 層", ha="center", fontsize=18, color=INK, weight="bold")
        for row, (y, title, reach, col) in enumerate([(6.6, "老實方法:一層跟一支箭嘴", r + 1, DEEP),
                                                       (2.2, "Pointer jumping:每層跳嘅距離 double", 2 ** r, LOOP)]):
            ax.text(-1.0, y + 1.75, title, fontsize=13, color=col, weight="bold")
            for i in range(N - 1):
                ax.annotate("", xy=(i + 0.72, y), xytext=(i + 0.28, y), arrowprops=dict(arrowstyle="-|>", color="#CED4DA", lw=1))
            if row == 1 and r > 0:
                span = 2 ** r
                for i in range(1, N - span):
                    ax.add_patch(FancyArrowPatch((i, y - 0.3), (i + span, y - 0.3), connectionstyle="arc3,rad=0.35",
                                                 arrowstyle="-", lw=0.8, color="#FFD8A8"))
            for i in range(N):
                hit = i == reach
                seen = i <= reach if row == 0 else i in (0, reach)
                fc = col if hit else ("#FFFFFF" if not seen else ("#D0EBFF" if row == 0 else "#FFE8CC"))
                ax.add_patch(Circle((i, y), 0.27, fc=fc, ec=col if seen else GREY, lw=1.4, zorder=3))
            ax.add_patch(FancyArrowPatch((0, y + 0.32), (reach, y + 0.32), connectionstyle=f"arc3,rad={-min(0.35, 2.2 / reach)}",
                                         arrowstyle="-|>", mutation_scale=16, lw=2.4, color=col, zorder=4))
            ax.text(0, y - 0.85, "query", ha="center", fontsize=10, color=GREY)
            ax.text(16, y - 0.85, "終點", ha="center", fontsize=10, color=GREY)
            msg = f"query 已經知道 {reach} hop 之後係邊個"
            if reach == 16: msg += " — 到終點"
            ax.text(8, y - 1.55, msg, ha="center", fontsize=12, color=INK)
        frames.append(grab(fig)); plt.close(fig)
        durs.append(1500)
    durs[-1] = 3500
    save(frames, durs, "02-pointer-jumping")


# 3. reach vs layers applied / params
def gif3():
    frames, durs = [], []
    runs = law["runs"]
    def agg(fam, L):
        rs = [r for r in runs if r["family"] == fam and r["L"] == L]
        return np.mean([r["max_solved"] for r in rs]), [r["max_solved"] for r in rs], rs[0]["params"] / 1e6
    for upto in [3, 4, 5, 6]:
        fig = canvas(9, 5)
        a1 = fig.add_axes([0.08, 0.14, 0.38, 0.66]); a2 = fig.add_axes([0.58, 0.14, 0.38, 0.66])
        fig.text(0.5, 0.93, "追 chain 追到幾遠?睇「行咗幾多層」,唔係「儲咗幾多層」", ha="center", fontsize=14, color=INK, weight="bold")
        for fam, col, lab, off in [("deep", DEEP, "Deep(每層獨立 weights)", 0.04), ("looped", LOOP, "Looped(1 層 core 重複行)", -0.04)]:
            Ls = list(range(3, upto + 1))
            A = [agg(fam, L) for L in Ls]
            a1.plot([L + off for L in Ls], [a[0] for a in A], "-o", color=col, lw=2.2, ms=8, label=lab)
            a2.plot([a[2] for a in A], [a[0] for a in A], "-o", color=col, lw=2.2, ms=8)
            for L, a in zip(Ls, A):
                for v in a[1]:
                    a1.plot(L + off, v, "o", color=col, ms=3.5, alpha=0.45)
            if fam == "looped":
                a2.annotate(f"{A[-1][0]:.0f} hops\n0.63M params", (A[-1][2], A[-1][0]), xytext=(0.7, A[-1][0] + 7) if upto < 6 else (0.78, 38),
                            fontsize=10, color=col, arrowprops=dict(arrowstyle="-", color=col, lw=0.8))
        a1.plot([3, 4, 5, 6], [7, 15, 31, 48], ":", color=GREY, lw=1.2)
        a1.text(3.05, 35, "虛線:理論上限 2^L − 1", fontsize=9, color=GREY)
        a1.set_xlim(2.7, 6.3); a1.set_xticks([3, 4, 5, 6]); a1.set_ylim(0, 52)
        a1.set_xlabel("每粒 token 行咗幾多層 (L)"); a1.set_ylabel("解到最長嘅 chain (hops)")
        a1.legend(loc="upper left", fontsize=9, frameon=False)
        a2.set_xlim(0.5, 1.35); a2.set_ylim(0, 52); a2.set_xlabel("儲存嘅 parameters (百萬)")
        a2.set_title("同一批結果,橫軸轉做 parameters", fontsize=11, color=GREY)
        a1.set_title("橫軸:applied layers", fontsize=11, color=GREY)
        frames.append(grab(fig)); plt.close(fig); durs.append(1400)
    durs[-1] = 3500
    save(frames, durs, "03-reach-vs-layers-and-params")


# 4. facts
def gif4():
    frames, durs = [], []
    R = facts["runs"]
    labs = ["Shallow\ncore 行 1 轉\n4 層 applied · 0.83M", "Looped\ncore 行 4 轉\n10 層 applied · 0.83M", "Deep\n8 層獨立 core\n10 層 applied · 2.0M"]
    cols = [GREY, LOOP, DEEP]
    n = 18
    for k in range(n + 1):
        t = 1 - (1 - k / n) ** 3
        fig = canvas(9, 5)
        ax = fig.add_axes([0.25, 0.14, 0.68, 0.68])
        fig.text(0.5, 0.92, "死記 100 萬條 random facts:記到幾多睇 parameters,唔睇行幾多轉", ha="center", fontsize=13.5, color=INK, weight="bold")
        for i, r in enumerate(R):
            v = r["facts_correct"] * t
            ax.barh(2 - i, v, color=cols[i], height=0.55)
            cap = r["params"] * 2 / 6
            ax.plot([cap, cap], [2 - i - 0.36, 2 - i + 0.36], color=INK, lw=1.6)
            ax.text(max(v, cap) + 14000, 2 - i, f"{v:,.0f}" + (f"  ({r['bits_per_param']:.2f} bits/param)" if k == n else ""), va="center", fontsize=12, color=INK)
        ax.set_yticks([2, 1, 0]); ax.set_yticklabels(labs, fontsize=10.5)
        ax.set_xlim(0, 1_000_000); ax.set_xticks([0, 250000, 500000, 750000, 1000000]); ax.set_xticklabels(["0", "25 萬", "50 萬", "75 萬", "100 萬"])
        ax.set_xlabel("記得幾多條 fact(黑線 = 2 bits/param 可以裝到嘅量)")
        frames.append(grab(fig)); plt.close(fig); durs.append(70)
    durs[0] = 600; durs[-1] = 4000
    save(frames, durs, "04-facts-memorised")


# 5. passes at test time
def gif5():
    frames, durs = [], []
    run = [r for r in var["runs"] if r["carry"] == "inject" and r["seed"] == 0][0]
    hops = var["hops"]
    for p in range(1, 17):
        fig = canvas(9, 5)
        ax = fig.add_axes([0.09, 0.14, 0.86, 0.6])
        reach = run["max_solved"][p - 1]
        extra = "(訓練最多得 6 轉)" if p > 6 else ""
        fig.text(0.5, 0.92, f"Test time 行 {p} 轉 → 解到 {reach} hops {extra}", ha="center", fontsize=15, color=LOOP if p <= 6 else "#C92A2A", weight="bold")
        ax.axvspan(0.5, 16.5, color="#E7F5FF", lw=0)
        ax.text(8.5, 0.05, "訓練見過嘅長度 (≤16 hops)", ha="center", fontsize=10, color=DEEP)
        for q in range(1, p):
            ax.plot(hops, run["acc"][str(q)], color="#FFD8A8", lw=1.1)
        ax.plot(hops, var["fixed4"]["acc"], ":", color=INK, lw=1.6, label="同一 architecture,但訓練時固定 4 轉")
        ax.plot(hops, run["acc"][str(p)], color=LOOP, lw=2.8, ls="-" if p <= 6 else "--", label=f"Variable-loop model,行 {p} 轉")
        ax.axvline(reach, color=LOOP, lw=1, alpha=0.6)
        ax.axhline(0.9, color=GREY, lw=0.8, ls="--"); ax.text(48.3, 0.905, "90%", fontsize=8, color=GREY, va="bottom", ha="right")
        ax.set_xlim(0.5, 48.5); ax.set_ylim(0, 1.04); ax.set_xlabel("條 chain 要行幾多 hops"); ax.set_ylabel("Accuracy")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=10, frameon=False)
        frames.append(grab(fig)); plt.close(fig); durs.append(800 if p <= 7 else 500)
    durs[-1] = 3500
    save(frames, durs, "05-passes-at-test-time")


# 6. watching the loop
def gif6():
    frames, durs = [], []
    run = [r for r in var["runs"] if r["carry"] == "inject" and r["seed"] == 0][0]
    tr = run["trace"]["32"]
    M = np.array(tr["mass"])[:8]
    cmap = matplotlib.colormaps["Oranges"]
    for p in range(0, 9):
        fig = canvas(9, 5)
        ax = fig.add_axes([0.1, 0.16, 0.74, 0.62])
        fig.text(0.5, 0.92, "每行完一轉就偷睇答案:32-hop chain(訓練最長只係 16)", ha="center", fontsize=14, color=INK, weight="bold")
        for i in range(8):
            for j in range(33):
                v = M[i, j] if i < p else 0
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=cmap(min(1, v ** 0.45)) if i < p else SOFT, ec="white", lw=0.6))
            if i < p:
                ax.text(33.2, i, f"{tr['acc'][i]*100:.0f}%", va="center", fontsize=11, color=INK)
                pk = int(np.argmax(M[i][:32]))
                if M[i, pk] > 0.03:
                    ax.text(pk, i, str(pk), ha="center", va="center", fontsize=8, color=INK)
        ax.add_patch(Rectangle((31.5, -0.5), 1, 8, fc="none", ec=INK, lw=1.8))
        ax.text(32, -0.9, "答案", ha="center", fontsize=10, color=INK)
        ax.text(34.4, -0.9, "準確度", ha="center", fontsize=10, color=INK)
        ax.set_xlim(-0.5, 36.5); ax.set_ylim(7.5, -1.4)
        ax.set_yticks(range(8)); ax.set_yticklabels([f"第 {i+1} 轉" for i in range(8)])
        ax.set_xticks([0, 8, 16, 24, 32]); ax.set_xlabel("沿住條 chain 嘅位置(0 = query);格仔愈深色 = model 愈覺得答案係呢粒 node")
        for s in ["left", "bottom"]: ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
        frames.append(grab(fig)); plt.close(fig); durs.append(1000)
    durs[0] = 600; durs[-1] = 4000
    save(frames, durs, "06-watching-the-loop")


# 7. norm + gate
def gif7():
    frames, durs = [], []
    g = lambda c: [r for r in var["runs"] if r["carry"] == c and r["seed"] == 0][0]
    ps = list(range(1, 17))
    series = [("plain", "Plain repeat", GREY), ("inject", "Re-add prelude output", LOOP), ("gated", "Gated update", GREEN)]
    gate_cols = {"4": "#B2F2BB", "8": "#69DB7C", "16": "#2F9E44", "32": "#1B5E20"}
    for k in range(1, 17):
        fig = canvas(9, 5)
        a1 = fig.add_axes([0.08, 0.14, 0.4, 0.64]); a2 = fig.add_axes([0.58, 0.14, 0.38, 0.64])
        fig.text(0.5, 0.92, f"Loop 得多會唔會爆?行到第 {k} 轉", ha="center", fontsize=15, color=INK, weight="bold")
        a1.axvspan(6.5, 16.5, color=SOFT, lw=0); a2.axvspan(6.5, 16.5, color=SOFT, lw=0)
        a1.text(11.5, 12, "超出訓練嘅轉數", ha="center", fontsize=9, color=GREY)
        for c, lab, col in series:
            y = g(c)["trace"]["16"]["norm"][:k]
            a1.plot(ps[:k], y, "-o", color=col, lw=2.2, ms=4, label=lab)
            a1.text(ps[k - 1] + 0.3, y[-1], f"{y[-1]:.0f}", fontsize=9, color=col, va="center")
        a1.set_xlim(0.5, 18); a1.set_ylim(0, 650); a1.set_xlabel("第幾轉"); a1.set_ylabel("Query token 個 vector 嘅 norm")
        a1.set_title("內部 state 嘅大細(16-hop chain)", fontsize=11, color=GREY)
        a1.legend(loc="upper left", fontsize=9, frameon=False); a1.set_xticks([1, 4, 8, 12, 16])
        for h, col in gate_cols.items():
            y = g("gated")["trace"][h]["gate"][:k]
            a2.plot(ps[:k], y, "-o", color=col, lw=2.2, ms=4, label=f"{h}-hop chain")
        a2.set_xlim(0.5, 16.5); a2.set_ylim(-0.03, 1.05); a2.set_xlabel("第幾轉"); a2.set_ylabel("Gate 值(1 = 全寫入,0 = 唔郁)")
        a2.set_title("Gate 自己學識:搵到答案就收手", fontsize=11, color=GREY)
        a2.legend(loc="upper right", fontsize=9, frameon=False); a2.set_xticks([1, 4, 8, 12, 16])
        frames.append(grab(fig)); plt.close(fig); durs.append(450)
    durs[-1] = 4000
    save(frames, durs, "07-norm-and-gate")


# 8. brain vs loop
def gif8():
    frames, durs = [], []
    brain_seq = [0, 1, 2, 3, 2, 1, 2, 3, 2, 1, 2, 3, 3]
    lt_seq = [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2]
    lt_pass = [0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3]
    areas = ["V1", "V2", "V4", "IT"]
    for s in range(len(brain_seq)):
        fig = canvas(9, 5)
        ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
        ax.text(2.5, 5.5, "人腦視覺皮層", ha="center", fontsize=16, color=DEEP, weight="bold")
        ax.text(7.5, 5.5, "Looped Transformer", ha="center", fontsize=16, color=LOOP, weight="bold")
        ax.plot([5, 5], [0.3, 5.8], color="#DEE2E6", lw=1)
        ys = [1.5, 2.45, 3.4, 4.35]
        for i, y in enumerate(ys):
            act = brain_seq[s] == i
            ax.add_patch(Circle((2.5, y), 0.36, fc=DEEP if act else "#D0EBFF", ec=DEEP, lw=1.5, zorder=3))
            ax.text(2.5, y, areas[i], ha="center", va="center", fontsize=11, color="white" if act else INK, zorder=4)
            if i < 3:
                ax.add_patch(FancyArrowPatch((2.28, y + 0.36), (2.28, ys[i + 1] - 0.36), arrowstyle="-|>", mutation_scale=12, lw=1.6, color=DEEP))
                ax.add_patch(FancyArrowPatch((2.72, ys[i + 1] - 0.36), (2.72, y + 0.36), arrowstyle="-|>", mutation_scale=12, lw=1.6, color="#C92A2A"))
        ax.text(1.55, 2.95, "feed-\nforward", ha="center", va="center", fontsize=10, color=DEEP)
        ax.text(3.5, 2.95, "feedback\n(recurrent)", ha="center", va="center", fontsize=10, color="#C92A2A")
        phase = "第一下 feedforward sweep:認到個大概" if s <= 3 else "訊號喺同一批神經元兜返轉頭:難嘅嘢先睇得清"
        ax.text(2.5, 0.6, phase, ha="center", fontsize=10.5, color=INK)
        names = ["Prelude", "Core\n(同一組 weights)", "Coda"]
        bys = [1.3, 2.45, 4.1]; bhs = [0.6, 1.1, 0.6]
        for i in range(3):
            act = lt_seq[s] == i
            col = LOOP if i == 1 else GREY
            box(ax, 6.4, bys[i], 2.2, bhs[i], col if act else ("#FFE8CC" if i == 1 else SOFT), col, names[i], "white" if act else INK, fs=11)
        ax.add_patch(FancyArrowPatch((7.5, 1.92), (7.5, 2.43), arrowstyle="-|>", mutation_scale=12, lw=1.6, color=GREY))
        ax.add_patch(FancyArrowPatch((7.5, 3.57), (7.5, 4.08), arrowstyle="-|>", mutation_scale=12, lw=1.6, color=GREY))
        ax.add_patch(FancyArrowPatch((8.65, 3.35), (8.65, 2.65), connectionstyle="arc3,rad=-1.1", arrowstyle="-|>", mutation_scale=16, lw=2.2, color=LOOP))
        if lt_pass[s]:
            ax.text(9.45, 3.0, f"第 {lt_pass[s]} 轉", ha="center", va="center", fontsize=13, color=LOOP, weight="bold")
        ph2 = "Prelude:token 變做內部表示" if lt_seq[s] == 0 else ("Core 兜多幾轉:同一組 weights 諗多幾步" if lt_seq[s] == 1 else "Coda:內部表示變返做答案")
        ax.text(7.5, 0.6, ph2, ha="center", fontsize=10.5, color=INK)
        frames.append(grab(fig)); plt.close(fig); durs.append(650)
    durs[-1] = 3000
    save(frames, durs, "08-brain-vs-loop")


for f in [gif1, gif2, gif3, gif4, gif5, gif6, gif7, gif8]:
    f()

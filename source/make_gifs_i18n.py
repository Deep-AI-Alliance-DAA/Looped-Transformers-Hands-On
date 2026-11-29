"""Re-render the article's GIFs with English or written-Chinese labels.
Usage: python make_gifs_i18n.py en|zh|zh-CN   (zh-CN = the zh labels converted to Simplified by zh_cn.py)
Reuses make_gifs.py / make_gif_own_run.py / make_gif_inkling.py and swaps the label strings."""
import os, sys, runpy, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
LANG = sys.argv[1]
OUT = os.path.join(HERE, "..", "gif", LANG)
os.makedirs(OUT, exist_ok=True)

T = [  # (source fragment, en, zh)
    ("for f in [gif1, gif2, gif3, gif4, gif5, gif6, gif7, gif8]:", "for f in [gif1, gif2, gif8]:", "for f in [gif1, gif2, gif8]:"),
    ('"普通 Transformer"', '"Standard Transformer"', '"一般 Transformer"'),
    ('儲存 6 層 weights · 行咗 ', '6 layers stored · ran ', '儲存 6 層權重 · 已執行 '),
    (' 層" + ("  (完)"', ' layers" + ("  (done)"', ' 層" + ("  (完)"'),
    ('Prelude(行 1 次)', 'Prelude (runs once)', 'Prelude(執行 1 次)'),
    ('Coda(行 1 次)', 'Coda (runs once)', 'Coda(執行 1 次)'),
    (r'"同一組\nweights\n再行過"', r'"same\nweights\nagain"', r'"同一組\n權重\n再跑一次"'),
    ('f"第 {npass} 轉"', 'f"Pass {npass}"', 'f"第 {npass} 輪"'),
    ('f"第 {lt_pass[s]} 轉"', 'f"Pass {lt_pass[s]}"', 'f"第 {lt_pass[s]} 輪"'),
    ('f"行完第 {r+1} 層"', 'f"After layer {r+1}"', 'f"跑完第 {r+1} 層"'),
    ('老實方法:一層跟一支箭嘴', 'Naive: follow one arrow per layer', '逐步做法:一層走一個箭頭'),
    ('Pointer jumping:每層跳嘅距離 double', 'Pointer jumping: reach doubles every layer', 'Pointer jumping:每層可達距離加倍'),
    ('"終點"', '"end"', '"終點"'),
    ('f"query 已經知道 {reach} hop 之後係邊個"', 'f"query now knows who is {reach} hop(s) ahead"', 'f"query 已知道 {reach} 步之後是誰"'),
    ('" — 到終點"', '" — reached the end"', '" — 到達終點"'),
    ('"人腦視覺皮層"', '"Visual cortex"', '"人腦視覺皮層"'),
    ('第一下 feedforward sweep:認到個大概', 'First feedforward sweep: a rough guess', '第一次 feedforward sweep:看出大概'),
    ('訊號喺同一批神經元兜返轉頭:難嘅嘢先睇得清', 'Signal loops back through the same neurons', '訊號回到同一批神經元:困難的才看得清'),
    (r'"Core\n(同一組 weights)"', r'"Core\n(same weights)"', r'"Core\n(同一組權重)"'),
    ('Prelude:token 變做內部表示', 'Prelude: tokens become internal state', 'Prelude:token 轉成內部表示'),
    ('Core 兜多幾轉:同一組 weights 諗多幾步', 'Core loops: same weights, more steps', 'Core 多跑幾輪:同一組權重多推幾步'),
    ('Coda:內部表示變返做答案', 'Coda: internal state becomes the answer', 'Coda:內部表示轉回答案'),
    ('f"訓練見過（1 至 {TH} 步）"', 'f"seen in training (1–{TH} hops)"', 'f"訓練時見過（1 至 {TH} 步）"'),
    ('"訓練冇見過"', '"never seen in training"', '"訓練時沒見過"'),
    ('"條 chain 有幾多步"', '"chain length (hops)"', '"chain 有多少步"'),
    ('"答啱 %"', '"accuracy %"', '"答對 %"'),
    ('f"中間嗰層行 {p} 轉"', 'f"Core layer run {p}×"', 'f"中間那層跑 {p} 輪"'),
    ('同一個 model、同一組 weights（', 'Same model, same weights (', '同一個 model、同一組權重（'),
    (' 粒 parameters），{HW} 訓練 ', ' parameters), trained on {HW} in ', ' 個參數），{HW} 訓練 '),
    (""" 秒", fontsize=11""", """ s", fontsize=11""", """ 秒", fontsize=11"""),
    ('"每秒出幾多 token"', '"tokens per second"', '"每秒輸出多少 token"'),
    ('"記憶體 (GB)"', '"memory (GB)"', '"記憶體 (GB)"'),
    ('"跟箭嘴題答啱 %（唔畀寫草稿）"', '"pointer-task accuracy %"', '"追箭頭題答對 %（不准寫草稿）"'),
    ('"中間 12 層行幾多轉"', '"passes through the 12 core layers"', '"中間 12 層跑多少輪"'),
    ('f"Inkling varloop：行 {P[k-1]} 轉"', 'f"Inkling varloop: passes = {P[k-1]}"', 'f"Inkling varloop：跑 {P[k-1]} 輪"'),
    ('同一份 20 GB checkpoint，M5 Ultra + MLX。轉數越多越慢，記憶體冇變。', 'Same 20 GB checkpoint, M5 Ultra + MLX. More passes = slower; memory unchanged.', '同一份 20 GB checkpoint，M5 Ultra + MLX。輪數越多越慢，記憶體不變。'),
]
col = {"en": 1, "zh": 2, "zh-CN": 2}[LANG]
if LANG == "zh-CN":
    from zh_cn import to_cn
    T = [(r[0], r[1], r[2] if r[2].startswith("for f in") else to_cn(r[2])) for r in T]

def run(script, argv):
    src = open(os.path.join(HERE, script), encoding="utf-8").read()
    for row in T:
        src = src.replace(row[0], row[col])
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(src)
    sys.argv = [f.name] + argv
    try:
        runpy.run_path(f.name, run_name="__main__")
    finally:
        os.unlink(f.name)

run("make_gifs.py", [HERE, OUT])
run("make_gif_own_run.py", [os.path.join(HERE, "result_5090.json"), os.path.join(OUT, "09-my-own-run-rtx5090.gif"), "RTX 5090 (PyTorch)"])
run("make_gif_own_run.py", [os.path.join(HERE, "result_m5ultra_mlx.json"), os.path.join(OUT, "10-my-own-run-m5ultra-mlx.gif"), "M5 Ultra (MLX)"])
run("make_gif_inkling.py", [os.path.join(HERE, "result_inkling_m5ultra_mlx.json"), os.path.join(OUT, "11-inkling-passes-m5ultra-mlx.gif")])

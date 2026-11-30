# 人哋玩 Agent，我就玩 Looped Transformers

[English](https://github.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/blob/main/medium/en.md) · [繁體中文](https://github.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/blob/main/medium/zh-TW.md) · [简体中文](https://github.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/blob/main/medium/zh-CN.md) · **廣東話**

個個都砌緊 Agent。我今次唔跟，走去玩另一樣嘢：**looped transformer**。我喺自己部 RTX 5090 同 M5 Ultra 各訓練咗一個，一個用 PyTorch，一個用 MLX，每次唔使半分鐘。跟住喺四部機將真嘅 looped model Inkling 由 1 轉跑到 5 轉：RTX 5090、L20 同一部 GB10 經 vLLM，Mac 就經 oMLX 0.8.4 同純 MLX。下面由零講起，連 code 同點樣跑都有。

### 一句講晒

> 普通 model 想諗深啲，就要加層數。Looped transformer 唔加層，將中間嗰幾層**行多幾轉**。

就係咁簡單。同一組 weights，用多幾次。

![普通 transformer 同 looped transformer](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh/01-standard-vs-looped.gif)

### 用考試嚟諗

想像你喺度做一條數。

- **Agent 嘅做法**：諗一步，寫低，睇返自己寫咗乜，再諗下一步。張草稿紙愈寫愈長。寫字好慢，紙亦都有限。
- **Looped transformer 嘅做法**：未落筆之前，喺個腦度兜多兩三轉先寫。紙上面一粒字都冇多。

兩樣唔係二揀一。Agent 每一步都係靠個 model 諗，個 model 自己諗得深啲，出面就可以兜少幾轉。

![個 loop 喺邊度兜：Agent 喺外面，looped transformer 喺入面](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/img/zh/01-where-the-loop-lives.png)

### 點解重要

一個 model 有兩樣嘢，以前係綁死一齊嘅：

![即係乜 / 靠乜嚟](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/yue-01.png)

普通 transformer 加一層，兩樣一齊加。想推多幾步，部機就要多啲 RAM。

Looped transformer 將兩樣拆開：weights 佔嘅 RAM 唔變，用時間換步數。所以佢最啱 RAM 緊張嘅地方，例如 laptop、單張顯示卡、手機。

![加層定兜圈：RAM、推理步數同時間嘅示意比較](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/img/zh/02-layers-vs-passes.png)

代價都要講：行 3 轉就慢 3 轉。同埋佢**唔會令個 model 知多咗嘢**，因為 parameters 冇多到。David Louapre 篇原文做過實驗，叫三個細 model 死記 100 萬條 random fact：loop 4 轉嗰個同冇 loop 嗰個記到嘅數幾乎一樣（約 29 萬條），parameters 多 2.4 倍嗰個先記到 66 萬條。

上星期有兩個真 model 就係用呢招：Thinking Machines 嘅 **Inkling 2 Mini**（24 層入面中間 12 層行 3 轉）同 Z.ai 嘅 **GLM-5.4**（28 層行 2 轉）。

### 個 model 入面得三嚿嘢

1.  **Prelude**（開頭）：行一次，將 input 變做 model 自己睇得明嘅嘢。
2.  **Core**（中間）：重複行嘅就係呢嚿。
3.  **Coda**（收尾）：行一次，將結果變返做答案。

![Prelude、Core、Coda 三嚿嘢](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/img/zh/03-prelude-core-coda.png)

成個重點其實得一個 `for` loop：

    x0 = prelude(x)
    x = x0
    for _ in range(passes):      # 行幾多轉，用嗰陣先決定
        x = core(x + x0)         # 同一組 weights；每轉加返 prelude 嘅 output
    answer = coda(x)

每轉加返 `x0` 係為咗穩定：等個 model 每一轉都記得條題目本身係乜。Inkling 都係每轉由 prelude 嘅 output 重新開始。

### 我自己個實驗：跟箭嘴

題目好簡單：32 個 node，每個指住下一個，連成幾條 chain。每個 node 都要答「我條 chain 最尾係邊個」。

![跟箭嘴點解可以每轉 double](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh/02-pointer-jumping.gif)

（示意圖。）老實做法係一層跟一支箭嘴。但 attention 有一招叫 **pointer jumping**：每個 node 同時問「我指住嗰個，佢又指住邊個？」，一層之後個個都知兩步之後係邊個，再一層就四步、八步。每層 double。

呢個題目係原文個尋寶遊戲嘅簡化版，code 係我自己寫嘅。個 model 好細：

- 344,960 粒 parameters，prelude、core、coda 各一層
- 訓練嗰陣 chain **最長 8 步**，每個 step 隨機行 1 至 4 轉
- 測試嗰陣去到 **16 步**，即係佢從來未見過嘅長度

四部機嘅結果（90% 準確度可以去到幾多步）：

![中間行幾多轉 / RTX 5090（PyTorch） / L20（PyTorch） / GB10（PyTorch） / M5 Ultra（MLX）](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/yue-02.png)

![RTX 5090 嘅結果](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh/09-my-own-run-rtx5090.gif)

![M5 Ultra 用 MLX 嘅結果](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh/10-my-own-run-m5ultra-mlx.gif)

睇到三樣嘢：

- **行 1 轉，啱啱好 8 步就停。** 1 轉即係總共 3 層，2 × 2 × 2 = 8。9 步以上係 0%。
- **行多幾轉，冇訓練過嘅 16 步都答到。** Weights 一粒冇改過，只係行多咗。
- **兩部機嘅 model 唔完全一樣。** 5090 嗰個 2 轉已經去到 15 步，Mac 嗰個要 3 轉先穩陣。兩個 framework 開頭嘅 random weights 唔同，訓練出嚟嘅解法就有少少出入。我每部機只係跑咗一次，所以唔好當呢個差別係 MLX 同 PyTorch 邊個叻啲。

時間方面，呢個 model 細到冇乜好比，30 秒同 16 秒都係一眨眼。唔好攞嚟當 Mac 同 5090 嘅 benchmark。

### 喺 Nvidia 點玩

**玩我個細 model**（有 GPU 自動用 CUDA，冇就用 CPU）：

    pip install torch numpy
    python looped_torch.py

想睇佢極限，可以改 `--train-hops 16 --test-hops 32 --train-passes 6`。

**玩真嘢 Inkling。** 我用可以自己揀轉數嘅 research 版（`TML-d24-varloop-research`，大約 20 GB），喺三部 Nvidia 機經 [vLLM](https://github.com/vllm-project/vllm) 實跑咗：RTX 5090（32 GB）、L20（48 GB），同一部 GB10（MSI EdgeXpert：Arm CPU，128 GB 記憶體係 CPU 同 GPU 共用）。

有個伏要講先。我測試嗰日（2026-11-29）vLLM 嘅正式版仲未 load 到 Inkling，所以我喺一個獨立環境裝咗 nightly 版（`0.34.1rc1.dev335`；GB10 係 Arm 架構，用嘅係下一個 commit 嘅 aarch64 wheel，`dev336`）：

    python3 -m venv vllm-venv
    vllm-venv/bin/pip install -U vllm --pre --extra-index-url https://wheels.vllm.ai/nightly

轉數係開 server 嗰陣定嘅，只係 override 入面一個數字，硬碟上面嘅 weights 完全冇變：

    vllm-venv/bin/vllm serve thinkingmachines/TML-d24-varloop-research \
      --hf-overrides '{"text_config": {"loop_num_passes": 3}}' \
      --limit-mm-per-prompt '{"image": 0}' \
      --max-model-len 1024 --gpu-memory-utilization 0.75

    python3 inkling_vllm.py --vllm vllm-venv/bin/vllm --gpu 1 --mem 0.75 --label rtx5090 --max-len 1024   # 我個測試 script

`inkling_vllm.py` 會每個轉數開一個 server，問同 Mac 嗰邊一樣嘅題目，跟住熄返嗰個 server。

結果（同一份 checkpoint，淨係改轉數）：

**每秒出幾多 token**（越高越快）

![轉數 / RTX 5090 / L20 / GB10](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/yue-03.png)

**答啱率**（亂估大約 8%）

![轉數 / RTX 5090 / L20 / GB10](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/yue-04.png)

**每 1,000 個 token 嘅 KV cache**（5090 同 L20 一樣）

![轉數 / KV cache](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/yue-05.png)

![Inkling 喺 RTX 5090、L20 同 GB10 經 vLLM 行 1 至 5 轉](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh/13-inkling-passes-nvidia-vllm.gif)

- **行多一轉就慢一截，慢幾多同估嘅差唔多。** 個 model 有 24 層，中間 12 層重複行，所以 1 轉即係行 24 層，3 轉即係行 48 層。層數 double，5090 就由每秒 349 個 token 變 183 個，差唔多啱啱一半。L20 都一樣（200 變 107）。GB10 跌得少啲（68 變 38）。
- **Weights 冇加過。** 三部機喺每個轉數，vLLM 報嘅 weights 都係 17.64 GiB。
- **KV cache 就會加，呢樣係「RAM 唔變」冇講嘅部分。** 每一轉都要留住自己嘅 attention cache，所以每 1,000 個 token 嘅 context 要用嘅記憶體係直線升，由 1 轉嘅 0.46 GiB 去到 5 轉嘅 1.39 GiB。Prompt 短就唔覺，context 長就會撞到：行 4 轉嗰陣，vLLM 喺我畀佢嘅記憶體入面開唔到 4,096 token 嘅 context，直接唔肯起。
- **跟箭嘴題嘅走勢同 Mac 嗰邊一樣。** 1 轉同 2 轉打和，3 轉上一級，之後冇再進步。題目一樣，一樣「唔畀寫草稿」（淨係睇 "Answer:" 之後第一個 token），每個轉數 280 條題目，跑咗一次，亂估大約 8%。佢支持「嗰幾轉真係有做嘢」，再細嘅結論就講唔到。
- **兩張卡都係共用嘅。** 5090 本身有另一個服務用緊 7 GB，L20 俾人用緊 20 GB，我冇停到佢哋。所以 context 設得好短：5090 係 1,024 token（4、5 轉係 512），L20 係 4,096（4、5 轉係 2,048）。官方話要 32 GB VRAM；context 短嘅話，5090 剩低嗰 23 GB 已經行到。
- **GB10 係三部之中最慢、記憶體最多嗰部。** 佢有 128 GB，不過係 CPU 同 GPU 共用；行 3 轉每秒 38 個 token，5090 係 183 個。佢一樣係共用嘅：LM Studio load 住另外三個 model（大約 53 GB），我冇停到。Context 同 5090 一樣係 1,024 token。
- **GB10 多咗三樣嘢要搞。** 第一，vLLM 第一次開嗰陣要 compile 一個細工具，要有 Python 嘅 header（`python3-dev`）。第二，開得好慢：第一個 server 大約 6 分鐘，之後每個 2 至 3 分鐘，兩張卡只係 24 秒。第三樣最嘥時間：記憶體係共用嘅，vLLM 量「GPU 仲有幾多記憶體」嗰陣個數會變，所以 `--gpu-memory-utilization` 信唔過。設 0.2，佢喺 weights 之外再畀咗 21.4 GiB 做 KV cache；設 0.1 就出 "Error in memory profiling" 唔肯開。最後得嘅做法係直接講明 KV cache 幾大，再將個比例設低：`--kv-cache-memory-bytes 8589934592 --gpu-memory-utilization 0.05`（8 GiB，我個 script 入面係 `--kv-gib 8 --mem 0.05`）。1 轉係用第一個方法跑，2 至 5 轉用固定大細。固定 8 GiB 之下，2 轉嗰陣個 cache 放到 11,389 個 token，5 轉係 5,693 個，即係每 1,000 個 token 0.70 同 1.41 GiB，升幅同兩張卡一樣。
- **唔好攞呢啲速度同下面 Mac 嘅數字當硬件 benchmark 嚟比。** 引擎唔同（呢度係 vLLM，Mac 嗰邊係未 merge 嘅 mlx-lm branch 或者 oMLX），oMLX 用嘅仲要係 4-bit checkpoint。

我都試過 model card 嗰個 `transformers` 寫法（`AutoModelForMultimodalLM.from_pretrained(model_id, text_config={"loop_num_passes": 2})`）。喺我部機 weights load 得好慢，我停咗佢，所以呢條路我保證唔到。另外仲有畀 llama.cpp 用嘅 GGUF 版（`ggml-org/Inkling-2-Mini-GGUF`），我冇跑過。

### 喺 Mac（MLX）點玩

**玩我個細 model**：

    pip install mlx numpy
    python looped_mlx.py

MLX 版同 PyTorch 版係同一個 model、同一條題目，逐行對得返。寫法上最大分別係 MLX 係 lazy 嘅，計完要叫 `mx.eval(...)` 佢先真係做嘢。

**玩真嘢 Inkling**。Mac 上面有兩條路，我兩條都喺部 M5 Ultra 實跑咗：

![路線一：oMLX / 路線二：純 MLX](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/yue-06.png)

![喺 Mac 玩 Inkling 嘅兩條路](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/img/zh/04-mac-two-routes.png)

#### 路線一：oMLX 0.8.4（最易、最快）

[oMLX](https://github.com/jundot/omlx) 係一個 Mac app，入面有 MLX server。佢由 0.8.1 開始支援 Inkling 2 Mini，0.8.4（2026-11-26）再加咗專為 loop 層寫嘅 Metal kernel 同 LoopCD。我部機本身係 0.8.0，早咗一個版本，未有 Inkling 支援，所以升咗去 0.8.4。

做法得三步：

1.  去 [GitHub releases](https://github.com/jundot/omlx/releases) 落 0.8.4 嘅 DMG（macOS 26/27 揀 `macos26-27` 嗰個），換咗舊個 app，重開。設定同 model 都喺 `~/.omlx`，唔會唔見。
2.  喺 oMLX 嘅 download 版面搵 `mlx-community/Inkling-2-Mini-oQ4e-mtp`，16.9 GB。
3.  當普通 OpenAI API 咁用：

<!-- -->

    curl http://localhost:8000/v1/chat/completions \
      -H "Authorization: Bearer $OMLX_API_KEY" -H "Content-Type: application/json" \
      -d '{"model": "Inkling-2-Mini-oQ4e-mtp", "messages": [{"role": "user", "content": "Why is the sky blue?"}]}'

    python3 inkling_omlx.py --model Inkling-2-Mini-oQ4e-mtp --label passes3   # 我個測試 script

落完之後 oMLX 自己認到佢係 `inkling2_loop`，config 寫明 24 層入面第 6 至 18 層行 3 轉。

結果（全部都係 3 轉，M5 Ultra）：

![設定 / 每秒出幾多 token / 記憶體 / 答啱率](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/yue-07.png)

![同樣行 3 轉，oMLX 0.8.4 快幾多](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh/12-inkling-omlx-speed-m5ultra.gif)

- **快咗兩倍幾。** 同樣行 3 轉，由每秒 46 個 token 變 106 個；開埋 MTP 去到 124 個。MTP 即係個 model 一次過估定後面幾個 token，估啱就慳返時間。
- **MTP 淨係改速度，唔改答案。** 開同熄，280 條跟箭嘴題嘅答案一模一樣。
- **LoopCD 喺呢條題目睇唔出分別。** LoopCD 係揀 token 嗰陣攞最後一轉同第一轉比較。開咗之後 280 條答啱 69 條，冇開係 66 條，差 3 條即係冇分別；速度就慢咗一成左右（106 變 94）。開 LoopCD 加 MTP 嗰組三次計時係 83、104、120，好飄，104 呢個數唔好睇得太實。
- **兩條路嘅數唔可以直接比。** Checkpoint 唔同（4-bit 16 GB 對原裝 20 GB），所以「快兩倍幾」入面有幾多係 oMLX 嘅 kernel、幾多係量化，我分唔開。答啱率嘅量度方法同題目亦有少少唔同，24% 對 28% 唔代表 oMLX 版差啲。
- **喺 oMLX 熄唔到 thinking。** 我喺 chat API 傳 `reasoning_effort: "none"`，佢照樣先寫一段 thinking。所以「唔畀寫草稿」嘅測試我改用 `/v1/completions`，自己砌 prompt，逼佢由 "Answer:" 之後直接答。
- **喺 oMLX 改到轉數，但得 3 轉有用。** 介面冇得揀轉數，不過佢係讀 model folder 入面 `config.json` 嘅 `loop_config.num_passes`。我備份咗個 config，逐次改做 1 至 5，unload 再 load，做完還原（`code/omlx_passes.sh`）：

![轉數 / 每秒出幾多 token / 記憶體 / 答啱率](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/yue-08.png)

速度照樣跟轉數跌，但答啱率一離開 3 轉就跌到亂估（約 8%）或者更差。原因係呢份 checkpoint 訓練嗰陣固定行 3 轉（config 寫住 `is_varloop: false`），唔似路線二嗰份 research 版係訓練到 1 至 5 轉都得。所以喺 oMLX 改轉數只係換到速度，換唔到可以用嘅答案；想逐個轉數試，仍然要行路線二。今次 3 轉三次計時係 97、113、126（中位數 113），上面個表嗰次係 124，即係呢個數本身有一成左右上落。記憶體得 3 轉係 18.4 GB，其餘係 17.7 GB，同熄咗 MTP 嗰個數一樣，似係 MTP 喺其他轉數冇開到，呢點我冇再查。

#### 路線二：純 MLX（可以自己揀轉數）

呢條路用嘅係可以自己揀轉數嘅 research 版 `TML-d24-varloop-research`（一個 20 GB 嘅 checkpoint）。

有個伏要先講：官方 blog 寫 `pip install mlx-lm` 就得，但我試嗰陣（2026-11-29）最新 release 0.32.2 入面仲未有 Inkling。支援仲係一個未 merge 嘅 pull request（[\#2086](https://github.com/ml-explore/mlx-lm/pull/2086)），要裝嗰條 branch，仲要 Python 3.11 或以上：

    export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_MLX_LM=0.32.3
    pip install "mlx-lm @ https://github.com/jundot/mlx-lm/archive/e2b5bbd3bd.zip"
    python inkling_passes_mlx.py        # 行 1 至 5 轉，逐個測

改轉數只係改 config 入面一個數，weights 完全一樣：

    cfg = json.load(open(f"{path}/config.json"))["text_config"]
    cfg["loop_config"]["num_passes"] = 2            # 1 至 5
    model, tok = load(path, model_config={"text_config": cfg})

結果（同一份 checkpoint，淨係改轉數）：

![中間 12 層行幾多轉 / 每秒出幾多 token / 記憶體 / 答啱率](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/yue-09.png)

![Inkling varloop 喺 M5 Ultra 行 1 至 5 轉](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh/11-inkling-passes-m5ultra-mlx.gif)

- **記憶體一粒都冇加（我啲 prompt 都好短），速度就跟住轉數跌。** 呢個就係上面講嘅「RAM 唔變，用時間換步數」，喺真 model 度睇得好清楚。
- **跟箭嘴題：1 轉去到 3 轉有進步，之後就停。** 題目同我個細 model 嗰條一樣，不過寫成英文句子（"Amy points to Ben."）。我唔畀佢寫草稿，直接睇佢喺 "Answer:" 之後第一個 token 揀邊個名，即係淨係靠入面兜圈。亂估大約得 8%。
- **呢個數唔好睇得太重。** 每格只係 40 條題目，跑咗一次，1 步嘅題目都只係答啱三成左右。佢證明到「多兩轉有幫助」呢個方向，證明唔到幾多轉最好。呢個 model 平時係會先寫一段 thinking 先答嘅，我係特登收起咗佢嗰張草稿紙。

有一樣要知：MLX 係 Apple Silicon 專用。我試過喺 Linux 行，CPU 版慢到跑唔完，CUDA 版喺部 GPU 機 compile 唔到。Nvidia 就用 PyTorch 同 vLLM，Mac 就用 MLX，唔好撈亂。

### 四部機擺埋一齊

上面 Nvidia 同 Mac 分開講，呢度將四部機放埋同一個表。全部用同一份 research checkpoint，淨係改轉數；三部 Nvidia 機用 vLLM，Mac 用純 MLX。最後一欄 oMLX 係另一份 4-bit checkpoint（`Inkling-2-Mini-oQ4e-mtp`），訓練嗰陣固定 3 轉。

**每秒出幾多 token**（越高越快）

![轉數 / RTX 5090 / L20 / GB10 / M5 Ultra（純 MLX） / M5 Ultra（oMLX）](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/yue-10.png)

**答啱率**（亂估大約 8%）

![轉數 / RTX 5090 / L20 / GB10 / M5 Ultra（純 MLX） / M5 Ultra（oMLX）](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/yue-11.png)

oMLX 嗰欄係改 config 逐個轉數行出嚟。佢快過純 MLX，但嗰份 checkpoint 訓練嗰陣固定 3 轉，所以得 3 轉答得啱，其餘轉數跌到亂估水平。

![Inkling 喺四部機行 1 至 5 轉](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh/14-inkling-passes-four-machines.gif)

- **「答啱」即係跟箭嘴題嘅答啱率。** 題目畀一串「Amy 指住 Ben、Ben 指住 Carl……」，問由某個人開始跟住箭嘴行幾步會去到邊個。Model 唔准寫草稿，淨係睇佢第一個答案，所以佢只可以靠入面兜圈去計。280 條題目答啱幾多個百分比，就係呢個數；亂估大約 8%。
- **四部機走勢一樣。** 轉數越多越慢；答啱率喺 3 轉上一級，之後冇再升。
- **Mac 唔係最差，要睇用邊個引擎。** 淨係睇 3 轉（Inkling 2 Mini 嘅設定），由快到慢排：

![3 轉排名 / 機器 / 引擎 / 每秒 token / 答啱率](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/yue-12.png)

用純 MLX，Mac 只係快過 GB10；轉用 oMLX 就快過 L20，僅次於 5090。圖入面斜紋嗰組柱就係 oMLX。排名表用嘅 124 係之前單獨跑 3 轉嗰次，逐個轉數跑嗰次係 113，兩個數都快過 L20。

- **唔好當硬件 benchmark。** Mac 用嘅引擎唔同（MLX 對 vLLM），每格只跑咗一次。oMLX 用嘅係另一份 4-bit checkpoint，訓練嗰陣固定 3 轉，所以佢快咗幾多係引擎、幾多係量化，分唔到。

### 引擎調校：同一部機可以快好多

上面個排名唔係硬件嘅極限。同一部 M5 Ultra，由純 MLX 轉去 oMLX，3 轉就由每秒 46 個 token 變 124 個，部機冇變過，變嘅係 inference 引擎同佢啲設定。所以睇呢類數字，要問埋「引擎調校咗未」。

我實際量到嘅調校：

![調校 / 機器 / 結果](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/medium/tables/yue-13.png)

仲有幾樣我**冇試**，但好可能有幫助：

- **Nvidia 用量化 checkpoint。** 三部 Nvidia 機行嘅係原裝 weights（17.64 GiB），Mac 最快嗰個結果用嘅係 4-bit。即係話 Nvidia 嗰邊仲未用到 Mac 用咗嘅招。
- **同時處理多個 request。** 我全部係一次問一條。vLLM 嘅強項係 batching，多人同時用嗰陣，總輸出量通常高過單一 request 好多。
- **清走張卡上面其他嘢。** 5090 同 GB10 測試嗰陣都有其他服務佔住記憶體，冇得用長 context。
- **GB10 嘅啟動時間。** 每個 server 要 2 至 6 分鐘先開到，我冇去搵原因。

一句講晒：硬件決定上限，引擎同設定決定你去到上限嘅幾多成。Looped model 仲新，各個引擎嘅支援啱啱先出（vLLM 要 nightly 版，oMLX 0.8.4 先有 loop kernel），所以呢啲數字之後好可能再升。

### 點樣扮人腦

![人腦同 looped transformer](https://raw.githubusercontent.com/Deep-AI-Alliance-DAA/Looped-Transformers-Hands-On/27580b2539ceb75280b8ad9ca4414bd2a1478d18/gif/zh/08-brain-vs-loop.gif)

呢段係類比，唔係話兩樣嘢一樣。

- **個腦本身就識兜圈。** 普通 transformer 係單程路，訊號由第一層行到最後一層就完。視覺皮層唔係，高層有大量連接返落低層，同一批神經元會處理多過一次。
- **易嘅一下搞掂，難嘅兜多幾轉。** 你認朋友塊面唔使諗，計 17 × 23 就要諗一陣。原文有個實驗，個 model 自己學識短 chain 早啲收手、長 chain 做耐啲，冇人教過佢。
- **用時間換深度，唔係用體積。** 頭骨得咁大。條題目難咗，你唔會生多幾層腦，你係諗耐啲。
- **諗耐啲幫唔到你記返未背過嘅嘢。** 同上面「loop 唔會加記性」係同一回事。

唔似嘅地方：個腦係連續咁運作，唔係整整齊齊行 3 轉；每層之間都有來回，唔係成嚿行完再由頭嚟過；學習方法亦唔同。所以準確講法係 looped transformer **借咗個腦一個設計原則**，唔係模擬咗個腦。

### 總結

Agent 係喺 model 出面兜圈，每轉都要寫字。Looped transformer 係喺入面兜圈，唔使寫字。兜圈買到嘅係推理步數，買唔到知識；慳嘅係 RAM，畀嘅係時間。我個 34 萬 parameters 嘅細 model，訓練只見過 8 步嘅題目，行多兩轉就答到 16 步，喺 5090、L20、GB10 同 M5 Ultra 都重現到。真 model Inkling 喺 RTX 5090、L20、GB10 同 Mac 都係行多一轉就慢一截，weights 大細冇變；會加嘅得 KV cache，context 長嗰陣就要留意。喺 Mac，oMLX 0.8.4 行同樣 3 轉比純 MLX 快兩倍幾。

### 檔案同出處

- Code：`code/looped_torch.py`（Nvidia）、`code/looped_mlx.py`（Mac）、`code/inkling_passes_mlx.py`（純 MLX，Inkling 行 1 至 5 轉）、`code/inkling_omlx.py`（經 oMLX 測 Inkling）、`code/omlx_passes.sh`（喺 oMLX 改 config 行 1 至 5 轉）、`code/inkling_vllm.py`（Nvidia 經 vLLM，Inkling 行 1 至 5 轉）
- 我嘅 run 結果同 log：`source/result_5090.json`、`source/result_l20.json`、`source/result_gb10.json`、`source/result_m5ultra_mlx.json`、`source/result_inkling_m5ultra_mlx.json`、`source/result_inkling_m5ultra_omlx.json`、`source/result_inkling_m5ultra_omlx_passes.json`、`source/result_inkling_5090_vllm.json`、`source/result_inkling_l20_vllm.json`、`source/result_inkling_gb10_vllm.json`、`source/run_*.log`
- 個 idea、chain 題目同「死記 fact」實驗嘅數字出自 David Louapre, [Looped Transformers: Thinking twice with the same weights](https://huggingface.co/spaces/dlouapre/looped-transformers)（Hugging Face，2026-11-25，CC BY 4.0）。GIF 01、02、08 係我重畫嘅示意圖。
- Inkling 2 Mini 嘅 run 法同硬件要求：[Hugging Face blog](https://hf.co/blog/inkling2mini)、[TML-d24-varloop-research model card](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)
- GLM-5.4：[Z.ai overview](https://docs.z.ai/guides/llm/glm-5.4)
- oMLX：[GitHub releases](https://github.com/jundot/omlx/releases)（0.8.1 開始支援 Inkling 2 Mini，0.8.4 加 loop kernel 同 LoopCD）、[Inkling-2-Mini-oQ4e-mtp](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ4e-mtp)
